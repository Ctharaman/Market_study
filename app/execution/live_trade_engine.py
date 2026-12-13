import logging
import math
from datetime import datetime, time
from typing import Any, Dict, List, Optional
import pandas as pd

from app.backtest.costs import apply_slippage, leg_cost
from app.config.cost_config import CostConfig
from app.database.live_database import get_live_db
from app.execution.streaming_strategy_engine import StreamingSignal, StreamingStrategyEngine
from app.gateways.base_gateway import BaseBrokerGateway
from app.notification.whatsapp_notifier import (
    send_emergency_square_off_alert,
    send_trade_entry_alert,
    send_trade_exit_alert,
    send_trade_modification_alert,
)
from app.risk.position_sizing import (
    BASE_CAPITAL_SLAB,
    BASE_TRADE_MARGIN_PCT,
    calculate_slab_quantity,
    compute_capital_slab_multiplier,
    get_default_stoploss_pct,
)
from app.strategy.strategy_store import get_strategy

logger = logging.getLogger(__name__)


class LiveTradeEngine:
    """
    Live Algorithmic Execution Engine for Upstox & Kotak Neo.
    Enforces 'Signal-Bar Close':
    Instant market order execution as soon as a candle completes,
    recording verified broker fill price and fill timestamp into trade log.
    """

    def __init__(
        self,
        gateway: BaseBrokerGateway,
        strategy_name: str,
        symbol: str,
        isin: str,
        timeframe: int = 1,
        capital: float = 100_000.0,
        lot_size: int = 65,
        target_pct: float = 3.0,
        stoploss_pct: Optional[float] = None,
        trailing_sl_enabled: bool = False,
        trail_beyond_target: bool = False,
        max_daily_loss: float = 2_000.0,
        max_sl_trades: int = 3,
        square_off_time: str = "15:15",
    ):
        self.gateway = gateway
        self.strategy_name = strategy_name
        self.symbol = symbol
        self.isin = isin
        self.timeframe = timeframe
        self.capital = capital
        self.lot_size = lot_size
        self.target_pct = target_pct
        self.stoploss_pct = (
            float(stoploss_pct)
            if stoploss_pct is not None
            else get_default_stoploss_pct(
                symbol=symbol,
                strategy_name=strategy_name,
                default_non_sensex=2.0,
            )
        )
        self.trailing_sl_enabled = trailing_sl_enabled
        self.trail_beyond_target = trail_beyond_target
        self.max_daily_loss = max_daily_loss
        self.max_sl_trades = int(max_sl_trades or 3)
        self.square_off_time = square_off_time

        # Strategy engine
        self.engine = StreamingStrategyEngine.from_saved_strategy(
            symbol=symbol,
            strategy_name=strategy_name,
        )

        # Database
        self.db = get_live_db()
        self.session_id = self.db.start_session(
            gateway=gateway.gateway_name,
            strategy_name=strategy_name,
            symbol=symbol,
            isin=isin,
            timeframe=timeframe,
            capital=capital,
        )

        # Execution tracking
        self.open_position: Optional[Dict[str, Any]] = None
        self.is_active = True
        self.daily_pnl = 0.0
        self.daily_loss = 0.0
        self.daily_sl_trades = 0
        self.day_start_capital = float(capital or 100_000.0)
        self.current_capital = float(capital or 100_000.0)
        self.total_trades = 0
        self.trade_counter = 0
        self.logs: List[Dict[str, Any]] = []
        self.cost_cfg = CostConfig()

        self._log("INFO", f"Live Trading Session #{self.session_id} initialized on {gateway.gateway_name} Gateway")

    def warmup(self, candles_df: pd.DataFrame) -> int:
        """Prime strategy indicators with historical candles before live stepping."""
        if candles_df is None or candles_df.empty:
            return 0
        warmed = 0
        for _, row in candles_df.iterrows():
            self.engine.on_candle(row)
            warmed += 1
        self._log("INFO", f"Engine pre-warmed with {warmed} historical bars. Indicators primed.")
        return warmed

    def _log(self, level: str, message: str) -> None:
        entry = {
            "timestamp": datetime.now().strftime("%H:%M:%S"),
            "level": level,
            "message": message,
        }
        self.logs.insert(0, entry)
        logger.info("[%s] %s", level, message)

    def on_candle_close(self, candle: pd.Series) -> Dict[str, Any]:
        """
        Invoked immediately upon candle close.
        Evaluates stop/target exits first, then fires new signal entries.
        """
        if not self.is_active:
            return {"status": "HALTED"}

        ts = str(candle["timestamp"])
        open_p = float(candle["open"])
        high_p = float(candle["high"])
        low_p = float(candle["low"])
        close_p = float(candle["close"])

        # Check square-off time (e.g. 15:15 IST)
        now_time = datetime.now().time()
        sq_parts = self.square_off_time.split(":")
        sq_t = time(int(sq_parts[0]), int(sq_parts[1]))

        # 1. Evaluate open position exits
        if self.open_position is not None:
            self._evaluate_exits(candle, close_p, high_p, low_p, now_time, sq_t)

        # Check per-broker daily loss & SL trades circuit breakers using unified capital-slab multiplier
        cap_for_limit = float(self.day_start_capital or self.capital or BASE_CAPITAL_SLAB)
        risk_mult = compute_capital_slab_multiplier(cap_for_limit)
        eff_max_daily_loss = float(self.max_daily_loss) * risk_mult
        if self.daily_sl_trades >= self.max_sl_trades:
            self._log("WARNING", f"Max Daily SL Trades limit hit ({self.daily_sl_trades}/{self.max_sl_trades}). Trading paused.")
            self.is_active = False
            self.db.update_session_status(self.session_id, "MAX_SL_LIMIT", self.total_trades, self.daily_pnl)
            return {"status": "MAX_SL_HALT"}
        if self.daily_loss >= eff_max_daily_loss or self.daily_pnl <= -eff_max_daily_loss:
            self._log("WARNING", f"Max Daily Loss limit hit (Total Daily Loss: ₹{self.daily_loss:,.2f}, Limit: ₹{eff_max_daily_loss:,.2f}). Trading paused.")
            self.is_active = False
            self.db.update_session_status(self.session_id, "DAILY_LOSS_LIMIT", self.total_trades, self.daily_pnl)
            return {"status": "MAX_LOSS_HALT"}

        # 2. Check new entries on candle close
        signal = self.engine.on_candle(candle)

        if self.open_position is None and now_time < sq_t and self.is_active:
            if signal.decision in ("LONG", "SHORT"):
                self._execute_entry(signal, candle, close_p, ts)

        return {"status": "OK", "last_close": close_p, "signal": signal.decision, "score": signal.score}

    def _execute_entry(self, signal, candle: pd.Series, close_p: float, ts: str) -> None:
        side = signal.decision
        order_side = "BUY" if side == "LONG" else "SELL"
        qty, capital_mult, trade_margin_budget = calculate_slab_quantity(
            current_capital=float(self.current_capital or self.capital or BASE_CAPITAL_SLAB),
            entry=close_p,
            lot_size=self.lot_size,
            base_slab=BASE_CAPITAL_SLAB,
            margin_pct=BASE_TRADE_MARGIN_PCT,
            min_one_lot_fallback=(self.lot_size > 1),
        )
        if qty <= 0:
            self._log(
                "WARNING",
                f"Skipping {side} entry on {self.symbol}: insufficient margin budget "
                f"(₹{trade_margin_budget:,.2f}) at price ₹{close_p:.2f} for lot size {self.lot_size}.",
            )
            return

        # Place instant Market Order through Gateway
        try:
            order = self.gateway.place_market_order(
                symbol=self.symbol,
                side=order_side,
                quantity=qty,
                isin=self.isin,
                reference_price=close_p,
            )
        except Exception as e:
            self._log("ERROR", f"Order execution failed on {self.gateway.gateway_name}: {e}")
            self.db.record_order({
                "session_id": self.session_id,
                "gateway": self.gateway.gateway_name,
                "order_id": f"REJECTED-{int(datetime.now().timestamp())}",
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "symbol": self.symbol,
                "side": order_side,
                "quantity": qty,
                "price": close_p,
                "status": "REJECTED",
                "reason": str(e),
            })
            raise

        if order.status != "FILLED":
            self.db.record_order({
                "session_id": self.session_id,
                "gateway": self.gateway.gateway_name,
                "order_id": order.order_id,
                "timestamp": order.fill_time or ts,
                "symbol": self.symbol,
                "side": order_side,
                "quantity": qty,
                "price": order.price or close_p,
                "status": order.status,
                "reason": order.reason or f"Order {order.status}",
            })
            raise RuntimeError(f"Order {order.status}: {order.reason}")

        # Verified broker fill parameters
        fill_price = order.fill_price or close_p
        fill_time = order.fill_time or ts

        # Compute Stop Loss & Target prices
        if side == "LONG":
            sl_price = round(fill_price * (1.0 - self.stoploss_pct / 100.0), 2)
            tp_price = round(fill_price * (1.0 + self.target_pct / 100.0), 2)
        else:
            sl_price = round(fill_price * (1.0 + self.stoploss_pct / 100.0), 2)
            tp_price = round(fill_price * (1.0 - self.target_pct / 100.0), 2)

        self.trade_counter += 1
        self.open_position = {
            "trade_id": self.trade_counter,
            "side": side,
            "quantity": qty,
            "signal_time": ts,
            "entry_time": fill_time,
            "entry_price": fill_price,
            "stop_loss": sl_price,
            "target": tp_price,
            "score": signal.score,
            "peak_price": fill_price,
            "target_reached": False,
        }

        # Record order to DB
        self.db.record_order({
            "session_id": self.session_id,
            "gateway": self.gateway.gateway_name,
            "order_id": order.order_id,
            "timestamp": fill_time,
            "symbol": self.symbol,
            "side": order_side,
            "quantity": qty,
            "price": fill_price,
            "status": "FILLED",
            "reason": f"SIGNAL_{side} (Score: {signal.score})",
        })

        self._log("INFO", f"Triggered {side} {qty} qty at Market. Fill: ₹{fill_price:.2f} @ {fill_time} | SL: {sl_price} | TP: {tp_price}")
        try:
            send_trade_entry_alert(
                gateway=self.gateway.gateway_name,
                strategy=self.strategy_name,
                symbol=self.symbol,
                side=side,
                quantity=qty,
                entry_price=fill_price,
                stop_loss=sl_price,
                target=tp_price,
                score=signal.score,
                order_id=order.order_id,
                product=getattr(self.gateway, "default_product", None),
                account_name=getattr(self.gateway, "account_name", None),
            )
        except Exception as wa_err:
            logger.debug("WhatsApp entry alert note (%s): %s", self.gateway.gateway_name, wa_err)

    def _evaluate_exits(self, candle: pd.Series, close_p: float, high_p: float, low_p: float, now_time: time, sq_t: time) -> None:
        pos = self.open_position
        side = pos["side"]
        entry_p = pos["entry_price"]
        sl_p = pos["stop_loss"]
        tp_p = pos["target"]
        qty = pos["quantity"]

        exit_triggered = False
        exit_price = close_p
        exit_reason = ""

        # A. Square-off time reached
        if now_time >= sq_t:
            exit_triggered = True
            exit_price = close_p
            exit_reason = "SQUARE_OFF"

        # B. Check Stop Loss & Target
        prev_sl_p = sl_p
        prev_tp_p = tp_p
        mod_reason = None
        peak_gain_pct = 0.0
        if not exit_triggered:
            if side == "LONG":
                pos["peak_price"] = max(pos.get("peak_price", entry_p), high_p)
                peak_gain_pct = (pos["peak_price"] - entry_p) / entry_p * 100.0 if entry_p > 0 else 0.0
                close_gain_pct = (close_p - entry_p) / entry_p * 100.0 if entry_p > 0 else 0.0
                gain_val = max(peak_gain_pct, close_gain_pct)
                if gain_val >= 25.0:
                    n = int((gain_val - 25.0) // 15.0)
                    new_tgt_pct = 45.0 + n * 15.0
                    new_sl_pct = 15.0 + n * 15.0
                    trailed_tgt = round(entry_p * (1.0 + new_tgt_pct / 100.0), 2)
                    trailed_sl = round(entry_p * (1.0 + new_sl_pct / 100.0), 2)
                    if trailed_tgt > tp_p:
                        pos["target"] = trailed_tgt
                        tp_p = trailed_tgt
                    if trailed_sl > sl_p:
                        pos["stop_loss"] = trailed_sl
                        sl_p = trailed_sl
                        pos["trailing_active"] = True
                    mod_reason = f"Milestone +{25 + n * 15}% Profit (Target ➔ +{new_tgt_pct:.0f}%, SL ➔ +{new_sl_pct:.0f}%)"
                elif gain_val >= 15.0:
                    trailed_5pct = round(entry_p * 1.05, 2)
                    if trailed_5pct > sl_p:
                        pos["stop_loss"] = trailed_5pct
                        sl_p = trailed_5pct
                        pos["trailing_active"] = True
                        mod_reason = "Milestone +15% Profit (SL Trailed to Lock +5%)"
                elif gain_val >= 10.0:
                    trailed_0pct = round(entry_p * 1.0, 2)
                    if trailed_0pct > sl_p:
                        pos["stop_loss"] = trailed_0pct
                        sl_p = trailed_0pct
                        pos["trailing_active"] = True
                        mod_reason = "Milestone +10% Profit (SL Trailed to Breakeven 0%)"

                if abs(sl_p - prev_sl_p) >= 0.05 or abs(tp_p - prev_tp_p) >= 0.05:
                    try:
                        send_trade_modification_alert(
                            gateway=self.gateway.gateway_name,
                            strategy=self.strategy_name,
                            symbol=self.symbol,
                            new_sl=sl_p if abs(sl_p - prev_sl_p) >= 0.05 else None,
                            new_target=tp_p if abs(tp_p - prev_tp_p) >= 0.05 else None,
                            old_sl=prev_sl_p if abs(sl_p - prev_sl_p) >= 0.05 else None,
                            old_target=prev_tp_p if abs(tp_p - prev_tp_p) >= 0.05 else None,
                            current_ltp=close_p,
                            reason=mod_reason or "Dynamic SL / Target Update",
                            trade_id=pos.get("trade_id"),
                            entry_price=entry_p,
                            side=side,
                            quantity=qty,
                            peak_gain_pct=round(peak_gain_pct, 2),
                            order_mode=getattr(self.gateway, "default_product", "NRML"),
                            account_name=getattr(self.gateway, "account_name", None),
                        )
                    except Exception as wa_err:
                        logger.debug("WhatsApp SL/Target alert note (%s): %s", self.gateway.gateway_name, wa_err)

                if low_p <= sl_p:
                    exit_triggered = True
                    exit_price = sl_p
                    exit_reason = "TRAILING_STOP" if pos.get("trailing_active") or sl_p >= entry_p else "STOP_LOSS"
                elif high_p >= tp_p:
                    if self.trailing_sl_enabled and self.trail_beyond_target:
                        pos["target_reached"] = True
                        new_runner_sl = max(pos["stop_loss"], round(high_p * (1.0 - 0.01), 2))
                        if abs(new_runner_sl - pos["stop_loss"]) >= 0.05:
                            old_r_sl = pos["stop_loss"]
                            pos["stop_loss"] = new_runner_sl
                            sl_p = new_runner_sl
                            try:
                                send_trade_modification_alert(
                                    gateway=self.gateway.gateway_name,
                                    strategy=self.strategy_name,
                                    symbol=self.symbol,
                                    new_sl=new_runner_sl,
                                    old_sl=old_r_sl,
                                    current_ltp=close_p,
                                    reason="Runner Trailing SL Beyond Target",
                                    trade_id=pos.get("trade_id"),
                                    entry_price=entry_p,
                                    side=side,
                                    quantity=qty,
                                    peak_gain_pct=round(peak_gain_pct, 2),
                                    order_mode=getattr(self.gateway, "default_product", "NRML"),
                                    account_name=getattr(self.gateway, "account_name", None),
                                )
                            except Exception:
                                pass
                    else:
                        exit_triggered = True
                        exit_price = tp_p
                        exit_reason = "TARGET"
            else:  # SHORT
                pos["trough_price"] = min(pos.get("trough_price", entry_p), low_p)
                peak_gain_pct = (entry_p - pos["trough_price"]) / entry_p * 100.0 if entry_p > 0 else 0.0
                close_gain_pct = (entry_p - close_p) / entry_p * 100.0 if entry_p > 0 else 0.0
                gain_val = max(peak_gain_pct, close_gain_pct)
                if gain_val >= 25.0:
                    n = int((gain_val - 25.0) // 15.0)
                    new_tgt_pct = 45.0 + n * 15.0
                    new_sl_pct = 15.0 + n * 15.0
                    trailed_tgt = round(entry_p * (1.0 - new_tgt_pct / 100.0), 2)
                    trailed_sl = round(entry_p * (1.0 - new_sl_pct / 100.0), 2)
                    if trailed_tgt < tp_p:
                        pos["target"] = trailed_tgt
                        tp_p = trailed_tgt
                    if trailed_sl < sl_p:
                        pos["stop_loss"] = trailed_sl
                        sl_p = trailed_sl
                        pos["trailing_active"] = True
                    mod_reason = f"Milestone +{25 + n * 15}% Profit (Target ➔ +{new_tgt_pct:.0f}%, SL ➔ +{new_sl_pct:.0f}%)"
                elif gain_val >= 15.0:
                    trailed_5pct = round(entry_p * 0.95, 2)
                    if trailed_5pct < sl_p:
                        pos["stop_loss"] = trailed_5pct
                        sl_p = trailed_5pct
                        pos["trailing_active"] = True
                        mod_reason = "Milestone +15% Profit (SL Trailed to Lock +5%)"
                elif gain_val >= 10.0:
                    trailed_0pct = round(entry_p * 1.0, 2)
                    if trailed_0pct < sl_p:
                        pos["stop_loss"] = trailed_0pct
                        sl_p = trailed_0pct
                        pos["trailing_active"] = True
                        mod_reason = "Milestone +10% Profit (SL Trailed to Breakeven 0%)"

                if abs(sl_p - prev_sl_p) >= 0.05 or abs(tp_p - prev_tp_p) >= 0.05:
                    try:
                        send_trade_modification_alert(
                            gateway=self.gateway.gateway_name,
                            strategy=self.strategy_name,
                            symbol=self.symbol,
                            new_sl=sl_p if abs(sl_p - prev_sl_p) >= 0.05 else None,
                            new_target=tp_p if abs(tp_p - prev_tp_p) >= 0.05 else None,
                            old_sl=prev_sl_p if abs(sl_p - prev_sl_p) >= 0.05 else None,
                            old_target=prev_tp_p if abs(tp_p - prev_tp_p) >= 0.05 else None,
                            current_ltp=close_p,
                            reason=mod_reason or "Dynamic SL / Target Update",
                            trade_id=pos.get("trade_id"),
                            entry_price=entry_p,
                            side=side,
                            quantity=qty,
                            peak_gain_pct=round(peak_gain_pct, 2),
                            order_mode=getattr(self.gateway, "default_product", "NRML"),
                            account_name=getattr(self.gateway, "account_name", None),
                        )
                    except Exception as wa_err:
                        logger.debug("WhatsApp SL/Target alert note (%s): %s", self.gateway.gateway_name, wa_err)

                if high_p >= sl_p:
                    exit_triggered = True
                    exit_price = sl_p
                    exit_reason = "TRAILING_STOP" if pos.get("trailing_active") or sl_p <= entry_p else "STOP_LOSS"
                elif low_p <= tp_p:
                    if self.trailing_sl_enabled and self.trail_beyond_target:
                        pos["target_reached"] = True
                        new_runner_sl = min(pos["stop_loss"], round(low_p * (1.0 + 0.01), 2))
                        if abs(new_runner_sl - pos["stop_loss"]) >= 0.05:
                            old_r_sl = pos["stop_loss"]
                            pos["stop_loss"] = new_runner_sl
                            sl_p = new_runner_sl
                            try:
                                send_trade_modification_alert(
                                    gateway=self.gateway.gateway_name,
                                    strategy=self.strategy_name,
                                    symbol=self.symbol,
                                    new_sl=new_runner_sl,
                                    old_sl=old_r_sl,
                                    current_ltp=close_p,
                                    reason="Runner Trailing SL Beyond Target",
                                    trade_id=pos.get("trade_id"),
                                    entry_price=entry_p,
                                    side=side,
                                    quantity=qty,
                                    peak_gain_pct=round(peak_gain_pct, 2),
                                    order_mode=getattr(self.gateway, "default_product", "NRML"),
                                    account_name=getattr(self.gateway, "account_name", None),
                                )
                            except Exception:
                                pass
                    else:
                        exit_triggered = True
                        exit_price = tp_p
                        exit_reason = "TARGET"

        if exit_triggered:
            order_side = "SELL" if side == "LONG" else "BUY"
            exit_order = self.gateway.place_market_order(
                symbol=self.symbol,
                side=order_side,
                quantity=qty,
                reference_price=exit_price,
            )

            fill_exit_p = exit_order.fill_price or exit_price
            exit_time = exit_order.fill_time or str(candle["timestamp"])

            # P&L calculations
            gross_pnl = round(qty * (fill_exit_p - entry_p) if side == "LONG" else qty * (entry_p - fill_exit_p), 2)
            charges = round(exit_order.charges, 2)
            net_pnl = round(gross_pnl - charges, 2)

            self.daily_pnl += net_pnl
            self.current_capital += net_pnl
            if net_pnl < 0:
                self.daily_loss += abs(net_pnl)
            if str(exit_reason or "").upper() in ("STOP_LOSS", "SL", "STOPLOSS"):
                self.daily_sl_trades += 1
            self.total_trades += 1

            # Save trade record
            self.db.record_trade({
                "session_id": self.session_id,
                "gateway": self.gateway.gateway_name,
                "strategy_name": self.strategy_name,
                "symbol": self.symbol,
                "trade_id": pos["trade_id"],
                "side": side,
                "quantity": qty,
                "signal_time": pos["signal_time"],
                "entry_time": pos["entry_time"],
                "entry_price": entry_p,
                "exit_time": exit_time,
                "exit_price": fill_exit_p,
                "exit_reason": exit_reason,
                "gross_pnl": gross_pnl,
                "charges": charges,
                "net_pnl": net_pnl,
                "stop_loss": sl_p,
                "target": tp_p,
                "score": pos["score"],
            })

            self.db.record_order({
                "session_id": self.session_id,
                "gateway": self.gateway.gateway_name,
                "order_id": exit_order.order_id,
                "timestamp": exit_time,
                "symbol": self.symbol,
                "side": order_side,
                "quantity": qty,
                "price": fill_exit_p,
                "status": "FILLED",
                "reason": f"EXIT_{exit_reason}",
            })

            self._log("INFO", f"Closed {side} trade ({exit_reason}) at ₹{fill_exit_p:.2f} | Net P&L: ₹{net_pnl:+,.2f}")
            try:
                send_trade_exit_alert(
                    gateway=self.gateway.gateway_name,
                    strategy=self.strategy_name,
                    symbol=self.symbol,
                    side=side,
                    quantity=qty,
                    entry_price=entry_p,
                    exit_price=fill_exit_p,
                    net_pnl=net_pnl,
                    exit_reason=exit_reason,
                    peak_gain_pct=round(peak_gain_pct, 2),
                    account_name=getattr(self.gateway, "account_name", None),
                )
            except Exception as wa_err:
                logger.debug("WhatsApp exit alert note (%s): %s", self.gateway.gateway_name, wa_err)
            self.open_position = None
            self.db.update_session_status(self.session_id, "ACTIVE", self.total_trades, self.daily_pnl)

    def emergency_square_off(self) -> None:
        """Emergency Kill Switch: instantly square off open position at market."""
        if self.open_position is not None:
            pos = self.open_position
            side = pos["side"]
            qty = pos["quantity"]
            order_side = "SELL" if side == "LONG" else "BUY"

            order = self.gateway.place_market_order(
                symbol=self.symbol,
                side=order_side,
                quantity=qty,
            )
            exit_p = order.fill_price or pos["entry_price"]
            gross_pnl = round(qty * (exit_p - pos["entry_price"]) if side == "LONG" else qty * (pos["entry_price"] - exit_p), 2)
            net_pnl = round(gross_pnl - order.charges, 2)
            self.daily_pnl += net_pnl
            self.current_capital += net_pnl
            if net_pnl < 0:
                self.daily_loss += abs(net_pnl)
            self.total_trades += 1

            self.db.record_trade({
                "session_id": self.session_id,
                "gateway": self.gateway.gateway_name,
                "strategy_name": self.strategy_name,
                "symbol": self.symbol,
                "trade_id": pos["trade_id"],
                "side": side,
                "quantity": qty,
                "signal_time": pos["signal_time"],
                "entry_time": pos["entry_time"],
                "entry_price": pos["entry_price"],
                "exit_time": order.fill_time,
                "exit_price": exit_p,
                "exit_reason": "KILL_SWITCH",
                "gross_pnl": gross_pnl,
                "charges": order.charges,
                "net_pnl": net_pnl,
                "stop_loss": pos["stop_loss"],
                "target": pos["target"],
                "score": pos["score"],
            })
            self.open_position = None
            self._log("CRITICAL", f"EMERGENCY KILL SWITCH: Position squared off at ₹{exit_p:.2f}")
            try:
                send_emergency_square_off_alert(
                    gateway=self.gateway.gateway_name,
                    strategy=self.strategy_name,
                    details=f"Kill switch closed {side} {qty} {self.symbol} @ ₹{exit_p:.2f} (Net P&L: ₹{net_pnl:+,.2f})",
                    account_name=getattr(self.gateway, "account_name", None),
                )
            except Exception as wa_err:
                logger.debug("WhatsApp emergency alert note (%s): %s", self.gateway.gateway_name, wa_err)

        self.is_active = False
        self.db.update_session_status(self.session_id, "EMERGENCY_HALT", self.total_trades, self.daily_pnl)

    def force_manual_entry(self, side: str, reference_price: Optional[float] = None) -> Dict[str, Any]:
        """
        Manually trigger an immediate trade (BUY / LONG or SELL / SHORT) from the Cockpit.
        Bypasses indicator wait and executes an immediate market order through the active Gateway.
        """
        if not self.is_active:
            return {"status": "ERROR", "message": "Engine is halted. Please re-arm engine."}

        if self.open_position is not None:
            return {"status": "ERROR", "message": f"Position already open ({self.open_position['side']} {self.open_position['quantity']} qty). Exit current position first."}

        ref_price = reference_price
        if not ref_price or ref_price <= 0:
            try:
                ref_price = self.gateway.get_ltp(self.symbol, self.isin)
            except Exception:
                ref_price = 0.0

        if not ref_price or ref_price <= 0:
            ref_price = 100.0

        sig_decision = "LONG" if side.upper() in ("BUY", "LONG") else "SHORT"
        mock_sig = StreamingSignal(
            timestamp=datetime.now(),
            symbol=self.symbol,
            decision=sig_decision,
            score=2 if sig_decision == "LONG" else -2,
            components={"MANUAL_OVERRIDE": 2 if sig_decision == "LONG" else -2},
            indicators={},
            close=ref_price,
            reasons=["MANUAL_OVERRIDE"],
        )
        dummy_candle = pd.Series({
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "open": ref_price,
            "high": ref_price,
            "low": ref_price,
            "close": ref_price,
            "volume": 1000,
        })
        try:
            self._execute_entry(mock_sig, dummy_candle, ref_price, str(dummy_candle["timestamp"]))
            fill_p = self.open_position["entry_price"] if self.open_position else ref_price
            return {"status": "SUCCESS", "side": sig_decision, "fill_price": fill_p}
        except Exception as e:
            return {"status": "ERROR", "message": str(e)}

    def force_manual_exit(self, reason: str = "MANUAL_EXIT") -> Dict[str, Any]:
        """Manually squares off the open position at current market price without halting the engine."""
        if self.open_position is None:
            return {"status": "ERROR", "message": "No open position to exit."}

        pos = self.open_position
        side = pos["side"]
        qty = pos["quantity"]
        order_side = "SELL" if side == "LONG" else "BUY"

        try:
            order = self.gateway.place_market_order(
                symbol=self.symbol,
                side=order_side,
                quantity=qty,
                isin=self.isin,
            )
        except Exception as e:
            return {"status": "ERROR", "message": f"Square-off rejected by broker: {e}"}

        exit_p = order.fill_price or pos["entry_price"]
        gross_pnl = round(qty * (exit_p - pos["entry_price"]) if side == "LONG" else qty * (pos["entry_price"] - exit_p), 2)
        net_pnl = round(gross_pnl - order.charges, 2)
        self.daily_pnl += net_pnl
        self.current_capital += net_pnl
        if net_pnl < 0:
            self.daily_loss += abs(net_pnl)
        self.total_trades += 1

        self.db.record_trade({
            "session_id": self.session_id,
            "gateway": self.gateway.gateway_name,
            "strategy_name": self.strategy_name,
            "symbol": self.symbol,
            "trade_id": pos["trade_id"],
            "side": side,
            "quantity": qty,
            "signal_time": pos["signal_time"],
            "entry_time": pos["entry_time"],
            "entry_price": pos["entry_price"],
            "exit_time": order.fill_time,
            "exit_price": exit_p,
            "exit_reason": reason,
            "gross_pnl": gross_pnl,
            "charges": order.charges,
            "net_pnl": net_pnl,
            "stop_loss": pos["stop_loss"],
            "target": pos["target"],
            "score": pos["score"],
        })
        self.open_position = None
        self._log("INFO", f"Manual Square Off executed: Closed {side} at ₹{exit_p:.2f} | Net P&L: ₹{net_pnl:+,.2f}")
        self.db.update_session_status(self.session_id, "ACTIVE", self.total_trades, self.daily_pnl)
        return {"status": "SUCCESS", "exit_price": exit_p, "net_pnl": net_pnl}


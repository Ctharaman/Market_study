import logging
from collections import Counter
from dataclasses import asdict, dataclass, fields
from typing import Optional

import pandas as pd

from app.backtest.costs import apply_slippage, leg_cost
from app.config.cost_config import CostConfig
from app.config.risk_config import RiskConfig
from app.config.strategy_config import StrategyConfig
from app.indicators.regime import detect_regime_row
from app.risk.risk_engine import PortfolioState, RiskEngine
from app.risk.position_sizing import calculate_nifty_or_pct_sl_target
from app.risk.stop_loss import calculate_fixed_pct_levels, round_to_tick
from app.strategy.signal_engine import generate_signal

logger = logging.getLogger(__name__)


@dataclass
class BacktestConfig:
    allow_short: bool = True   # delivery-based shorting isn't possible in Indian equities; intraday is
    trade_side: str = "BOTH"   # "LONG", "SHORT", or "BOTH"
    short_lot_size: int = 1    # fixed lot count for SHORT trades (1 lot)
    snooze_minutes: int = 0    # cooldown minutes after trade exit to prevent new entries
    trailing_sl_enabled: bool = False  # Enable Model B Trailing Stop-Loss
    trail_beyond_target: bool = False  # If True, trade does not exit at target, keeps trailing
    execution_mode: str = "SIGNAL_BAR_CLOSE"  # "SIGNAL_BAR_CLOSE" (immediate fill at candle close) or "NEXT_BAR_OPEN"
    fo_mode: str = "Normal Mode"  # "Normal Mode" or "OIPulse Mode"
    ce_strength: float = 20.0  # CE Strength threshold (e.g. 10 to 90)
    pe_strength: float = -20.0 # PE Strength threshold (e.g. -10 to -90)


@dataclass
class OpenTrade:
    side: str
    quantity: int
    entry_price: float
    stop_loss: float
    target: float
    signal_time: object
    entry_time: object
    score: int
    regime: str
    entry_slippage_cost: float
    peak_price: float = 0.0
    trough_price: float = 0.0
    trailing_active: bool = False
    contract_symbol: str = ""
    opt_exp_dt: Optional[object] = None
    opt_strike: Optional[float] = None
    opt_type: Optional[str] = None
    index_ltp: Optional[float] = None


@dataclass
class Trade:
    symbol: str
    side: str
    strategy_version: str
    regime: str
    score: int
    signal_time: object
    entry_time: object
    exit_time: object
    quantity: int
    entry_price: float
    exit_price: float
    stop_loss: float
    target: float
    exit_reason: str
    gross_pnl: float       # price P&L (slippage is already inside the fill prices)
    costs: float           # brokerage + taxes + charges, both legs
    slippage_cost: float   # informational: how much of the loss was slippage
    net_pnl: float         # gross_pnl - costs
    peak_gain_pct: float = 0.0
    opt_type: Optional[str] = None
    index_ltp: Optional[float] = None


class Backtester:
    def __init__(self, symbol: str, strategy_cfg: StrategyConfig, risk_cfg: RiskConfig,
                 cost_cfg: CostConfig, bt_cfg: BacktestConfig):
        self.symbol = symbol
        self.strategy_cfg = strategy_cfg
        self.cost_cfg = cost_cfg
        self.bt_cfg = bt_cfg
        # Ensure snooze_minutes and other strategy-level risk settings are reliably populated
        snooze = (
            getattr(risk_cfg, "snooze_minutes", 0)
            or getattr(bt_cfg, "snooze_minutes", 0)
            or getattr(strategy_cfg, "snooze_minutes", 0)
            or 0
        )
        replacements = {}
        if snooze and getattr(risk_cfg, "snooze_minutes", 0) != snooze:
            replacements["snooze_minutes"] = snooze
        if getattr(strategy_cfg, "fixed_target_pct", None) is not None and getattr(risk_cfg, "fixed_target_pct", None) is None:
            replacements["fixed_target_pct"] = getattr(strategy_cfg, "fixed_target_pct")
        if getattr(strategy_cfg, "fixed_stoploss_pct", None) is not None and getattr(risk_cfg, "fixed_stoploss_pct", None) is None:
            replacements["fixed_stoploss_pct"] = getattr(strategy_cfg, "fixed_stoploss_pct")
        if getattr(strategy_cfg, "trailing_sl_enabled", False) and not getattr(risk_cfg, "trailing_sl_enabled", False):
            replacements["trailing_sl_enabled"] = True
        if getattr(strategy_cfg, "trail_beyond_target", False) and not getattr(risk_cfg, "trail_beyond_target", False):
            replacements["trail_beyond_target"] = True
        if getattr(strategy_cfg, "trade_side", None) and getattr(risk_cfg, "trade_side", "BOTH") == "BOTH":
            replacements["trade_side"] = getattr(strategy_cfg, "trade_side")
        if replacements:
            import dataclasses
            risk_cfg = dataclasses.replace(risk_cfg, **replacements)
        self.risk = RiskEngine(risk_cfg)

        self.trades = []
        self.position = None          # OpenTrade or None
        self.pending = None           # (RiskDecision, Signal, regime) waiting for next open
        self.daily_pnl = 0.0
        self.daily_loss = 0.0
        self.consecutive_losses = 0
        self.trades_today = 0
        self.daily_targets_hit = 0
        self.current_day = None
        self.last_exit_time = None
        self.current_capital = float(getattr(risk_cfg, "capital", 100_000.0) or 100_000.0)
        self.signal_counts = Counter()
        self.rejections = Counter()
        self._option_scored_cache = {}  # (contract_symbol, date) -> (scored_df, {ts: pos})

    def _get_option_signal_row(self, contract_symbol: str, dt_val):
        """
        Loads & scores the real 1-minute broker/CSV option candles for `contract_symbol` on `dt_val.date()`.
        Returns (opt_row, prev_opt_row) at `dt_val`, or (None, None) if no real option candles exist.
        Caches indicator calculations per (contract_symbol, date) for fast backtesting.
        """
        if not contract_symbol or dt_val is None or not hasattr(dt_val, "date"):
            return None, None
        from datetime import time as _dtime
        from app.strategy.oipulse_resolver import get_option_market_dataframe

        target_d = dt_val.date()
        cache_key = (str(contract_symbol).strip().upper(), target_d)
        if cache_key not in self._option_scored_cache:
            opt_df = get_option_market_dataframe(
                contract_symbol=contract_symbol,
                target_date=target_d,
                timeframe_minutes=1,
                auto_fetch_broker=True,
            )
            if opt_df is None or opt_df.empty:
                self._option_scored_cache[cache_key] = (None, {})
            else:
                day_df = opt_df[
                    (opt_df["timestamp"].dt.date == target_d)
                    & (opt_df["timestamp"].dt.time >= _dtime(9, 15, 0))
                    & (opt_df["timestamp"].dt.time <= _dtime(15, 30, 0))
                ].sort_values("timestamp").reset_index(drop=True)
                if day_df.empty:
                    self._option_scored_cache[cache_key] = (None, {})
                else:
                    if getattr(self.strategy_cfg, "is_custom", False):
                        from app.strategy.custom_strategy import calculate_custom_indicators
                        scored_df = calculate_custom_indicators(day_df, self.strategy_cfg)
                    else:
                        from app.indicators.indicator_engine import calculate_all
                        scored_df = calculate_all(day_df)
                    ts_map = {}
                    for pos, ts_item in enumerate(scored_df["timestamp"]):
                        ts_py = ts_item.to_pydatetime() if hasattr(ts_item, "to_pydatetime") else ts_item
                        if hasattr(ts_py, "tzinfo") and ts_py.tzinfo is not None:
                            ts_py = ts_py.replace(tzinfo=None)
                        ts_map[ts_py.replace(second=0, microsecond=0)] = pos
                    self._option_scored_cache[cache_key] = (scored_df, ts_map)

        scored_df, ts_map = self._option_scored_cache[cache_key]
        if scored_df is None or not ts_map:
            return None, None

        norm_dt = dt_val.replace(tzinfo=None, second=0, microsecond=0) if getattr(dt_val, "tzinfo", None) is not None else dt_val.replace(second=0, microsecond=0)
        pos = ts_map.get(norm_dt)
        if pos is None:
            return None, None
        opt_row = scored_df.iloc[pos]
        prev_opt_row = scored_df.iloc[pos - 1] if pos > 0 else None
        return opt_row, prev_opt_row

    # ---------- main loop ----------
    def run(self, df: pd.DataFrame) -> pd.DataFrame:
        prev = None
        for _, row in df.iterrows():
            if row["timestamp"].date() != self.current_day:
                self._start_new_day(row["timestamp"], prev)
            self._process_candle(row)
            prev = row

        if self.position is not None and prev is not None:
            p = self.position
            if getattr(p, "opt_strike", None) is not None and p.opt_exp_dt is not None:
                from app.strategy.oipulse_resolver import calculate_option_price, get_option_market_candle
                real_c = get_option_market_candle(p.contract_symbol, prev["timestamp"])
                if real_c is not None:
                    exit_ref = float(real_c["close"])
                else:
                    exit_ref = calculate_option_price(prev["close"], p.opt_strike, p.opt_type, prev["timestamp"], p.opt_exp_dt, contract_symbol=p.contract_symbol)
            else:
                exit_ref = prev["close"]
            self._exit(exit_ref, prev["timestamp"], "END_OF_DATA", slippage=True)

        columns = [f.name for f in fields(Trade)]
        return pd.DataFrame([asdict(t) for t in self.trades], columns=columns)

    def _start_new_day(self, ts, prev) -> None:
        if self.position is not None and prev is not None:   # safety net; square-off should prevent this
            p = self.position
            if getattr(p, "opt_strike", None) is not None and p.opt_exp_dt is not None:
                from app.strategy.oipulse_resolver import calculate_option_price, get_option_market_candle
                real_c = get_option_market_candle(p.contract_symbol, prev["timestamp"])
                if real_c is not None:
                    exit_ref = float(real_c["close"])
                else:
                    exit_ref = calculate_option_price(prev["close"], p.opt_strike, p.opt_type, prev["timestamp"], p.opt_exp_dt, contract_symbol=p.contract_symbol)
            else:
                exit_ref = prev["close"]
            self._exit(exit_ref, prev["timestamp"], "FORCED_DAY_END", slippage=True)
        self.pending = None
        self.daily_pnl = 0.0
        self.daily_loss = 0.0
        self.consecutive_losses = 0
        self.trades_today = 0
        self.daily_targets_hit = 0
        self.last_exit_time = None
        self.risk.reset_for_new_day()
        self.current_day = ts.date()

    def _process_candle(self, row: pd.Series) -> None:
        ts = row["timestamp"]

        # 1. exits for a position carried over from earlier candles
        if self.position is not None:
            if self.risk.should_square_off(ts):
                p = self.position
                if getattr(p, "opt_strike", None) is not None and p.opt_exp_dt is not None:
                    from app.strategy.oipulse_resolver import calculate_option_price, get_option_market_candle
                    real_c = get_option_market_candle(p.contract_symbol, ts)
                    if real_c is not None:
                        exit_ref = float(real_c["open"])
                    else:
                        exit_ref = calculate_option_price(row["open"], p.opt_strike, p.opt_type, ts, p.opt_exp_dt, contract_symbol=p.contract_symbol)
                else:
                    exit_ref = row["open"]
                self._exit(exit_ref, ts, "SQUARE_OFF", slippage=True)
            else:
                self._check_stop_target(row)

        # 2. fill the order decided at the PREVIOUS candle's close
        if self.pending is not None:
            if self.risk.should_square_off(ts):
                self.pending = None                     # too late in the day to enter
            else:
                self._fill_pending(row)
                self._check_stop_target(row)            # the entry candle can hit stop/target too

        # 3. look for a new entry using THIS candle's close
        if self.position is None and self.pending is None:
            self._look_for_entry(row)

    # ---------- entry ----------
    def _look_for_entry(self, row: pd.Series) -> None:
        fo_mode = getattr(self.bt_cfg, "fo_mode", "Normal Mode")
        dt_val = row["timestamp"]
        if hasattr(dt_val, "to_pydatetime"):
            dt_val = dt_val.to_pydatetime()
        elif isinstance(dt_val, str):
            from datetime import datetime as _dt
            try:
                dt_val = _dt.fromisoformat(dt_val.replace("Z", "+00:00"))
            except Exception:
                pass

        if fo_mode == "OIPulse Mode":
            # 1. Evaluate Strength from row or DB
            from app.strategy.oipulse_resolver import (
                resolve_oipulse_option,
                parse_strength_value,
                calculate_option_price,
            )
            strength = row.get("strength")
            if isinstance(strength, str):
                strength = parse_strength_value(strength)
            ltp = row.get("ltp", row.get("close"))

            if strength is None:
                from app.strategy.oipulse_resolver import get_oipulse_record_from_db
                db_ltp, db_strength = get_oipulse_record_from_db(dt_val, underlying=self.symbol)
                strength = db_strength
                if ltp is None:
                    ltp = db_ltp

            ce_strength = getattr(self.bt_cfg, "ce_strength", 20.0)
            pe_strength = getattr(self.bt_cfg, "pe_strength", -20.0)
            if strength is None or (pe_strength <= strength <= ce_strength):
                self.signal_counts["HOLD"] += 1
                self.rejections[f"OIPulse: Strength within neutral band ({pe_strength:.0f} to {ce_strength:.0f})"] += 1
                return

            oi_res = resolve_oipulse_option(
                self.symbol, dt_val, live_ltp=ltp, live_strength=strength,
                ce_strength=ce_strength, pe_strength=pe_strength
            )
            if not oi_res.get("has_signal") or not oi_res.get("is_valid_symbol"):
                self.signal_counts["HOLD"] += 1
                self.rejections[oi_res.get("validation_reason", "OIPulse: Invalid contract symbol or no signal")] += 1
                return

            resolved_contract_symbol = oi_res["resolved_symbol"]
            opt_type = oi_res["option_type"]  # "CE" or "PE"
            strike = oi_res["strike"]
            exp_date = oi_res["expiry_date"]

            # 2. Evaluate technical indicator consensus ON THE ACTIVE OPTION CONTRACT'S 1-MINUTE CANDLES
            #    (matching Live Studio behavior — NOT on NIFTY spot / 3-minute stepped OI Pulse LTP).
            opt_row, prev_opt_row = self._get_option_signal_row(resolved_contract_symbol, dt_val)
            signal_source_row = row

            if opt_row is not None and float(opt_row.get("close", 0.0) or 0.0) > 0:
                opt_price = round(float(opt_row["close"]), 2)
                sig_obj = generate_signal(opt_row, resolved_contract_symbol, self.strategy_cfg)
                score = sig_obj.score
                signal_source_row = opt_row

                # Option buying (both CE and PE) requires a bullish LONG signal on the option's own 1m chart
                max_sc = int(getattr(self.strategy_cfg, "max_score", 1) or 1)
                cfg_long_th = int(getattr(self.strategy_cfg, "long_threshold", 1) or 1)
                min_opt_long_score = max(cfg_long_th, 6) if max_sc >= 6 else cfg_long_th

                if sig_obj.signal != "LONG" or score < min_opt_long_score:
                    self.signal_counts["HOLD"] += 1
                    rej_msg = (
                        f"signal {sig_obj.signal} (score {score:+d} < +{min_opt_long_score}) on {resolved_contract_symbol}"
                    )
                    self.rejections[f"{opt_type} Option Chart: {rej_msg}"] += 1
                    return

                # Reject falling 1-minute option candles (e.g. 10:09 close <= 10:08 close)
                if prev_opt_row is not None:
                    prev_opt_close = float(prev_opt_row.get("close", 0.0) or 0.0)
                    if prev_opt_close > 0 and opt_price <= prev_opt_close:
                        self.signal_counts["HOLD"] += 1
                        self.rejections[f"{opt_type} Option Chart: 1m close <= prev 1m close (falling candle)"] += 1
                        return

                signal_side = "LONG"
            else:
                # Fallback for already-expired historical months where real option 1m CSV/broker data is unavailable
                opt_price = calculate_option_price(ltp, strike, opt_type, dt_val, exp_date, contract_symbol=resolved_contract_symbol)
                sig_obj = generate_signal(row, self.symbol, self.strategy_cfg)
                score = sig_obj.score

                if opt_type == "CE":
                    if sig_obj.signal != "LONG":
                        self.signal_counts["HOLD"] += 1
                        rej_msg = "; ".join(sig_obj.reasons) if sig_obj.reasons else f"signal {sig_obj.signal} != LONG"
                        self.rejections[f"CE: {rej_msg}"] += 1
                        return
                    signal_side = "LONG"
                else:  # "PE"
                    if sig_obj.signal != "SHORT":
                        self.signal_counts["HOLD"] += 1
                        rej_msg = "; ".join(sig_obj.reasons) if sig_obj.reasons else f"signal {sig_obj.signal} != SHORT"
                        self.rejections[f"PE: {rej_msg}"] += 1
                        return
                    # Option Buying: buying a PE contract is entered as a LONG position in that option
                    signal_side = "LONG"

            self.signal_counts[signal_side] += 1

            trade_side = (getattr(self.bt_cfg, "trade_side", "BOTH") or getattr(self.risk.cfg, "trade_side", "BOTH") or "BOTH").upper()
            if trade_side == "LONG" and opt_type == "PE":
                self.rejections["PE ignored (LONG only selected)"] += 1
                return
            if trade_side == "SHORT" and opt_type == "CE":
                self.rejections["CE ignored (SHORT only selected)"] += 1
                return

            from app.strategy.signal_engine import Signal
            ind_dict = signal_source_row.to_dict() if hasattr(signal_source_row, "to_dict") else dict(signal_source_row)
            ind_dict["option_price"] = opt_price
            ind_dict["underlying_ltp"] = ltp
            ind_dict["scored_on_option_candles"] = bool(opt_row is not None)

            signal = Signal(
                symbol=resolved_contract_symbol,
                timestamp=dt_val,
                signal=signal_side,
                score=score,
                max_score=getattr(self.strategy_cfg, "max_score", 1),
                confidence=round(abs(score) / max(getattr(self.strategy_cfg, "max_score", 1), 1), 2),
                strategy_version=getattr(self.strategy_cfg, "name", getattr(self.strategy_cfg, "version", "custom")),
                indicators=ind_dict,
                components=getattr(sig_obj, "components", {}),
                reasons=getattr(sig_obj, "reasons", []),
            )
            opt_meta = (strike, opt_type, exp_date, opt_price)
        else:
            signal_source_row = row
            signal = generate_signal(row, self.symbol, self.strategy_cfg)
            self.signal_counts[signal.signal] += 1
            if signal.signal == "HOLD":
                return

            trade_side = getattr(self.bt_cfg, "trade_side", "BOTH") or getattr(self.risk.cfg, "trade_side", "BOTH") or "BOTH"
            if trade_side == "LONG" and signal.signal == "SHORT":
                self.rejections["SHORT ignored (LONG only selected)"] += 1
                return
            if trade_side == "SHORT" and signal.signal == "LONG":
                self.rejections["LONG ignored (SHORT only selected)"] += 1
                return

            if signal.signal == "SHORT" and not self.bt_cfg.allow_short:
                self.rejections["shorting disabled"] += 1
                return

            resolved_contract_symbol = self.symbol
            opt_meta = (None, None, None, None)

        state = PortfolioState(open_positions=[], daily_pnl=self.daily_pnl,
                               daily_loss=self.daily_loss,
                               consecutive_losses=self.consecutive_losses,
                               trades_today=self.trades_today,
                               daily_targets_hit=self.daily_targets_hit,
                               last_exit_time=self.last_exit_time,
                               current_capital=self.current_capital)
        decision = self.risk.evaluate(signal, state)
        if decision.approved:
            regime = signal_source_row.get("regime", "") or detect_regime_row(signal_source_row)
            if getattr(self.bt_cfg, "execution_mode", "SIGNAL_BAR_CLOSE") == "NEXT_BAR_OPEN":
                self.pending = (decision, signal, regime, resolved_contract_symbol, *opt_meta)
            else:
                self._enter_immediate(
                    row, decision, signal, regime,
                    contract_symbol=resolved_contract_symbol,
                    opt_strike=opt_meta[0], opt_type=opt_meta[1],
                    opt_exp_dt=opt_meta[2], opt_price=opt_meta[3]
                )
        else:
            self.rejections[decision.rejection_reason.split(" (")[0]] += 1

    def _resolve_index_ltp(self, row: pd.Series, symbol: str) -> Optional[float]:
        import re
        calc_idx_ltp = None
        for k in ["index_ltp", "spot_ltp", "underlying_ltp", "spot_close"]:
            if k in row and pd.notna(row[k]):
                try:
                    calc_idx_ltp = float(row[k])
                    break
                except Exception:
                    pass

        is_option_sym = bool(re.search(r"(?:\d+[\s\-_]?|)(CE|PE)$", (symbol or "").upper()))
        sym_u = (symbol or self.symbol or "").strip().upper()
        is_sensex_sym = sym_u.startswith("SENSEX") or str(self.symbol or "").strip().upper() == "SENSEX"
        und_name = "SENSEX" if is_sensex_sym else ("NIFTY" if (sym_u.startswith("NIFTY") or str(self.symbol or "").strip().upper() == "NIFTY") else str(self.symbol or "NIFTY").strip().upper())

        # Reject cross-index spot LTP pollution (e.g. SENSEX ~83k LTP on a NIFTY trade or NIFTY ~25k LTP on a SENSEX trade)
        if calc_idx_ltp is not None:
            if und_name == "NIFTY" and (calc_idx_ltp > 45000.0 or calc_idx_ltp < 10000.0):
                calc_idx_ltp = None
            elif und_name == "SENSEX" and calc_idx_ltp < 50000.0:
                calc_idx_ltp = None

        if is_option_sym:
            if calc_idx_ltp is None or calc_idx_ltp < 1000:
                try:
                    from app.strategy.oipulse_resolver import get_oipulse_record_from_db
                    ts_val = row["timestamp"]
                    if hasattr(ts_val, "to_pydatetime"):
                        ts_val = ts_val.to_pydatetime()
                    elif isinstance(ts_val, str):
                        from datetime import datetime as _dt
                        ts_val = _dt.fromisoformat(ts_val.replace("Z", "+00:00"))
                    db_spot, _ = get_oipulse_record_from_db(ts_val, underlying=und_name)
                    if db_spot is not None:
                        calc_idx_ltp = float(db_spot)
                except Exception:
                    pass
        elif calc_idx_ltp is None:
            calc_idx_ltp = float(row.get("ltp", row.get("close"))) if pd.notna(row.get("ltp", row.get("close"))) else None
        return calc_idx_ltp

    def _enter_immediate(
        self, row: pd.Series, decision, signal, regime: str, contract_symbol: str = "",
        opt_strike: Optional[float] = None, opt_type: Optional[str] = None,
        opt_exp_dt: Optional[object] = None, opt_price: Optional[float] = None
    ) -> None:
        leg = "BUY" if decision.side == "LONG" else "SELL"
        reference = opt_price if opt_price is not None else row["close"]
        fill = apply_slippage(reference, leg, self.cost_cfg.slippage_pct,
                              cfg=self.cost_cfg, quantity=decision.quantity)

        active_sym = contract_symbol or self.symbol
        stop_loss = decision.stop_loss
        target = decision.target
        if getattr(self.risk.cfg, "fixed_target_pct", None) is not None and getattr(self.risk.cfg, "fixed_stoploss_pct", None) is not None:
            stop_loss, target = calculate_nifty_or_pct_sl_target(
                side=decision.side,
                entry_price=fill,
                target_pct=float(self.risk.cfg.fixed_target_pct),
                stoploss_pct=float(self.risk.cfg.fixed_stoploss_pct),
                symbol=active_sym,
                underlying=self.symbol,
                quantity=decision.quantity,
                current_capital=self.current_capital,
                tick_size=float(self.risk.cfg.tick_size),
            )

        resolved_ltp = self._resolve_index_ltp(row, active_sym)

        self.position = OpenTrade(
            side=decision.side, quantity=decision.quantity, entry_price=fill,
            stop_loss=stop_loss, target=target,
            signal_time=signal.timestamp, entry_time=row["timestamp"],
            score=signal.score, regime=regime,
            entry_slippage_cost=round(abs(fill - reference) * decision.quantity, 2),
            peak_price=fill,
            trough_price=fill,
            trailing_active=False,
            contract_symbol=active_sym,
            opt_exp_dt=opt_exp_dt,
            opt_strike=opt_strike,
            opt_type=opt_type,
            index_ltp=resolved_ltp,
        )

    def _fill_pending(self, row: pd.Series) -> None:
        opt_strike, opt_type, opt_exp_dt = None, None, None
        if len(self.pending) >= 7:
            decision, signal, regime, contract_sym, opt_strike, opt_type, opt_exp_dt, _ = self.pending
        elif len(self.pending) == 4:
            decision, signal, regime, contract_sym = self.pending
        else:
            decision, signal, regime = self.pending
            contract_sym = self.symbol
        self.pending = None
        leg = "BUY" if decision.side == "LONG" else "SELL"
        if opt_strike is not None and opt_exp_dt is not None:
            from app.strategy.oipulse_resolver import calculate_option_price, get_option_market_candle
            real_c = get_option_market_candle(contract_sym, row["timestamp"])
            if real_c is not None:
                reference = float(real_c["open"])
            else:
                reference = calculate_option_price(row["open"], opt_strike, opt_type, row["timestamp"], opt_exp_dt, contract_symbol=contract_sym, price_col="open")
        else:
            reference = row["open"]
        fill = apply_slippage(reference, leg, self.cost_cfg.slippage_pct,
                              cfg=self.cost_cfg, quantity=decision.quantity)

        active_sym = contract_sym or self.symbol
        stop_loss = decision.stop_loss
        target = decision.target
        if getattr(self.risk.cfg, "fixed_target_pct", None) is not None and getattr(self.risk.cfg, "fixed_stoploss_pct", None) is not None:
            stop_loss, target = calculate_nifty_or_pct_sl_target(
                side=decision.side,
                entry_price=fill,
                target_pct=float(self.risk.cfg.fixed_target_pct),
                stoploss_pct=float(self.risk.cfg.fixed_stoploss_pct),
                symbol=active_sym,
                underlying=self.symbol,
                quantity=decision.quantity,
                current_capital=self.current_capital,
                tick_size=float(self.risk.cfg.tick_size),
            )

        resolved_ltp = self._resolve_index_ltp(row, active_sym)

        self.position = OpenTrade(
            side=decision.side, quantity=decision.quantity, entry_price=fill,
            stop_loss=stop_loss, target=target,
            signal_time=signal.timestamp, entry_time=row["timestamp"],
            score=signal.score, regime=regime,
            entry_slippage_cost=round(abs(fill - reference) * decision.quantity, 2),
            peak_price=fill,
            trough_price=fill,
            trailing_active=False,
            contract_symbol=active_sym,
            opt_exp_dt=opt_exp_dt,
            opt_strike=opt_strike,
            opt_type=opt_type,
            index_ltp=resolved_ltp,
        )

    # ---------- exits ----------
    def _check_stop_target(self, row: pd.Series) -> None:
        p = self.position
        if p is None:
            return
        ts, o = row["timestamp"], row["open"]

        if getattr(p, "opt_strike", None) is not None and p.opt_exp_dt is not None:
            from app.strategy.oipulse_resolver import calculate_option_price, get_option_market_candle
            real_cand = get_option_market_candle(p.contract_symbol, ts)
            if real_cand is not None:
                candle_o = float(real_cand["open"])
                candle_h = float(real_cand["high"])
                candle_l = float(real_cand["low"])
                candle_c = float(real_cand["close"])
            else:
                opt_c = calculate_option_price(row["close"], p.opt_strike, p.opt_type, ts, p.opt_exp_dt, contract_symbol=p.contract_symbol)
                opt_o = calculate_option_price(row["open"], p.opt_strike, p.opt_type, ts, p.opt_exp_dt, contract_symbol=p.contract_symbol)
                opt_h = calculate_option_price(row["low" if p.opt_type == "PE" else "high"], p.opt_strike, p.opt_type, ts, p.opt_exp_dt, contract_symbol=p.contract_symbol)
                opt_l = calculate_option_price(row["high" if p.opt_type == "PE" else "low"], p.opt_strike, p.opt_type, ts, p.opt_exp_dt, contract_symbol=p.contract_symbol)
                candle_h = max(opt_h, opt_c, opt_o)
                candle_l = min(opt_l, opt_c, opt_o)
                candle_o = opt_o
                candle_c = opt_c
        else:
            candle_h = row["high"]
            candle_l = row["low"]
            candle_o = o
            candle_c = row["close"]

        trailing_enabled = bool(
            getattr(self.bt_cfg, "trailing_sl_enabled", False)
            or getattr(self.risk.cfg, "trailing_sl_enabled", False)
        )
        trail_beyond = bool(
            getattr(self.bt_cfg, "trail_beyond_target", False)
            or getattr(self.risk.cfg, "trail_beyond_target", False)
        )
        fixed_target_pct = getattr(self.risk.cfg, "fixed_target_pct", None)
        fixed_stoploss_pct = getattr(self.risk.cfg, "fixed_stoploss_pct", None)
        tick_size = getattr(self.risk.cfg, "tick_size", 0.05)

        # Stop is checked BEFORE target: if both are touched in one candle we
        # can't know the order, so we assume the worse outcome.
        if p.side == "LONG":
            p.peak_price = max(getattr(p, "peak_price", p.entry_price), candle_h)
            if candle_l <= p.stop_loss:
                if candle_o < p.stop_loss:
                    reason = "STOP_GAP"
                elif p.trailing_active or p.stop_loss >= p.entry_price:
                    reason = "TRAILING_STOP"
                else:
                    reason = "STOP"
                self._exit(min(p.stop_loss, candle_o), ts, reason, slippage=True)
                return

            # Milestone protection & dynamic target trailing:
            # 1. Modify target from 30% to 45% once trade reaches 25% profit; trail SL to 15%
            # 2. Modify target to 60% when trade reaches 40% profit; trail SL to 30% from 15%
            # 3. Keep moving target 15% higher while trades move further to profit side; trail SL to next 15% level
            # 4. At 15% profit, trail stop loss to lock in 5% profit
            # 5. At 10% profit, trail stop loss to 0% (breakeven from -5%)
            peak_gain_pct = ((p.peak_price - p.entry_price) / p.entry_price * 100.0) if p.entry_price > 0 else 0.0
            close_gain_pct = ((candle_c - p.entry_price) / p.entry_price * 100.0) if p.entry_price > 0 else 0.0
            gain_val = max(peak_gain_pct, close_gain_pct)
            if gain_val >= 25.0:
                n = int((gain_val - 25.0) // 15.0)
                new_tgt_pct = 45.0 + n * 15.0
                new_sl_pct = 15.0 + n * 15.0
                trailed_tgt = round_to_tick(p.entry_price * (1.0 + new_tgt_pct / 100.0), tick_size)
                trailed_sl = round_to_tick(p.entry_price * (1.0 + new_sl_pct / 100.0), tick_size)
                if trailed_tgt > p.target:
                    p.target = trailed_tgt
                if trailed_sl > p.stop_loss:
                    p.stop_loss = trailed_sl
                    p.trailing_active = True
            elif gain_val >= 15.0:
                trail_5pct_sl = round_to_tick(p.entry_price * 1.05, tick_size)
                if trail_5pct_sl > p.stop_loss:
                    p.stop_loss = trail_5pct_sl
                    p.trailing_active = True
            elif gain_val >= 10.0:
                trail_0pct_sl = round_to_tick(p.entry_price * 1.0, tick_size)
                if trail_0pct_sl > p.stop_loss:
                    p.stop_loss = trail_0pct_sl
                    p.trailing_active = True

            if not trail_beyond and candle_h >= p.target:
                self._exit(max(p.target, candle_o), ts, "TARGET", slippage=False)
                return

            # Update Trailing Stop for subsequent candles if enabled (Model B)
            if trailing_enabled and fixed_target_pct and fixed_stoploss_pct:
                # Model B: Milestone 1 - 50% of Target % triggers Breakeven (entry price)
                be_trigger = p.entry_price * (1.0 + 0.5 * (float(fixed_target_pct) / 100.0))
                if p.peak_price >= be_trigger:
                    cand_sl = p.entry_price
                    # Milestone 2: As peak climbs higher, trail by fixed_stoploss_pct
                    trailed_sl = p.peak_price * (1.0 - (float(fixed_stoploss_pct) / 100.0))
                    if trailed_sl > cand_sl:
                        cand_sl = trailed_sl
                    cand_sl = round_to_tick(cand_sl, tick_size)
                    if cand_sl > p.stop_loss:
                        p.stop_loss = cand_sl
                        p.trailing_active = True
        else:
            p.trough_price = min(getattr(p, "trough_price", p.entry_price), candle_l)
            if candle_h >= p.stop_loss:
                if candle_o > p.stop_loss:
                    reason = "STOP_GAP"
                elif p.trailing_active or p.stop_loss <= p.entry_price:
                    reason = "TRAILING_STOP"
                else:
                    reason = "STOP"
                self._exit(max(p.stop_loss, candle_o), ts, reason, slippage=True)
                return

            # Milestone protection & dynamic target trailing:
            # 1. Modify target from 30% to 45% once trade reaches 25% profit; trail SL to 15%
            # 2. Modify target to 60% when trade reaches 40% profit; trail SL to 30% from 15%
            # 3. Keep moving target 15% higher while trades move further to profit side; trail SL to next 15% level
            # 4. At 15% profit, trail stop loss to lock in 5% profit
            # 5. At 10% profit, trail stop loss to 0% (breakeven from -5%)
            peak_gain_pct = ((p.entry_price - p.trough_price) / p.entry_price * 100.0) if p.entry_price > 0 else 0.0
            close_gain_pct = ((p.entry_price - candle_c) / p.entry_price * 100.0) if p.entry_price > 0 else 0.0
            gain_val = max(peak_gain_pct, close_gain_pct)
            if gain_val >= 25.0:
                n = int((gain_val - 25.0) // 15.0)
                new_tgt_pct = 45.0 + n * 15.0
                new_sl_pct = 15.0 + n * 15.0
                trailed_tgt = round_to_tick(p.entry_price * (1.0 - new_tgt_pct / 100.0), tick_size)
                trailed_sl = round_to_tick(p.entry_price * (1.0 - new_sl_pct / 100.0), tick_size)
                if trailed_tgt < p.target:
                    p.target = trailed_tgt
                if trailed_sl < p.stop_loss:
                    p.stop_loss = trailed_sl
                    p.trailing_active = True
            elif gain_val >= 15.0:
                trail_5pct_sl = round_to_tick(p.entry_price * 0.95, tick_size)
                if trail_5pct_sl < p.stop_loss:
                    p.stop_loss = trail_5pct_sl
                    p.trailing_active = True
            elif gain_val >= 10.0:
                trail_0pct_sl = round_to_tick(p.entry_price * 1.0, tick_size)
                if trail_0pct_sl < p.stop_loss:
                    p.stop_loss = trail_0pct_sl
                    p.trailing_active = True

            if not trail_beyond and candle_l <= p.target:
                self._exit(min(p.target, candle_o), ts, "TARGET", slippage=False)
                return

            # Update Trailing Stop for subsequent candles if enabled (Model B)
            if trailing_enabled and fixed_target_pct and fixed_stoploss_pct:
                # Model B: Milestone 1 - 50% of Target % triggers Breakeven (entry price)
                be_trigger = p.entry_price * (1.0 - 0.5 * (float(fixed_target_pct) / 100.0))
                if p.trough_price <= be_trigger:
                    cand_sl = p.entry_price
                    # Milestone 2: As trough drops lower, trail by fixed_stoploss_pct
                    trailed_sl = p.trough_price * (1.0 + (float(fixed_stoploss_pct) / 100.0))
                    if trailed_sl < cand_sl:
                        cand_sl = trailed_sl
                    cand_sl = round_to_tick(cand_sl, tick_size)
                    if cand_sl < p.stop_loss:
                        p.stop_loss = cand_sl
                        p.trailing_active = True

    def _exit(self, reference: float, ts, reason: str, slippage: bool) -> None:
        p = self.position
        exit_leg = "SELL" if p.side == "LONG" else "BUY"
        entry_leg = "BUY" if p.side == "LONG" else "SELL"
        slip = self.cost_cfg.slippage_pct if slippage else 0.0
        slip_cfg = self.cost_cfg if slippage else None

        fill = apply_slippage(reference, exit_leg, slip, cfg=slip_cfg, quantity=p.quantity)
        direction = 1 if p.side == "LONG" else -1
        gross = round(direction * (fill - p.entry_price) * p.quantity, 2)
        costs = round(leg_cost(entry_leg, p.entry_price, p.quantity, self.cost_cfg)
                      + leg_cost(exit_leg, fill, p.quantity, self.cost_cfg), 2)
        net = round(gross - costs, 2)
        slip_cost = round(p.entry_slippage_cost + abs(fill - reference) * p.quantity, 2)

        if p.side == "LONG":
            peak = max(getattr(p, "peak_price", p.entry_price), p.entry_price)
            peak_pct = round(max(0.0, (peak - p.entry_price) / p.entry_price * 100.0), 2) if p.entry_price > 0 else 0.0
        else:
            trough = min(getattr(p, "trough_price", p.entry_price), p.entry_price)
            peak_pct = round(max(0.0, (p.entry_price - trough) / p.entry_price * 100.0), 2) if p.entry_price > 0 else 0.0

        t_opt_type = getattr(p, "opt_type", None)
        sym_str = getattr(p, "contract_symbol", "") or self.symbol
        if not t_opt_type:
            import re
            m_ot = re.search(r"(?:\d+[\s\-_]?|\b)(CE|PE)$", sym_str.upper())
            if m_ot:
                t_opt_type = m_ot.group(1)

        self.trades.append(Trade(
            symbol=getattr(p, "contract_symbol", "") or self.symbol, side=p.side, strategy_version=self.strategy_cfg.version,
            regime=p.regime, score=p.score, signal_time=p.signal_time,
            entry_time=p.entry_time, exit_time=ts, quantity=p.quantity,
            entry_price=p.entry_price, exit_price=fill, stop_loss=p.stop_loss,
            target=p.target, exit_reason=reason, gross_pnl=gross, costs=costs,
            slippage_cost=slip_cost, net_pnl=net, peak_gain_pct=peak_pct,
            opt_type=t_opt_type,
            index_ltp=getattr(p, "index_ltp", None),
        ))
        self.daily_pnl += net
        self.current_capital += net
        if net < 0:
            self.daily_loss += abs(net)
        self.consecutive_losses = self.consecutive_losses + 1 if net < 0 else 0
        self.trades_today += 1
        if str(reason or "").strip().upper() == "TARGET":
            self.daily_targets_hit += 1
        self.last_exit_time = ts
        self.position = None
        logger.info("CLOSED %s %s qty=%d in=%.2f out=%.2f %s net=%.2f",
                    p.side, self.symbol, p.quantity, p.entry_price, fill, reason, net)


def run_backtest(df: pd.DataFrame, symbol: str, strategy_cfg: StrategyConfig,
                 risk_cfg: RiskConfig, cost_cfg: CostConfig, bt_cfg: BacktestConfig = None):
    """Returns (trades DataFrame, the Backtester, which holds signal/rejection counters)."""
    bt = Backtester(symbol, strategy_cfg, risk_cfg, cost_cfg, bt_cfg or BacktestConfig())
    return bt.run(df), bt
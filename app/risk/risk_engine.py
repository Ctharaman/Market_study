import logging
from dataclasses import asdict, dataclass, field
from typing import Optional

import pandas as pd

from app.config.risk_config import RiskConfig
from app.risk.exposure import remaining_exposure
from app.risk.position_sizing import (
    BASE_CAPITAL_SLAB,
    BASE_RISK_PER_TRADE,
    BASE_TRADE_MARGIN_PCT,
    NIFTY_DEFAULT_SL_POINTS,
    calculate_nifty_or_pct_sl_target,
    calculate_quantity,
    calculate_slab_quantity,
    compute_slab_risk_profile,
    compute_trade_margin_budget,
    is_nifty_instrument,
    is_sensex_instrument,
)
from app.risk.stop_loss import calculate_fixed_pct_levels, calculate_levels, is_stop_valid
from app.strategy.signal_engine import Signal

logger = logging.getLogger(__name__)


@dataclass
class PortfolioState:
    """What the risk engine needs to know. The portfolio module fills this in (Phase 7)."""
    open_positions: list = field(default_factory=list)
    daily_pnl: float = 0.0              # realized only for now; negative = loss
    daily_loss: float = 0.0             # cumulative losses (positive value: sum of losses from losing trades today)
    consecutive_losses: int = 0
    trades_today: int = 0                    # total trades taken today (checked against max_trades_per_day)
    daily_targets_hit: int = 0               # TARGET exits today (checked against max_daily_targets)
    available_cash: Optional[float] = None   # None = don't limit by cash (backtester)
    last_exit_time: Optional[object] = None  # timestamp of previous trade exit for snooze cooldown
    current_capital: Optional[float] = None  # dynamic capital to scale sizing & risk


@dataclass
class RiskDecision:
    approved: bool
    symbol: str
    side: str
    quantity: int = 0
    entry_price: float = 0.0
    stop_loss: float = 0.0
    target: float = 0.0
    risk_amount: float = 0.0            # quantity x |entry - stop|
    rejection_reason: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def validate_order(
    d: RiskDecision,
    cfg: RiskConfig,
    capital_mult: int = 1,
    trade_margin_budget: Optional[float] = None,
) -> Optional[str]:
    """Last gate. Independent of the sizing code. Returns an error text, or None if OK."""
    if d.quantity <= 0:
        return "quantity must be positive"
    if d.quantity % cfg.lot_size != 0:
        return "quantity is not a multiple of lot size"
    eff_max_qty = max(cfg.max_quantity, cfg.lot_size * capital_mult)
    if d.quantity > eff_max_qty:
        return "quantity above max_quantity"
    if d.entry_price <= 0:
        return "entry price must be positive"
    if not is_stop_valid(d.side, d.entry_price, d.stop_loss):
        return "stop loss on the wrong side of entry"
    if (d.side == "LONG" and d.target <= d.entry_price) or \
       (d.side == "SHORT" and d.target >= d.entry_price):
        return "target on the wrong side of entry"
    is_one_lot_derivative = (getattr(cfg, "fo_mode", "") == "OIPulse Mode" or cfg.lot_size > 1) and d.quantity <= cfg.lot_size
    is_fixed_short = (d.side == "SHORT" and getattr(cfg, "short_lot_size", None) is not None
                      and d.quantity <= cfg.lot_size * getattr(cfg, "short_lot_size", 1) * capital_mult)
    if trade_margin_budget is None:
        if capital_mult > 1:
            trade_margin_budget = round(BASE_CAPITAL_SLAB * BASE_TRADE_MARGIN_PCT * capital_mult, 2)
        else:
            _, trade_margin_budget = compute_trade_margin_budget(
                float(getattr(cfg, "capital", BASE_CAPITAL_SLAB) or BASE_CAPITAL_SLAB),
                base_slab=BASE_CAPITAL_SLAB,
                margin_pct=BASE_TRADE_MARGIN_PCT,
            )
    notional = round(d.quantity * d.entry_price, 6)
    if not is_fixed_short and not is_one_lot_derivative and notional > float(trade_margin_budget) + 1e-6:
        return "order value above per-trade margin budget"
    return None


class RiskEngine:
    def __init__(self, cfg: RiskConfig):
        self.cfg = cfg
        self.kill_switch = False
        self.kill_reason = ""
        self.trading_enabled = True
        self._seen_keys = set()          # approved (symbol, side, timestamp), for duplicate protection

    # ---- controls ----
    def activate_kill_switch(self, reason: str) -> None:
        self.kill_switch = True
        self.kill_reason = reason
        logger.critical("KILL SWITCH ACTIVATED: %s", reason)

    def release_kill_switch(self) -> None:
        """Deliberately manual. Nothing calls this automatically."""
        self.kill_switch = False
        self.kill_reason = ""
        logger.warning("Kill switch released manually")

    def reset_for_new_day(self) -> None:
        self.trading_enabled = True
        self._seen_keys.clear()          # kill switch is intentionally NOT reset here

    def should_square_off(self, ts) -> bool:
        return ts.time() >= self.cfg.square_off_time

    # ---- main gate ----
    def evaluate(self, signal: Signal, state: PortfolioState) -> RiskDecision:
        cfg = self.cfg
        decision = RiskDecision(approved=False, symbol=signal.symbol, side=signal.signal)

        if self.kill_switch:
            return self._reject(decision, f"kill switch active ({self.kill_reason})")

        base_capital = float(getattr(cfg, "capital", BASE_CAPITAL_SLAB) or BASE_CAPITAL_SLAB)
        curr_cap = float(state.current_capital) if state.current_capital is not None else base_capital
        risk_profile = compute_slab_risk_profile(
            curr_cap,
            base_slab=BASE_CAPITAL_SLAB,
            margin_pct=BASE_TRADE_MARGIN_PCT,
            base_risk_per_trade=BASE_RISK_PER_TRADE,
            base_daily_loss=cfg.max_daily_loss,
            max_consecutive_losses=cfg.max_consecutive_losses,
        )
        capital_mult = risk_profile["slab_multiplier"]
        trade_margin_budget = risk_profile["trade_margin_budget"]
        max_risk_per_trade = risk_profile["max_risk_per_trade"]
        eff_max_daily_loss = risk_profile["max_daily_loss"]

        # Check daily loss limit:
        # Max daily loss must NOT be offset by cumulative daily profits.
        # Trading is disabled once total daily losses from losing trades reach eff_max_daily_loss.
        loss_val = state.daily_loss if state.daily_loss > 0 else (abs(state.daily_pnl) if state.daily_pnl < 0 else 0.0)
        if loss_val >= eff_max_daily_loss:
            if self.trading_enabled:
                logger.critical("Daily loss limit reached (daily_loss=%.2f, limit=%.2f)", loss_val, eff_max_daily_loss)
            self.trading_enabled = False
        if not self.trading_enabled:
            return self._reject(decision, f"trading disabled for the day "
                                          f"(daily loss {loss_val:.2f}, limit {eff_max_daily_loss:.2f})")

        if signal.signal not in ("LONG", "SHORT"):
            return self._reject(decision, "no trade signal (HOLD)")

        ts = signal.timestamp
        if not (cfg.entry_start <= ts.time() <= cfg.entry_end):
            return self._reject(decision, f"outside entry hours ({ts.time()})")

        if state.consecutive_losses >= cfg.max_consecutive_losses:
            return self._reject(decision, f"{state.consecutive_losses} consecutive losses")

        max_trades_day = max(1, int(getattr(cfg, "max_trades_per_day", 10) or 10))
        if state.trades_today >= max_trades_day:
            return self._reject(decision, f"max trades per day reached ({state.trades_today}/{max_trades_day})")

        max_targets_day = max(1, int(getattr(cfg, "max_daily_targets", 8) or 8))
        if state.daily_targets_hit >= max_targets_day:
            return self._reject(decision, f"max daily targets reached ({state.daily_targets_hit}/{max_targets_day})")

        if len(state.open_positions) >= cfg.max_open_positions:
            return self._reject(decision, "max open positions reached")

        if any(p.symbol == signal.symbol for p in state.open_positions):
            return self._reject(decision, f"position already open in {signal.symbol}")

        key = (signal.symbol, signal.signal, str(ts))
        if key in self._seen_keys:
            return self._reject(decision, "duplicate order for this signal")

        # Snooze / cooldown check: prevent new entries for snooze_minutes after previous exit
        snooze_min = getattr(cfg, "snooze_minutes", 0) or 0
        if snooze_min > 0 and state.last_exit_time is not None:
            try:
                last_dt = pd.to_datetime(state.last_exit_time)
                curr_dt = pd.to_datetime(signal.timestamp)
                if last_dt.date() == curr_dt.date():
                    elapsed_min = (curr_dt - last_dt).total_seconds() / 60.0
                    if 0 <= elapsed_min < snooze_min:
                        return self._reject(decision, f"snooze active ({snooze_min}m cooldown)")
            except Exception as e:
                logger.warning("Error evaluating snooze cooldown: %s", e)

        entry = signal.indicators.get("option_price") or signal.indicators.get("close")
        atr = signal.indicators.get("atr")
        if entry is None or entry <= 0:
            return self._reject(decision, "missing or invalid close")

        is_nifty_sig = is_nifty_instrument(signal.symbol)
        is_sensex_sig = is_sensex_instrument(signal.symbol)
        if getattr(cfg, "fixed_target_pct", None) is not None and getattr(cfg, "fixed_stoploss_pct", None) is not None:
            stop, target = calculate_nifty_or_pct_sl_target(
                side=signal.signal,
                entry_price=entry,
                target_pct=float(cfg.fixed_target_pct),
                stoploss_pct=float(cfg.fixed_stoploss_pct),
                symbol=signal.symbol,
                tick_size=cfg.tick_size,
                nifty_sl_points=NIFTY_DEFAULT_SL_POINTS,
            )
        else:
            if atr is None or atr <= 0:
                return self._reject(decision, "missing or invalid close/ATR")
            stop, target = calculate_levels(signal.signal, entry, atr, cfg.atr_stop_multiplier,
                                            cfg.reward_risk_ratio, cfg.tick_size)
        if not is_stop_valid(signal.signal, entry, stop):
            return self._reject(decision, "invalid stop loss")

        # Check trade side direction filter (LONG, SHORT, BOTH)
        trade_side = getattr(cfg, "trade_side", "BOTH") or "BOTH"
        if trade_side == "LONG" and signal.signal == "SHORT":
            return self._reject(decision, "SHORT ignored (LONG only selected)")
        if trade_side == "SHORT" and signal.signal == "LONG":
            return self._reject(decision, "LONG ignored (SHORT only selected)")

        room = remaining_exposure(curr_cap, cfg.max_exposure_pct, state.open_positions)
        avail_cash_net = (state.available_cash * (1 - cfg.cash_buffer_pct)) if state.available_cash is not None else None

        eff_max_quantity = max(cfg.max_quantity, cfg.lot_size * capital_mult)
        if signal.signal == "SHORT" and getattr(cfg, "short_lot_size", None) is not None:
            # For SHORT trades when short_lot_size is configured, strictly short_lot_size lots * capital_mult are taken
            short_lots = cfg.short_lot_size * capital_mult
            qty = min(short_lots * cfg.lot_size, eff_max_quantity)
        else:
            qty, capital_mult, trade_margin_budget = calculate_slab_quantity(
                current_capital=curr_cap,
                entry=entry,
                lot_size=cfg.lot_size,
                base_slab=BASE_CAPITAL_SLAB,
                margin_pct=BASE_TRADE_MARGIN_PCT,
                max_exposure_value=room,
                max_quantity=eff_max_quantity,
                min_one_lot_fallback=(getattr(cfg, "fo_mode", "") == "OIPulse Mode" or cfg.lot_size > 1),
                available_cash=avail_cash_net,
                max_risk_per_trade=max_risk_per_trade if (is_nifty_sig or is_sensex_sig) else None,
                risk_per_unit=abs(entry - stop) if (is_nifty_sig or is_sensex_sig) else None,
            )
        if qty == 0:
            return self._reject(decision, "quantity is 0 (price exceeds per-trade margin budget, "
                                          "or no exposure room left)")

        # Re-verify NIFTY SL against final quantity so per-trade risk never exceeds ₹650 × slab_mult
        if is_nifty_sig and getattr(cfg, "fixed_target_pct", None) is not None and getattr(cfg, "fixed_stoploss_pct", None) is not None:
            stop, target = calculate_nifty_or_pct_sl_target(
                side=signal.signal,
                entry_price=entry,
                target_pct=float(cfg.fixed_target_pct),
                stoploss_pct=float(cfg.fixed_stoploss_pct),
                symbol=signal.symbol,
                quantity=qty,
                current_capital=curr_cap,
                tick_size=cfg.tick_size,
                nifty_sl_points=NIFTY_DEFAULT_SL_POINTS,
            )

        decision.quantity = qty
        decision.entry_price = entry
        decision.stop_loss = stop
        decision.target = target
        decision.risk_amount = round(qty * abs(entry - stop), 2)

        error = validate_order(
            decision,
            cfg,
            capital_mult=capital_mult,
            trade_margin_budget=trade_margin_budget,
        )
        if error:
            return self._reject(decision, f"order validation failed: {error}")

        self._seen_keys.add(key)
        decision.approved = True
        logger.info("APPROVED %s %s qty=%d entry=%.2f stop=%.2f target=%.2f risk=%.2f",
                    signal.signal, signal.symbol, qty, entry, stop, target, decision.risk_amount)
        return decision

    def _reject(self, decision: RiskDecision, reason: str) -> RiskDecision:
        decision.approved = False
        decision.rejection_reason = reason
        logger.info("REJECTED %s %s: %s", decision.side, decision.symbol, reason)
        return decision


if __name__ == "__main__":
    import json

    from app.config.strategy_config import StrategyConfig
    from app.data.regime_simulator import generate_regime_sample
    from app.indicators.indicator_engine import calculate_all
    from app.monitoring.logging_setup import setup_logging
    from app.strategy.signal_engine import generate_signal

    setup_logging("INFO")
    data = calculate_all(generate_regime_sample())
    engine = RiskEngine(RiskConfig())

    sig = None
    for _, row in data.iterrows():
        candidate = generate_signal(row, "RELIANCE", StrategyConfig())
        if candidate.signal != "HOLD":
            sig = candidate
            break

    print("Signal:", sig.signal, "score", sig.score, "at", sig.timestamp)
    print(json.dumps(engine.evaluate(sig, PortfolioState()).to_dict(), indent=2))
    print("Same signal again ->", engine.evaluate(sig, PortfolioState()).rejection_reason)
    print("After -2500 daily loss ->", engine.evaluate(sig, PortfolioState(daily_pnl=-2500)).rejection_reason)
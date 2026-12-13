import math
from typing import Any, Dict, Optional, Tuple

BASE_CAPITAL_SLAB: float = 100_000.0
BASE_TRADE_MARGIN_PCT: float = 0.20
BASE_RISK_PER_TRADE: float = 650.0       # ₹650 at 1X (10 pts × 65 qty NIFTY lot), scales 2X=₹1300, 3X=₹1950...
BASE_DAILY_LOSS_LIMIT: float = 2_000.0   # ₹2,000 at 1X, scales 2X=₹4000, 3X=₹6000, 4X=₹8000, 5X=₹10000...
DEFAULT_MAX_CONSECUTIVE_LOSSES: int = 3
DEFAULT_MAX_TRADES_PER_DAY: int = 10
DEFAULT_MAX_DAILY_TARGETS: int = 8
NIFTY_DEFAULT_SL_POINTS: float = 10.0    # 10 points initial SL for NIFTY (= ₹650 per 65-qty lot)
NIFTY_LOT_SIZE: int = 65
SENSEX_DEFAULT_SL_PCT: float = 10.0      # 10% default SL for SENSEX options
SENSEX_LOT_SIZE: int = 20
SHORT_DEFAULT_SL_PCT: float = 15.0       # 15% default SL for Live Studio option SHORT trades


def is_nifty_instrument(symbol: Optional[str] = None, underlying: Optional[str] = None) -> bool:
    """Returns True when the instrument or underlying is NIFTY (excluding BANKNIFTY/FINNIFTY/MIDCPNIFTY/SENSEX)."""
    for raw in (symbol, underlying):
        s = str(raw or "").strip().upper()
        if not s:
            continue
        if any(other in s for other in ("BANKNIFTY", "FINNIFTY", "MIDCPNIFTY", "SENSEX", "BANKEX")):
            return False
        if s == "NIFTY" or s.startswith("NIFTY"):
            return True
    return False


def is_sensex_instrument(symbol: Optional[str] = None, underlying: Optional[str] = None) -> bool:
    """Returns True when the instrument or underlying is SENSEX (BSE Sensex index/options)."""
    for raw in (symbol, underlying):
        s = str(raw or "").strip().upper()
        if not s:
            continue
        if "SENSEX" in s:
            return True
    return False


def get_default_stoploss_pct(
    symbol: Optional[str] = None,
    underlying: Optional[str] = None,
    strategy_name: Optional[str] = None,
    default_non_sensex: float = 5.0,
) -> float:
    """Returns default fixed stoploss percentage: 10.0% for SENSEX, default_non_sensex otherwise."""
    if is_sensex_instrument(symbol, underlying) or "SENSEX" in str(strategy_name or "").strip().upper():
        return SENSEX_DEFAULT_SL_PCT
    return float(default_non_sensex)


def compute_slab_risk_profile(
    current_capital: float,
    base_slab: float = BASE_CAPITAL_SLAB,
    margin_pct: float = BASE_TRADE_MARGIN_PCT,
    base_risk_per_trade: float = BASE_RISK_PER_TRADE,
    base_daily_loss: float = BASE_DAILY_LOSS_LIMIT,
    max_consecutive_losses: int = DEFAULT_MAX_CONSECUTIVE_LOSSES,
    max_trades_per_day: int = DEFAULT_MAX_TRADES_PER_DAY,
    max_daily_targets: int = DEFAULT_MAX_DAILY_TARGETS,
) -> Dict[str, Any]:
    """Unified capital-slab risk schedule across Backtest, Paper, and Live studios.

    Schedule (anchored at ₹1,00,000 base slab):
      - <= ₹1,50,000                  -> 1X | 20% margin (₹20k @ ₹1L) | Risk/Trade <= ₹650   | Daily Loss <= ₹2,000  | 3 Consec Losses
      - >  ₹1,50,000 and <= ₹1,99,999 -> 2X | ₹40,000 margin          | Risk/Trade <= ₹1,300 | Daily Loss <= ₹4,000  | 3 Consec Losses
      - >= ₹2,00,000 and <= ₹2,99,999 -> 3X | ₹60,000 margin          | Risk/Trade <= ₹1,950 | Daily Loss <= ₹6,000  | 3 Consec Losses
      - >= ₹3,00,000 and <= ₹3,99,999 -> 4X | ₹80,000 margin          | Risk/Trade <= ₹2,600 | Daily Loss <= ₹8,000  | 3 Consec Losses
      - >= ₹4,00,000 and <= ₹4,99,999 -> 5X | ₹1,00,000 margin        | Risk/Trade <= ₹3,250 | Daily Loss <= ₹10,000 | 3 Consec Losses
      - Continues +1X per ₹1,00,000 slab.
    """
    mult, margin_budget = compute_trade_margin_budget(
        current_capital=current_capital,
        base_slab=base_slab,
        margin_pct=margin_pct,
    )
    rpt = abs(float(base_risk_per_trade if base_risk_per_trade is not None else BASE_RISK_PER_TRADE))
    if rpt <= 0.0:
        rpt = BASE_RISK_PER_TRADE
    dl = abs(float(base_daily_loss if base_daily_loss is not None else BASE_DAILY_LOSS_LIMIT))
    if dl <= 0.0:
        dl = BASE_DAILY_LOSS_LIMIT
    consec = max(1, int(max_consecutive_losses or DEFAULT_MAX_CONSECUTIVE_LOSSES))
    max_tr = max(1, int(max_trades_per_day or DEFAULT_MAX_TRADES_PER_DAY))
    max_tg = max(1, int(max_daily_targets or DEFAULT_MAX_DAILY_TARGETS))
    return {
        "slab_multiplier": mult,
        "trade_margin_budget": margin_budget,
        "max_risk_per_trade": round(rpt * mult, 2),
        "max_daily_loss": round(dl * mult, 2),
        "max_consecutive_losses": consec,
        "max_trades_per_day": max_tr,
        "max_daily_targets": max_tg,
    }


def parse_manual_lots_input(manual_lots_text: Any) -> Optional[int]:
    """Parses the 'How many lots to trade today?' text input. Returns positive int or None if blank/invalid."""
    if manual_lots_text is None:
        return None
    s = str(manual_lots_text).strip()
    if not s:
        return None
    try:
        val = int(float(s))
        return val if val >= 1 else None
    except Exception:
        return None


def calculate_nifty_or_pct_sl_target(
    side: str,
    entry_price: float,
    target_pct: float,
    stoploss_pct: float,
    symbol: Optional[str] = None,
    underlying: Optional[str] = None,
    quantity: int = 0,
    current_capital: Optional[float] = None,
    tick_size: float = 0.05,
    nifty_sl_points: float = NIFTY_DEFAULT_SL_POINTS,
    base_risk_per_trade: float = BASE_RISK_PER_TRADE,
    manual_lot_override: bool = False,
    force_pct_sl: bool = False,
) -> Tuple[float, float]:
    """Computes initial (stop_loss, target) rounded to tick_size.

    - For NIFTY LONG instruments (when force_pct_sl=False): initial SL uses fixed 10.0 points (₹650 for 1 lot of 65 qty)
      instead of tight 5% SL, capped so Auto-sized risk per trade never exceeds ₹650 × slab_mult.
    - For non-NIFTY instruments (SENSEX 10%, BANKNIFTY, Equities) OR when force_pct_sl=True (e.g., Live SHORT 15% SL):
      uses fixed stoploss_pct% of entry price.
    - Target always uses fixed target_pct% (e.g. +30% for LONG, -30% for SHORT).
    """
    sd = str(side or "LONG").strip().upper()
    if sd not in ("LONG", "SHORT"):
        raise ValueError(f"side must be LONG or SHORT, got {side}")
    ep = float(entry_price or 0.0)
    if ep <= 0.0:
        raise ValueError("entry_price must be positive")
    tk = float(tick_size or 0.05)
    if tk <= 0.0:
        tk = 0.05

    def _rt(p: float) -> float:
        return round(round(p / tk) * tk, 2)

    tgt_dist = ep * (float(target_pct or 30.0) / 100.0)
    if (not force_pct_sl) and is_nifty_instrument(symbol, underlying):
        sl_dist = float(nifty_sl_points if nifty_sl_points and nifty_sl_points > 0 else NIFTY_DEFAULT_SL_POINTS)
        if not manual_lot_override and current_capital is not None and quantity and int(quantity) > 0:
            prof = compute_slab_risk_profile(current_capital, base_risk_per_trade=base_risk_per_trade)
            max_pts_allowed = prof["max_risk_per_trade"] / float(quantity)
            if max_pts_allowed > 0.0 and sl_dist > max_pts_allowed:
                # Floor to tick so qty * sl_dist never exceeds max_risk_per_trade
                sl_dist = max(tk, math.floor((max_pts_allowed + 1e-9) / tk) * tk)
    else:
        default_sl = SHORT_DEFAULT_SL_PCT if (force_pct_sl and sd == "SHORT") else (SENSEX_DEFAULT_SL_PCT if is_sensex_instrument(symbol, underlying) else 5.0)
        eff_sl_pct = float(stoploss_pct) if (stoploss_pct is not None and float(stoploss_pct) > 0) else default_sl
        sl_dist = ep * (eff_sl_pct / 100.0)

    if sd == "LONG":
        sl_p = _rt(ep - sl_dist)
        if sl_p <= 0.0:
            sl_p = tk
        if sl_p >= ep:
            sl_p = max(tk, round(ep - tk, 2))
        tgt_p = _rt(ep + tgt_dist)
        if tgt_p <= ep:
            tgt_p = round(ep + tk, 2)
    else:
        sl_p = _rt(ep + sl_dist)
        if sl_p <= ep:
            sl_p = round(ep + tk, 2)
        tgt_p = _rt(ep - tgt_dist)
        if tgt_p <= 0.0:
            tgt_p = tk
        if tgt_p >= ep:
            tgt_p = max(tk, round(ep - tk, 2))

    return sl_p, tgt_p


def compute_capital_slab_multiplier(
    current_capital: float,
    base_slab: float = BASE_CAPITAL_SLAB,
) -> int:
    """Unified capital-slab multiplier across Backtest, Paper, and Live studios.

    Slab schedule (anchored at ₹1,00,000 base slab):
      - <= ₹1,50,000                    -> 1X
      - >  ₹1,50,000 and <= ₹1,99,999   -> 2X
      - >= ₹2,00,000 and <= ₹2,99,999   -> 3X
      - >= ₹3,00,000 and <= ₹3,99,999   -> 4X
      - >= ₹4,00,000 and <= ₹4,99,999   -> 5X
      - and +1X for every subsequent ₹1,00,000 slab.
    """
    cap = max(0.0, float(current_capital or 0.0))
    slab = float(base_slab or BASE_CAPITAL_SLAB)
    if slab <= 0.0:
        slab = BASE_CAPITAL_SLAB

    if cap <= slab * 1.5:
        return 1
    if cap < slab * 2.0:
        return 2
    return int(cap // slab) + 1


def compute_trade_margin_budget(
    current_capital: float,
    base_slab: float = BASE_CAPITAL_SLAB,
    margin_pct: float = BASE_TRADE_MARGIN_PCT,
) -> Tuple[int, float]:
    """Return (slab_multiplier, per_trade_margin_budget) using the 20% base-slab rule.

    - At ₹1,00,000 slab (1X): 20% of ₹1,00,000 = ₹20,000 per trade.
    - Below ₹1,00,000 (1X): 20% of current capital (e.g. ₹25,000 -> ₹5,000).
    - Higher slabs: multiplier × (20% of ₹1,00,000), i.e. 2X=₹40k, 3X=₹60k, 4X=₹80k, 5X=₹1L, ...
      never exceeding current capital.
    """
    cap = max(0.0, float(current_capital or 0.0))
    slab = float(base_slab or BASE_CAPITAL_SLAB)
    if slab <= 0.0:
        slab = BASE_CAPITAL_SLAB
    pct = float(margin_pct if margin_pct is not None else BASE_TRADE_MARGIN_PCT)
    if pct <= 0.0:
        pct = BASE_TRADE_MARGIN_PCT

    mult = compute_capital_slab_multiplier(cap, base_slab=slab)
    if cap <= 0.0:
        return mult, 0.0
    if cap < slab:
        return mult, round(cap * pct, 2)
    budget = min(cap, slab * pct * mult)
    return mult, round(budget, 2)


def calculate_slab_quantity(
    current_capital: float,
    entry: float,
    lot_size: int = 1,
    base_slab: float = BASE_CAPITAL_SLAB,
    margin_pct: float = BASE_TRADE_MARGIN_PCT,
    max_exposure_value: Optional[float] = None,
    max_quantity: Optional[int] = None,
    min_one_lot_fallback: bool = True,
    available_cash: Optional[float] = None,
    max_risk_per_trade: Optional[float] = None,
    risk_per_unit: Optional[float] = None,
) -> Tuple[int, int, float]:
    """Calculate whole-lot trade quantity from the 20% capital-slab margin budget
    (and optional per-trade risk cap such as ₹650 × slab_mult for NIFTY 10-pt SL).

    Returns (quantity, slab_multiplier, trade_margin_budget).
    Never rounds up past the slab budget, except an optional 1-lot fallback for
    F&O contracts (lot_size > 1) when 1 lot exceeds the 20% budget yet still fits
    within current capital, available cash, and remaining exposure room.
    """
    if entry is None or entry <= 0 or lot_size < 1:
        raise ValueError("entry must be positive and lot_size >= 1")

    cap = max(0.0, float(current_capital or 0.0))
    mult, budget = compute_trade_margin_budget(cap, base_slab=base_slab, margin_pct=margin_pct)
    if cap <= 0.0 or budget <= 0.0:
        return 0, mult, budget

    eff_budget = budget
    if max_exposure_value is not None:
        eff_budget = min(eff_budget, max(0.0, float(max_exposure_value)))
    if available_cash is not None:
        eff_budget = min(eff_budget, max(0.0, float(available_cash)))

    raw_qty = math.floor((eff_budget + 1e-6) / entry)
    if max_risk_per_trade is not None and risk_per_unit is not None and float(max_risk_per_trade) > 0.0 and float(risk_per_unit) > 0.0:
        risk_qty_cap = math.floor((float(max_risk_per_trade) + 1e-6) / float(risk_per_unit))
        raw_qty = min(raw_qty, risk_qty_cap)
    if max_quantity is not None:
        raw_qty = min(raw_qty, int(max_quantity))

    qty = (max(raw_qty, 0) // lot_size) * lot_size

    if qty == 0 and min_one_lot_fallback and lot_size > 1:
        one_lot_cost = lot_size * entry
        fits_cap = one_lot_cost <= cap + 1e-6
        fits_exp = max_exposure_value is None or one_lot_cost <= float(max_exposure_value) + 1e-6
        fits_cash = available_cash is None or one_lot_cost <= float(available_cash) + 1e-6
        fits_max_qty = max_quantity is None or lot_size <= int(max_quantity)
        if fits_cap and fits_exp and fits_cash and fits_max_qty:
            qty = lot_size

    return max(qty, 0), mult, budget


def resolve_manual_or_auto_quantity(
    lot_mode: str,
    manual_lots_text: Any,
    lot_size: int,
    current_capital: float,
    entry_price: float,
    max_quantity: Optional[int] = None,
    max_exposure_value: Optional[float] = None,
    available_cash: Optional[float] = None,
    is_derivative: bool = True,
    symbol: Optional[str] = None,
    underlying: Optional[str] = None,
    nifty_sl_points: float = NIFTY_DEFAULT_SL_POINTS,
    stoploss_pct: Optional[float] = None,
) -> Tuple[int, int, float, bool, int]:
    """Resolves final trade quantity honoring Manual vs Auto lot selection.

    - If lot_mode is 'Manual' and manual_lots_text parses to a positive integer N:
        returns (N * lot_size, slab_mult, margin_budget, True, N)
    - If lot_mode is 'Auto' OR manual_lots_text is blank/invalid:
        uses default system capital-slab Auto sizing (20% slab margin budget, capped by
        ₹650 × slab_mult per-trade risk for NIFTY at 10-pt SL and for SENSEX at 10% SL
        so 1 SL hit never exhausts the full ₹2,000 × slab_mult daily loss limit).
        returns (auto_qty, slab_mult, margin_budget, False, auto_qty // lot_size)
    """
    ls = max(1, int(lot_size or 1))
    prof = compute_slab_risk_profile(current_capital)
    slab_mult = prof["slab_multiplier"]
    margin_budget = prof["trade_margin_budget"]

    is_manual_mode = str(lot_mode or "Auto").strip().lower().startswith("manual")
    parsed_lots = parse_manual_lots_input(manual_lots_text) if is_manual_mode else None

    if is_manual_mode and parsed_lots is not None:
        return parsed_lots * ls, slab_mult, margin_budget, True, parsed_lots

    # Auto (System Default) sizing
    is_nifty = is_nifty_instrument(symbol, underlying)
    is_sensex = is_sensex_instrument(symbol, underlying)
    eff_max_qty = max(int(max_quantity or 5000), ls * slab_mult)

    max_rpt = None
    risk_unit = None
    if is_nifty:
        max_rpt = prof["max_risk_per_trade"]
        risk_unit = float(nifty_sl_points)
    elif is_sensex:
        eff_sl_pct = float(stoploss_pct) if (stoploss_pct is not None and float(stoploss_pct) > 0.0) else SENSEX_DEFAULT_SL_PCT
        max_rpt = prof["max_risk_per_trade"]
        risk_unit = max(0.05, float(entry_price) * (eff_sl_pct / 100.0))

    qty, slab_mult, margin_budget = calculate_slab_quantity(
        current_capital=current_capital,
        entry=entry_price,
        lot_size=ls,
        base_slab=BASE_CAPITAL_SLAB,
        margin_pct=BASE_TRADE_MARGIN_PCT,
        max_exposure_value=max_exposure_value,
        max_quantity=eff_max_qty,
        min_one_lot_fallback=(bool(is_derivative) or ls > 1),
        available_cash=available_cash,
        max_risk_per_trade=max_rpt,
        risk_per_unit=risk_unit,
    )
    return qty, slab_mult, margin_budget, False, (qty // ls if ls > 0 else 0)


def calculate_quantity(
    capital: float,
    risk_pct: float,
    entry: float,
    stop: float,
    lot_size: int = 1,
    max_exposure_value: Optional[float] = None,
    max_quantity: Optional[int] = None,
) -> int:
    """Quantity = floor(risk amount / risk per unit), then limited by every cap.
    Returns 0 if nothing fits. Never rounds UP (that would exceed the risk budget)."""
    if capital <= 0 or entry <= 0 or lot_size < 1:
        raise ValueError("capital and entry must be positive, lot_size >= 1")

    risk_per_unit = abs(entry - stop)
    if risk_per_unit <= 0:
        raise ValueError("stop must differ from entry")

    risk_amount = round(capital * risk_pct, 6)   # round() guards against 999.9999999 float noise
    qty = math.floor(risk_amount / risk_per_unit)

    if max_exposure_value is not None:
        qty = min(qty, math.floor(max_exposure_value / entry))
    if max_quantity is not None:
        qty = min(qty, max_quantity)

    qty = (qty // lot_size) * lot_size           # round DOWN to a whole number of lots
    return max(qty, 0)
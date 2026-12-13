import dataclasses

import pandas as pd
import pytest

from app.config.risk_config import RiskConfig
from app.config.settings import Settings
from app.risk.exposure import OpenPosition
from app.risk.position_sizing import (
    calculate_quantity,
    calculate_slab_quantity,
    compute_capital_slab_multiplier,
    compute_trade_margin_budget,
)
from app.risk.risk_engine import PortfolioState, RiskEngine, validate_order
from app.strategy.signal_engine import Signal

CFG = RiskConfig()   # capital 100,000 | risk 1% | daily loss 2,000 | 3 positions | no leverage


def make_signal(side="LONG", close=2500.0, atr=10.0, ts="2026-08-03 10:00") -> Signal:
    return Signal(symbol="RELIANCE", timestamp=pd.Timestamp(ts), signal=side,
                  score=0,  # the risk engine ignores the score
                  max_score=8, confidence=0.0, strategy_version="strategy_v1",
                  indicators={"close": close, "atr": atr})


def test_normal_long_trade_approved():
    d = RiskEngine(CFG).evaluate(make_signal(), PortfolioState())
    assert d.approved
    assert d.quantity == 8           # 20% of ₹1,00,000 slab = ₹20,000 -> floor(20,000 / 2,500) = 8
    assert d.stop_loss == 2485.0
    assert d.target == 2530.0
    assert d.risk_amount == 120.0


def test_short_trade_levels():
    d = RiskEngine(CFG).evaluate(make_signal("SHORT"), PortfolioState())
    assert d.approved
    assert d.stop_loss == 2515.0
    assert d.target == 2470.0


def test_hold_signal_rejected():
    d = RiskEngine(CFG).evaluate(make_signal("HOLD"), PortfolioState())
    assert not d.approved


def test_daily_loss_latches_trading_off():
    engine = RiskEngine(CFG)
    assert not engine.evaluate(make_signal(), PortfolioState(daily_pnl=-2000.0)).approved
    assert engine.trading_enabled is False
    # even if P&L "recovers", trading stays off until an explicit reset
    again = engine.evaluate(make_signal(ts="2026-08-03 10:05"), PortfolioState(daily_pnl=0.0))
    assert not again.approved
    engine.reset_for_new_day()
    assert engine.evaluate(make_signal(ts="2026-08-03 10:10"), PortfolioState()).approved


def test_daily_loss_not_offset_by_cumulative_profit():
    """
    User scenario:
    Profit of 4000 in first trade, loss of 1000 in second trade, loss of 1000 in third trade.
    Net cumulative daily PnL is +2000 (profit), but total daily losses from losing trades reached 2000.
    RiskEngine with max_daily_loss=2000 must stop trading for the day.
    """
    engine = RiskEngine(CFG)
    # 1. First trade gives 4000 profit (daily_pnl = 4000, daily_loss = 0)
    d1 = engine.evaluate(make_signal(ts="2026-08-03 09:30"), PortfolioState(daily_pnl=4000.0, daily_loss=0.0))
    assert d1.approved

    # 2. Second trade loses 1000 (daily_pnl = 3000, daily_loss = 1000)
    d2 = engine.evaluate(make_signal(ts="2026-08-03 10:00"), PortfolioState(daily_pnl=3000.0, daily_loss=1000.0))
    assert d2.approved

    # 3. Third trade loses 1000 (daily_pnl = 2000, daily_loss = 2000)
    d3 = engine.evaluate(make_signal(ts="2026-08-03 10:30"), PortfolioState(daily_pnl=2000.0, daily_loss=2000.0))
    assert not d3.approved
    assert engine.trading_enabled is False
    assert "trading disabled for the day" in d3.rejection_reason


def test_max_open_positions():
    state = PortfolioState(open_positions=[OpenPosition("A", 1, 10.0),
                                           OpenPosition("B", 1, 10.0),
                                           OpenPosition("C", 1, 10.0)])
    d = RiskEngine(CFG).evaluate(make_signal(), state)
    assert not d.approved
    assert "max open positions" in d.rejection_reason


def test_same_symbol_already_open():
    state = PortfolioState(open_positions=[OpenPosition("RELIANCE", 1, 10.0)])
    assert not RiskEngine(CFG).evaluate(make_signal(), state).approved


def test_exposure_exhausted_rejects():
    state = PortfolioState(open_positions=[OpenPosition("TCS", 99, 1000.0)])  # 99,000 used
    d = RiskEngine(CFG).evaluate(make_signal(), state)                        # room 1,000 < 1 share
    assert not d.approved
    assert "quantity is 0" in d.rejection_reason


def test_missing_or_zero_atr_rejected():
    engine = RiskEngine(CFG)
    assert not engine.evaluate(make_signal(atr=None), PortfolioState()).approved
    assert not engine.evaluate(make_signal(atr=0.0), PortfolioState()).approved


def test_outside_entry_hours_rejected():
    engine = RiskEngine(CFG)
    assert not engine.evaluate(make_signal(ts="2026-08-03 15:10"), PortfolioState()).approved
    d = engine.evaluate(make_signal(ts="2026-08-03 09:15"), PortfolioState())
    assert not d.approved
    assert "entry hours" in d.rejection_reason


def test_consecutive_losses_rejected():
    d = RiskEngine(CFG).evaluate(make_signal(), PortfolioState(consecutive_losses=3))
    assert not d.approved


def test_kill_switch_is_manual_only():
    engine = RiskEngine(CFG)
    engine.activate_kill_switch("manual test")
    assert not engine.evaluate(make_signal(), PortfolioState()).approved
    engine.reset_for_new_day()
    assert engine.kill_switch is True            # new day does NOT clear it
    engine.release_kill_switch()
    assert engine.evaluate(make_signal(), PortfolioState()).approved


def test_duplicate_signal_rejected():
    engine = RiskEngine(CFG)
    sig = make_signal()
    assert engine.evaluate(sig, PortfolioState()).approved
    second = engine.evaluate(sig, PortfolioState())
    assert not second.approved
    assert "duplicate" in second.rejection_reason


def test_quantity_never_exceeds_risk_budget():
    for entry, stop in [(2500, 2485), (500, 485), (99.5, 97.0), (3000.0, 3010.5)]:
        qty = calculate_quantity(100_000, 0.01, entry, stop)
        assert qty * abs(entry - stop) <= 1_000 + 1e-9


def test_lot_size_rounding():
    assert calculate_quantity(100_000, 0.01, 500, 490) == 100
    assert calculate_quantity(100_000, 0.01, 500, 485, lot_size=25) == 50   # 66 -> 50


def test_zero_risk_per_unit_raises():
    with pytest.raises(ValueError):
        calculate_quantity(100_000, 0.01, 500, 500)


def test_square_off_time():
    engine = RiskEngine(CFG)
    assert engine.should_square_off(pd.Timestamp("2026-08-03 15:15"))
    assert not engine.should_square_off(pd.Timestamp("2026-08-03 15:10"))


def test_config_from_settings_and_validation():
    s = Settings(trading_mode="PAPER", log_level="INFO", max_daily_loss=1500.0,
                 max_risk_per_trade=0.005, max_positions=2, database_url="")
    cfg = RiskConfig.from_settings(s, capital=200_000)
    assert (cfg.capital, cfg.max_daily_loss, cfg.risk_per_trade_pct, cfg.max_open_positions) \
        == (200_000, 1500.0, 0.005, 2)
    with pytest.raises(ValueError):
        RiskConfig(risk_per_trade_pct=1.0)       # typo guard


def test_validate_order_catches_tampering():
    d = RiskEngine(CFG).evaluate(make_signal(), PortfolioState())
    assert validate_order(d, CFG) is None
    assert validate_order(dataclasses.replace(d, quantity=10_000), CFG) is not None
    assert validate_order(dataclasses.replace(d, stop_loss=2600.0), CFG) is not None

def test_new_validations():
    for bad in [dict(tick_size=0), dict(atr_stop_multiplier=0),
                dict(reward_risk_ratio=-1), dict(max_consecutive_losses=0)]:
        with pytest.raises(ValueError):
            RiskConfig(**bad)

def test_available_cash_limits_quantity():
    d = RiskEngine(CFG).evaluate(make_signal(), PortfolioState(available_cash=10_000.0))
    assert d.approved
    assert d.quantity == 3       # 10,000 x 0.99 = 9,900 (< 20,000 slab budget) -> floor(9,900 / 2,500) = 3


def test_capital_slab_schedule_exact_boundaries():
    """Verify exact slab multiplier & 20% trade margin budget across all user-defined slabs."""
    cases = [
        (25_000.0, 1, 5_000.0),       # < ₹1L -> 1X, 20% of ₹25k = ₹5,000
        (50_000.0, 1, 10_000.0),      # < ₹1L -> 1X, 20% of ₹50k = ₹10,000
        (100_000.0, 1, 20_000.0),     # ₹1L slab -> 1X, 20% = ₹20,000
        (150_000.0, 1, 20_000.0),     # <= ₹1,50,000 -> 1X, ₹20,000
        (150_001.0, 2, 40_000.0),     # > ₹1,50,000 and <= ₹1,99,999 -> 2X, ₹40,000
        (199_999.0, 2, 40_000.0),     # <= ₹1,99,999 -> 2X, ₹40,000
        (200_000.0, 3, 60_000.0),     # ₹2,00,000..₹2,99,999 -> 3X, ₹60,000
        (299_999.0, 3, 60_000.0),     # <= ₹2,99,999 -> 3X, ₹60,000
        (300_000.0, 4, 80_000.0),     # ₹3,00,000..₹3,99,999 -> 4X, ₹80,000
        (399_999.0, 4, 80_000.0),     # <= ₹3,99,999 -> 4X, ₹80,000
        (400_000.0, 5, 100_000.0),    # ₹4,00,000..₹4,99,999 -> 5X, ₹1,00,000
        (499_999.0, 5, 100_000.0),    # <= ₹4,99,999 -> 5X, ₹1,00,000
        (500_000.0, 6, 120_000.0),    # ₹5,00,000..₹5,99,999 -> 6X, ₹1,20,000
        (650_000.0, 7, 140_000.0),    # ₹6,00,000..₹6,99,999 -> 7X, ₹1,40,000
    ]
    for cap, exp_mult, exp_budget in cases:
        assert compute_capital_slab_multiplier(cap) == exp_mult
        mult, budget = compute_trade_margin_budget(cap)
        assert mult == exp_mult
        assert budget == exp_budget


def test_dynamic_capital_scaling_quantity_and_risk():
    """
    Unified Capital Slab Schedule (20% trade margin per ₹1L base slab):
    - <= ₹1,50,000:               1X (₹20,000 budget, ₹2,000 daily loss limit)
    - ₹1,50,001 to ₹1,99,999:     2X (₹40,000 budget, ₹4,000 daily loss limit)
    - ₹2,00,000 to ₹2,99,999:     3X (₹60,000 budget, ₹6,000 daily loss limit)
    - ₹3,00,000 to ₹3,99,999:     4X (₹80,000 budget, ₹8,000 daily loss limit)
    - ₹4,00,000 to ₹4,99,999:     5X (₹1,00,000 budget, ₹10,000 daily loss limit)
    """
    # 1. ₹1,00,000 capital -> 1X (8 shares @ ₹2,500 = ₹20,000)
    eng1 = RiskEngine(CFG)
    d1 = eng1.evaluate(make_signal(ts="2026-08-03 09:30"), PortfolioState(current_capital=100_000.0))
    assert d1.approved
    base_qty = d1.quantity
    assert base_qty == 8

    # Daily loss limit at 1X is ₹2,000:
    assert eng1.evaluate(make_signal(ts="2026-08-03 10:00"), PortfolioState(current_capital=150_000.0, daily_loss=1900.0)).approved
    d1_rej = eng1.evaluate(make_signal(ts="2026-08-03 10:05"), PortfolioState(current_capital=150_000.0, daily_loss=2000.0))
    assert not d1_rej.approved
    assert "limit 2000.00" in d1_rej.rejection_reason

    # 2. ₹1,75,000 capital -> 2X (16 shares = ₹40,000, daily loss limit ₹4,000)
    eng2 = RiskEngine(CFG)
    d2 = eng2.evaluate(make_signal(ts="2026-08-03 09:30"), PortfolioState(current_capital=175_000.0))
    assert d2.approved
    assert d2.quantity == base_qty * 2
    assert eng2.evaluate(make_signal(ts="2026-08-03 10:00"), PortfolioState(current_capital=175_000.0, daily_loss=3000.0)).approved
    d2_rej = eng2.evaluate(make_signal(ts="2026-08-03 10:05"), PortfolioState(current_capital=175_000.0, daily_loss=4000.0))
    assert not d2_rej.approved
    assert "limit 4000.00" in d2_rej.rejection_reason

    # 3. ₹2,50,000 capital -> 3X (24 shares = ₹60,000, daily loss limit ₹6,000)
    eng3 = RiskEngine(CFG)
    d3 = eng3.evaluate(make_signal(ts="2026-08-03 09:30"), PortfolioState(current_capital=250_000.0))
    assert d3.approved
    assert d3.quantity == base_qty * 3
    assert eng3.evaluate(make_signal(ts="2026-08-03 10:00"), PortfolioState(current_capital=250_000.0, daily_loss=5000.0)).approved
    d3_rej = eng3.evaluate(make_signal(ts="2026-08-03 10:05"), PortfolioState(current_capital=250_000.0, daily_loss=6000.0))
    assert not d3_rej.approved
    assert "limit 6000.00" in d3_rej.rejection_reason

    # 4. ₹3,20,000 capital -> 4X (32 shares = ₹80,000, daily loss limit ₹8,000)
    eng4 = RiskEngine(CFG)
    d4 = eng4.evaluate(make_signal(ts="2026-08-03 09:30"), PortfolioState(current_capital=320_000.0))
    assert d4.approved
    assert d4.quantity == base_qty * 4

    # 5. ₹4,50,000 capital -> 5X (40 shares = ₹1,00,000, daily loss limit ₹10,000)
    eng5 = RiskEngine(CFG)
    d5 = eng5.evaluate(make_signal(ts="2026-08-03 09:30"), PortfolioState(current_capital=450_000.0))
    assert d5.approved
    assert d5.quantity == base_qty * 5


def test_dynamic_capital_scaling_fo_derivatives():
    """
    F&O Derivatives (NIFTY lot=65 & SENSEX lot=20 with 10% SL) using 20% capital-slab budget:
    - NIFTY @ ₹150 (1 lot = ₹9,750):
      1X (₹20k) -> 2 lots (130), 2X (₹40k) -> 4 lots (260), 3X (₹60k) -> 6 lots (390),
      4X (₹80k) -> 8 lots (520), 5X (₹1,00k) -> 10 lots (650).
    - SENSEX @ ₹400 (1 lot = ₹8,000, 10% SL):
      1X (₹20k) -> 2 lots (40), 2X (₹40k) -> 5 lots (100), 3X (₹60k) -> 7 lots (140).
    - Small ₹25,000 account:
      NIFTY @ ₹150 (1 lot = ₹9,750 <= ₹25k) -> 1 lot fallback (65).
      NIFTY @ ₹400 (1 lot = ₹26,000 > ₹25k) -> rejected (0 qty).
    """
    nifty_cfg = dataclasses.replace(CFG, lot_size=65, fixed_target_pct=30.0, fixed_stoploss_pct=5.0)
    engine = RiskEngine(nifty_cfg)

    for idx, (cap, expected_qty) in enumerate([
        (100_000.0, 130),   # 1X: ₹20k -> 2 lots (₹19,500)
        (150_000.0, 130),   # 1X: ₹20k -> 2 lots
        (175_000.0, 260),   # 2X: ₹40k -> 4 lots (₹39,000)
        (215_000.0, 390),   # 3X: ₹60k -> 6 lots (₹58,500)
        (350_000.0, 520),   # 4X: ₹80k -> 8 lots (₹78,000)
        (450_000.0, 650),   # 5X: ₹1,00k -> 10 lots (₹97,500)
    ]):
        d = engine.evaluate(make_signal(close=150.0, ts=f"2026-08-03 09:{30 + idx:02d}"), PortfolioState(current_capital=cap))
        assert d.approved, f"Failed for cap={cap}: {d.rejection_reason}"
        assert d.quantity == expected_qty

    # SENSEX with 10% SL must pass validate_order under 20% trade margin budget
    sensex_cfg = dataclasses.replace(CFG, lot_size=20, fixed_target_pct=30.0, fixed_stoploss_pct=10.0)
    sx_eng = RiskEngine(sensex_cfg)
    ds1 = sx_eng.evaluate(make_signal(close=400.0, ts="2026-08-03 10:00"), PortfolioState(current_capital=100_000.0))
    assert ds1.approved
    assert ds1.quantity == 40       # 2 lots = ₹16,000 <= ₹20,000 (risk = ₹1,600 at 10% SL)
    ds2 = sx_eng.evaluate(make_signal(close=400.0, ts="2026-08-03 10:05"), PortfolioState(current_capital=180_000.0))
    assert ds2.approved
    assert ds2.quantity == 100      # 5 lots = ₹40,000 <= ₹40,000

    # ₹25,000 small account behavior
    qty_ok, mult_ok, budget_ok = calculate_slab_quantity(25_000.0, entry=150.0, lot_size=65)
    assert (qty_ok, mult_ok, budget_ok) == (65, 1, 5_000.0)  # 1-lot fallback (₹9,750 <= ₹25k)
    qty_no, _, _ = calculate_slab_quantity(25_000.0, entry=400.0, lot_size=65)
    assert qty_no == 0  # 1 lot costs ₹26,000 > ₹25k -> safely skipped


def test_nifty_10pt_initial_sl_and_capital_slab_risk_schedule():
    """
    Verifies NIFTY 10-point (₹650 per 65-qty lot) initial SL and full capital slab schedule:
    - <= ₹1,50,000                -> 1X: margin ₹20k, Risk/Trade <= ₹650,   Daily Loss <= ₹2,000,  3 Consec Losses
    - ₹1,50,001 to ₹1,99,999      -> 2X: margin ₹40k, Risk/Trade <= ₹1,300, Daily Loss <= ₹4,000,  3 Consec Losses
    - ₹2,00,000 to ₹2,99,999      -> 3X: margin ₹60k, Risk/Trade <= ₹1,950, Daily Loss <= ₹6,000,  3 Consec Losses
    - ₹3,00,000 to ₹3,99,999      -> 4X: margin ₹80k, Risk/Trade <= ₹2,600, Daily Loss <= ₹8,000,  3 Consec Losses
    - ₹4,00,000 to ₹4,99,999      -> 5X: margin ₹1L,  Risk/Trade <= ₹3,250, Daily Loss <= ₹10,000, 3 Consec Losses
    - ₹5,00,000 to ₹5,99,999      -> 6X: margin ₹1.2L,Risk/Trade <= ₹3,900, Daily Loss <= ₹12,000, 3 Consec Losses
    """
    from app.risk.position_sizing import (
        calculate_nifty_or_pct_sl_target,
        compute_slab_risk_profile,
        is_nifty_instrument,
        resolve_manual_or_auto_quantity,
    )

    assert is_nifty_instrument("NIFTY26D0826350CE") is True
    assert is_nifty_instrument("NIFTY") is True
    assert is_nifty_instrument("SENSEX26D0383500PE") is False
    assert is_nifty_instrument("BANKNIFTY26DEC55000CE") is False

    schedule = [
        (100_000.0, 1, 20_000.0, 650.0, 2_000.0, 65),
        (150_000.0, 1, 20_000.0, 650.0, 2_000.0, 65),
        (150_001.0, 2, 40_000.0, 1_300.0, 4_000.0, 130),
        (199_999.0, 2, 40_000.0, 1_300.0, 4_000.0, 130),
        (200_000.0, 3, 60_000.0, 1_950.0, 6_000.0, 195),
        (299_999.0, 3, 60_000.0, 1_950.0, 6_000.0, 195),
        (300_000.0, 4, 80_000.0, 2_600.0, 8_000.0, 260),
        (399_999.0, 4, 80_000.0, 2_600.0, 8_000.0, 260),
        (400_000.0, 5, 100_000.0, 3_250.0, 10_000.0, 325),
        (499_999.0, 5, 100_000.0, 3_250.0, 10_000.0, 325),
        (500_000.0, 6, 120_000.0, 3_900.0, 12_000.0, 390),
    ]

    nifty_cfg = dataclasses.replace(CFG, lot_size=65, fixed_target_pct=30.0, fixed_stoploss_pct=5.0)
    engine = RiskEngine(nifty_cfg)

    for idx, (cap, exp_mult, exp_margin, exp_rpt, exp_dl, exp_nifty_qty) in enumerate(schedule):
        prof = compute_slab_risk_profile(cap)
        assert prof["slab_multiplier"] == exp_mult
        assert prof["trade_margin_budget"] == exp_margin
        assert prof["max_risk_per_trade"] == exp_rpt
        assert prof["max_daily_loss"] == exp_dl
        assert prof["max_consecutive_losses"] == 3

        # NIFTY option @ ₹120: 10-point SL -> SL = ₹110.00 (NOT 5% = ₹114.00!), target = ₹156.00 (+30%)
        nifty_sig = Signal(
            symbol="NIFTY26D0826350CE",
            timestamp=pd.Timestamp(f"2026-08-03 09:{30 + idx:02d}"),
            signal="LONG",
            score=7,
            max_score=8,
            confidence=0.9,
            strategy_version="strategy_v1",
            indicators={"close": 120.0, "atr": 5.0},
        )
        d = engine.evaluate(nifty_sig, PortfolioState(current_capital=cap))
        assert d.approved, f"Expected approval for cap={cap}: {d.rejection_reason}"
        assert d.stop_loss == pytest.approx(110.0, abs=0.05)
        assert d.target == pytest.approx(156.0, abs=0.05)
        assert d.quantity == exp_nifty_qty
        assert d.risk_amount <= exp_rpt + 1e-6

    # Non-NIFTY (SENSEX) continues to use configured % SL (e.g. 10%)
    sx_sl, sx_tgt = calculate_nifty_or_pct_sl_target(
        side="LONG", entry_price=200.0, target_pct=30.0, stoploss_pct=10.0,
        symbol="SENSEX26D0383500PE", underlying="SENSEX", quantity=20, current_capital=100_000.0,
    )
    assert sx_sl == pytest.approx(180.0, abs=0.05)
    assert sx_tgt == pytest.approx(260.0, abs=0.05)

    # Manual vs Auto lot selection ("How many lots to trade today?")
    qty_m, _, _, is_m, lots_m = resolve_manual_or_auto_quantity(
        lot_mode="Manual", manual_lots_text="3", lot_size=65,
        current_capital=100_000.0, entry_price=120.0, symbol="NIFTY26D0826350CE",
    )
    assert (qty_m, is_m, lots_m) == (195, True, 3)

    # Manual with blank text box -> falls back cleanly to default system Auto lot size (1 lot = 65 @ ₹1L)
    qty_blank, _, _, is_m_blank, lots_blank = resolve_manual_or_auto_quantity(
        lot_mode="Manual", manual_lots_text="   ", lot_size=65,
        current_capital=100_000.0, entry_price=120.0, symbol="NIFTY26D0826350CE",
    )
    assert (qty_blank, is_m_blank, lots_blank) == (65, False, 1)

    # Auto mode at 2X slab (₹1.75L) -> 2 lots (130 qty)
    qty_auto2, mult_auto2, _, is_m_auto2, lots_auto2 = resolve_manual_or_auto_quantity(
        lot_mode="Auto (System Default)", manual_lots_text="5", lot_size=65,
        current_capital=175_000.0, entry_price=120.0, symbol="NIFTY26D0826350CE",
    )
    assert (qty_auto2, mult_auto2, is_m_auto2, lots_auto2) == (130, 2, False, 2)


def test_sensex_default_stoploss_is_10_pct():
    """SENSEX instruments & Sensex-Momentum strategy must always default to 10% SL."""
    from app.risk.position_sizing import (
        SENSEX_DEFAULT_SL_PCT,
        calculate_nifty_or_pct_sl_target,
        get_default_stoploss_pct,
        is_sensex_instrument,
    )
    from app.strategy.strategy_store import DEFAULT_TEMPLATES, get_strategy

    assert SENSEX_DEFAULT_SL_PCT == 10.0
    assert is_sensex_instrument("SENSEX26D1084400CE") is True
    assert is_sensex_instrument("SENSEX") is True
    assert is_sensex_instrument("NIFTY26D1526250CE") is False

    assert get_default_stoploss_pct(symbol="SENSEX26D1084400CE") == 10.0
    assert get_default_stoploss_pct(strategy_name="Sensex-Momentum") == 10.0
    assert get_default_stoploss_pct(symbol="NIFTY26D1526250CE") == 5.0

    # When stoploss_pct is omitted / 0 for SENSEX, calculate_nifty_or_pct_sl_target defaults to 10%
    sx_sl, sx_tgt = calculate_nifty_or_pct_sl_target(
        side="LONG", entry_price=500.0, target_pct=30.0, stoploss_pct=0.0,
        symbol="SENSEX26D1084400CE", underlying="SENSEX",
    )
    assert sx_sl == pytest.approx(450.0, abs=0.05)
    assert sx_tgt == pytest.approx(650.0, abs=0.05)

    # Verify default template & saved Sensex-Momentum strategy both have 10% SL
    tmpl = DEFAULT_TEMPLATES["Sensex-Momentum"]
    assert float(tmpl["indicators"]["fixed_stoploss_pct"]) == 10.0
    assert float(tmpl["risk"]["fixed_stoploss_pct"]) == 10.0

    saved = get_strategy("Sensex-Momentum")
    assert saved is not None
    assert float(saved["indicators"]["fixed_stoploss_pct"]) == 10.0
    assert float(saved["risk"]["fixed_stoploss_pct"]) == 10.0





def test_max_trades_per_day_and_max_daily_targets_enforcement():
    """Verify max_trades_per_day (10) and max_daily_targets (8) are enforced in RiskConfig & RiskEngine."""
    cfg = RiskConfig(max_trades_per_day=10, max_daily_targets=8)
    assert cfg.max_trades_per_day == 10
    assert cfg.max_daily_targets == 8

    for bad in (dict(max_trades_per_day=0), dict(max_daily_targets=0)):
        with pytest.raises(ValueError):
            RiskConfig(**bad)

    eng = RiskEngine(cfg)
    # 9 trades taken & 7 targets hit -> still approved
    d_ok = eng.evaluate(
        make_signal(ts="2026-08-03 11:00"),
        PortfolioState(trades_today=9, daily_targets_hit=7),
    )
    assert d_ok.approved

    # 10 trades taken -> rejected
    d_tr = eng.evaluate(
        make_signal(ts="2026-08-03 11:05"),
        PortfolioState(trades_today=10, daily_targets_hit=3),
    )
    assert not d_tr.approved
    assert "max trades per day" in d_tr.rejection_reason

    # 8 targets hit -> rejected
    d_tg = eng.evaluate(
        make_signal(ts="2026-08-03 11:10"),
        PortfolioState(trades_today=8, daily_targets_hit=8),
    )
    assert not d_tg.approved
    assert "max daily targets" in d_tg.rejection_reason


def test_sensex_10pct_sl_and_per_trade_risk_cap():
    """
    Sensex-Momentum at ₹1L capital must keep strict 10% SL per trade AND size Auto lots
    so 1 SL hit never exhausts the full ₹2,000 daily loss limit.
    """
    from app.risk.position_sizing import (
        calculate_nifty_or_pct_sl_target,
        resolve_manual_or_auto_quantity,
    )

    sx_cfg = dataclasses.replace(
        CFG,
        lot_size=20,
        fixed_target_pct=30.0,
        fixed_stoploss_pct=10.0,
        max_trades_per_day=10,
        max_daily_targets=8,
    )
    eng = RiskEngine(sx_cfg)

    for idx, (px, exp_qty, exp_sl, max_exp_risk) in enumerate([
        (100.0, 60, 90.0, 650.0),    # 3 lots -> risk ₹600 <= ₹650
        (150.0, 40, 135.0, 650.0),   # 2 lots -> risk ₹600 <= ₹650
        (200.0, 20, 180.0, 650.0),   # 1 lot  -> risk ₹400 (NOT 5 lots / ₹2,000!)
        (300.0, 20, 270.0, 650.0),   # 1 lot  -> risk ₹600 <= ₹650
        (500.0, 20, 450.0, 1000.0),  # 1 lot fallback -> risk ₹1,000 (< ₹2,000 daily limit)
    ]):
        sig = Signal(
            symbol="SENSEX26D1784400CE",
            timestamp=pd.Timestamp(f"2026-12-14 09:{30 + idx:02d}"),
            signal="LONG",
            score=7,
            max_score=9,
            confidence=0.8,
            strategy_version="Sensex-Momentum",
            indicators={"close": px, "atr": 10.0},
        )
        d = eng.evaluate(sig, PortfolioState(current_capital=100_000.0))
        assert d.approved, f"Sensex rejected @ {px}: {d.rejection_reason}"
        assert d.quantity == exp_qty
        assert d.stop_loss == pytest.approx(exp_sl, abs=0.05)
        assert d.target == pytest.approx(px * 1.30, abs=0.05)
        assert d.risk_amount <= max_exp_risk + 1e-6
        assert d.risk_amount < 2_000.0

        # Also verify resolve_manual_or_auto_quantity agrees
        qty_r, _, _, _, _ = resolve_manual_or_auto_quantity(
            lot_mode="Auto",
            manual_lots_text="",
            lot_size=20,
            current_capital=100_000.0,
            entry_price=px,
            symbol="SENSEX26D1784400CE",
            underlying="SENSEX",
            stoploss_pct=10.0,
        )
        assert qty_r == exp_qty

    # Verify SHORT 15% SL & 30% Target calculation (both NIFTY and SENSEX)
    n_sl, n_tgt = calculate_nifty_or_pct_sl_target(
        side="SHORT", entry_price=200.0, target_pct=30.0, stoploss_pct=15.0,
        symbol="NIFTY26D1525900CE", underlying="NIFTY", force_pct_sl=True,
    )
    assert n_sl == pytest.approx(230.0, abs=0.05)
    assert n_tgt == pytest.approx(140.0, abs=0.05)

    s_sl, s_tgt = calculate_nifty_or_pct_sl_target(
        side="SHORT", entry_price=300.0, target_pct=30.0, stoploss_pct=15.0,
        symbol="SENSEX26D1784400PE", underlying="SENSEX", force_pct_sl=True,
    )
    assert s_sl == pytest.approx(345.0, abs=0.05)
    assert s_tgt == pytest.approx(210.0, abs=0.05)

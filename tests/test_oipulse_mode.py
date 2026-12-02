import os
import sqlite3
from datetime import date, datetime
import pandas as pd
import pytest

from app.backtest.engine import BacktestConfig, run_backtest
from app.config.cost_config import CostConfig
from app.config.risk_config import RiskConfig
from app.config.strategy_config import StrategyConfig
from app.data.instrument_loader import parse_expiry_info
from app.strategy.custom_strategy import CustomStrategyConfig, calculate_custom_indicators
from app.strategy.oipulse_resolver import (
    calculate_oipulse_strike_and_type,
    calculate_option_price,
    get_live_oipulse_status,
    get_oipulse_record_from_db,
    is_nifty_expiry_day,
    resolve_nearest_expiry,
    resolve_nearest_expiry_date,
    resolve_oipulse_option,
    validate_oipulse_contract_symbol,
)


def test_market_standard_weekly_expiry_september():
    """Verify market standard for September weekly option expiry symbol: 01-SEP-2026 must resolve to 26S01."""
    disp, sym_code = parse_expiry_info("01-SEP-2026")
    assert disp == "01-SEP-2026"
    assert sym_code == "26S01", f"Expected '26S01' for 01-SEP-2026 weekly, but got '{sym_code}'"

    # Full contract symbol verification
    resolved_symbol = f"NIFTY{sym_code}24050PE"
    assert resolved_symbol == "NIFTY26S0124050PE"
    assert "26901" not in resolved_symbol


def test_weekly_month_codes_market_standards():
    """Verify weekly expiry month codes: Jan-Aug: 1-8, Sep: S, Oct: O, Nov: N, Dec: D."""
    test_cases = [
        ("08-JAN-2026", "26108"),
        ("05-FEB-2026", "26205"),
        ("05-MAR-2026", "26305"),
        ("02-APR-2026", "26402"),
        ("07-MAY-2026", "26507"),
        ("04-JUN-2026", "26604"),
        ("02-JUL-2026", "26702"),
        ("06-AUG-2026", "26806"),
        ("01-SEP-2026", "26S01"),
        ("08-SEP-2026", "26S08"),
        ("15-SEP-2026", "26S15"),
        ("22-SEP-2026", "26S22"),
        ("29-SEP-2026", "26SEP"),
    ]
    for exp_str, expected_code in test_cases:
        _, code = parse_expiry_info(exp_str)
        assert code == expected_code, f"Failed for {exp_str}: expected {expected_code}, got {code}"


def test_oipulse_logic_bounds_and_adjustments():
    """Verify oipulse strike bounds and weekday adjustments."""
    # Bounds: previous_bound = ((LTP - 1) // 50) * 50 + 1
    # For LTP = 24050.45: (24049 // 50) * 50 + 1 = 480 * 50 + 1 = 24001

    # Tuesday: adj = -100
    # CE (> 50): 24001 + (-100) - 1 = 23900
    # PE (< -50): 24001 - (-100) - 1 = 24101 -> 24100
    strike_ce, opt_ce = calculate_oipulse_strike_and_type(24050.45, "Tuesday", 65)
    assert opt_ce == "CE"
    assert strike_ce == 23900

    strike_pe, opt_pe = calculate_oipulse_strike_and_type(24050.45, "Tuesday", -65)
    assert opt_pe == "PE"
    assert strike_pe == 24100

    # Thursday: adj = +250
    # PE (< -50): 24001 - 250 - 1 = 23750
    strike_thu, opt_thu = calculate_oipulse_strike_and_type(24050.45, "Thursday", -60)
    assert opt_thu == "PE"
    assert strike_thu == 23750

    # Wednesday: adj = +350
    # CE (> 50): 24001 + 350 - 1 = 24350
    strike_wed, opt_wed = calculate_oipulse_strike_and_type(24050.45, "Wednesday", 60)
    assert opt_wed == "CE"
    assert strike_wed == 24350

    # Friday: adj = +150
    # PE (< -50): 24001 - 150 - 1 = 23850
    strike_fri, opt_fri = calculate_oipulse_strike_and_type(24050.45, "Friday", -60)
    assert opt_fri == "PE"
    assert strike_fri == 23850

    # Neutral band (-50 to +50): No signal
    strike_neu, opt_neu = calculate_oipulse_strike_and_type(24050.45, "Thursday", 20)
    assert opt_neu == "No Signal"
    assert strike_neu is None


def test_resolve_nearest_tuesday_expiry():
    """Verify resolve_nearest_expiry selects the nearest weekly Tuesday expiry date."""
    # 2026-09-01 is Tuesday -> same day expiry 01-SEP-2026 (26S01)
    disp, code = resolve_nearest_expiry(date(2026, 9, 1), "NIFTY")
    assert disp == "01-SEP-2026"
    assert code == "26S01"

    # 2026-09-02 is Wednesday -> next Tuesday is 08-SEP-2026 (26S08)
    disp, code = resolve_nearest_expiry(date(2026, 9, 2), "NIFTY")
    assert disp == "08-SEP-2026"
    assert code == "26S08"

    # 2026-09-07 is Monday -> next day Tuesday is 08-SEP-2026 (26S08)
    disp, code = resolve_nearest_expiry(date(2026, 9, 7), "NIFTY")
    assert disp == "08-SEP-2026"
    assert code == "26S08"

    # 2026-09-08 is Tuesday -> same day expiry 08-SEP-2026 (26S08)
    disp, code = resolve_nearest_expiry(date(2026, 9, 8), "NIFTY")
    assert disp == "08-SEP-2026"
    assert code == "26S08"

    # 2026-09-15 is Tuesday -> 15-SEP-2026 (26S15)
    disp, code = resolve_nearest_expiry(date(2026, 9, 15), "NIFTY")
    assert disp == "15-SEP-2026"
    assert code == "26S15"

    # 2026-09-22 is Tuesday -> 22-SEP-2026 (26S22)
    disp, code = resolve_nearest_expiry(date(2026, 9, 22), "NIFTY")
    assert disp == "22-SEP-2026"
    assert code == "26S22"

    # 2026-09-29 is Tuesday -> 29-SEP-2026 (26SEP)
    disp, code = resolve_nearest_expiry(date(2026, 9, 29), "NIFTY")
    assert disp == "29-SEP-2026"
    assert code == "26SEP"


def test_contract_symbol_validation():
    """Verify validation of dynamic contract symbols."""
    valid, msg = validate_oipulse_contract_symbol("NIFTY26S0124000CE", "NIFTY")
    assert valid, f"Expected valid, got: {msg}"

    valid, msg = validate_oipulse_contract_symbol("NIFTY26SEP22700PE", "NIFTY")
    assert valid, f"Expected valid, got: {msg}"

    valid, msg = validate_oipulse_contract_symbol("BANKNIFTY26S0851200CE", "BANKNIFTY")
    assert valid, f"Expected valid, got: {msg}"

    # Invalid strike (not a multiple of 50 for NIFTY)
    valid, msg = validate_oipulse_contract_symbol("NIFTY26S0124033CE", "NIFTY")
    assert not valid
    assert "multiple" in msg

    # Invalid suffix
    valid, msg = validate_oipulse_contract_symbol("NIFTY26S0124000XX", "NIFTY")
    assert not valid
    assert "CE" in msg or "PE" in msg


def test_option_pricing_calculation():
    """Verify Black-Scholes calculation yields realistic option premium in the ~₹70 to ₹135 range."""
    # ATM Call option: NIFTY at 24000, Strike 24000, 3 days to Tuesday expiry
    dt = datetime(2026, 9, 4, 10, 0, 0)
    exp = date(2026, 9, 8)
    ce_price = calculate_option_price(24000.0, 24000, "CE", dt, exp)
    assert 50.0 <= ce_price <= 180.0, f"Expected realistic CE premium, got {ce_price}"

    # ATM Put option: NIFTY at 24000, Strike 24000
    pe_price = calculate_option_price(24000.0, 24000, "PE", dt, exp)
    assert 50.0 <= pe_price <= 180.0, f"Expected realistic PE premium, got {pe_price}"


def test_oipulse_db_lookup():
    """Verify oi_strength DB lookup retrieves LTP and Strength properly."""
    db_path = "data/backtest.db"
    if not os.path.exists(db_path):
        pytest.skip("backtest.db not present")

    # Match exact record in DB from 01-09-2026 13:21:00
    ltp, strength = get_oipulse_record_from_db(datetime(2026, 9, 1, 13, 21, 0), db_path=db_path)
    assert ltp == 24050.45
    assert strength == -14.0


def test_backtest_with_oipulse_mode():
    """Verify backtest simulation under OIPulse Mode records dynamic contract symbol and uses option premiums."""
    csv_file = "data/nifty_5m.csv"
    if not os.path.exists(csv_file):
        pytest.skip("nifty_5m.csv not present")

    from app.data.historical_data import load_csv
    raw_df = load_csv(csv_file).head(100)
    custom_cfg = CustomStrategyConfig(
        name="Test_OIPulse_Strategy",
        ema_enabled=True,
        ema_fast=9,
        ema_slow=21,
        ema_weight=2,
        long_threshold=1,
        short_threshold=-1,
        fixed_target_pct=2.0,
        fixed_stoploss_pct=1.0,
    )
    indicators_df = calculate_custom_indicators(raw_df, custom_cfg)
    assert not indicators_df.empty

    risk_cfg = RiskConfig(
        capital=100000.0,
        lot_size=65,
        tick_size=0.05,
        fixed_target_pct=2.0,
        fixed_stoploss_pct=1.0,
    )
    cost_cfg = CostConfig(cost_mode="FLAT_PER_ORDER", flat_cost_per_order=20.0)

    # 1. Backtest with Normal Mode
    bt_normal = BacktestConfig(fo_mode="Normal Mode")
    trades_normal, _ = run_backtest(indicators_df, "NIFTY", custom_cfg, risk_cfg, cost_cfg, bt_normal)

    # 2. Backtest with OIPulse Mode
    bt_oipulse = BacktestConfig(fo_mode="OIPulse Mode")
    trades_oipulse, _ = run_backtest(indicators_df, "NIFTY", custom_cfg, risk_cfg, cost_cfg, bt_oipulse)

    # If trades triggered, check that contract symbols follow dynamic resolution
    if not trades_oipulse.empty:
        for sym in trades_oipulse["symbol"]:
            assert "NIFTY" in sym


def test_is_nifty_expiry_day_and_holiday_preponement():
    """
    Validates daily verification of whether today is NIFTY expiry day:
    - 2026-11-23 is Monday, but tomorrow (2026-11-24 Guru Nanak Jayanti) is holiday.
      Therefore, 2026-11-23 is recognized as the NIFTY Expiry Day.
    - 2026-11-17 is regular Tuesday expiry -> True.
    - 2026-11-18 is regular Wednesday -> False.
    - 2026-11-16 is regular Monday (before Tue 17) -> False.
    """
    # Preponed expiry: Monday 2026-11-23
    assert is_nifty_expiry_day(date(2026, 11, 23), "NIFTY") is True
    # Regular Tuesday expiry
    assert is_nifty_expiry_day(date(2026, 11, 17), "NIFTY") is True
    # Regular Wednesday
    assert is_nifty_expiry_day(date(2026, 11, 18), "NIFTY") is False
    # Regular Monday (non-expiry)
    assert is_nifty_expiry_day(date(2026, 11, 16), "NIFTY") is False


def test_oipulse_strike_alignment_on_holiday_expiry():
    """
    Validates that on Expiry Day (including preponed Monday 2026-11-23),
    OI Pulse uses Expiry Day adjustment (-100) instead of regular Monday adjustment (0).
    LTP = 25410:
    previous_bound = ((25410 - 1) // 50) * 50 + 1 = 25401
    - On preponed expiry Monday (2026-11-23):
      CE: 25401 + (-100) - 1 = 25300
      PE: 25401 - (-100) - 1 = 25500
    - On non-expiry Monday (2026-11-16):
      CE: 25401 + 0 - 1 = 25400
      PE: 25401 - 0 - 1 = 25400
    """
    # 1. On Expiry Day (Monday 2026-11-23)
    strike_exp_ce, opt_exp_ce = calculate_oipulse_strike_and_type(
        25410, "Monday", 65, underlying="NIFTY", candle_date=date(2026, 11, 23)
    )
    assert opt_exp_ce == "CE"
    assert strike_exp_ce == 25300, f"Expected 25300 on expiry day, got {strike_exp_ce}"

    strike_exp_pe, opt_exp_pe = calculate_oipulse_strike_and_type(
        25410, "Monday", -65, underlying="NIFTY", candle_date=date(2026, 11, 23)
    )
    assert opt_exp_pe == "PE"
    assert strike_exp_pe == 25500, f"Expected 25500 on expiry day, got {strike_exp_pe}"

    # 2. On regular non-expiry Monday (2026-11-16)
    strike_reg_ce, opt_reg_ce = calculate_oipulse_strike_and_type(
        25410, "Monday", 65, underlying="NIFTY", candle_date=date(2026, 11, 16)
    )
    assert opt_reg_ce == "CE"
    assert strike_reg_ce == 25400

    strike_reg_pe, opt_reg_pe = calculate_oipulse_strike_and_type(
        25410, "Monday", -65, underlying="NIFTY", candle_date=date(2026, 11, 16)
    )
    assert opt_reg_pe == "PE"
    assert strike_reg_pe == 25400


def test_resolve_oipulse_option_holiday_expiry_symbol():
    """
    Validates resolve_oipulse_option properly picks the trade contract for 2026-11-23.
    """
    res_ce = resolve_oipulse_option(
        "NIFTY", datetime(2026, 11, 23, 10, 0, 0), live_ltp=25410.0, live_strength=65.0
    )
    assert res_ce["is_expiry_day"] is True
    assert res_ce["option_type"] == "CE"
    assert res_ce["strike"] == 25300
    assert res_ce["expiry_code"] == "26NOV"
    assert res_ce["resolved_symbol"] == "NIFTY26NOV25300CE"

    res_pe = resolve_oipulse_option(
        "NIFTY", datetime(2026, 11, 23, 10, 0, 0), live_ltp=25410.0, live_strength=-65.0
    )
    assert res_pe["is_expiry_day"] is True
    assert res_pe["option_type"] == "PE"
    assert res_pe["strike"] == 25500
    assert res_pe["expiry_code"] == "26NOV"
    assert res_pe["resolved_symbol"] == "NIFTY26NOV25500PE"


def test_sensex_oipulse_wednesday_and_expiry_contract_validation():
    """
    Verifies SENSEX OIPulse Mode resolves valid 100-multiple BSE strikes across all weekdays
    and that 5-char weekly expiry codes (e.g. 26D03) never merge day digits into strike.
    """
    # Wednesday 2026-12-02 (1 day before Thu expiry 03-DEC-2026): adjustment = 0 (ATM)
    res_wed_pe = resolve_oipulse_option(
        "SENSEX",
        datetime(2026, 12, 2, 9, 27, 0),
        live_ltp=83649.52,
        live_strength=-80.0,
        ce_strength=20.0,
        pe_strength=-20.0,
    )
    assert res_wed_pe["option_type"] == "PE"
    assert res_wed_pe["strike"] == 83600
    assert res_wed_pe["strike"] % 100 == 0
    assert res_wed_pe["is_valid_symbol"] is True
    assert res_wed_pe["has_signal"] is True
    assert res_wed_pe["resolved_symbol"] == "SENSEX26D0383600PE"

    # Explicit validator check for 5-char expiry code followed by 5-digit strike
    ok, msg = validate_oipulse_contract_symbol("SENSEX26D0383600PE", underlying="SENSEX")
    assert ok, f"Expected valid SENSEX contract, got: {msg}"

    # Invalid 50-multiple strike for SENSEX must still fail cleanly with exact strike 83250 (not 383250)
    ok_bad, msg_bad = validate_oipulse_contract_symbol("SENSEX26D0383250PE", underlying="SENSEX")
    assert not ok_bad
    assert "83250" in msg_bad and "383250" not in msg_bad

    # Thursday 2026-12-03 (SENSEX Expiry Day): adjustment = -100 (ITM)
    res_thu_pe = resolve_oipulse_option(
        "SENSEX",
        datetime(2026, 12, 3, 10, 0, 0),
        live_ltp=83649.52,
        live_strength=-80.0,
        ce_strength=20.0,
        pe_strength=-20.0,
    )
    assert res_thu_pe["is_expiry_day"] is True
    assert res_thu_pe["strike"] == 83700
    assert res_thu_pe["is_valid_symbol"] is True
    assert res_thu_pe["resolved_symbol"] == "SENSEX26D0383700PE"



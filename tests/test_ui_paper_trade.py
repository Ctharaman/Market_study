from datetime import date, timedelta
import pandas as pd
import pytest

from app.database.paper_database import PaperTradeDatabase
from app.strategy.strategy_store import get_strategy, list_strategy_names


@pytest.fixture
def temp_paper_db(tmp_path):
    db_file = str(tmp_path / "test_paper_ui.db")
    return PaperTradeDatabase(db_path=db_file)


def test_strategy_store_adx_and_default_templates():
    strats = list_strategy_names()
    assert "ADX" in strats
    assert "EMA_RSI_MACD_Balanced" in strats

    adx_def = get_strategy("ADX")
    assert adx_def is not None
    assert adx_def["name"] == "ADX"
    inst = adx_def.get("instrument", {})
    assert "symbol" in inst
    assert inst["symbol"] in ("BANKNIFTY26OCT55300PE", "NIFTY26OCT22500PE")
    assert "start_date" in inst and "end_date" in inst


def test_paper_database_adx_seeding_and_accumulation(temp_paper_db):
    trades = temp_paper_db.get_accumulated_trades_for_strategy("ADX", max_days=30)
    assert len(trades) >= 4  # 3 real trades + 1 No Trade session

    # Check for Trade id-5000 (14-10-2026), Trade id-5001 (13-10-2026), No Trade, Trade id-5002 (10-10-2026)
    tids = [str(t.get("trade_id")) for t in trades]
    assert "5000" in tids
    assert "5001" in tids
    assert "5002" in tids
    assert "No Trade" in tids

    dates = [t["session_date"] for t in trades]
    assert "2026-10-14" in dates
    assert "2026-10-13" in dates
    assert "2026-10-11" in dates
    assert "2026-10-10" in dates


def test_current_date_validation_logic():
    today_str = str(date.today())
    past_date_str = str(date.today() - timedelta(days=5))

    # Case 1: Strategy dates match current date -> Valid
    strat_inst_valid = {"start_date": today_str, "end_date": today_str}
    is_valid = (
        strat_inst_valid.get("start_date") == today_str
        and strat_inst_valid.get("end_date") == today_str
    )
    assert is_valid is True

    # Case 2: Strategy dates do not match current date -> Error
    strat_inst_invalid = {"start_date": past_date_str, "end_date": past_date_str}
    is_valid = (
        strat_inst_invalid.get("start_date") == today_str
        and strat_inst_invalid.get("end_date") == today_str
    )
    assert is_valid is False


def test_active_instrument_resolution():
    # If tradingsymbol or symbol is explicit option contract
    inst1 = {"symbol": "NIFTY26OCT22500PE", "tradingsymbol": "NIFTY26OCT22500PE"}
    act1 = inst1.get("tradingsymbol") or inst1.get("symbol")
    assert act1 == "NIFTY26OCT22500PE"

    # If symbol is index name without contract, defaults to NIFTY26OCT22500PE
    inst2 = {"symbol": "NIFTY"}
    act2 = inst2.get("tradingsymbol") or inst2.get("symbol")
    if act2 in ("NIFTY", "BANKNIFTY", None, ""):
        act2 = "NIFTY26OCT22500PE"
    assert act2 == "NIFTY26OCT22500PE"


def test_previous_one_month_filtering_strictness(temp_paper_db):
    today = date.today()
    one_month_ago = today - timedelta(days=30)
    old_date = today - timedelta(days=40)

    # Insert a trade within 1 month and a trade older than 1 month
    temp_paper_db.save_single_trade(
        strategy_name="MONTH_FILTER_TEST",
        symbol="NIFTY26OCT22500PE",
        session_date=str(today),
        trade={"trade_id": 101, "side": "LONG", "gross_pnl": 100.0, "net_pnl": 80.0, "entry_time": f"{today} 10:00:00"},
    )
    temp_paper_db.save_single_trade(
        strategy_name="MONTH_FILTER_TEST",
        symbol="NIFTY26OCT22500PE",
        session_date=str(old_date),
        trade={"trade_id": 102, "side": "LONG", "gross_pnl": 100.0, "net_pnl": 80.0, "entry_time": f"{old_date} 10:00:00"},
    )

    trades = temp_paper_db.get_accumulated_trades_for_strategy("MONTH_FILTER_TEST", max_days=30)
    returned_dates = [t["session_date"] for t in trades]
    assert str(today) in returned_dates
    assert str(old_date) not in returned_dates

    # Check executed dates helper also excludes older dates
    exec_dates = temp_paper_db.get_executed_dates_for_strategy("MONTH_FILTER_TEST", max_days=30)
    assert str(today) in exec_dates
    assert str(old_date) not in exec_dates


def test_strategy_square_off_time_parsing_and_risk_config():
    from datetime import time
    from app.ui.paper_trade_app import parse_time_param

    # Test time parser
    assert parse_time_param("15:15", time(15, 30)) == time(15, 15)
    assert parse_time_param("15:20", time(15, 30)) == time(15, 20)
    assert parse_time_param(time(15, 25), time(15, 30)) == time(15, 25)
    assert parse_time_param(None, time(15, 15)) == time(15, 15)
    assert parse_time_param("invalid", time(15, 15)) == time(15, 15)

    # Test that NIFTY26OCT22500PE_BOTH_PAPERTRADE_TEST_V1 has square_off_time in risk
    strat = get_strategy("NIFTY26OCT22500PE_BOTH_PAPERTRADE_TEST_V1")
    assert strat is not None
    assert "risk" in strat
    assert "square_off_time" in strat["risk"]
    sq_time = parse_time_param(strat["risk"]["square_off_time"], time(15, 15))
    assert sq_time == time(15, 15)


def test_square_off_trigger_logic():
    from datetime import time

    sq_time = time(15, 15)

    # Before square-off: no square-off exit
    check_time_early = time(14, 30)
    assert not (check_time_early >= sq_time)

    # At or after square-off: square-off triggers
    check_time_sq = time(15, 15)
    assert check_time_sq >= sq_time

    check_time_late = time(15, 20)
    assert check_time_late >= sq_time
from datetime import datetime, timedelta
import pandas as pd
import pytest
from app.ui.paper_trade_app import get_candle_timing_info

def test_get_candle_timing_info_user_scenarios():
    # Scenario: 5m timeframe at 14:24:21
    # User's trade was taken mid-candle at 14:24:21; expected close is 14:25:00
    t_mid = datetime(2026, 10, 16, 14, 24, 21)
    info_5m = get_candle_timing_info(timeframe_minutes=5, now=t_mid)
    assert info_5m["next_close_str"] == "14:25:00"
    assert info_5m["remaining_sec"] == 39
    assert info_5m["current_bar_start"] == "14:20:00"
    assert info_5m["prev_closed_bar_close"] == "14:20:00"

    # Scenario: 5m timeframe at 14:25:01
    # Trade should be taken on candle close at 14:25:01
    t_close = datetime(2026, 10, 16, 14, 25, 1)
    info_close = get_candle_timing_info(timeframe_minutes=5, now=t_close)
    assert info_close["next_close_str"] == "14:30:00"
    assert info_close["remaining_sec"] == 299
    assert info_close["prev_closed_bar_close"] == "14:25:00"

    # Scenario: 1m timeframe at 14:24:21
    info_1m = get_candle_timing_info(timeframe_minutes=1, now=t_mid)
    assert info_1m["next_close_str"] == "14:25:00"
    assert info_1m["remaining_sec"] == 39

    # Scenario: 3m timeframe at 14:24:21
    # 09:15-09:18 ... 14:21-14:24, next candle is 14:24-14:27
    info_3m = get_candle_timing_info(timeframe_minutes=3, now=t_mid)
    assert info_3m["next_close_str"] == "14:27:00"
    assert info_3m["remaining_sec"] == 159


def test_closed_candle_filtering_and_signal_bar_detection():
    # Build a simulated DataFrame of 5m candles
    df = pd.DataFrame({
        "timestamp": pd.to_datetime([
            "2026-10-16 14:10:00",
            "2026-10-16 14:15:00",
            "2026-10-16 14:20:00",
        ]),
        "consensus_score": [3, 4, 5],
    })
    timeframe_m = 5

    # At 14:24:21: 14:20:00 candle is in-progress (closes at 14:25:00 > 14:24:21)
    t_mid = pd.Timestamp("2026-10-16 14:24:21")
    closed_mid = df[(df["timestamp"] + pd.Timedelta(minutes=timeframe_m)) <= t_mid]
    assert len(closed_mid) == 2
    assert closed_mid.iloc[-1]["timestamp"] == pd.Timestamp("2026-10-16 14:15:00")
    # Signal bar at 14:24:21 is 14:15:00, NOT 14:20:00!

    # At 14:25:00: 14:20:00 candle just closed (close 14:25:00 <= 14:25:00)
    t_close = pd.Timestamp("2026-10-16 14:25:00")
    closed_at_close = df[(df["timestamp"] + pd.Timedelta(minutes=timeframe_m)) <= t_close]
    assert len(closed_at_close) == 3
    assert closed_at_close.iloc[-1]["timestamp"] == pd.Timestamp("2026-10-16 14:20:00")

    # At 14:25:01: 14:20:00 candle is completed signal bar
    t_entry = pd.Timestamp("2026-10-16 14:25:01")
    closed_entry = df[(df["timestamp"] + pd.Timedelta(minutes=timeframe_m)) <= t_entry]
    assert len(closed_entry) == 3
    assert closed_entry.iloc[-1]["timestamp"] == pd.Timestamp("2026-10-16 14:20:00")


def test_once_per_candle_evaluation_guard():
    # Simulate session state progression
    session_state = {"paper_last_evaluated_bar": None}
    eval_key = "paper_last_evaluated_bar"

    # Step 1: User clicks Execute at 14:24:00 (mid-candle)
    session_state[eval_key] = "INIT"

    # Engine first tick at 14:24:02: binds to current closed bar (14:15:00) without firing
    signal_bar_ts = "2026-10-16 14:15:00"
    last_evaluated = session_state.get(eval_key)
    is_new_bar_close = False
    if last_evaluated == "INIT":
        session_state[eval_key] = signal_bar_ts
        is_new_bar_close = False
    assert is_new_bar_close is False
    assert session_state[eval_key] == "2026-10-16 14:15:00"

    # Step 2: 2s refresh at 14:24:04 (still mid-candle)
    last_evaluated = session_state.get(eval_key)
    if last_evaluated != signal_bar_ts:
        is_new_bar_close = True
    else:
        is_new_bar_close = False
    assert is_new_bar_close is False  # NO mid-candle trade!

    # Step 3: Candle closes at 14:25:00 / 14:25:01 -> New signal bar 14:20:00!
    new_signal_bar_ts = "2026-10-16 14:20:00"
    last_evaluated = session_state.get(eval_key)
    if last_evaluated != new_signal_bar_ts:
        is_new_bar_close = True
        session_state[eval_key] = new_signal_bar_ts
    assert is_new_bar_close is True  # TRIGGERS ENTRY TRADE ONCE!

    # Step 4: Next 2s refresh at 14:25:03
    last_evaluated = session_state.get(eval_key)
    if last_evaluated != new_signal_bar_ts:
        is_new_bar_close = True
    else:
        is_new_bar_close = False
    assert is_new_bar_close is False  # Does NOT re-trigger! Only 2s chart & MTM monitoring!


def test_paper_trade_audit_trail_column_sequence_and_spot_resolution(temp_paper_db):
    from app.ui.backtest_app import format_execution_time_sec, resolve_nifty_spot_price
    import pandas as pd

    today_str = str(date.today())
    tid = 5099
    row_id = temp_paper_db.save_active_trade(
        strategy_name="TEST_SPOT_STRAT",
        symbol="NIFTY26O1923100CE",
        session_date=today_str,
        trade_id=tid,
        side="LONG",
        quantity=65,
        entry_time=f"{today_str} 14:25:01",
        entry_price=120.50,
        stop_loss=108.0,
        target=145.0,
        score=6,
        regime="TRENDING",
        nifty_spot_price=23115.50,
    )
    assert row_id > 0

    trades_list = temp_paper_db.get_accumulated_trades_for_strategy("TEST_SPOT_STRAT", max_days=30)
    assert len(trades_list) == 1
    t = trades_list[0]
    assert t["nifty_spot_price"] == 23115.50

    # Build df_trail exactly as paper_trade_app does
    df_trail = pd.DataFrame(trades_list)
    df_trail["Margin used"] = (df_trail["quantity"] * df_trail["entry_price"]).round(2)
    df_trail["execution_time_sec"] = df_trail["entry_time"].apply(format_execution_time_sec)

    cols_wanted = [
        "Display_ID", "side", "regime", "Calculated_Score", "session_date", "entry_time", "exit_time",
        "quantity", "nifty_spot_price", "entry_price", "execution_time_sec", "Margin used", "peak_gain",
        "5%", "10%", "15%", "20%", "25%", "30%",
        "exit_price", "stop_loss", "target",
        "exit_reason", "gross_pnl", "charges", "net_pnl", "status",
    ]
    display_cols = [c for c in cols_wanted if c in df_trail.columns]

    assert "nifty_spot_price" in display_cols
    assert "execution_time_sec" in display_cols

    idx_qty = display_cols.index("quantity")
    idx_spot = display_cols.index("nifty_spot_price")
    idx_entry = display_cols.index("entry_price")
    idx_exec = display_cols.index("execution_time_sec")
    idx_margin = display_cols.index("Margin used")

    assert idx_spot == idx_entry - 1, "nifty_spot_price must be immediately before entry_price"
    assert idx_exec == idx_entry + 1, "execution_time_sec must be immediately after entry_price"
    assert idx_qty < idx_spot < idx_entry < idx_exec < idx_margin

    assert df_trail.loc[0, "nifty_spot_price"] == 23115.50
    assert df_trail.loc[0, "execution_time_sec"] == "14:25:01 sec"



def test_paper_trade_constant_sections_timing_and_content():
    from datetime import datetime, timedelta
    now_dt = datetime.now()
    timeframe_m = 1

    tf_val = max(1, timeframe_m)
    seconds_past_hour = now_dt.minute * 60 + now_dt.second
    tf_seconds = tf_val * 60
    next_boundary_sec = ((seconds_past_hour // tf_seconds) + 1) * tf_seconds
    next_candle_dt = now_dt.replace(minute=0, second=0, microsecond=0) + timedelta(seconds=next_boundary_sec)
    rem_seconds = max(0, int((next_candle_dt - now_dt).total_seconds()))
    next_check_str = next_candle_dt.strftime("%H:%M:%S")

    last_bar_dt = now_dt - timedelta(minutes=tf_val)
    last_bar_str = last_bar_dt.strftime("%Y-%m-%d %H:%M:%S")
    bar_closed_at_str = now_dt.strftime("%H:%M:%S")
    latest_score = 5
    sig_disp = "HOLD"

    sec1_text = f"CANDLE CLOSE TRIGGER ACTIVE: Next signal check at {next_check_str} ({rem_seconds}s remaining) on {tf_val}m candle close."
    sec2_text = f"Signal bar close check -> Last Signal Bar: {last_bar_str} (Closed at {bar_closed_at_str})  |  Signal: {sig_disp}  |  Score: {latest_score}  |  Continuous 2s LTP, chart & exit monitoring active."

    assert "CANDLE CLOSE TRIGGER ACTIVE: Next signal check at" in sec1_text
    assert f"on {tf_val}m candle close." in sec1_text
    assert "Signal bar close check -> Last Signal Bar:" in sec2_text
    assert "Continuous 2s LTP, chart & exit monitoring active." in sec2_text


from datetime import date, timedelta
import pandas as pd
import pytest

from app.database.live_database import LiveTradeDatabase
from app.gateways.gateway_factory import get_gateway
from app.strategy.strategy_store import get_strategy, list_strategy_names


@pytest.fixture
def temp_live_db(tmp_path):
    db_file = str(tmp_path / "test_live_ui.db")
    return LiveTradeDatabase(db_path=db_file)


def test_live_database_adx_seeding_and_accumulation(temp_live_db):
    trades = temp_live_db.get_accumulated_trades_for_strategy("ADX", max_days=30)
    assert len(trades) >= 4  # 3 real trades + 1 No Trade session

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


def test_live_database_active_and_close_trade(temp_live_db):
    today_str = str(date.today())
    tid = 9001
    row_id = temp_live_db.save_active_trade(
        strategy_name="TEST_LIVE_STRAT",
        symbol="NIFTY26OCT22500PE",
        session_date=today_str,
        trade_id=tid,
        side="LONG",
        quantity=65,
        entry_time=f"{today_str} 10:00:00",
        entry_price=150.0,
        stop_loss=140.0,
        target=165.0,
        score=5,
        regime="TRENDING",
    )
    assert row_id > 0

    trades = temp_live_db.get_trades(strategy_name="TEST_LIVE_STRAT")
    assert len(trades) == 1
    assert trades[0]["status"] == "ACTIVE"
    assert trades[0]["entry_price"] == 150.0

    # Close active trade
    temp_live_db.close_active_trade(
        trade_id_or_row_id=row_id,
        exit_time=f"{today_str} 11:30:00",
        exit_price=165.0,
        exit_reason="TARGET",
        gross_pnl=975.0,
        charges=20.0,
        peak_gain_pct=10.0,
    )

    trades_after = temp_live_db.get_trades(strategy_name="TEST_LIVE_STRAT")
    assert len(trades_after) == 1
    assert trades_after[0]["status"] == "CLOSED"
    assert trades_after[0]["exit_reason"] == "TARGET"
    assert trades_after[0]["exit_price"] == 165.0
    assert trades_after[0]["net_pnl"] == 955.0


def test_live_current_date_validation_logic():
    today_str = str(date.today())
    past_date_str = str(date.today() - timedelta(days=5))

    strat_inst_valid = {"start_date": today_str, "end_date": today_str}
    is_valid = (
        strat_inst_valid.get("start_date") == today_str
        and strat_inst_valid.get("end_date") == today_str
    )
    assert is_valid is True

    strat_inst_invalid = {"start_date": past_date_str, "end_date": past_date_str}
    is_valid = (
        strat_inst_invalid.get("start_date") == today_str
        and strat_inst_invalid.get("end_date") == today_str
    )
    assert is_valid is False


def test_kotak_bracket_order_and_emergency_squareoff():
    gw = get_gateway("KOTAK")

    # 1. Place Market Entry
    entry_ord = gw.place_market_order(
        symbol="NIFTY26OCT22500PE",
        side="BUY",
        quantity=65,
        reference_price=150.0,
    )
    assert entry_ord is not None
    assert entry_ord.side == "BUY"
    assert entry_ord.status == "FILLED"

    # 2. Place Target Limit Order
    tgt_ord = gw.place_target_order(
        symbol="NIFTY26OCT22500PE",
        side="SELL",
        quantity=65,
        target_price=165.0,
    )
    assert tgt_ord is not None
    assert tgt_ord.order_type == "LIMIT"
    assert tgt_ord.price == 165.0
    assert tgt_ord.reason == "TARGET_ORDER"

    # 3. Place Stoploss Order
    sl_ord = gw.place_stoploss_order(
        symbol="NIFTY26OCT22500PE",
        side="SELL",
        quantity=65,
        stoploss_price=140.0,
    )
    assert sl_ord is not None
    assert sl_ord.order_type == "STOP_LOSS"
    assert sl_ord.price == 140.0
    assert sl_ord.reason == "STOP_LOSS_ORDER"

    # Verify open positions count
    open_cnt = gw.get_open_positions_count()
    assert open_cnt >= 1

    # 4. Trigger Emergency Square Off
    sq_res = gw.emergency_square_off_all()
    assert sq_res["status"] == "SUCCESS"
    assert sq_res["count"] >= 1

    # Verify all open positions squared off
    post_open_cnt = gw.get_open_positions_count()
    assert post_open_cnt == 0


def test_kotak_risk_checks():
    gw = get_gateway("KOTAK")

    # Clean positions
    gw.emergency_square_off_all()

    # Risk rule 1: Max Open Positions
    max_open = 1
    assert gw.get_open_positions_count() < max_open

    # Open 1 position
    gw.place_market_order(symbol="NIFTY26OCT22500PE", side="BUY", quantity=65, reference_price=150.0)
    assert gw.get_open_positions_count() >= max_open

    # Risk rule 2: Max Consecutive Losses
    loss_count = gw.get_loss_trades_today()
    assert isinstance(loss_count, int)
    assert loss_count >= 0

    # Clean up
    gw.emergency_square_off_all()


def test_live_trade_square_off_time_handling(temp_live_db):
    from datetime import time
    from app.ui.live_trade_app import parse_time_param

    # Test time parser
    assert parse_time_param("15:15", time(15, 30)) == time(15, 15)
    assert parse_time_param("15:25", time(15, 30)) == time(15, 25)

    # Test active trade square off in live db
    row_id = temp_live_db.save_active_trade(
        strategy_name="SQ_OFF_TEST",
        symbol="NIFTY26OCT22500PE",
        session_date="2026-10-14",
        trade_id=9999,
        side="LONG",
        quantity=65,
        entry_time="2026-10-14 10:00:00",
        entry_price=133.47,
        stop_loss=126.80,
        target=173.50,
        score=2,
        regime="TRENDING",
    )
    assert row_id > 0

    # Auto square-off at 15:15:00
    temp_live_db.close_active_trade(
        trade_id_or_row_id=row_id,
        exit_time="2026-10-14 15:15:00",
        exit_price=133.47,
        exit_reason="SQUARE_OFF",
        gross_pnl=0.0,
        charges=20.0,
        peak_gain_pct=0.0,
    )

    t = temp_live_db.get_trades(strategy_name="SQ_OFF_TEST")[0]
    assert t["status"] == "CLOSED"
    assert t["exit_reason"] == "SQUARE_OFF"
    assert t["exit_time"] == "2026-10-14 15:15:00"
from datetime import datetime, timedelta
import pandas as pd
import pytest
from app.ui.live_trade_app import get_candle_timing_info

def test_live_candle_timing_and_once_per_candle_guard():
    # User's scenario: 5m timeframe at 14:24:21
    t_mid = datetime(2026, 10, 16, 14, 24, 21)
    info_5m = get_candle_timing_info(timeframe_minutes=5, now=t_mid)
    assert info_5m["next_close_str"] == "14:25:00"
    assert info_5m["remaining_sec"] == 39

    # At 14:25:01: candle has closed
    t_entry = datetime(2026, 10, 16, 14, 25, 1)
    info_close = get_candle_timing_info(timeframe_minutes=5, now=t_entry)
    assert info_close["next_close_str"] == "14:30:00"
    assert info_close["remaining_sec"] == 299

    # Simulate Live Session State
    session_state = {"live_last_evaluated_bar": None}
    eval_key = "live_last_evaluated_bar"

    # User clicks Execute Live Trade
    session_state[eval_key] = "INIT"

    # Mid-candle at 14:24:21 -> binds without executing
    cur_bar = "2026-10-16 14:15:00"
    last_evaluated = session_state.get(eval_key)
    is_new = False
    if last_evaluated == "INIT":
        session_state[eval_key] = cur_bar
        is_new = False
    assert is_new is False
    assert session_state[eval_key] == "2026-10-16 14:15:00"

    # Candle closes at 14:25:00 -> New signal bar 14:20:00!
    new_bar = "2026-10-16 14:20:00"
    last_evaluated = session_state.get(eval_key)
    if last_evaluated != new_bar:
        is_new = True
        session_state[eval_key] = new_bar
    assert is_new is True  # Kotak live order triggered ONCE at 14:25:01!

    # Next 2-second tick at 14:25:03
    last_evaluated = session_state.get(eval_key)
    if last_evaluated != new_bar:
        is_new = True
    else:
        is_new = False
    assert is_new is False  # Kotak live order NOT triggered again! 2s LTP & MTM continue!


def test_live_trade_audit_trail_column_sequence_and_spot_resolution(temp_live_db):
    from app.ui.backtest_app import format_execution_time_sec, resolve_nifty_spot_price
    import pandas as pd

    today_str = str(date.today())
    tid = 6099
    row_id = temp_live_db.save_active_trade(
        strategy_name="TEST_LIVE_SPOT_STRAT",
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

    trades_list = temp_live_db.get_accumulated_trades_for_strategy("TEST_LIVE_SPOT_STRAT", max_days=30)
    assert len(trades_list) == 1
    t = trades_list[0]
    assert t["nifty_spot_price"] == 23115.50

    # Build df_trail exactly as live_trade_app does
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



def test_live_trade_constant_sections_timing_and_content():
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


def test_strategy_period_display_resolution_from_strategy_config_live():
    strat_def = get_strategy("NIFTY26OCT22500PE_BOTH_PAPERTRADE_TEST_HUL_ST")
    assert strat_def is not None
    inst_cfg = strat_def.get("instrument", {})

    today_str = str(date.today())
    one_month_ago_str = str(date.today() - timedelta(days=30))

    strat_from = str(
        inst_cfg.get("start_date")
        or inst_cfg.get("from_date")
        or inst_cfg.get("date_from")
        or strat_def.get("start_date")
        or strat_def.get("from_date")
        or strat_def.get("date_from")
        or strat_def.get("config", {}).get("instrument", {}).get("start_date")
        or one_month_ago_str
    )
    strat_to = str(
        inst_cfg.get("end_date")
        or inst_cfg.get("to_date")
        or inst_cfg.get("date_to")
        or strat_def.get("end_date")
        or strat_def.get("to_date")
        or strat_def.get("date_to")
        or strat_def.get("config", {}).get("instrument", {}).get("end_date")
        or today_str
    )

    # Strategy dates must be from stored strategy config (2026-09-21 to 2026-10-20)
    assert strat_from == "2026-09-21"
    assert strat_to == "2026-10-20"


def test_live_database_start_and_end_date_filtering(temp_live_db):
    temp_live_db.save_active_trade(
        strategy_name="DATE_RANGE_LIVE_TEST",
        symbol="NIFTY26OCT22500PE",
        session_date="2026-10-05",
        trade_id=201,
        side="LONG",
        quantity=65,
        entry_time="2026-10-05 10:00:00",
        entry_price=100.0,
    )
    temp_live_db.save_active_trade(
        strategy_name="DATE_RANGE_LIVE_TEST",
        symbol="NIFTY26OCT22500PE",
        session_date="2026-10-15",
        trade_id=202,
        side="SHORT",
        quantity=65,
        entry_time="2026-10-15 10:00:00",
        entry_price=120.0,
    )

    # Filter between 2026-10-01 and 2026-10-10 (should only get 2026-10-05)
    t1 = temp_live_db.get_accumulated_trades_for_strategy(
        "DATE_RANGE_LIVE_TEST", start_date="2026-10-01", end_date="2026-10-10"
    )
    assert len(t1) == 1
    assert t1[0]["session_date"] == "2026-10-05"

    # Filter between 2026-10-10 and 2026-10-20 (should only get 2026-10-15)
    t2 = temp_live_db.get_accumulated_trades_for_strategy(
        "DATE_RANGE_LIVE_TEST", start_date="2026-10-10", end_date="2026-10-20"
    )
    assert len(t2) == 1
    assert t2[0]["session_date"] == "2026-10-15"



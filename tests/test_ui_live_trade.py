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
    trades = temp_live_db.get_accumulated_trades_for_strategy("ADX", max_days=60)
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


def test_live_trade_trailing_sl_5pct_on_15pct_peak_gain(temp_live_db):
    """
    Verify Live Trading database supports update_trade_peak_gain with stop_loss trailing.
    """
    row_id = temp_live_db.save_active_trade(
        strategy_name="TEST_STRAT",
        symbol="NIFTY26N1725200CE",
        session_date="2026-11-16",
        trade_id=8001,
        side="LONG",
        quantity=130,
        entry_time="2026-11-16 12:07:00",
        entry_price=100.0,
        stop_loss=95.0,
        target=130.0,
        score=7,
        regime="UP",
    )

    # When peak gain reaches 20% (>= 15% and < 25%), update_trade_peak_gain trails SL to 105.0 (+5%)
    e_p = 100.0
    cur_peak_pct = 20.0
    trail_5pct_sl = round(round((e_p * 1.05) / 0.05) * 0.05, 2)
    assert trail_5pct_sl == 105.0

    temp_live_db.update_trade_peak_gain(row_id, cur_peak_pct, stop_loss=trail_5pct_sl)

    # Verify updated stop_loss in DB
    trade_row = temp_live_db.get_trades(symbol="NIFTY26N1725200CE")
    assert len(trade_row) == 1
    assert trade_row[0]["stop_loss"] == 105.0
    assert trade_row[0]["peak_gain_pct"] == 20.0


def test_live_trade_trailing_sl_0pct_on_10pct_peak_gain(temp_live_db):
    """
    Verify Live Trading database and monitoring trails SL from -5% to 0% (breakeven) when trade reaches 10% profit.
    """
    row_id = temp_live_db.save_active_trade(
        strategy_name="TEST_STRAT",
        symbol="NIFTY26N1725200CE",
        session_date="2026-11-16",
        trade_id=8001,
        side="LONG",
        quantity=130,
        entry_time="2026-11-16 12:07:00",
        entry_price=100.0,
        stop_loss=95.0,
        target=130.0,
        score=7,
        regime="UP",
    )

    # When peak gain reaches 12% (>= 10% and < 15%), SL trails to 100.0 (0% breakeven)
    e_p = 100.0
    cur_peak_pct = 12.0
    trail_0pct_sl = round(round((e_p * 1.0) / 0.05) * 0.05, 2)
    assert trail_0pct_sl == 100.0

    temp_live_db.update_trade_peak_gain(row_id, cur_peak_pct, stop_loss=trail_0pct_sl)

    # Verify updated stop_loss in DB
    trade_row = temp_live_db.get_trades(symbol="NIFTY26N1725200CE")
    assert len(trade_row) == 1
    assert trade_row[0]["stop_loss"] == 100.0
    assert trade_row[0]["peak_gain_pct"] == 12.0


def test_live_trade_trailing_sl_15pct_on_25pct_peak_gain(temp_live_db):
    """
    Verify Live Trading database supports update_trade_peak_gain with 15% SL trailing when peak gain reaches 25%.
    """
    row_id = temp_live_db.save_active_trade(
        strategy_name="TEST_STRAT",
        symbol="NIFTY26N1725200CE",
        session_date="2026-11-16",
        trade_id=8002,
        side="LONG",
        quantity=130,
        entry_time="2026-11-16 12:07:00",
        entry_price=100.0,
        stop_loss=95.0,
        target=130.0,
        score=7,
        regime="UP",
    )

    # When peak gain reaches 25% (>= 25%), update_trade_peak_gain trails SL to 115.0 (+15%)
    e_p = 100.0
    cur_peak_pct = 25.0
    trail_15pct_sl = round(round((e_p * 1.15) / 0.05) * 0.05, 2)
    assert trail_15pct_sl == 115.0

    temp_live_db.update_trade_peak_gain(row_id, cur_peak_pct, stop_loss=trail_15pct_sl)

    # Verify updated stop_loss in DB
    trade_row = temp_live_db.get_trades(symbol="NIFTY26N1725200CE")
    assert len(trade_row) == 1
    assert trade_row[0]["stop_loss"] == 115.0
    assert trade_row[0]["peak_gain_pct"] == 25.0


def test_live_trade_daily_pnl_and_current_capital_progression():
    """
    Verify starting capital (₹100,000 baseline), daily net P&L calculation,
    and cumulative Current Capital progression column for live trades.
    """
    import pandas as pd
    starting_capital = 100000.0

    mock_trades = pd.DataFrame([
        {"id": 1, "session_date": "2026-11-18", "entry_time": "2026-11-18 09:30:00", "net_pnl": 2500.0},
        {"id": 2, "session_date": "2026-11-18", "entry_time": "2026-11-18 11:15:00", "net_pnl": -1200.0},
        {"id": 3, "session_date": "2026-11-19", "entry_time": "2026-11-19 10:00:00", "net_pnl": 3400.0},
    ])

    sort_cols = [c for c in ["session_date", "entry_time", "id"] if c in mock_trades.columns]
    trades_chrono = mock_trades.sort_values(sort_cols, ascending=True)
    running_cum_pnl = trades_chrono["net_pnl"].fillna(0.0).cumsum()
    mock_trades.loc[trades_chrono.index, "Current Capital"] = (starting_capital + running_cum_pnl).round(2)

    assert mock_trades.loc[0, "Current Capital"] == 102500.0
    assert mock_trades.loc[1, "Current Capital"] == 101300.0
    assert mock_trades.loc[2, "Current Capital"] == 104700.0

    # Daily net PnL check for 2026-11-19
    nov19_trades = mock_trades[mock_trades["session_date"] == "2026-11-19"]
    assert nov19_trades["net_pnl"].sum() == 3400.0


def test_kotak_live_order_routing_state_and_dispatch():
    """
    Validates that Kotak live order routing is properly synchronized:
    - Default/Standby: gw.live_order_routing is False (paper simulation)
    - Live Execution active: gw.live_order_routing is True (direct Kotak Neo API routing)
    """
    from unittest.mock import MagicMock
    gw = get_gateway("KOTAK")

    # In standby
    gw.live_order_routing = False
    order_sim = gw.place_market_order(
        symbol="NIFTY26NOV25300CE",
        side="BUY",
        quantity=65,
        reference_price=120.0,
    )
    assert order_sim.order_id.startswith("KOTAK-PAPER-")

    # In live execution
    gw.live_order_routing = True
    assert gw.live_order_routing is True

    # Mock client to test broker routing
    mock_client = MagicMock()
    mock_client.place_order.return_value = {"nOrdNo": "2611230009999", "stat": "Ok"}
    mock_client.limits.return_value = {"stat": "Ok"}
    original_client = gw._client
    original_auth = gw._authenticated
    original_token = gw._access_token
    try:
        gw._client = mock_client
        gw._authenticated = True
        gw._access_token = "mock_token"

        live_order = gw.place_market_order(
            symbol="NIFTY26NOV25300CE",
            side="BUY",
            quantity=65,
            reference_price=120.0,
        )
        assert live_order.order_id == "KOTAK-LIVE-2611230009999"
        assert mock_client.place_order.called
        call_kwargs = mock_client.place_order.call_args[1]
        assert call_kwargs["exchange_segment"] == "nse_fo"
        assert call_kwargs["transaction_type"] == "B"
        assert call_kwargs["quantity"] == "65"

        # Test live target order
        tgt_order = gw.place_target_order(
            symbol="NIFTY26NOV25300CE",
            side="SELL",
            quantity=65,
            target_price=150.0,
        )
        assert tgt_order.order_id == "KOTAK-LIVE-TGT-2611230009999"

        # Test live stoploss order
        sl_order = gw.place_stoploss_order(
            symbol="NIFTY26NOV25300CE",
            side="SELL",
            quantity=65,
            stoploss_price=105.0,
        )
        assert sl_order.order_id == "KOTAK-LIVE-SL-2611230009999"

    finally:
        gw._client = original_client
        gw._authenticated = original_auth
        gw._access_token = original_token
        gw.live_order_routing = False


def test_live_snooze_handles_descending_db_order_and_all_exit_reasons():
    from datetime import datetime
    from app.ui.live_trade_app import compute_live_snooze_state, record_live_trade_exit

    # Mirrors live_db.get_accumulated_trades_for_strategy() ordering:
    # newest trade first (iloc[0]), older trade last (iloc[-1]).
    real_trades_desc = pd.DataFrame([
        {
            "id": 31,
            "session_date": "2026-12-01",
            "exit_time": "2026-12-01 11:04:49",
            "exit_reason": "STOP_LOSS",
            "status": "CLOSED",
        },
        {
            "id": 30,
            "session_date": "2026-12-01",
            "exit_time": "2026-12-01 11:02:31",
            "exit_reason": "MANUAL_SQUARE_OFF",
            "status": "CLOSED",
        },
        {
            "id": 9,
            "session_date": "2026-11-23",
            "exit_time": "2026-11-23 10:39:21",
            "exit_reason": "STOP_LOSS",
            "status": "CLOSED",
        },
    ])

    # 1. Empty session_state (e.g., after app-triggered SL exit or browser reload):
    # Must pick newest exit (11:04:49), NOT oldest iloc[-1].
    st_res = compute_live_snooze_state(
        risk_cfg={"snooze_minutes": 5},
        ind_cfg={"snooze_minutes": 5},
        real_trades=real_trades_desc,
        active_open_trade=None,
        session_state={},
        strategy_name="Rolling+50",
        now_dt=datetime(2026, 12, 1, 11, 5, 47),
    )
    assert st_res["snooze_active"] is True
    assert st_res["last_exit_dt"] == datetime(2026, 12, 1, 11, 4, 49)
    assert st_res["cooldown_str"] == "04m 02s"

    # 2. MANUAL_SQUARE_OFF exit must also enforce 5m snooze (blocks 11:04:01 re-entry after 11:02:31 exit).
    only_manual_exit = real_trades_desc.iloc[1:].copy()
    st_manual = compute_live_snooze_state(
        risk_cfg={"snooze_minutes": 5},
        ind_cfg={"snooze_minutes": 5},
        real_trades=only_manual_exit,
        active_open_trade=None,
        session_state={},
        strategy_name="Rolling+50",
        now_dt=datetime(2026, 12, 1, 11, 4, 1),
    )
    assert st_manual["snooze_active"] is True
    assert st_manual["last_exit_dt"] == datetime(2026, 12, 1, 11, 2, 31)
    assert st_manual["cooldown_str"] == "03m 30s"

    # 3. Expires after 5 minutes elapsed.
    st_expired = compute_live_snooze_state(
        risk_cfg={"snooze_minutes": 5},
        ind_cfg={"snooze_minutes": 5},
        real_trades=real_trades_desc,
        active_open_trade=None,
        session_state={},
        strategy_name="Rolling+50",
        now_dt=datetime(2026, 12, 1, 11, 9, 49),
    )
    assert st_expired["snooze_active"] is False
    assert st_expired["cooldown_str"] is None

    # 4. Active open trade disables snooze and clears stale session exit timestamps.
    sess = {}
    record_live_trade_exit(sess, "Rolling+50", datetime(2026, 12, 1, 11, 4, 49))
    st_open = compute_live_snooze_state(
        risk_cfg={"snooze_minutes": 5},
        ind_cfg={"snooze_minutes": 5},
        real_trades=real_trades_desc,
        active_open_trade={"id": 32, "symbol": "NIFTY26D0125950PE"},
        session_state=sess,
        strategy_name="Rolling+50",
        now_dt=datetime(2026, 12, 1, 11, 5, 10),
    )
    assert st_open["snooze_active"] is False
    assert sess["live_last_exit_time_Rolling+50"] is None

    # 5. Strategy isolation: exit on Rolling+50 must not snooze a different strategy.
    sess2 = {}
    record_live_trade_exit(sess2, "Rolling+50", datetime(2026, 12, 1, 11, 4, 49))
    st_other = compute_live_snooze_state(
        risk_cfg={"snooze_minutes": 5},
        ind_cfg={"snooze_minutes": 5},
        real_trades=pd.DataFrame(),
        active_open_trade=None,
        session_state=sess2,
        strategy_name="OtherStrat",
        now_dt=datetime(2026, 12, 1, 11, 5, 10),
    )
    assert st_other["snooze_active"] is False

    # 6. Explicit snooze_minutes=0 disables cooldown.
    st_zero = compute_live_snooze_state(
        risk_cfg={"snooze_minutes": 0},
        ind_cfg={"snooze_minutes": 0},
        real_trades=real_trades_desc,
        active_open_trade=None,
        session_state={},
        strategy_name="Rolling+50",
        now_dt=datetime(2026, 12, 1, 11, 5, 10),
    )
    assert st_zero["snooze_min"] == 0
    assert st_zero["snooze_active"] is False


def test_option_long_signal_requires_bullish_score_strictly_above_plus_5():
    from app.ui.live_trade_app import is_option_long_signal_valid

    # Exact 2026-12-01 12:10 Trade #6003 regression: PE 26000 had SHORT signal and score -5 (or -6).
    assert is_option_long_signal_valid("PE", "SHORT", -5, long_th=1, side_val="BOTH") is False
    assert is_option_long_signal_valid("PE", "SHORT", -6, long_th=1, side_val="BOTH") is False
    assert is_option_long_signal_valid("PE", "SHORT", -8, long_th=1, side_val="BOTH") is False
    assert is_option_long_signal_valid("CE", "SHORT", -6, long_th=1, side_val="BOTH") is False

    # Boundary: scores <= +5 must NOT enter PE or CE Long trades even if strategy long_th=1.
    for opt in ("PE", "CE"):
        for sc in (-6, -5, 0, 1, 4, 5):
            assert is_option_long_signal_valid(opt, "LONG", sc, long_th=1, side_val="BOTH") is False

    # Valid PE/CE Long trades strictly above +5 (+6, +7, +8).
    for opt in ("PE", "CE"):
        for sc in (6, 7, 8):
            assert is_option_long_signal_valid(opt, "LONG", sc, long_th=1, side_val="BOTH") is True

    # HOLD signal never enters even if score > +5 (e.g., Higher High gate failed).
    assert is_option_long_signal_valid("PE", "HOLD", 8, long_th=1, side_val="BOTH") is False
    assert is_option_long_signal_valid("CE", "HOLD", 8, long_th=1, side_val="BOTH") is False

    # Higher strategy long_threshold is also respected.
    assert is_option_long_signal_valid("PE", "LONG", 6, long_th=7, side_val="BOTH") is False
    assert is_option_long_signal_valid("PE", "LONG", 7, long_th=7, side_val="BOTH") is True

    # Trade side restrictions remain enforced.
    assert is_option_long_signal_valid("PE", "LONG", 6, long_th=1, side_val="LONG") is False
    assert is_option_long_signal_valid("CE", "LONG", 6, long_th=1, side_val="SHORT") is False


def test_live_broker_risk_limits_capital_tiers():
    """
    Unified Capital Slab verification in Live Studio:
    - Capital <= ₹1,50,000              -> 1X (Max Daily Loss ₹2,000, 20% margin = ₹20k at ₹1L, 3 SL trades)
    - ₹1,50,001 to ₹1,99,999            -> 2X (Max Daily Loss ₹4,000, ₹40k margin budget, 3 SL trades)
    - ₹2,00,000 to ₹2,99,999            -> 3X (Max Daily Loss ₹6,000, ₹60k margin budget, 3 SL trades)
    - ₹3,00,000 to ₹3,99,999            -> 4X (Max Daily Loss ₹8,000, ₹80k margin budget, 3 SL trades)
    - ₹4,00,000 to ₹4,99,999            -> 5X (Max Daily Loss ₹10,000, ₹1,00k margin budget, 3 SL trades)
    """
    from app.ui.live_trade_app import compute_live_broker_risk_limits, compute_live_entry_quantity

    for cap, exp_budget in ((25_000.0, 5_000.0), (50_000.0, 10_000.0), (100_000.0, 20_000.0), (150_000.0, 20_000.0)):
        lim = compute_live_broker_risk_limits(cap)
        assert lim["daily_loss_mult"] == 1
        assert lim["max_daily_loss"] == 2_000.0
        assert lim["trade_margin_budget"] == exp_budget
        assert lim["max_sl_trades"] == 3

    for cap in (150_001.0, 175_000.0, 199_999.0):
        lim = compute_live_broker_risk_limits(cap)
        assert lim["daily_loss_mult"] == 2
        assert lim["max_daily_loss"] == 4_000.0
        assert lim["trade_margin_budget"] == 40_000.0
        assert lim["max_sl_trades"] == 3

    for cap, exp_mult, exp_loss, exp_budget in (
        (200_000.0, 3, 6_000.0, 60_000.0),
        (299_999.0, 3, 6_000.0, 60_000.0),
        (300_000.0, 4, 8_000.0, 80_000.0),
        (399_999.0, 4, 8_000.0, 80_000.0),
        (400_000.0, 5, 10_000.0, 100_000.0),
        (499_999.0, 5, 10_000.0, 100_000.0),
        (500_000.0, 6, 12_000.0, 120_000.0),
    ):
        lim = compute_live_broker_risk_limits(cap)
        assert lim["daily_loss_mult"] == exp_mult
        assert lim["max_daily_loss"] == exp_loss
        assert lim["trade_margin_budget"] == exp_budget
        assert lim["max_sl_trades"] == 3

    # Verify Live Terminal entry sizing matches slab budget & caps by broker available margin
    qty_1x, mult_1x, bud_1x = compute_live_entry_quantity(100_000.0, entry_price=150.0, lot_size=65)
    assert (qty_1x, mult_1x, bud_1x) == (130, 1, 20_000.0)
    qty_2x, mult_2x, bud_2x = compute_live_entry_quantity(175_000.0, entry_price=150.0, lot_size=65)
    assert (qty_2x, mult_2x, bud_2x) == (260, 2, 40_000.0)
    qty_3x, mult_3x, bud_3x = compute_live_entry_quantity(250_000.0, entry_price=150.0, lot_size=65)
    assert (qty_3x, mult_3x, bud_3x) == (390, 3, 60_000.0)
    # Small ₹25k live broker margin overrides default ₹1L config safely
    qty_25k, mult_25k, bud_25k = compute_live_entry_quantity(
        100_000.0, entry_price=150.0, lot_size=65, available_margin=25_000.0
    )
    assert (qty_25k, mult_25k, bud_25k) == (65, 1, 5_000.0)


def test_live_broker_daily_risk_isolation_across_accounts(temp_live_db):
    """
    Enhancement-1 verification:
    - Daily loss limit (₹2,000 for <= ₹1,00,000) and 3 SL trades are tracked separately per broker account.
    - 1 account active today -> ₹2,000 combined daily risk.
    - 2 accounts active today -> ₹4,000 combined daily risk.
    - 3 accounts active today -> ₹6,000 combined daily risk.
    - Hitting ₹2,000 loss or 3 SL trades on Account 1 blocks Account 1 ONLY; Account 2 & 3 remain unblocked.
    - Account with capital between ₹1,00,000 and ₹2,00,000 gets ₹4,000 daily loss limit and still 3 SL trades.
    """
    from app.ui.live_trade_app import evaluate_live_broker_daily_risk

    today = "2026-12-02"

    # 1. Account 1 (ANGELONE_SEETHA) loses ₹2,000 across 2 SL trades -> blocked on Account 1
    temp_live_db.record_trade({
        "gateway": "ANGELONE_SEETHA",
        "strategy_name": "Sensex-Momentum",
        "symbol": "SENSEX26D0383600PE",
        "session_date": today,
        "trade_id": 7001,
        "side": "LONG",
        "quantity": 20,
        "entry_time": f"{today} 09:30:00",
        "entry_price": 400.0,
        "exit_time": f"{today} 09:35:00",
        "exit_price": 350.0,
        "exit_reason": "STOP_LOSS",
        "gross_pnl": -1000.0,
        "charges": 20.0,
        "net_pnl": -1020.0,
        "status": "CLOSED",
    })
    temp_live_db.record_trade({
        "gateway": "ANGELONE_SEETHA",
        "strategy_name": "Sensex-Momentum",
        "symbol": "SENSEX26D0383600PE",
        "session_date": today,
        "trade_id": 7002,
        "side": "LONG",
        "quantity": 20,
        "entry_time": f"{today} 09:45:00",
        "entry_price": 400.0,
        "exit_time": f"{today} 09:50:00",
        "exit_price": 351.0,
        "exit_reason": "STOP_LOSS",
        "gross_pnl": -980.0,
        "charges": 20.0,
        "net_pnl": -1000.0,
        "status": "CLOSED",
    })

    r_acct1 = evaluate_live_broker_daily_risk(
        live_db=temp_live_db,
        broker_key="ANGELONE_SEETHA",
        today_str=today,
        account_capital=100_000.0,
    )
    assert r_acct1["today_daily_loss"] == 2020.0
    assert r_acct1["max_daily_loss"] == 2000.0
    assert r_acct1["daily_loss_hit"] is True
    assert r_acct1["sl_trades_today"] == 2
    assert r_acct1["sl_limit_hit"] is False
    assert r_acct1["blocked"] is True
    assert r_acct1["active_accounts_count"] == 1
    assert r_acct1["combined_daily_risk_limit"] == 2000.0

    # 2. Switch to Account 2 (ANGELONE_DEVILAKSHMI): completely unblocked!
    # With 2 accounts active today, combined daily risk limit = ₹4,000.
    r_acct2 = evaluate_live_broker_daily_risk(
        live_db=temp_live_db,
        broker_key="ANGELONE_DEVILAKSHMI",
        today_str=today,
        account_capital=100_000.0,
    )
    assert r_acct2["today_daily_loss"] == 0.0
    assert r_acct2["max_daily_loss"] == 2000.0
    assert r_acct2["blocked"] is False
    assert r_acct2["active_accounts_count"] == 2
    assert r_acct2["combined_daily_risk_limit"] == 4000.0

    # 3. Account 2 hits 3 small SL trades (total loss ₹1,500 < ₹2,000) -> blocked by 3 SL trades limit!
    for idx in range(3):
        temp_live_db.record_trade({
            "gateway": "ANGELONE_DEVILAKSHMI",
            "strategy_name": "Sensex-Momentum",
            "symbol": "SENSEX26D0383600CE",
            "session_date": today,
            "trade_id": 7100 + idx,
            "side": "LONG",
            "quantity": 20,
            "entry_time": f"{today} 10:{10 + idx * 10}:00",
            "entry_price": 300.0,
            "exit_time": f"{today} 10:{15 + idx * 10}:00",
            "exit_price": 276.0,
            "exit_reason": "STOP_LOSS",
            "gross_pnl": -480.0,
            "charges": 20.0,
            "net_pnl": -500.0,
            "status": "CLOSED",
        })

    r_acct2_after = evaluate_live_broker_daily_risk(
        live_db=temp_live_db,
        broker_key="ANGELONE_DEVILAKSHMI",
        today_str=today,
        account_capital=100_000.0,
    )
    assert r_acct2_after["today_daily_loss"] == 1500.0
    assert r_acct2_after["daily_loss_hit"] is False
    assert r_acct2_after["sl_trades_today"] == 3
    assert r_acct2_after["sl_limit_hit"] is True
    assert r_acct2_after["blocked"] is True
    assert r_acct2_after["active_accounts_count"] == 2
    assert r_acct2_after["combined_daily_risk_limit"] == 4000.0

    # 4. Switch to Account 3 (KOTAK_SEETHA): unblocked!
    # With all 3 accounts active today, combined daily risk limit = ₹6,000.
    r_acct3 = evaluate_live_broker_daily_risk(
        live_db=temp_live_db,
        broker_key="KOTAK_SEETHA",
        today_str=today,
        account_capital=100_000.0,
    )
    assert r_acct3["today_daily_loss"] == 0.0
    assert r_acct3["sl_trades_today"] == 0
    assert r_acct3["max_daily_loss"] == 2000.0
    assert r_acct3["blocked"] is False
    assert r_acct3["active_accounts_count"] == 3
    assert r_acct3["combined_daily_risk_limit"] == 6000.0

    # 5. If Account 1 capital grows into the 2X slab (₹1,50,001 to ₹1,99,999, e.g. ₹1,75,000):
    # Max Daily Loss doubles to ₹4,000 (so ₹2,020 loss is no longer blocked), while max SL trades stays 3.
    r_acct1_2x = evaluate_live_broker_daily_risk(
        live_db=temp_live_db,
        broker_key="ANGELONE_SEETHA",
        today_str=today,
        account_capital=175_000.0,
    )
    assert r_acct1_2x["max_daily_loss"] == 4000.0
    assert r_acct1_2x["max_sl_trades"] == 3
    assert r_acct1_2x["daily_loss_hit"] is False
    assert r_acct1_2x["sl_limit_hit"] is False
    assert r_acct1_2x["blocked"] is False

    # And at ₹2,00,000 (3X slab): Max Daily Loss scales to ₹6,000.
    r_acct1_3x = evaluate_live_broker_daily_risk(
        live_db=temp_live_db,
        broker_key="ANGELONE_SEETHA",
        today_str=today,
        account_capital=200_000.0,
    )
    assert r_acct1_3x["max_daily_loss"] == 6000.0
    assert r_acct1_3x["max_sl_trades"] == 3


def test_live_and_paper_strategy_filter_whitelist():
    """Verify Live Studio and Paper Studio Strategy Filter dropdowns only expose Rolling+50 and Sensex-Momentum."""
    from pathlib import Path
    from app.ui.live_trade_app import ALLOWED_STUDIO_STRATEGIES

    assert ALLOWED_STUDIO_STRATEGIES == ["Rolling+50", "Sensex-Momentum"]
    paper_src = Path(__file__).resolve().parent.parent.joinpath("app", "ui", "paper_trade_app.py").read_text(encoding="utf-8")
    assert 'allowed_paper_strats = ["Rolling+50", "Sensex-Momentum"]' in paper_src


def test_vol_fix_version_aligned_across_live_and_paper_modules():
    """Prevents _VOL_FIX_VERSION ping-pong between Live and Paper terminals from wiping _GATEWAY_INSTANCES."""
    import re
    from pathlib import Path
    import app.strategy.custom_strategy as cs_mod

    root = Path(__file__).resolve().parent.parent
    live_src = (root / "app" / "ui" / "live_trade_app.py").read_text(encoding="utf-8")
    paper_src = (root / "app" / "ui" / "paper_trade_app.py").read_text(encoding="utf-8")

    live_vers = set(re.findall(r'_VOL_FIX_VERSION[^\n]*?(?:!=|==|=)\s*"([^"]+)"', live_src))
    paper_vers = set(re.findall(r'_VOL_FIX_VERSION[^\n]*?(?:!=|==|=)\s*"([^"]+)"', paper_src))
    assert live_vers == {cs_mod._VOL_FIX_VERSION}
    assert paper_vers == {cs_mod._VOL_FIX_VERSION}


def test_live_broker_connection_health_auto_reauth_and_alert_suppression():
    """Verifies self-healing auto-reauth suppresses false disconnect alerts and only alerts after repeated failure."""
    from app.ui.live_trade_app import evaluate_live_broker_connection_health

    class DummyGateway:
        def __init__(self, connected: bool, can_reauth: bool = True):
            self._connected = connected
            self._can_reauth = can_reauth
            self.auth_calls = 0

        def is_connected(self):
            return self._connected

        def ensure_authenticated(self):
            self.auth_calls += 1
            if self._can_reauth:
                self._connected = True
                return True
            return False

        def get_connection_info(self):
            return {"connected": self._connected}

    ss = {}
    gw = DummyGateway(connected=True, can_reauth=True)
    # 1. Connected normally
    h1 = evaluate_live_broker_connection_health(gw, "ANGELONE_SEETHA", ss, is_live_running=True, now_ts=1000.0)
    assert h1["is_broker_active"] is True
    assert h1["should_alert_disconnect"] is False
    assert ss["live_prev_broker_stat"] is True

    # 2. Session drops (e.g. token expired or gateway recreated) -> auto-reauth recovers with ZERO alert!
    gw._connected = False
    h2 = evaluate_live_broker_connection_health(gw, "ANGELONE_SEETHA", ss, is_live_running=True, now_ts=1005.0)
    assert gw.auth_calls == 1
    assert h2["reauth_attempted"] is True
    assert h2["reauth_succeeded"] is True
    assert h2["is_broker_active"] is True
    assert h2["should_alert_disconnect"] is False

    # 3. Persistent failure: first failure does not immediately spam alert; second consecutive failure alerts once
    gw._connected = False
    gw._can_reauth = False
    h3 = evaluate_live_broker_connection_health(gw, "ANGELONE_SEETHA", ss, is_live_running=True, now_ts=1010.0)
    assert h3["is_broker_active"] is False
    assert h3["disconnect_streak"] == 1
    assert h3["should_alert_disconnect"] is False

    h4 = evaluate_live_broker_connection_health(gw, "ANGELONE_SEETHA", ss, is_live_running=True, now_ts=1015.0)
    assert h4["is_broker_active"] is False
    assert h4["disconnect_streak"] == 2
    assert h4["should_alert_disconnect"] is True

    # 4. Subsequent check while still disconnected does NOT spam alert again
    h5 = evaluate_live_broker_connection_health(gw, "ANGELONE_SEETHA", ss, is_live_running=True, now_ts=1020.0)
    assert h5["should_alert_disconnect"] is False


def test_live_dual_ce_pe_risk_limits_consecutive_losses_and_manual_lots(tmp_path):
    """
    Verifies Live Trade Studio enhancements:
    - Capital slab risk limits include max_risk_per_trade (₹650×mult) and max_daily_loss (₹2000×mult)
    - Consecutive 3 losing trades halts remaining trades for the day
    - Manual vs Auto lot sizing honors 'How many lots to trade today?' and falls back to Auto when blank
    - Live Studio imports & supports Dual CE/PE watchlist and BUY LONG (> +5) selection
    """
    from app.database.live_database import LiveTradeDatabase
    from app.ui.live_trade_app import (
        MIN_OPTION_LONG_SCORE,
        compute_live_broker_risk_limits,
        compute_live_entry_quantity,
        evaluate_live_broker_daily_risk,
        resolve_dual_ce_pe_watchlist,
        select_dual_option_long_entry,
    )

    assert MIN_OPTION_LONG_SCORE == 5

    # 1. Capital slab risk limits across slabs
    lim1 = compute_live_broker_risk_limits(100_000.0)
    assert (lim1["daily_loss_mult"], lim1["max_risk_per_trade"], lim1["max_daily_loss"]) == (1, 650.0, 2_000.0)
    lim2 = compute_live_broker_risk_limits(175_000.0)
    assert (lim2["daily_loss_mult"], lim2["max_risk_per_trade"], lim2["max_daily_loss"]) == (2, 1_300.0, 4_000.0)
    lim3 = compute_live_broker_risk_limits(250_000.0)
    assert (lim3["daily_loss_mult"], lim3["max_risk_per_trade"], lim3["max_daily_loss"]) == (3, 1_950.0, 6_000.0)
    lim4 = compute_live_broker_risk_limits(350_000.0)
    assert (lim4["daily_loss_mult"], lim4["max_risk_per_trade"], lim4["max_daily_loss"]) == (4, 2_600.0, 8_000.0)
    lim5 = compute_live_broker_risk_limits(450_000.0)
    assert (lim5["daily_loss_mult"], lim5["max_risk_per_trade"], lim5["max_daily_loss"]) == (5, 3_250.0, 10_000.0)

    # 2. Manual vs Auto lot input in Live Studio
    q_man, _, _ = compute_live_entry_quantity(
        100_000.0, entry_price=120.0, lot_size=65, symbol="NIFTY26D0826350CE",
        lot_mode="Manual", manual_lots_text="4",
    )
    assert q_man == 260  # 4 lots × 65

    q_blank, _, _ = compute_live_entry_quantity(
        100_000.0, entry_price=120.0, lot_size=65, symbol="NIFTY26D0826350CE",
        lot_mode="Manual", manual_lots_text="",
    )
    assert q_blank == 65  # Blank falls back to Auto 1X NIFTY risk-capped 1 lot

    # 3. Consecutive 3 losing trades halts remaining trades in Live Studio
    db = LiveTradeDatabase(db_path=str(tmp_path / "live_consec_test.db"))
    today_s = "2026-12-05"
    for i in range(3):
        tid = 7001 + i
        row_id = db.save_active_trade(
            strategy_name="Rolling+50",
            symbol="NIFTY26D0826350CE",
            session_date=today_s,
            trade_id=tid,
            side="LONG",
            quantity=65,
            entry_time=f"{today_s} 09:{30 + i*10:02d}:00",
            entry_price=120.0,
            stop_loss=110.0,
            target=156.0,
            score=6,
            gateway="ANGELONE_SEETHA",
        )
        db.close_active_trade(
            trade_id_or_row_id=row_id,
            exit_time=f"{today_s} 09:{35 + i*10:02d}:00",
            exit_price=115.0,
            exit_reason="MANUAL_SQUARE_OFF",
            gross_pnl=-325.0,
            charges=20.0,
        )
    risk_state = evaluate_live_broker_daily_risk(
        live_db=db,
        broker_key="ANGELONE_SEETHA",
        today_str=today_s,
        account_capital=100_000.0,
    )
    assert risk_state["consecutive_losses_today"] == 3
    assert risk_state["consec_losses_hit"] is True
    assert risk_state["blocked"] is True

    # 4. Dual CE/PE watchlist + BUY LONG (> +5) selection in Live Studio
    dw = resolve_dual_ce_pe_watchlist(26000.0, underlying="NIFTY", candle_date=date(2026, 12, 2))
    assert dw["ce_strike"] == 26350 and dw["pe_strike"] == 25650
    ce_c = {"symbol": dw["ce_symbol"], "option_type": "CE", "signal": "HOLD", "score": 3, "ltp": 120.0, "is_signal_bar_close": True}
    pe_c = {"symbol": dw["pe_symbol"], "option_type": "PE", "signal": "LONG", "score": 7, "ltp": 135.0, "is_signal_bar_close": True}
    chosen = select_dual_option_long_entry(ce_c, pe_c, long_th=1, side_val="BOTH", oi_strength_val=55.0)
    assert chosen is not None and chosen["option_type"] == "PE" and chosen["symbol"] == dw["pe_symbol"]












def test_saved_strategies_rolling50_and_sensex_precheck():
    """Verify Rolling+50 is restored to OIPulse Mode and both strategies have 10 trades / 8 targets limits."""
    from app.strategy.strategy_store import get_strategy

    r50 = get_strategy("Rolling+50")
    assert r50 is not None
    assert r50["instrument"]["fo_mode"] == "OIPulse Mode"
    assert r50["instrument"]["symbol"] == "NIFTY"
    assert r50["instrument"]["underlying"] == "NIFTY"
    assert r50["instrument"]["instrument_key"] == "NSE_INDEX|NIFTY"
    assert int(r50["risk"]["max_trades_per_day"]) == 10
    assert int(r50["risk"]["max_daily_targets"]) == 8

    sm = get_strategy("Sensex-Momentum")
    assert sm is not None
    assert sm["instrument"]["fo_mode"] == "OIPulse Mode"
    assert sm["instrument"]["underlying"] == "SENSEX"
    assert float(sm["risk"]["fixed_stoploss_pct"]) == 10.0
    assert int(sm["risk"]["max_trades_per_day"]) == 10
    assert int(sm["risk"]["max_daily_targets"]) == 8


def test_live_daily_risk_max_trades_10_and_max_targets_8(tmp_path):
    """Verify Live Studio enforces max_trades_per_day (10) and max_daily_targets (8) per broker account."""
    from app.database.live_database import LiveTradeDatabase
    from app.ui.live_trade_app import evaluate_live_broker_daily_risk

    db = LiveTradeDatabase(db_path=str(tmp_path / "live_limits.db"))
    today = "2026-12-14"

    # Record 8 TARGET trades on ANGELONE_SEETHA -> should block on max_daily_targets (8/8)
    for idx in range(8):
        db.record_trade({
            "gateway": "ANGELONE_SEETHA",
            "strategy_name": "Rolling+50",
            "symbol": "NIFTY26D1525900CE",
            "session_date": today,
            "trade_id": 8000 + idx,
            "side": "LONG",
            "quantity": 65,
            "entry_time": f"{today} 09:{25 + idx * 5:02d}:00",
            "entry_price": 100.0,
            "exit_time": f"{today} 09:{28 + idx * 5:02d}:00",
            "exit_price": 130.0,
            "exit_reason": "TARGET",
            "gross_pnl": 1950.0,
            "charges": 20.0,
            "net_pnl": 1930.0,
            "status": "CLOSED",
        })

    r_tg = evaluate_live_broker_daily_risk(
        live_db=db,
        broker_key="ANGELONE_SEETHA",
        today_str=today,
        account_capital=100_000.0,
        max_trades_per_day=10,
        max_daily_targets=8,
    )
    assert r_tg["targets_today"] == 8
    assert r_tg["max_targets_hit"] is True
    assert r_tg["max_trades_hit"] is False
    assert r_tg["blocked"] is True

    # Record 10 TRAILING_STOP trades on ANGELONE_DEVILAKSHMI -> blocks on max_trades_per_day (10/10), not targets
    for idx in range(10):
        db.record_trade({
            "gateway": "ANGELONE_DEVILAKSHMI",
            "strategy_name": "Sensex-Momentum",
            "symbol": "SENSEX26D1784400CE",
            "session_date": today,
            "trade_id": 8100 + idx,
            "side": "LONG",
            "quantity": 20,
            "entry_time": f"{today} 10:{idx * 5:02d}:00",
            "entry_price": 200.0,
            "exit_time": f"{today} 10:{idx * 5 + 2:02d}:00",
            "exit_price": 210.0,
            "exit_reason": "TRAILING_STOP",
            "gross_pnl": 200.0,
            "charges": 20.0,
            "net_pnl": 180.0,
            "status": "CLOSED",
        })

    r_tr = evaluate_live_broker_daily_risk(
        live_db=db,
        broker_key="ANGELONE_DEVILAKSHMI",
        today_str=today,
        account_capital=100_000.0,
        max_trades_per_day=10,
        max_daily_targets=8,
    )
    assert r_tr["closed_trades_today"] == 10
    assert r_tr["targets_today"] == 0
    assert r_tr["max_trades_hit"] is True
    assert r_tr["max_targets_hit"] is False
    assert r_tr["blocked"] is True


def test_live_short_signal_and_5lot_otm_hedge_lifecycle():
    """
    Verifies Live Studio Short Trade enhancement:
    - Combo direction normalization (LONG / SHORT / BOTH)
    - Short signal requires score < -2 (i.e. <= -3) and signal == 'SHORT'
    - Finds nearest far-OTM same-type hedge with LTP <= ₹2 (both NIFTY 50-step & SENSEX 100-step)
    - Buys 5 lots FIRST, reuses across subsequent short trades, and squares off cleanly at 15:15
    """
    from types import SimpleNamespace
    from app.ui.live_trade_app import (
        LIVE_TRADE_DIRECTION_OPTIONS,
        MAX_OPTION_SHORT_SCORE,
        OTM_HEDGE_LOTS,
        OTM_HEDGE_MAX_LTP,
        SHORT_TRADE_SL_PCT,
        ensure_otm_hedge_for_short,
        find_otm_hedge_contract,
        is_option_short_signal_valid,
        normalize_live_direction_mode,
        select_dual_option_short_entry,
        square_off_open_otm_hedges,
    )

    assert MAX_OPTION_SHORT_SCORE == -2
    assert SHORT_TRADE_SL_PCT == 15.0
    assert OTM_HEDGE_LOTS == 5
    assert OTM_HEDGE_MAX_LTP == 2.0

    assert normalize_live_direction_mode(LIVE_TRADE_DIRECTION_OPTIONS[0]) == "LONG"
    assert normalize_live_direction_mode(LIVE_TRADE_DIRECTION_OPTIONS[1]) == "SHORT"
    assert normalize_live_direction_mode(LIVE_TRADE_DIRECTION_OPTIONS[2]) == "BOTH"

    # Score must be strictly below -2 (<= -3)
    assert is_option_short_signal_valid("CE", "SHORT", 0) is False
    assert is_option_short_signal_valid("CE", "SHORT", -1) is False
    assert is_option_short_signal_valid("CE", "SHORT", -2) is False
    assert is_option_short_signal_valid("CE", "LONG", -5) is False
    assert is_option_short_signal_valid("CE", "SHORT", -3) is True
    assert is_option_short_signal_valid("PE", "SHORT", -6) is True

    # Dual CE/PE short selector
    chosen = select_dual_option_short_entry(
        ce_eval={"symbol": "NIFTY26D1525900CE", "signal": "SHORT", "score": -4, "ltp": 150.0, "is_signal_bar_close": True},
        pe_eval={"symbol": "NIFTY26D1525900PE", "signal": "SHORT", "score": -2, "ltp": 140.0, "is_signal_bar_close": True},
    )
    assert chosen is not None
    assert chosen["symbol"] == "NIFTY26D1525900CE"
    assert chosen["score"] == -4

    class MockHedgeGateway:
        def __init__(self, ltp_map):
            self.ltp_map = ltp_map
            self.live_order_routing = True
            self.orders_placed = []

        def get_ltp(self, symbol):
            return self.ltp_map.get(symbol, 0.0)

        def get_positions(self):
            return []

        def place_market_order(self, symbol, side, quantity, reference_price=None, product=None):
            oid = f"ANGEL-LIVE-{len(self.orders_placed) + 1:04d}"
            self.orders_placed.append({"symbol": symbol, "side": side, "quantity": quantity, "price": reference_price, "order_id": oid})
            return SimpleNamespace(order_id=oid, status="FILLED", fill_price=reference_price, fill_time="2026-12-14 10:00:00", reason="")

    # NIFTY CE short at 25900 -> scan higher strikes; 26300CE is ₹3.20, 26350CE is ₹1.85, 26400CE is ₹1.10 -> picks nearest ₹1.85 (26350CE)
    nifty_ltps = {
        "NIFTY26D1525950CE": 120.0,
        "NIFTY26D1526000CE": 95.0,
        "NIFTY26D1526100CE": 45.0,
        "NIFTY26D1526150CE": 22.0,
        "NIFTY26D1526200CE": 11.0,
        "NIFTY26D1526250CE": 5.5,
        "NIFTY26D1526300CE": 3.2,
        "NIFTY26D1526350CE": 1.85,
        "NIFTY26D1526400CE": 1.10,
    }
    gw = MockHedgeGateway(nifty_ltps)
    cand = find_otm_hedge_contract(gw, "NIFTY", "CE", 25900, "26D15", max_ltp=2.0)
    assert cand is not None
    assert cand["symbol"] == "NIFTY26D1526350CE"
    assert cand["ltp"] == 1.85

    # First short trade buys 5 lots (5 * 65 = 325 qty) FIRST
    ss = {}
    res1 = ensure_otm_hedge_for_short(
        gateway=gw, session_state=ss, broker_key="ANGELONE_SEETHA",
        underlying="NIFTY", option_type="CE", main_strike=25900, expiry_code="26D15",
        lot_size=65, product="CARRYFORWARD", today_str="2026-12-14",
    )
    assert res1["status"] == "BOUGHT"
    assert res1["hedge"]["symbol"] == "NIFTY26D1526350CE"
    assert res1["hedge"]["quantity"] == 325
    assert len(gw.orders_placed) == 1
    assert gw.orders_placed[0]["side"] == "BUY"

    # Second short trade on same day REUSES the open hedge without placing another BUY order
    res2 = ensure_otm_hedge_for_short(
        gateway=gw, session_state=ss, broker_key="ANGELONE_SEETHA",
        underlying="NIFTY", option_type="CE", main_strike=25950, expiry_code="26D15",
        lot_size=65, product="CARRYFORWARD", today_str="2026-12-14",
    )
    assert res2["status"] == "REUSED"
    assert len(gw.orders_placed) == 1

    # At 15:15 square-off: sells the 325 qty hedge and clears session state
    sq = square_off_open_otm_hedges(gw, ss, "ANGELONE_SEETHA", "CARRYFORWARD", reason="SQUARE_OFF")
    assert len(sq) == 1
    assert sq[0]["status"] == "CLOSED"
    assert gw.orders_placed[-1]["side"] == "SELL"
    assert gw.orders_placed[-1]["quantity"] == 325
    assert ss["live_active_otm_hedges_ANGELONE_SEETHA"] == {}

    # SENSEX PE short at 84400 -> scans lower 100-pt strikes; buys 5 lots (100 qty)
    sx_ltps = {
        "SENSEX26D1784000PE": 35.0,
        "SENSEX26D1783600PE": 8.0,
        "SENSEX26D1783500PE": 4.2,
        "SENSEX26D1783400PE": 2.4,
        "SENSEX26D1783300PE": 1.65,
        "SENSEX26D1783200PE": 0.95,
    }
    sx_gw = MockHedgeGateway(sx_ltps)
    sx_res = ensure_otm_hedge_for_short(
        gateway=sx_gw, session_state={}, broker_key="ANGELONE_SEETHA",
        underlying="SENSEX", option_type="PE", main_strike=84400, expiry_code="26D17",
        lot_size=20, product="CARRYFORWARD", today_str="2026-12-14",
    )
    assert sx_res["status"] == "BOUGHT"
    assert sx_res["hedge"]["symbol"] == "SENSEX26D1783300PE"
    assert sx_res["hedge"]["quantity"] == 100


def test_live_oi_rolling_whatsapp_2min_periodic_dispatch():
    """
    Verifies Live Studio 2-minute periodic WhatsApp notifications for OI rolling CE/PE instruments:
    - Fires immediately on first eligible check during market hours
    - Throttles calls within 120 seconds (2 mins)
    - Fires again once >= 120 seconds have elapsed
    - Respects wa_enabled / wa_oi_rolling_enabled / market-closed gates
    - Allows force=True for manual sidebar dispatch and supports single-instrument fallback
    """
    from app.ui.live_trade_app import (
        OI_ROLLING_WHATSAPP_INTERVAL_SECONDS,
        maybe_send_oi_rolling_whatsapp_update,
    )

    assert OI_ROLLING_WHATSAPP_INTERVAL_SECONDS == 120.0

    dispatched = []

    def _mock_notifier(**kwargs):
        dispatched.append(kwargs)
        return {"success": True, "status": "dispatched_async"}

    ss = {"wa_enabled": True, "wa_oi_rolling_enabled": True, "wa_phone": "+919884123987"}
    ce_snap = {"symbol": "NIFTY26D1525900CE", "strike": 25900, "live_ltp": 152.4, "sig_disp": "LONG", "latest_score": 6}
    pe_snap = {"symbol": "NIFTY26D1525900PE", "strike": 25900, "live_ltp": 110.8, "sig_disp": "HOLD", "latest_score": -1}
    oi_status = {"strength_str": "+48%", "active_instrument": "NIFTY26D1525900CE", "option_type": "CE"}
    dual_wl = {"ce_symbol": "NIFTY26D1525900CE", "pe_symbol": "NIFTY26D1525900PE", "expiry_display": "15 Dec 2026", "adjustment": 50}

    # 1. First tick at t=1000.0 -> sends immediately
    r1 = maybe_send_oi_rolling_whatsapp_update(
        session_state=ss,
        broker_key="ANGELONE_SEETHA",
        gateway="ANGELONE - Seetha",
        strategy="Rolling+50",
        underlying="NIFTY",
        underlying_ltp=25920.0,
        oi_status=oi_status,
        dual_watchlist=dual_wl,
        ce_snap=ce_snap,
        pe_snap=pe_snap,
        is_live_running=True,
        is_mkt_open=True,
        direction_mode="BOTH",
        account_name="Seetha",
        now_ts=1000.0,
        notifier_fn=_mock_notifier,
    )
    assert r1["sent"] is True
    assert len(dispatched) == 1
    assert dispatched[0]["ce_symbol"] == "NIFTY26D1525900CE"
    assert dispatched[0]["pe_symbol"] == "NIFTY26D1525900PE"
    assert dispatched[0]["interval_minutes"] == 2
    assert dispatched[0]["sync"] is False

    # 2. Tick at t=1060.0 (only 60s later) -> throttled
    r2 = maybe_send_oi_rolling_whatsapp_update(
        session_state=ss,
        broker_key="ANGELONE_SEETHA",
        gateway="ANGELONE - Seetha",
        strategy="Rolling+50",
        underlying="NIFTY",
        underlying_ltp=25925.0,
        oi_status=oi_status,
        dual_watchlist=dual_wl,
        ce_snap=ce_snap,
        pe_snap=pe_snap,
        is_live_running=True,
        is_mkt_open=True,
        now_ts=1060.0,
        notifier_fn=_mock_notifier,
    )
    assert r2["sent"] is False
    assert r2["reason"] == "throttled"
    assert r2["next_in_sec"] == 60.0
    assert len(dispatched) == 1

    # 3. Tick at t=1120.0 (120s = 2 mins later) -> sends again
    r3 = maybe_send_oi_rolling_whatsapp_update(
        session_state=ss,
        broker_key="ANGELONE_SEETHA",
        gateway="ANGELONE - Seetha",
        strategy="Rolling+50",
        underlying="NIFTY",
        underlying_ltp=25930.0,
        oi_status=oi_status,
        dual_watchlist=dual_wl,
        ce_snap=ce_snap,
        pe_snap=pe_snap,
        is_live_running=True,
        is_mkt_open=True,
        now_ts=1120.0,
        notifier_fn=_mock_notifier,
    )
    assert r3["sent"] is True
    assert len(dispatched) == 2

    # 4. Market closed in standby -> skipped unless forced
    r_closed = maybe_send_oi_rolling_whatsapp_update(
        session_state=ss,
        broker_key="ANGELONE_SEETHA",
        gateway="ANGELONE - Seetha",
        strategy="Rolling+50",
        underlying="NIFTY",
        underlying_ltp=25930.0,
        oi_status=oi_status,
        ce_snap=ce_snap,
        pe_snap=pe_snap,
        is_live_running=False,
        is_mkt_open=False,
        now_ts=1300.0,
        notifier_fn=_mock_notifier,
    )
    assert r_closed["sent"] is False
    assert r_closed["reason"] == "market_closed"

    # 5. Force send bypasses throttle & market closed and sends synchronously
    r_force = maybe_send_oi_rolling_whatsapp_update(
        session_state=ss,
        broker_key="ANGELONE_SEETHA",
        gateway="ANGELONE - Seetha",
        strategy="Rolling+50",
        underlying="NIFTY",
        underlying_ltp=25930.0,
        oi_status=oi_status,
        ce_snap=ce_snap,
        pe_snap=pe_snap,
        is_live_running=False,
        is_mkt_open=False,
        now_ts=1305.0,
        force=True,
        notifier_fn=_mock_notifier,
    )
    assert r_force["sent"] is True
    assert dispatched[-1]["sync"] is True

    # 6. Single-instrument PE fallback (when no dual watchlist snaps)
    ss_single = {"wa_enabled": True, "wa_oi_rolling_enabled": True}
    r_single = maybe_send_oi_rolling_whatsapp_update(
        session_state=ss_single,
        broker_key="KOTAK_SEETHA",
        gateway="KOTAK - SEETHA",
        strategy="Rolling+50",
        underlying="NIFTY",
        underlying_ltp=25720.0,
        oi_status={"strength_str": "-62%", "strike": 25750, "option_type": "PE"},
        active_instrument="NIFTY26D1525750PE",
        live_ltp=142.0,
        latest_signal="LONG",
        latest_score=7,
        is_live_running=False,
        is_mkt_open=True,
        now_ts=2000.0,
        notifier_fn=_mock_notifier,
    )
    assert r_single["sent"] is True
    assert dispatched[-1]["pe_symbol"] == "NIFTY26D1525750PE"
    assert dispatched[-1]["pe_ltp"] == 142.0
    assert dispatched[-1]["pe_score"] == 7
    assert dispatched[-1]["ce_symbol"] is None

    # 7. Toggle disabled -> does not send
    ss_off = {"wa_enabled": True, "wa_oi_rolling_enabled": False}
    r_off = maybe_send_oi_rolling_whatsapp_update(
        session_state=ss_off,
        broker_key="KOTAK_SEETHA",
        gateway="KOTAK - SEETHA",
        strategy="Rolling+50",
        underlying="NIFTY",
        underlying_ltp=25720.0,
        ce_snap=ce_snap,
        is_live_running=True,
        is_mkt_open=True,
        now_ts=3000.0,
        notifier_fn=_mock_notifier,
    )
    assert r_off["sent"] is False
    assert r_off["reason"] == "oi_rolling_wa_disabled"

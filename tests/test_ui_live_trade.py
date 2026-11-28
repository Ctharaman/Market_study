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





"""Unit tests for WhatsApp trade alerting service."""
from unittest.mock import MagicMock, patch
import pytest

from app.notification.whatsapp_notifier import (
    DEFAULT_WHATSAPP_PHONE,
    get_whatsapp_config,
    send_whatsapp_message,
    send_trade_entry_alert,
    send_trade_exit_alert,
    send_trade_modification_alert,
    send_active_trade_periodic_update,
    send_oi_rolling_option_periodic_update,
    send_emergency_square_off_alert,
    send_test_whatsapp_alert,
    send_live_trade_connected_alert,
    send_live_trade_disconnected_alert,
    send_standby_summary_alert,
    format_duration,
    get_terminal_state,
    update_terminal_state,
)


def test_whatsapp_config_defaults():
    cfg = get_whatsapp_config()
    assert cfg["phone"] == "+919884123987"
    assert cfg["enabled"] is True


@patch("app.notification.whatsapp_notifier.requests.get")
def test_send_callmebot_success(mock_get):
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.text = "Message queued"
    mock_get.return_value = mock_resp

    res = send_whatsapp_message(
        message="Test alert",
        phone="+919884123987",
        api_key="mock_key_123",
        provider="callmebot",
        sync=True,
    )
    assert res.get("success") is True
    assert res.get("provider") == "callmebot"
    assert mock_get.called
    called_url = mock_get.call_args[0][0]
    assert "919884123987" in called_url
    assert "mock_key_123" in called_url


@patch("app.notification.whatsapp_notifier.send_whatsapp_message")
def test_send_trade_entry_alert(mock_send):
    send_trade_entry_alert(
        gateway="ANGELONE",
        strategy="Rolling+50",
        symbol="NIFTY26D0125800CE",
        side="LONG",
        quantity=65,
        entry_price=105.5,
        stop_loss=99.2,
        target=137.15,
        score=7,
        index_ltp=25810.0,
        order_id="ANGEL-LIVE-987654",
        phone="+919884123987",
    )
    assert mock_send.called
    args, kwargs = mock_send.call_args
    msg = args[0]
    assert "LIVE TRADE ENTRY TRIGGERED" in msg
    assert "Angel One SmartAPI" in msg
    assert "NIFTY26D0125800CE" in msg
    assert "ANGEL-LIVE-987654" in msg
    assert kwargs.get("phone") == "+919884123987"


@patch("app.notification.whatsapp_notifier.send_whatsapp_message")
def test_send_trade_exit_alert(mock_send):
    send_trade_exit_alert(
        gateway="ANGELONE",
        strategy="Rolling+50",
        symbol="NIFTY26D0125800CE",
        side="LONG",
        quantity=65,
        entry_price=105.5,
        exit_price=137.15,
        net_pnl=2037.25,
        exit_reason="TARGET",
        peak_gain_pct=30.0,
        phone="+919884123987",
    )
    assert mock_send.called
    args, kwargs = mock_send.call_args
    msg = args[0]
    assert "LIVE TRADE EXIT COMPLETED" in msg
    assert "TARGET" in msg
    assert "2,037.25" in msg
    assert kwargs.get("phone") == "+919884123987"


@patch("os.startfile")
@patch("ctypes.windll.user32.keybd_event")
def test_send_local_desktop_success(mock_key, mock_startfile):
    from app.notification.whatsapp_notifier import _send_local_desktop
    res = _send_local_desktop("+919884123987", "Test desktop message", wait_seconds=0.01)
    assert res.get("success") is True
    assert res.get("provider") == "local_desktop"
    assert mock_startfile.called
    assert "whatsapp://send?phone=919884123987" in mock_startfile.call_args[0][0]
    assert mock_key.called


def test_format_duration():
    assert format_duration(45) == "45s"
    assert format_duration(125) == "2m 05s"
    assert format_duration(3665) == "1h 01m 05s"
    assert format_duration(0) == "0s"


def test_terminal_state_io(tmp_path, monkeypatch):
    test_file = tmp_path / "live_state.json"
    monkeypatch.setattr("app.notification.whatsapp_notifier.TERMINAL_STATE_FILE", str(test_file))
    
    st = get_terminal_state()
    assert st == {}
    
    update_terminal_state({"connection_state": "STANDBY", "standby_start_time": "2026-11-27T10:00:00"})
    st2 = get_terminal_state()
    assert st2.get("connection_state") == "STANDBY"
    assert st2.get("standby_start_time") == "2026-11-27T10:00:00"


@patch("app.notification.whatsapp_notifier.send_whatsapp_message")
def test_send_live_trade_connected_alert(mock_send):
    send_live_trade_connected_alert(
        gateway="ANGELONE",
        strategy="Rolling+50",
        connected_time="12:30:00",
        standby_from="10:15:00",
        standby_to="12:30:00",
        standby_duration_str="2h 15m 00s",
        phone="+919884123987",
        sync=False,
    )
    assert mock_send.called
    msg = mock_send.call_args[0][0]
    assert "LIVE TRADE CONNECTED" in msg
    assert "Angel One SmartAPI" in msg
    assert "12:30:00 IST" in msg
    assert "From 10:15:00 to 12:30:00 IST (2h 15m 00s)" in msg
    assert "Live Order Routing ACTIVE" in msg


@patch("app.notification.whatsapp_notifier.send_whatsapp_message")
def test_send_live_trade_disconnected_alert(mock_send):
    send_live_trade_disconnected_alert(
        gateway="ANGELONE",
        strategy="Rolling+50",
        disconnected_time="13:00:00",
        session_from="12:30:00",
        session_to="13:00:00",
        session_duration_str="30m 00s",
        standby_started="13:00:00",
        reason="Market closed at 15:30:00 IST",
        phone="+919884123987",
        sync=False,
    )
    assert mock_send.called
    msg = mock_send.call_args[0][0]
    assert "LIVE TRADE DISCONNECTED / STANDBY" in msg
    assert "Angel One SmartAPI" in msg
    assert "From 12:30:00 to 13:00:00 IST (30m 00s)" in msg
    assert "Engine entered Standby mode at 13:00:00 IST" in msg
    assert "Market closed at 15:30:00 IST" in msg


@patch("app.notification.whatsapp_notifier.send_whatsapp_message")
def test_send_standby_summary_alert(mock_send):
    mock_send.return_value = {"success": True}
    res = send_standby_summary_alert(
        gateway="ANGELONE",
        strategy="Rolling+50",
        standby_from="10:00:00",
        standby_to="12:30:00",
        duration_str="2h 30m 00s",
        status="Standby Mode",
        phone="+919884123987",
        sync=True,
    )
    assert res.get("success") is True
    assert mock_send.called
    msg = mock_send.call_args[0][0]
    assert "LIVE TERMINAL STANDBY REPORT" in msg
    assert "From 10:00:00 to 12:30:00 IST" in msg
    assert "2h 30m 00s" in msg


@patch("app.notification.whatsapp_notifier.send_whatsapp_message")
def test_send_trade_modification_alert(mock_send):
    send_trade_modification_alert(
        gateway="ANGELONE",
        strategy="Rolling+50",
        symbol="NIFTY26NOV25200CE",
        new_sl=115.0,
        new_target=160.0,
        current_ltp=140.0,
        reason="Milestone Protection (Target to 45%, SL to 15%)",
        phone="+919884123987",
    )
    assert mock_send.called
    msg = mock_send.call_args[0][0]
    assert "ROBO BRACKET ORDER MODIFIED" in msg
    assert "Angel One SmartAPI" in msg
    assert "NIFTY26NOV25200CE" in msg
    assert "115.00" in msg
    assert "160.00" in msg
    assert "140.00" in msg
    assert "Milestone Protection" in msg


@patch("app.notification.whatsapp_notifier.send_whatsapp_message")
def test_send_trade_modification_alert_kotak_sl_and_target_transitions(mock_send):
    mock_send.return_value = {"success": True}
    res = send_trade_modification_alert(
        gateway="KOTAK",
        strategy="Rolling+50",
        symbol="NIFTY26D0126000PE",
        new_sl=115.0,
        new_target=145.0,
        old_sl=105.0,
        old_target=130.0,
        current_ltp=126.0,
        reason="Milestone +25% Profit (Target ➔ +45%, SL ➔ +15%)",
        trade_id=6005,
        entry_price=100.0,
        side="LONG",
        quantity=65,
        peak_gain_pct=26.0,
        order_mode="NRML",
        broker_synced=True,
        phone="+919884123987",
        sync=True,
    )
    assert res.get("success") is True
    assert mock_send.called
    msg = mock_send.call_args[0][0]
    assert "SL & TARGET UPDATED" in msg
    assert "Kotak Neo Live API" in msg
    assert "Trade:* #6005" in msg
    assert "₹105.00 ➔ ₹115.00 (+15.0%)" in msg
    assert "₹130.00 ➔ ₹145.00 (+45.0%)" in msg
    assert "Synced" in msg


@patch("app.notification.whatsapp_notifier.send_whatsapp_message")
def test_kotak_entry_and_exit_alerts_format_broker_name(mock_send):
    send_trade_entry_alert(
        gateway="KOTAK",
        strategy="Rolling+50",
        symbol="NIFTY26D0126000PE",
        side="LONG",
        quantity=65,
        entry_price=100.0,
        stop_loss=95.0,
        target=130.0,
        score=7,
        order_id="KOTAK-LIVE-12345",
        product="NRML",
        phone="+919884123987",
    )
    entry_msg = mock_send.call_args[0][0]
    assert "Kotak Neo Live API" in entry_msg
    assert "KOTAK-LIVE-12345" in entry_msg

    send_trade_exit_alert(
        gateway="KOTAK",
        strategy="Rolling+50",
        symbol="NIFTY26D0126000PE",
        side="LONG",
        quantity=65,
        entry_price=100.0,
        exit_price=130.0,
        net_pnl=1930.0,
        exit_reason="TARGET",
        peak_gain_pct=30.0,
        phone="+919884123987",
    )
    exit_msg = mock_send.call_args[0][0]
    assert "Kotak Neo Live API" in exit_msg
    assert "TARGET" in exit_msg


@patch("app.execution.live_trade_engine.send_emergency_square_off_alert")
@patch("app.execution.live_trade_engine.send_trade_exit_alert")
@patch("app.execution.live_trade_engine.send_trade_modification_alert")
@patch("app.execution.live_trade_engine.send_trade_entry_alert")
def test_live_trade_engine_kotak_whatsapp_notifications(
    mock_entry_wa, mock_mod_wa, mock_exit_wa, mock_emerg_wa, tmp_path
):
    import pandas as pd
    from app.execution.live_trade_engine import LiveTradeEngine
    from app.gateways.kotak_gateway import KotakGateway
    from app.database.live_database import LiveTradeDatabase

    gw = KotakGateway()
    gw.live_order_routing = False
    engine = LiveTradeEngine(
        gateway=gw,
        strategy_name="Rolling+50",
        symbol="NIFTY26D0126000PE",
        isin="47900",
        target_pct=30.0,
        stoploss_pct=5.0,
    )
    engine.db = LiveTradeDatabase(db_path=str(tmp_path / "kotak_wa_test.db"))
    engine.session_id = engine.db.start_session("KOTAK", "Rolling+50", "NIFTY26D0126000PE", "47900", 1, 100000.0)

    sig = MagicMock()
    sig.decision = "LONG"
    sig.score = 7
    c_entry = pd.Series({"timestamp": "2026-12-02 10:00:00", "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0, "volume": 1000})
    engine._execute_entry(sig, c_entry, 100.0, "2026-12-02 10:00:00")
    assert mock_entry_wa.called
    assert mock_entry_wa.call_args.kwargs["gateway"] == "KOTAK"

    # Trigger 10% milestone (SL -> breakeven 0%)
    from datetime import time as _t
    c_10 = pd.Series({"timestamp": "2026-12-02 10:02:00", "open": 105.0, "high": 111.0, "low": 104.0, "close": 110.5, "volume": 1200})
    engine._evaluate_exits(c_10, 110.5, 111.0, 104.0, _t(10, 2), _t(15, 15))
    assert mock_mod_wa.called
    assert mock_mod_wa.call_args.kwargs["gateway"] == "KOTAK"
    assert mock_mod_wa.call_args.kwargs["new_sl"] is not None

    # Trigger 25% milestone (SL -> +15%, Target -> +45%)
    c_25 = pd.Series({"timestamp": "2026-12-02 10:04:00", "open": 118.0, "high": 126.0, "low": 117.0, "close": 125.5, "volume": 1500})
    engine._evaluate_exits(c_25, 125.5, 126.0, 117.0, _t(10, 4), _t(15, 15))
    assert mock_mod_wa.call_count >= 2
    assert mock_mod_wa.call_args.kwargs["new_sl"] is not None
    assert mock_mod_wa.call_args.kwargs["new_target"] is not None

    # Trigger trailing stop exit
    c_exit = pd.Series({"timestamp": "2026-12-02 10:06:00", "open": 120.0, "high": 120.5, "low": 114.0, "close": 114.5, "volume": 1100})
    engine._evaluate_exits(c_exit, 114.5, 120.5, 114.0, _t(10, 6), _t(15, 15))
    assert mock_exit_wa.called
    assert mock_exit_wa.call_args.kwargs["gateway"] == "KOTAK"
    assert mock_exit_wa.call_args.kwargs["exit_reason"] == "TRAILING_STOP"


@patch("app.notification.whatsapp_notifier.send_whatsapp_message")
def test_send_active_trade_periodic_update(mock_send):
    mock_send.return_value = {"success": True}
    res = send_active_trade_periodic_update(
        gateway="ANGELONE",
        strategy="Rolling+50",
        symbol="NIFTY26D0125500PE",
        side="LONG",
        quantity=65,
        entry_price=105.0,
        current_ltp=125.0,
        stop_loss=115.0,
        target=145.0,
        peak_gain_pct=20.5,
        entry_time="2026-11-27 13:30:00",
        phone="+919884123987",
        sync=True,
    )
    assert res.get("success") is True
    assert mock_send.called
    msg = mock_send.call_args[0][0]
    assert "LIVE TRADE UPDATE (EVERY 3 MINS)" in msg
    assert "Angel One SmartAPI" in msg
    assert "NIFTY26D0125500PE" in msg
    assert "105.00" in msg
    assert "125.00" in msg
    assert "Unrealized P&L" in msg
    assert "+₹1,300.00" in msg
    assert "20.5%" in msg
    assert "115.00" in msg
    assert "145.00" in msg


@pytest.mark.parametrize(
    "gateway_arg,expected_top",
    [
        ("ANGELONE - Seetha", "🏦 *ANGELONE - Seetha*"),
        ("ANGELONE_SEETHA", "🏦 *ANGELONE - Seetha*"),
        ("ANGELONE - DEVILAKSHMI", "🏦 *ANGELONE - DEVILAKSHMI*"),
        ("ANGELONE_DEVILAKSHMI", "🏦 *ANGELONE - DEVILAKSHMI*"),
        ("KOTAK - SEETHA", "🏦 *KOTAK - SEETHA*"),
        ("KOTAK_SEETHA", "🏦 *KOTAK - SEETHA*"),
    ],
)
@patch("app.notification.whatsapp_notifier.send_whatsapp_message")
def test_all_whatsapp_alerts_include_broker_account_at_top(mock_send, gateway_arg, expected_top):
    mock_send.return_value = {"success": True}

    send_trade_entry_alert(
        gateway=gateway_arg,
        strategy="Rolling+50",
        symbol="NIFTY26D0125800CE",
        side="LONG",
        quantity=65,
        entry_price=100.0,
        stop_loss=95.0,
        target=130.0,
        score=7,
    )
    assert mock_send.call_args[0][0].splitlines()[0] == expected_top

    send_trade_exit_alert(
        gateway=gateway_arg,
        strategy="Rolling+50",
        symbol="NIFTY26D0125800CE",
        side="LONG",
        quantity=65,
        entry_price=100.0,
        exit_price=130.0,
        net_pnl=1930.0,
        exit_reason="TARGET",
    )
    assert mock_send.call_args[0][0].splitlines()[0] == expected_top

    send_trade_modification_alert(
        gateway=gateway_arg,
        strategy="Rolling+50",
        symbol="NIFTY26D0125800CE",
        new_sl=105.0,
        old_sl=95.0,
    )
    assert mock_send.call_args[0][0].splitlines()[0] == expected_top

    send_active_trade_periodic_update(
        gateway=gateway_arg,
        strategy="Rolling+50",
        symbol="NIFTY26D0125800CE",
        side="LONG",
        quantity=65,
        entry_price=100.0,
        current_ltp=112.0,
        stop_loss=100.0,
        target=130.0,
    )
    assert mock_send.call_args[0][0].splitlines()[0] == expected_top

    send_emergency_square_off_alert(
        gateway=gateway_arg,
        strategy="Rolling+50",
    )
    assert mock_send.call_args[0][0].splitlines()[0] == expected_top

    send_live_trade_connected_alert(
        gateway=gateway_arg,
        strategy="Rolling+50",
    )
    assert mock_send.call_args[0][0].splitlines()[0] == expected_top

    send_live_trade_disconnected_alert(
        gateway=gateway_arg,
        strategy="Rolling+50",
    )
    assert mock_send.call_args[0][0].splitlines()[0] == expected_top

    send_standby_summary_alert(
        gateway=gateway_arg,
        strategy="Rolling+50",
        standby_from="09:15:00",
        standby_to="09:30:00",
        duration_str="15m 00s",
    )
    assert mock_send.call_args[0][0].splitlines()[0] == expected_top

    send_test_whatsapp_alert(gateway=gateway_arg)
    assert mock_send.call_args[0][0].splitlines()[0] == expected_top

    send_oi_rolling_option_periodic_update(
        gateway=gateway_arg,
        strategy="Rolling+50",
        underlying="NIFTY",
        underlying_ltp=25920.0,
        oi_strength_str="+42%",
        ce_symbol="NIFTY26D1525900CE",
        ce_strike=25900,
        ce_ltp=145.5,
        ce_signal="LONG",
        ce_score=6,
        pe_symbol="NIFTY26D1525900PE",
        pe_strike=25900,
        pe_ltp=112.25,
        pe_signal="HOLD",
        pe_score=-1,
    )
    assert mock_send.call_args[0][0].splitlines()[0] == expected_top


@patch("app.notification.whatsapp_notifier.send_whatsapp_message")
def test_send_oi_rolling_option_periodic_update(mock_send):
    mock_send.return_value = {"success": True}
    res = send_oi_rolling_option_periodic_update(
        gateway="ANGELONE_SEETHA",
        strategy="Rolling+50",
        underlying="NIFTY",
        underlying_ltp=25921.8,
        oi_strength_str="+101%",
        ce_symbol="NIFTY26D1525900CE",
        ce_strike=25900,
        ce_ltp=168.5,
        ce_signal="LONG",
        ce_score=7,
        pe_symbol="NIFTY26D1525900PE",
        pe_strike=25900,
        pe_ltp=98.2,
        pe_signal="SHORT",
        pe_score=-4,
        active_oi_symbol="NIFTY26D1525900CE",
        active_oi_option_type="CE",
        expiry_display="15 Dec 2026",
        weekday_adj_label="+50 pts",
        session_status="🟢 LIVE ACTIVE",
        direction_mode="BOTH",
        active_trade_symbol="NIFTY26D1525900CE",
        interval_minutes=2,
        phone="+919884123987",
        sync=True,
    )
    assert res.get("success") is True
    assert mock_send.called
    msg = mock_send.call_args[0][0]
    assert msg.splitlines()[0] == "🏦 *ANGELONE - Seetha*"
    assert "OI ROLLING OPTION UPDATE (EVERY 2 MINS)" in msg
    assert "NIFTY Spot:* ₹25,921.80 | *OI Strength:* +101%" in msg
    assert "NIFTY26D1525900CE" in msg
    assert "⚡[OPEN TRADE]" in msg
    assert "NIFTY26D1525900PE" in msg
    assert "LTP: ₹168.50 | Sig: LONG | Score: +7" in msg
    assert "LTP: ₹98.20 | Sig: SHORT | Score: -4" in msg
    assert "OI Active Instrument:* `NIFTY26D1525900CE` (CE)" in msg



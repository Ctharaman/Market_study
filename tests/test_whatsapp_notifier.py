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


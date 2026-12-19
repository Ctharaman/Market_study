"""Unit tests for Windows Phone Link Mobile SMS trade alerting service and Live Studio integration."""
import base64
from unittest.mock import MagicMock, patch
import pytest

from app.notification.phone_link_sms_notifier import (
    DEFAULT_SMS_PHONE,
    _send_via_phone_link,
    check_phone_link_status,
    format_alert_for_sms,
    get_sms_config,
    is_sms_mirror_active,
    normalize_sms_phone,
    send_sms_message,
    send_test_sms_alert,
    set_sms_runtime_config,
)
from app.notification.whatsapp_notifier import (
    _select_streamlit_target_window,
    send_active_trade_periodic_update,
    send_emergency_square_off_alert,
    send_live_trade_connected_alert,
    send_live_trade_disconnected_alert,
    send_oi_rolling_option_periodic_update,
    send_standby_summary_alert,
    send_trade_entry_alert,
    send_trade_exit_alert,
    send_trade_modification_alert,
)


@pytest.fixture(autouse=True)
def _reset_sms_runtime_state():
    """Ensures process-level SMS runtime overrides do not leak across tests."""
    from app.notification import phone_link_sms_notifier as mod

    orig = dict(mod._RUNTIME_SMS_CONFIG)
    mod._RUNTIME_SMS_CONFIG.update({"mirror_active": False, "enabled": None, "phone": None})
    yield
    mod._RUNTIME_SMS_CONFIG.clear()
    mod._RUNTIME_SMS_CONFIG.update(orig)


def test_normalize_sms_phone_formats():
    assert normalize_sms_phone(None) == DEFAULT_SMS_PHONE
    assert normalize_sms_phone("") == DEFAULT_SMS_PHONE
    assert normalize_sms_phone("9884123987") == "+919884123987"
    assert normalize_sms_phone("919884123987") == "+919884123987"
    assert normalize_sms_phone("+91 98841-23987") == "+919884123987"


def test_sms_config_defaults_and_runtime_override(monkeypatch):
    monkeypatch.delenv("SMS_ENABLED", raising=False)
    monkeypatch.delenv("SMS_PHONE", raising=False)

    cfg = get_sms_config()
    assert cfg["phone"] == "+919884123987"
    assert cfg["enabled"] is True
    assert cfg["provider"] == "phone_link"
    assert is_sms_mirror_active() is False

    set_sms_runtime_config(enabled=True, phone="9884123987")
    assert is_sms_mirror_active() is True
    cfg2 = get_sms_config()
    assert cfg2["enabled"] is True
    assert cfg2["phone"] == "+919884123987"

    set_sms_runtime_config(enabled=False)
    assert is_sms_mirror_active() is False
    assert get_sms_config()["enabled"] is False


def test_format_alert_for_sms_strips_whatsapp_markdown_and_preserves_trade_details():
    wa_msg = (
        "🏦 *ANGELONE - Seetha*\n"
        "🚀 *LIVE TRADE ENTRY TRIGGERED*\n"
        "━━━━━━━━━━━━━━━━━━\n"
        "🏦 *Broker:* Angel One SmartAPI (Seetha) Live Studio\n"
        "📈 *Strategy:* Rolling+50\n"
        "🟢 *Action:* LONG NIFTY26D1525900CE\n"
        "💵 *Entry Price:* ₹105.50\n"
        "🛑 *Modified Stop Loss:* ₹100.00 ➔ ₹115.00 (+9.0%)\n"
        "🆔 *Order ID:* `ANGEL-LIVE-987654`\n"
        "━━━━━━━━━━━━━━━━━━"
    )
    sms_text = format_alert_for_sms(wa_msg)
    assert "*" not in sms_text
    assert "`" not in sms_text
    assert "━" not in sms_text
    assert "₹" not in sms_text
    assert "ANGELONE - Seetha" in sms_text
    assert "LIVE TRADE ENTRY TRIGGERED" in sms_text
    assert "Rs.105.50" in sms_text
    assert "Rs.100.00 -> Rs.115.00 (+9.0%)" in sms_text
    assert "ANGEL-LIVE-987654" in sms_text
    # Strictly ASCII GSM-7 friendly
    assert all(ord(ch) < 128 for ch in sms_text)


def test_select_streamlit_target_window_excludes_phone_link():
    windows = [
        (101, "Phone Link"),
        (102, "WhatsApp"),
        (103, "AI Auto-Trading Suite - Microsoft Edge"),
    ]
    assert _select_streamlit_target_window(windows, prev_hwnd=101, prev_title="Phone Link") == (
        103,
        "AI Auto-Trading Suite - Microsoft Edge",
    )


@patch("app.notification.phone_link_sms_notifier._restore_streamlit_window", return_value=True)
@patch("app.notification.phone_link_sms_notifier._capture_foreground_window", return_value=(1234, "Edge"))
@patch("app.notification.phone_link_sms_notifier.time.sleep")
@patch("app.notification.phone_link_sms_notifier._run_powershell_json")
def test_send_via_phone_link_encodes_payload_and_restores_streamlit(
    mock_ps, mock_sleep, mock_capture, mock_restore
):
    mock_ps.return_value = {
        "success": True,
        "provider": "phone_link",
        "phone": "+919884123987",
        "device": "POCO M4 5G",
    }

    res = _send_via_phone_link("+919884123987", "Trade Entry Rs.105.50", return_delay_seconds=1.5)
    assert res["success"] is True
    assert res["provider"] == "phone_link"
    assert res["returned_to_streamlit"] is True
    assert mock_ps.called
    env_extra = mock_ps.call_args.kwargs["env_extra"]
    assert base64.b64decode(env_extra["PL_SMS_PHONE_B64"]).decode("utf-8") == "+919884123987"
    assert base64.b64decode(env_extra["PL_SMS_BODY_B64"]).decode("utf-8") == "Trade Entry Rs.105.50"
    assert mock_restore.called
    mock_sleep.assert_called_with(1.5)


@patch("app.notification.phone_link_sms_notifier._send_via_phone_link")
def test_send_test_sms_alert_dispatches_via_phone_link(mock_send_pl):
    mock_send_pl.return_value = {"success": True, "provider": "phone_link", "phone": "+919884123987"}
    res = send_test_sms_alert(phone="+919884123987", gateway="ANGELONE - Seetha")
    assert res["success"] is True
    assert mock_send_pl.called
    called_phone, called_body = mock_send_pl.call_args[0]
    assert called_phone == "+919884123987"
    assert "TEST SMS ALERT" in called_body
    assert "ANGELONE - Seetha" in called_body
    assert "Phone Link" in called_body


@patch("app.notification.phone_link_sms_notifier.send_sms_message")
@patch("app.notification.whatsapp_notifier.send_whatsapp_message")
def test_all_whatsapp_designed_alerts_mirror_to_phone_link_sms(mock_wa, mock_sms):
    """Verifies every alert designed for WhatsApp also sends via Phone Link SMS when enabled."""
    mock_wa.return_value = {"success": True, "provider": "local_desktop"}
    mock_sms.return_value = {"success": True, "provider": "phone_link"}

    send_trade_entry_alert(
        gateway="ANGELONE - Seetha",
        strategy="Rolling+50",
        symbol="NIFTY26D1525900CE",
        side="LONG",
        quantity=65,
        entry_price=105.5,
        stop_loss=99.0,
        target=137.0,
        score=7,
        wa_enabled=True,
        sms_enabled=True,
        sms_phone="+919884123987",
    )
    send_trade_exit_alert(
        gateway="ANGELONE - Seetha",
        strategy="Rolling+50",
        symbol="NIFTY26D1525900CE",
        side="LONG",
        quantity=65,
        entry_price=105.5,
        exit_price=137.0,
        net_pnl=2027.5,
        exit_reason="TARGET",
        wa_enabled=True,
        sms_enabled=True,
        sms_phone="+919884123987",
    )
    send_trade_modification_alert(
        gateway="KOTAK - SEETHA",
        strategy="Rolling+50",
        symbol="NIFTY26D1525900PE",
        new_sl=115.0,
        old_sl=100.0,
        wa_enabled=True,
        sms_enabled=True,
        sms_phone="+919884123987",
    )
    send_active_trade_periodic_update(
        gateway="ANGELONE - Seetha",
        strategy="Rolling+50",
        symbol="NIFTY26D1525900CE",
        side="LONG",
        quantity=65,
        entry_price=105.0,
        current_ltp=120.0,
        stop_loss=105.0,
        target=136.5,
        wa_enabled=True,
        sms_enabled=True,
        sms_phone="+919884123987",
    )
    send_oi_rolling_option_periodic_update(
        gateway="ANGELONE - Seetha",
        strategy="Rolling+50",
        underlying="NIFTY",
        underlying_ltp=25920.0,
        ce_symbol="NIFTY26D1525900CE",
        ce_ltp=150.0,
        wa_enabled=True,
        sms_enabled=True,
        sms_phone="+919884123987",
    )
    send_emergency_square_off_alert(
        gateway="ANGELONE - Seetha",
        strategy="Rolling+50",
        wa_enabled=True,
        sms_enabled=True,
        sms_phone="+919884123987",
    )
    send_live_trade_connected_alert(
        gateway="ANGELONE - Seetha",
        strategy="Rolling+50",
        wa_enabled=True,
        sms_enabled=True,
        sms_phone="+919884123987",
    )
    send_live_trade_disconnected_alert(
        gateway="ANGELONE - Seetha",
        strategy="Rolling+50",
        wa_enabled=True,
        sms_enabled=True,
        sms_phone="+919884123987",
    )
    send_standby_summary_alert(
        gateway="ANGELONE - Seetha",
        strategy="Rolling+50",
        standby_from="09:15:00",
        standby_to="09:30:00",
        duration_str="15m 00s",
        wa_enabled=True,
        sms_enabled=True,
        sms_phone="+919884123987",
    )

    assert mock_wa.call_count == 9
    assert mock_sms.call_count == 9
    for call in mock_sms.call_args_list:
        assert call.kwargs["phone"] == "+919884123987"
        assert call.kwargs["format_for_sms"] is True


@patch("app.notification.phone_link_sms_notifier.send_sms_message")
@patch("app.notification.whatsapp_notifier.send_whatsapp_message")
def test_sms_only_mode_skips_whatsapp_and_sends_sms(mock_wa, mock_sms):
    """When WhatsApp is disabled and Mobile SMS is enabled, only Phone Link SMS fires."""
    mock_sms.return_value = {"success": True, "provider": "phone_link"}

    res = send_standby_summary_alert(
        gateway="ANGELONE - Seetha",
        strategy="Rolling+50",
        standby_from="09:15:00",
        standby_to="09:30:00",
        duration_str="15m 00s",
        wa_enabled=False,
        sms_enabled=True,
        sms_phone="+919884123987",
        sync=True,
    )
    assert res["success"] is True
    assert not mock_wa.called
    assert mock_sms.called
    assert mock_sms.call_args.kwargs["phone"] == "+919884123987"


@patch("app.notification.phone_link_sms_notifier.send_sms_message")
@patch("app.notification.whatsapp_notifier.send_whatsapp_message")
def test_runtime_mirror_active_auto_dispatches_sms_for_engine_alerts(mock_wa, mock_sms):
    """LiveTradeEngine background alerts automatically mirror to SMS when Live Studio enables it."""
    mock_wa.return_value = {"success": True}
    mock_sms.return_value = {"success": True}

    set_sms_runtime_config(enabled=True, phone="+919884123987")
    send_trade_entry_alert(
        gateway="KOTAK",
        strategy="Rolling+50",
        symbol="NIFTY26D1525900CE",
        side="LONG",
        quantity=65,
        entry_price=100.0,
        stop_loss=95.0,
        target=130.0,
        score=7,
    )
    assert mock_wa.called
    assert mock_sms.called


def test_live_studio_oi_rolling_sms_2min_periodic_dispatch_and_channel_helpers():
    from app.ui.live_trade_app import (
        any_live_alert_channel_enabled,
        build_live_alert_channel_kwargs,
        maybe_send_oi_rolling_sms_update,
    )

    # Channel helpers support independent WhatsApp / SMS toggles
    assert any_live_alert_channel_enabled({"wa_enabled": False, "sms_enabled": True}) is True
    assert any_live_alert_channel_enabled({"wa_enabled": False, "sms_enabled": False}) is False
    ch = build_live_alert_channel_kwargs(
        {"wa_enabled": False, "sms_enabled": True, "sms_phone": "+919884123987"}
    )
    assert ch["wa_enabled"] is False
    assert ch["sms_enabled"] is True
    assert ch["sms_phone"] == "+919884123987"

    dispatched = []

    def _mock_notifier(**kwargs):
        dispatched.append(kwargs)
        return {"success": True, "provider": "phone_link"}

    ss = {"sms_enabled": True, "sms_oi_rolling_enabled": True, "sms_phone": "+919884123987"}
    ce_snap = {"symbol": "NIFTY26D1525900CE", "strike": 25900, "live_ltp": 152.4, "sig_disp": "LONG", "latest_score": 6}
    pe_snap = {"symbol": "NIFTY26D1525900PE", "strike": 25900, "live_ltp": 110.8, "sig_disp": "HOLD", "latest_score": -1}

    # 1. First tick sends immediately via SMS only
    r1 = maybe_send_oi_rolling_sms_update(
        session_state=ss,
        broker_key="ANGELONE_SEETHA",
        gateway="ANGELONE - Seetha",
        strategy="Rolling+50",
        underlying="NIFTY",
        underlying_ltp=25920.0,
        ce_snap=ce_snap,
        pe_snap=pe_snap,
        is_live_running=True,
        is_mkt_open=True,
        now_ts=1000.0,
        notifier_fn=_mock_notifier,
    )
    assert r1["sent"] is True
    assert len(dispatched) == 1
    assert dispatched[0]["wa_enabled"] is False
    assert dispatched[0]["sms_enabled"] is True
    assert dispatched[0]["sms_phone"] == "+919884123987"

    # 2. Throttled within 120s
    r2 = maybe_send_oi_rolling_sms_update(
        session_state=ss,
        broker_key="ANGELONE_SEETHA",
        gateway="ANGELONE - Seetha",
        strategy="Rolling+50",
        underlying="NIFTY",
        underlying_ltp=25925.0,
        ce_snap=ce_snap,
        pe_snap=pe_snap,
        is_live_running=True,
        is_mkt_open=True,
        now_ts=1050.0,
        notifier_fn=_mock_notifier,
    )
    assert r2["sent"] is False
    assert r2["reason"] == "throttled"

    # 3. Fires again at +120s
    r3 = maybe_send_oi_rolling_sms_update(
        session_state=ss,
        broker_key="ANGELONE_SEETHA",
        gateway="ANGELONE - Seetha",
        strategy="Rolling+50",
        underlying="NIFTY",
        underlying_ltp=25930.0,
        ce_snap=ce_snap,
        pe_snap=pe_snap,
        is_live_running=True,
        is_mkt_open=True,
        now_ts=1120.0,
        notifier_fn=_mock_notifier,
    )
    assert r3["sent"] is True
    assert len(dispatched) == 2

    # 4. Respects sms_disabled and oi_rolling_sms_disabled gates
    r_disabled = maybe_send_oi_rolling_sms_update(
        session_state={"sms_enabled": False, "sms_oi_rolling_enabled": True},
        broker_key="KOTAK_SEETHA",
        gateway="KOTAK - SEETHA",
        strategy="Rolling+50",
        underlying="NIFTY",
        underlying_ltp=25900.0,
        ce_snap=ce_snap,
        is_live_running=True,
        is_mkt_open=True,
        now_ts=2000.0,
        notifier_fn=_mock_notifier,
    )
    assert r_disabled["sent"] is False
    assert r_disabled["reason"] == "sms_disabled"

    r_oi_off = maybe_send_oi_rolling_sms_update(
        session_state={"sms_enabled": True, "sms_oi_rolling_enabled": False},
        broker_key="KOTAK_SEETHA",
        gateway="KOTAK - SEETHA",
        strategy="Rolling+50",
        underlying="NIFTY",
        underlying_ltp=25900.0,
        ce_snap=ce_snap,
        is_live_running=True,
        is_mkt_open=True,
        now_ts=2000.0,
        notifier_fn=_mock_notifier,
    )
    assert r_oi_off["sent"] is False
    assert r_oi_off["reason"] == "oi_rolling_sms_disabled"


@patch("app.notification.phone_link_sms_notifier._run_powershell_json")
def test_check_phone_link_status(mock_ps):
    mock_ps.return_value = {
        "running": True,
        "connected": True,
        "status_text": "Connected",
        "device_name": "POCO M4 5G",
    }
    st = check_phone_link_status()
    assert st["running"] is True
    assert st["connected"] is True
    assert st["device_name"] == "POCO M4 5G"

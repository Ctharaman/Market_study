"""
WhatsApp Notification Service for Live Trading Triggers
-------------------------------------------------------
Sends instant WhatsApp notifications for:
- Trade Entry Triggers (Broker, Strategy, Symbol, Price, SL, Target, Score, Order ID)
- Trade Exit Triggers (Exit Price, PnL, Reason, Duration)
- Emergency Square Off Alerts

Supported Gateways/APIs:
1. CallMeBot WhatsApp API (Free personal messaging API):
   - Endpoint: https://api.callmebot.com/whatsapp.php?phone=[phone]&text=[text]&apikey=[apikey]
   - Setup: Send "I allow callmebot to send me messages" to +34 941 12 11 20 on WhatsApp.
     Bot returns a free personal API key.
2. Twilio WhatsApp API:
   - Configured via TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN, TWILIO_WHATSAPP_FROM
3. Generic Webhook:
   - Configured via WHATSAPP_WEBHOOK_URL

Non-blocking / Background:
All outgoing alerts are dispatched in a background daemon thread so network I/O
never introduces latency into order execution loops.
"""

import os
import time
import json
import ctypes
import urllib.parse
import threading
import logging
from datetime import datetime
from typing import Optional, Dict, Any

import requests
from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger(__name__)

# Default recipient requested by user
DEFAULT_WHATSAPP_PHONE = "+919884123987"
DEFAULT_WHATSAPP_RETURN_DELAY_SECONDS = 3.0
_LOCAL_DESKTOP_LOCK = threading.Lock()

_STREAMLIT_WINDOW_KEYWORDS = (
    "ai auto-trading suite",
    "[live •",
    "live trading terminal",
    "live terminal",
    "standby:",
    "ai paper trading",
    "paper trading studio",
    "strategy backtesting",
    "localhost:8501",
    "127.0.0.1:8501",
    "streamlit",
)
_BROWSER_WINDOW_KEYWORDS = ("edge", "chrome", "firefox", "brave")

TERMINAL_STATE_FILE = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "data",
    "live_terminal_state.json",
)


def format_duration(seconds: float) -> str:
    """Formats duration in seconds into a human-readable string (e.g., '1h 12m 30s')."""
    secs = int(max(0, seconds))
    hours = secs // 3600
    minutes = (secs % 3600) // 60
    rem_secs = secs % 60
    if hours > 0:
        return f"{hours}h {minutes:02d}m {rem_secs:02d}s"
    elif minutes > 0:
        return f"{minutes}m {rem_secs:02d}s"
    else:
        return f"{rem_secs}s"


def get_terminal_state() -> Dict[str, Any]:
    """Reads terminal connection and standby state from persistent disk cache."""
    try:
        if os.path.exists(TERMINAL_STATE_FILE):
            with open(TERMINAL_STATE_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
    except Exception as e:
        logger.debug("Failed reading terminal state: %s", e)
    return {}


def update_terminal_state(updates: Dict[str, Any]) -> Dict[str, Any]:
    """Updates terminal connection and standby state on disk."""
    try:
        os.makedirs(os.path.dirname(TERMINAL_STATE_FILE), exist_ok=True)
        data = get_terminal_state()
        data.update(updates)
        with open(TERMINAL_STATE_FILE, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        return data
    except Exception as e:
        logger.error("Failed saving terminal state: %s", e)
        return {}


def get_whatsapp_config() -> Dict[str, Any]:
    """Retrieves WhatsApp alerting configuration from environment or defaults."""
    phone = os.getenv("WHATSAPP_PHONE", DEFAULT_WHATSAPP_PHONE).strip()
    if not phone:
        phone = DEFAULT_WHATSAPP_PHONE

    # Ensure phone has leading + if missing
    if phone and not phone.startswith("+"):
        if phone.startswith("91") and len(phone) == 12:
            phone = f"+{phone}"
        elif len(phone) == 10:
            phone = f"+91{phone}"

    enabled = os.getenv("WHATSAPP_ENABLED", "True").strip().lower() in ("1", "true", "yes", "on")
    api_key = os.getenv("WHATSAPP_API_KEY", "").strip()
    provider = os.getenv("WHATSAPP_PROVIDER", "local_desktop").strip().lower()
    webhook_url = os.getenv("WHATSAPP_WEBHOOK_URL", "").strip()

    return {
        "enabled": enabled,
        "phone": phone,
        "api_key": api_key,
        "provider": provider,
        "webhook_url": webhook_url,
    }


def _get_window_title(user32: Any, hwnd: int) -> str:
    """Returns the Win32 window title for a given HWND."""
    if not hwnd:
        return ""
    try:
        length = int(user32.GetWindowTextLengthW(hwnd) or 0)
        if length <= 0:
            return ""
        buf = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, buf, length + 1)
        return (buf.value or "").strip()
    except Exception:
        return ""


def _list_visible_windows(user32: Any) -> list[tuple[int, str]]:
    """Enumerates all visible top-level Win32 windows as (hwnd, title) tuples."""
    from ctypes import wintypes

    windows: list[tuple[int, str]] = []
    EnumWindowsProc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    def _cb(hwnd, _lparam):
        try:
            if user32.IsWindowVisible(hwnd):
                title = _get_window_title(user32, hwnd)
                if title:
                    windows.append((int(hwnd), title))
        except Exception:
            pass
        return True

    user32.EnumWindows(EnumWindowsProc(_cb), 0)
    return windows


def _select_streamlit_target_window(
    windows: list[tuple[int, str]],
    prev_hwnd: Optional[int] = None,
    prev_title: str = "",
) -> Optional[tuple[int, str]]:
    """
    Picks the best window handle to bring back to the foreground after sending WhatsApp:
    1. Exact Streamlit / AI Auto-Trading Suite browser window title match.
    2. Previously active non-WhatsApp browser window (e.g. Edge/Chrome with Streamlit tab).
    3. Any visible Microsoft Edge window (primary Streamlit browser, excluding WhatsApp).
    4. Previously active non-WhatsApp window.
    5. Any non-OIPulse Chrome/Firefox/Brave browser window.
    """
    visible_non_wa = [
        (hwnd, title)
        for hwnd, title in windows
        if hwnd and title and "whatsapp" not in title.lower() and "phone link" not in title.lower()
    ]

    # 1. Explicit Streamlit / Trading Suite window title match
    for hwnd, title in visible_non_wa:
        low = title.lower()
        if any(kw in low for kw in _STREAMLIT_WINDOW_KEYWORDS):
            return hwnd, title

    # 2. Previously focused browser window (when user had Streamlit in Edge/Chrome)
    if prev_hwnd:
        prev_low = (prev_title or "").lower()
        if (
            prev_low
            and "whatsapp" not in prev_low
            and "phone link" not in prev_low
            and any(b in prev_low for b in _BROWSER_WINDOW_KEYWORDS)
        ):
            for hwnd, title in visible_non_wa:
                if hwnd == prev_hwnd:
                    return hwnd, title

    # 3. Any visible Edge browser window (default local Streamlit browser)
    for hwnd, title in visible_non_wa:
        if "edge" in title.lower():
            return hwnd, title

    # 4. Fall back to previously active non-WhatsApp window
    if prev_hwnd:
        for hwnd, title in visible_non_wa:
            if hwnd == prev_hwnd:
                return hwnd, title

    # 5. Any other non-OIPulse browser window
    for hwnd, title in visible_non_wa:
        low = title.lower()
        if any(b in low for b in _BROWSER_WINDOW_KEYWORDS) and "oi pulse" not in low:
            return hwnd, title

    return None


def _switch_back_to_streamlit_window(prev_hwnd: Optional[int] = None, prev_title: str = "") -> bool:
    """Restores focus to the Streamlit browser window on Windows after a WhatsApp Desktop send."""
    if os.name != "nt":
        return False
    try:
        user32 = ctypes.windll.user32
        windows = _list_visible_windows(user32)
        chosen = _select_streamlit_target_window(windows, prev_hwnd=prev_hwnd, prev_title=prev_title)
        if not chosen:
            logger.debug("No Streamlit/browser window found to restore focus after WhatsApp alert.")
            return False

        target_hwnd, target_title = chosen
        SW_SHOW = 5
        SW_RESTORE = 9
        VK_MENU = 0x12
        KEYEVENTF_KEYUP = 0x0002

        if user32.IsIconic(target_hwnd):
            user32.ShowWindow(target_hwnd, SW_RESTORE)
        else:
            user32.ShowWindow(target_hwnd, SW_SHOW)

        fg_hwnd = user32.GetForegroundWindow()
        if int(fg_hwnd or 0) == target_hwnd:
            return True

        kernel32 = ctypes.windll.kernel32
        curr_tid = kernel32.GetCurrentThreadId()
        fg_tid = user32.GetWindowThreadProcessId(fg_hwnd, None) if fg_hwnd else 0
        target_tid = user32.GetWindowThreadProcessId(target_hwnd, None)

        attached_fg = False
        attached_target = False
        try:
            if fg_tid and fg_tid != curr_tid:
                attached_fg = bool(user32.AttachThreadInput(curr_tid, fg_tid, True))
            if target_tid and target_tid != curr_tid and target_tid != fg_tid:
                attached_target = bool(user32.AttachThreadInput(curr_tid, target_tid, True))

            # Brief Alt key tap unlocks SetForegroundWindow from background threads on Windows
            user32.keybd_event(VK_MENU, 0, 0, 0)
            user32.keybd_event(VK_MENU, 0, KEYEVENTF_KEYUP, 0)

            user32.BringWindowToTop(target_hwnd)
            ok = bool(user32.SetForegroundWindow(target_hwnd))
            focused = ok or (int(user32.GetForegroundWindow() or 0) == target_hwnd)
            logger.info("Switched focus back to Streamlit screen ('%s', focused=%s)", target_title, focused)
            return focused
        finally:
            if attached_target:
                user32.AttachThreadInput(curr_tid, target_tid, False)
            if attached_fg:
                user32.AttachThreadInput(curr_tid, fg_tid, False)
    except Exception as e:
        logger.debug("Could not switch focus back to Streamlit window: %s", e)
        return False


def _send_local_desktop(
    phone: str,
    text: str,
    wait_seconds: float = 1.8,
    return_delay_seconds: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Sends message using locally running Windows WhatsApp Desktop app via whatsapp:// protocol,
    then waits `return_delay_seconds` (default 3.0s) and switches focus back to the Streamlit screen.
    No API key or external gateway required.
    """
    clean_phone = phone.replace("+", "").replace(" ", "").replace("-", "")
    encoded_text = urllib.parse.quote(text)
    uri = f"whatsapp://send?phone={clean_phone}&text={encoded_text}"
    if return_delay_seconds is None:
        try:
            return_delay_seconds = float(
                os.getenv("WHATSAPP_RETURN_DELAY_SECONDS", str(DEFAULT_WHATSAPP_RETURN_DELAY_SECONDS))
            )
        except Exception:
            return_delay_seconds = DEFAULT_WHATSAPP_RETURN_DELAY_SECONDS
    return_delay_seconds = max(0.0, float(return_delay_seconds))

    try:
        with _LOCAL_DESKTOP_LOCK:
            user32 = ctypes.windll.user32
            prev_hwnd = None
            prev_title = ""
            try:
                prev_hwnd = int(user32.GetForegroundWindow() or 0) or None
                prev_title = _get_window_title(user32, prev_hwnd) if prev_hwnd else ""
            except Exception:
                prev_hwnd = None
                prev_title = ""

            os.startfile(uri)
            time.sleep(wait_seconds)

            # Press Enter key (VK_RETURN = 0x0D) to send the pre-filled message
            VK_RETURN = 0x0D
            KEYEVENTF_KEYUP = 0x0002
            user32.keybd_event(VK_RETURN, 0, 0, 0)
            time.sleep(0.05)
            user32.keybd_event(VK_RETURN, 0, KEYEVENTF_KEYUP, 0)

            # Wait 3 seconds after sending, then switch focus back to the Streamlit screen
            if return_delay_seconds > 0:
                time.sleep(return_delay_seconds)
            returned_to_streamlit = _switch_back_to_streamlit_window(prev_hwnd=prev_hwnd, prev_title=prev_title)

        logger.info("WhatsApp alert dispatched via Local WhatsApp Desktop app to %s", phone)
        return {
            "success": True,
            "provider": "local_desktop",
            "phone": phone,
            "returned_to_streamlit": returned_to_streamlit,
        }
    except Exception as e:
        logger.error("Failed to send via Local WhatsApp Desktop: %s", e)
        return {"success": False, "provider": "local_desktop", "error": str(e)}


def _send_callmebot(phone: str, text: str, api_key: str) -> Dict[str, Any]:
    """Sends a WhatsApp message via CallMeBot API."""
    clean_phone = phone.replace("+", "").replace(" ", "").replace("-", "")
    encoded_text = urllib.parse.quote(text)
    
    # CallMeBot URL format
    url = f"https://api.callmebot.com/whatsapp.php?phone={clean_phone}&text={encoded_text}&apikey={api_key}"
    try:
        resp = requests.get(url, timeout=8)
        if resp.status_code == 200 and ("Message queued" in resp.text or "success" in resp.text.lower() or "ok" in resp.text.lower()):
            logger.info("WhatsApp alert delivered to %s via CallMeBot", phone)
            return {"success": True, "provider": "callmebot", "response": resp.text.strip()}
        else:
            logger.warning("CallMeBot HTTP %d response: %s", resp.status_code, resp.text.strip())
            return {"success": False, "provider": "callmebot", "error": resp.text.strip(), "status_code": resp.status_code}
    except Exception as e:
        logger.error("CallMeBot request failed: %s", e)
        return {"success": False, "provider": "callmebot", "error": str(e)}


def _send_twilio(phone: str, text: str) -> Dict[str, Any]:
    """Sends a WhatsApp message via Twilio REST API without requiring twilio package."""
    account_sid = os.getenv("TWILIO_ACCOUNT_SID", "").strip()
    auth_token = os.getenv("TWILIO_AUTH_TOKEN", "").strip()
    from_number = os.getenv("TWILIO_WHATSAPP_FROM", "whatsapp:+14155238886").strip()

    if not (account_sid and auth_token):
        return {"success": False, "provider": "twilio", "error": "TWILIO_ACCOUNT_SID or TWILIO_AUTH_TOKEN missing"}

    to_number = f"whatsapp:{phone}" if not phone.startswith("whatsapp:") else phone
    url = f"https://api.twilio.com/2010-04-01/Accounts/{account_sid}/Messages.json"
    data = {
        "From": from_number,
        "To": to_number,
        "Body": text,
    }
    try:
        resp = requests.post(url, data=data, auth=(account_sid, auth_token), timeout=8)
        if resp.status_code in (200, 201):
            logger.info("WhatsApp alert delivered to %s via Twilio", phone)
            return {"success": True, "provider": "twilio", "response": resp.json()}
        else:
            logger.warning("Twilio error %d: %s", resp.status_code, resp.text)
            return {"success": False, "provider": "twilio", "error": resp.text, "status_code": resp.status_code}
    except Exception as e:
        logger.error("Twilio request failed: %s", e)
        return {"success": False, "provider": "twilio", "error": str(e)}


def _send_webhook(webhook_url: str, phone: str, text: str) -> Dict[str, Any]:
    """Sends a WhatsApp message via generic webhook."""
    payload = {
        "phone": phone,
        "message": text,
        "timestamp": datetime.now().isoformat(),
        "source": "Market Trading Terminal",
    }
    try:
        resp = requests.post(webhook_url, json=payload, timeout=8)
        return {
            "success": resp.status_code in (200, 201, 202),
            "provider": "webhook",
            "status_code": resp.status_code,
            "response": resp.text[:200],
        }
    except Exception as e:
        logger.error("WhatsApp webhook failed: %s", e)
        return {"success": False, "provider": "webhook", "error": str(e)}


def send_whatsapp_message(
    message: str,
    phone: Optional[str] = None,
    api_key: Optional[str] = None,
    provider: Optional[str] = None,
    sync: bool = False,
) -> Dict[str, Any]:
    """
    Sends a WhatsApp message to the specified phone number.
    By default runs asynchronously in a daemon thread so it never blocks trading execution.
    """
    cfg = get_whatsapp_config()
    target_phone = phone or cfg["phone"] or DEFAULT_WHATSAPP_PHONE
    key = api_key if api_key is not None else cfg["api_key"]
    active_provider = (provider or cfg["provider"] or "local_desktop").strip().lower()
    webhook_url = cfg["webhook_url"]

    if not cfg["enabled"]:
        logger.debug("WhatsApp alerts are disabled in config (WHATSAPP_ENABLED=False).")
        return {"success": False, "reason": "disabled"}

    def _execute():
        # 1. Custom Webhook if configured
        if webhook_url and active_provider == "webhook":
            return _send_webhook(webhook_url, target_phone, message)

        # 2. Twilio if configured
        if active_provider == "twilio" or (os.getenv("TWILIO_ACCOUNT_SID") and os.getenv("TWILIO_AUTH_TOKEN")):
            res = _send_twilio(target_phone, message)
            if res.get("success"):
                return res

        # 3. CallMeBot if specifically selected
        if active_provider == "callmebot":
            if key:
                return _send_callmebot(target_phone, message, key)
            else:
                logger.info(
                    "CallMeBot API key missing for %s. Set WHATSAPP_API_KEY in .env or switch to Local WhatsApp Desktop.",
                    target_phone
                )
                return {
                    "success": False,
                    "reason": "missing_api_key",
                    "phone": target_phone,
                    "help": "Send 'I allow callmebot to send me messages' to +34 941 12 11 20 on WhatsApp, or select 'Local WhatsApp Desktop'",
                }

        # 4. Local Desktop App (Default when WhatsApp is running on Windows)
        return _send_local_desktop(target_phone, message)

    if sync:
        return _execute()
    else:
        thread = threading.Thread(target=_execute, daemon=True, name="WhatsAppAlertThread")
        thread.start()
        return {"success": True, "status": "dispatched_async", "phone": target_phone, "provider": active_provider}


def _dispatch_alert_channels(
    message: str,
    phone: Optional[str] = None,
    api_key: Optional[str] = None,
    provider: Optional[str] = None,
    sync: bool = False,
    wa_enabled: Optional[bool] = None,
    sms_enabled: Optional[bool] = None,
    sms_phone: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Dispatches a formatted trade alert to WhatsApp and/or Windows Phone Link Mobile SMS.
    - WhatsApp runs whenever `wa_enabled` is not explicitly False.
    - Mobile SMS runs when `sms_enabled=True`, or when `sms_enabled is None` and Live Studio
      has activated runtime SMS mirroring via `set_sms_runtime_config(enabled=True)`.
    """
    send_wa = True if wa_enabled is None else bool(wa_enabled)

    if sms_enabled is None:
        try:
            from app.notification.phone_link_sms_notifier import is_sms_mirror_active
            send_sms = is_sms_mirror_active()
        except Exception:
            send_sms = False
    else:
        send_sms = bool(sms_enabled)

    wa_res: Optional[Dict[str, Any]] = None
    sms_res: Optional[Dict[str, Any]] = None

    if send_wa:
        wa_res = send_whatsapp_message(
            message,
            phone=phone,
            api_key=api_key,
            provider=provider,
            sync=sync,
        )

    if send_sms:
        try:
            from app.notification.phone_link_sms_notifier import send_sms_message
            sms_res = send_sms_message(
                message,
                phone=sms_phone,
                sync=sync,
                format_for_sms=True,
                force_enabled=(sms_enabled is True),
            )
        except Exception as sms_err:
            logger.warning("Mobile SMS mirror dispatch error: %s", sms_err)
            sms_res = {"success": False, "provider": "phone_link", "error": str(sms_err)}

    if wa_res is not None and sms_res is not None:
        combined = dict(wa_res)
        combined["sms_result"] = sms_res
        combined["success"] = bool(wa_res.get("success") or sms_res.get("success"))
        return combined
    if wa_res is not None:
        return wa_res
    if sms_res is not None:
        return sms_res
    return {"success": False, "reason": "all_channels_disabled"}


def _resolve_broker_and_account(gateway: Optional[str], account_name: Optional[str] = None) -> tuple:
    """
    Resolves (top_account_label, broker_detail_label) from a gateway key/label and optional account_name.
    Examples:
      ("ANGELONE_SEETHA", None)      -> ("ANGELONE - Seetha", "Angel One SmartAPI (Seetha)")
      ("ANGELONE_DEVILAKSHMI", None) -> ("ANGELONE - DEVILAKSHMI", "Angel One SmartAPI (DEVILAKSHMI)")
      ("KOTAK_SEETHA", None)         -> ("KOTAK - SEETHA", "Kotak Neo Live API (SEETHA)")
    """
    raw = str(gateway or "").strip()
    gw_u = raw.upper()
    acc = str(account_name or "").strip()

    if "ANGEL" in gw_u or "DEVILAKSHMI" in gw_u or "S51865338" in gw_u:
        if not acc:
            if any(tok in gw_u for tok in ("DEVILAKSHMI", "S51865338", "CHILD", "SECONDARY")):
                acc = "DEVILAKSHMI"
            else:
                acc = "Seetha"
        return f"ANGELONE - {acc}", f"Angel One SmartAPI ({acc})"

    if "KOTAK" in gw_u:
        if not acc:
            acc = "SEETHA"
        return f"KOTAK - {acc}", f"Kotak Neo Live API ({acc})"

    if "UPSTOX" in gw_u:
        top = f"UPSTOX - {acc}" if acc else "UPSTOX"
        detail = f"Upstox Pro v2 ({acc})" if acc else "Upstox Pro v2"
        return top, detail

    if raw:
        top = f"{raw} - {acc}" if (acc and acc.upper() not in gw_u) else raw
        return top, top

    return "LIVE BROKER", "LIVE BROKER"


def _format_account_top_header(gateway: Optional[str], account_name: Optional[str] = None) -> str:
    """Builds the top-of-message broker + account identification line for WhatsApp alerts."""
    top_label, _ = _resolve_broker_and_account(gateway, account_name=account_name)
    return f"🏦 *{top_label}*"


def _format_gateway_name(gateway: str, account_name: Optional[str] = None) -> str:
    """Formats gateway identifier into a clear, human-readable broker + account label."""
    _, detail_label = _resolve_broker_and_account(gateway, account_name=account_name)
    return detail_label


def send_trade_entry_alert(
    gateway: str,
    strategy: str,
    symbol: str,
    side: str,
    quantity: int,
    entry_price: float,
    stop_loss: float,
    target: float,
    score: Any,
    index_ltp: Optional[float] = None,
    order_id: Optional[str] = None,
    product: Optional[str] = None,
    phone: Optional[str] = None,
    api_key: Optional[str] = None,
    provider: Optional[str] = None,
    account_name: Optional[str] = None,
    wa_enabled: Optional[bool] = None,
    sms_enabled: Optional[bool] = None,
    sms_phone: Optional[str] = None,
) -> None:
    """Dispatches a formatted WhatsApp / Mobile SMS alert when a live trade entry executes."""
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    top_header = _format_account_top_header(gateway, account_name=account_name)
    gw_name = _format_gateway_name(gateway, account_name=account_name)
    oid_text = f"🆔 *Order ID:* `{order_id}`\n" if order_id else ""
    idx_text = f"📊 *Index LTP:* {index_ltp:,.2f}\n" if index_ltp else ""
    prod_text = f"🏷️ *Product:* {product}\n" if product else ""

    side_emoji = "🟢" if side.upper() == "LONG" or side.upper() == "BUY" else "🔴"
    
    sl_pct = abs((stop_loss - entry_price) / entry_price * 100.0) if entry_price > 0 else 0.0
    tgt_pct = abs((target - entry_price) / entry_price * 100.0) if entry_price > 0 else 0.0

    msg = (
        f"{top_header}\n"
        f"🚀 *LIVE TRADE ENTRY TRIGGERED*\n"
        f"━━━━━━━━━━━━━━━━━━\n"
        f"🏦 *Broker:* {gw_name} Live Studio\n"
        f"📈 *Strategy:* {strategy}\n"
        f"{side_emoji} *Action:* {side.upper()} {symbol}\n"
        f"🔢 *Quantity:* {quantity}\n"
        f"💵 *Entry Price:* ₹{entry_price:.2f}\n"
        f"🛑 *Stop Loss:* ₹{stop_loss:.2f} (-{sl_pct:.1f}%)\n"
        f"🎯 *Target:* ₹{target:.2f} (+{tgt_pct:.1f}%)\n"
        f"⚡ *Signal Score:* {score}\n"
        f"{idx_text}"
        f"{prod_text}"
        f"{oid_text}"
        f"⏰ *Time:* {now_str} IST\n"
        f"━━━━━━━━━━━━━━━━━━\n"
        f"📱 *Market Live Trading Terminal*"
    )
    _dispatch_alert_channels(
        msg,
        phone=phone,
        api_key=api_key,
        provider=provider,
        sync=False,
        wa_enabled=wa_enabled,
        sms_enabled=sms_enabled,
        sms_phone=sms_phone,
    )


def send_trade_exit_alert(
    gateway: str,
    strategy: str,
    symbol: str,
    side: str,
    quantity: int,
    entry_price: float,
    exit_price: float,
    net_pnl: float,
    exit_reason: str,
    peak_gain_pct: float = 0.0,
    phone: Optional[str] = None,
    api_key: Optional[str] = None,
    provider: Optional[str] = None,
    account_name: Optional[str] = None,
    wa_enabled: Optional[bool] = None,
    sms_enabled: Optional[bool] = None,
    sms_phone: Optional[str] = None,
) -> None:
    """Dispatches a formatted WhatsApp / Mobile SMS alert when a live trade exits."""
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    top_header = _format_account_top_header(gateway, account_name=account_name)
    gw_name = _format_gateway_name(gateway, account_name=account_name)
    
    pnl_emoji = "🎉 🟢" if net_pnl >= 0 else "🔻 🔴"
    pnl_sign = "+" if net_pnl >= 0 else ""
    pnl_pct = ((exit_price - entry_price) / entry_price * 100.0) if (side.upper() == "LONG" and entry_price > 0) else (((entry_price - exit_price) / entry_price * 100.0) if entry_price > 0 else 0.0)

    msg = (
        f"{top_header}\n"
        f"⏹️ *LIVE TRADE EXIT COMPLETED*\n"
        f"━━━━━━━━━━━━━━━━━━\n"
        f"🏦 *Broker:* {gw_name} Live Studio\n"
        f"📈 *Strategy:* {strategy}\n"
        f"🎯 *Contract:* {symbol} ({side.upper()})\n"
        f"🔢 *Quantity:* {quantity}\n"
        f"💵 *Entry Price:* ₹{entry_price:.2f}\n"
        f"💵 *Exit Price:* ₹{exit_price:.2f}\n"
        f"🏷️ *Exit Reason:* {exit_reason}\n"
        f"{pnl_emoji} *Net P&L:* {pnl_sign}₹{net_pnl:,.2f} ({pnl_sign}{pnl_pct:.1f}%)\n"
        f"🏆 *Peak Gain:* +{peak_gain_pct:.1f}%\n"
        f"⏰ *Exit Time:* {now_str} IST\n"
        f"━━━━━━━━━━━━━━━━━━\n"
        f"📱 *Market Live Trading Terminal*"
    )
    _dispatch_alert_channels(
        msg,
        phone=phone,
        api_key=api_key,
        provider=provider,
        sync=False,
        wa_enabled=wa_enabled,
        sms_enabled=sms_enabled,
        sms_phone=sms_phone,
    )


def send_emergency_square_off_alert(
    gateway: str,
    strategy: str,
    details: str = "Emergency Square Off triggered manually via UI",
    phone: Optional[str] = None,
    api_key: Optional[str] = None,
    provider: Optional[str] = None,
    account_name: Optional[str] = None,
    wa_enabled: Optional[bool] = None,
    sms_enabled: Optional[bool] = None,
    sms_phone: Optional[str] = None,
) -> None:
    """Dispatches an emergency alert when positions are squared off."""
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    top_header = _format_account_top_header(gateway, account_name=account_name)
    gw_name = _format_gateway_name(gateway, account_name=account_name)
    msg = (
        f"{top_header}\n"
        f"🚨 *EMERGENCY SQUARE OFF ALERT*\n"
        f"━━━━━━━━━━━━━━━━━━\n"
        f"🏦 *Broker:* {gw_name}\n"
        f"📈 *Strategy:* {strategy}\n"
        f"⚠️ *Status:* All open live positions closed immediately\n"
        f"📝 *Details:* {details}\n"
        f"⏰ *Time:* {now_str} IST\n"
        f"━━━━━━━━━━━━━━━━━━"
    )
    _dispatch_alert_channels(
        msg,
        phone=phone,
        api_key=api_key,
        provider=provider,
        sync=False,
        wa_enabled=wa_enabled,
        sms_enabled=sms_enabled,
        sms_phone=sms_phone,
    )


def send_live_trade_connected_alert(
    gateway: str,
    strategy: str,
    connected_time: Optional[str] = None,
    standby_from: Optional[str] = None,
    standby_to: Optional[str] = None,
    standby_duration_str: Optional[str] = None,
    phone: Optional[str] = None,
    api_key: Optional[str] = None,
    provider: Optional[str] = None,
    sync: bool = False,
    account_name: Optional[str] = None,
    wa_enabled: Optional[bool] = None,
    sms_enabled: Optional[bool] = None,
    sms_phone: Optional[str] = None,
) -> Dict[str, Any]:
    """Dispatches a notification when the Live Trading Terminal connects & starts live order routing."""
    now_str = connected_time or datetime.now().strftime("%H:%M:%S")
    top_header = _format_account_top_header(gateway, account_name=account_name)
    gw_name = _format_gateway_name(gateway, account_name=account_name)

    standby_block = ""
    if standby_from and standby_to:
        dur_txt = f" ({standby_duration_str})" if standby_duration_str else ""
        standby_block = f"⏸️ *Standby Period:* From {standby_from} to {standby_to} IST{dur_txt}\n"

    msg = (
        f"{top_header}\n"
        f"🟢 *LIVE TRADE CONNECTED*\n"
        f"━━━━━━━━━━━━━━━━━━\n"
        f"🏦 *Broker:* {gw_name}\n"
        f"📈 *Strategy:* {strategy}\n"
        f"⏰ *Connected At:* {now_str} IST\n"
        f"{standby_block}"
        f"⚡ *Status:* Live Order Routing ACTIVE\n"
        f"━━━━━━━━━━━━━━━━━━\n"
        f"📱 *Market Live Trading Terminal*"
    )
    return _dispatch_alert_channels(
        msg,
        phone=phone,
        api_key=api_key,
        provider=provider,
        sync=sync,
        wa_enabled=wa_enabled,
        sms_enabled=sms_enabled,
        sms_phone=sms_phone,
    )


def send_live_trade_disconnected_alert(
    gateway: str,
    strategy: str,
    disconnected_time: Optional[str] = None,
    session_from: Optional[str] = None,
    session_to: Optional[str] = None,
    session_duration_str: Optional[str] = None,
    standby_started: Optional[str] = None,
    reason: Optional[str] = None,
    phone: Optional[str] = None,
    api_key: Optional[str] = None,
    provider: Optional[str] = None,
    sync: bool = False,
    account_name: Optional[str] = None,
    wa_enabled: Optional[bool] = None,
    sms_enabled: Optional[bool] = None,
    sms_phone: Optional[str] = None,
) -> Dict[str, Any]:
    """Dispatches a notification when the Live Trading Terminal disconnects & enters standby mode."""
    now_str = disconnected_time or datetime.now().strftime("%H:%M:%S")
    top_header = _format_account_top_header(gateway, account_name=account_name)
    gw_name = _format_gateway_name(gateway, account_name=account_name)

    session_block = ""
    if session_from and session_to:
        dur_txt = f" ({session_duration_str})" if session_duration_str else ""
        session_block = f"⏳ *Live Session Duration:* From {session_from} to {session_to} IST{dur_txt}\n"

    standby_time_str = standby_started or now_str
    reason_txt = f"ℹ️ *Reason:* {reason}\n" if reason else ""

    msg = (
        f"{top_header}\n"
        f"⏸️ *LIVE TRADE DISCONNECTED / STANDBY*\n"
        f"━━━━━━━━━━━━━━━━━━\n"
        f"🏦 *Broker:* {gw_name}\n"
        f"📈 *Strategy:* {strategy}\n"
        f"⏰ *Disconnected At:* {now_str} IST\n"
        f"{session_block}"
        f"💤 *Standby Mode:* Engine entered Standby mode at {standby_time_str} IST\n"
        f"{reason_txt}"
        f"━━━━━━━━━━━━━━━━━━\n"
        f"📱 *Market Live Trading Terminal*"
    )
    return _dispatch_alert_channels(
        msg,
        phone=phone,
        api_key=api_key,
        provider=provider,
        sync=sync,
        wa_enabled=wa_enabled,
        sms_enabled=sms_enabled,
        sms_phone=sms_phone,
    )


def send_trade_modification_alert(
    gateway: str,
    strategy: str,
    symbol: str,
    new_sl: Optional[float] = None,
    new_target: Optional[float] = None,
    current_ltp: Optional[float] = None,
    reason: Optional[str] = None,
    old_sl: Optional[float] = None,
    old_target: Optional[float] = None,
    trade_id: Optional[Any] = None,
    entry_price: Optional[float] = None,
    side: Optional[str] = None,
    quantity: Optional[int] = None,
    peak_gain_pct: Optional[float] = None,
    order_mode: Optional[str] = None,
    broker_synced: Optional[bool] = None,
    phone: Optional[str] = None,
    api_key: Optional[str] = None,
    provider: Optional[str] = None,
    sync: bool = False,
    account_name: Optional[str] = None,
    wa_enabled: Optional[bool] = None,
    sms_enabled: Optional[bool] = None,
    sms_phone: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Dispatches a WhatsApp / Mobile SMS alert whenever a live trade's Stop Loss (SL) and/or Target
    is dynamically updated (works for Angel One ROBO/OCO/CF, Kotak Neo, and Upstox).
    """
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    top_header = _format_account_top_header(gateway, account_name=account_name)
    gw_name = _format_gateway_name(gateway, account_name=account_name)

    sl_updated = new_sl is not None and (old_sl is None or abs(float(new_sl) - float(old_sl)) >= 0.01)
    tgt_updated = new_target is not None and (old_target is None or abs(float(new_target) - float(old_target)) >= 0.01)

    if order_mode and str(order_mode).upper() not in ("BO", "ROBO"):
        if sl_updated and tgt_updated:
            header = "⚡ *SL & TARGET UPDATED*"
        elif sl_updated:
            header = "🛡️ *STOP LOSS UPDATED*"
        elif tgt_updated:
            header = "🎯 *TARGET UPDATED*"
        else:
            header = "⚡ *TRADE LEVELS UPDATED*"
    else:
        if sl_updated and tgt_updated:
            header = "⚡ *SL & TARGET UPDATED (ROBO BRACKET ORDER MODIFIED)*"
        elif sl_updated:
            header = "🛡️ *STOP LOSS UPDATED (ROBO BRACKET ORDER MODIFIED)*"
        elif tgt_updated:
            header = "🎯 *TARGET UPDATED (ROBO BRACKET ORDER MODIFIED)*"
        else:
            header = "⚡ *ROBO BRACKET ORDER MODIFIED*"

    trade_id_text = f"🆔 *Trade:* #{trade_id}\n" if trade_id is not None else ""
    side_qty_bits = []
    if side:
        side_qty_bits.append(str(side).upper())
    if quantity:
        side_qty_bits.append(f"{int(quantity)} qty")
    pos_suffix = f" ({' • '.join(side_qty_bits)})" if side_qty_bits else ""
    entry_text = f"💵 *Entry Price:* ₹{float(entry_price):.2f}\n" if entry_price and float(entry_price) > 0 else ""

    def _pct_tag(val: float) -> str:
        if entry_price and float(entry_price) > 0:
            ep = float(entry_price)
            s_u = str(side or "LONG").upper()
            pct = ((val - ep) / ep * 100.0) if s_u in ("LONG", "BUY") else ((ep - val) / ep * 100.0)
            sign = "+" if pct >= 0 else ""
            return f" ({sign}{pct:.1f}%)"
        return ""

    if new_sl is not None:
        if old_sl is not None and abs(float(new_sl) - float(old_sl)) >= 0.01:
            sl_text = f"🛑 *Modified Stop Loss:* ₹{float(old_sl):.2f} ➔ ₹{float(new_sl):.2f}{_pct_tag(float(new_sl))}\n"
        else:
            sl_text = f"🛑 *Modified Stop Loss:* ₹{float(new_sl):.2f}{_pct_tag(float(new_sl))}\n"
    else:
        sl_text = ""

    if new_target is not None:
        if old_target is not None and abs(float(new_target) - float(old_target)) >= 0.01:
            tgt_text = f"🎯 *Modified Target:* ₹{float(old_target):.2f} ➔ ₹{float(new_target):.2f}{_pct_tag(float(new_target))}\n"
        else:
            tgt_text = f"🎯 *Modified Target:* ₹{float(new_target):.2f}{_pct_tag(float(new_target))}\n"
    else:
        tgt_text = ""

    ltp_text = f"📊 *Current LTP:* ₹{float(current_ltp):.2f}\n" if current_ltp else ""
    peak_text = f"📈 *Peak Gain:* +{float(peak_gain_pct):.1f}%\n" if peak_gain_pct is not None and float(peak_gain_pct) > 0 else ""
    reason_text = f"🏆 *Trigger:* {reason}\n" if reason else ""
    sync_text = ""
    if broker_synced is True:
        sync_text = "✅ *Broker Order:* Synced\n"
    elif broker_synced is False:
        sync_text = "⚠️ *Broker Order:* Local level updated (broker sync pending)\n"

    msg = (
        f"{top_header}\n"
        f"{header}\n"
        f"━━━━━━━━━━━━━━━━━━\n"
        f"🏦 *Broker:* {gw_name}\n"
        f"📈 *Strategy:* {strategy}\n"
        f"{trade_id_text}"
        f"🎯 *Symbol:* {symbol}{pos_suffix}\n"
        f"{entry_text}"
        f"{sl_text}"
        f"{tgt_text}"
        f"{ltp_text}"
        f"{peak_text}"
        f"{reason_text}"
        f"{sync_text}"
        f"⏰ *Time:* {now_str} IST\n"
        f"━━━━━━━━━━━━━━━━━━\n"
        f"📱 *Market Live Trading Terminal*"
    )
    return _dispatch_alert_channels(
        msg,
        phone=phone,
        api_key=api_key,
        provider=provider,
        sync=sync,
        wa_enabled=wa_enabled,
        sms_enabled=sms_enabled,
        sms_phone=sms_phone,
    )


def send_active_trade_periodic_update(
    gateway: str,
    strategy: str,
    symbol: str,
    side: str,
    quantity: int,
    entry_price: float,
    current_ltp: float,
    stop_loss: float,
    target: float,
    peak_gain_pct: float = 0.0,
    entry_time: Optional[str] = None,
    phone: Optional[str] = None,
    api_key: Optional[str] = None,
    provider: Optional[str] = None,
    sync: bool = False,
    account_name: Optional[str] = None,
    wa_enabled: Optional[bool] = None,
    sms_enabled: Optional[bool] = None,
    sms_phone: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Dispatches a structured progress update every 3 minutes while an active trade is open.
    Reports current LTP, unrealized P&L, duration, peak gain, and active SL/Target.
    """
    now_dt = datetime.now()
    now_str = now_dt.strftime("%H:%M:%S")
    top_header = _format_account_top_header(gateway, account_name=account_name)
    gw_name = _format_gateway_name(gateway, account_name=account_name)

    side_u = str(side).upper()
    side_emoji = "🟢" if side_u in ("LONG", "BUY") else "🔴"

    diff = (current_ltp - entry_price) if side_u in ("LONG", "BUY") else (entry_price - current_ltp)
    unrealized_pnl = diff * quantity
    unrealized_pct = (diff / entry_price * 100.0) if entry_price > 0 else 0.0

    pnl_sign = "+" if unrealized_pnl >= 0 else ""
    pnl_emoji = "📈 🟢" if unrealized_pnl >= 0 else "📉 🔴"

    dur_str = "Active"
    if entry_time:
        try:
            e_dt = datetime.strptime(str(entry_time), "%Y-%m-%d %H:%M:%S")
            dur_sec = (now_dt - e_dt).total_seconds()
            dur_str = format_duration(dur_sec)
        except Exception:
            try:
                e_dt = datetime.fromisoformat(str(entry_time))
                dur_sec = (now_dt - e_dt).total_seconds()
                dur_str = format_duration(dur_sec)
            except Exception:
                pass

    sl_pct = abs((stop_loss - entry_price) / entry_price * 100.0) if entry_price > 0 else 0.0
    sl_prefix = "+" if stop_loss >= entry_price else "-"
    tgt_pct = abs((target - entry_price) / entry_price * 100.0) if entry_price > 0 else 0.0

    msg = (
        f"{top_header}\n"
        f"📊 *LIVE TRADE UPDATE (EVERY 3 MINS)*\n"
        f"━━━━━━━━━━━━━━━━━━\n"
        f"🏦 *Broker:* {gw_name}\n"
        f"📈 *Strategy:* {strategy}\n"
        f"{side_emoji} *Position:* {side_u} {symbol} ({quantity} qty)\n"
        f"💵 *Entry Price:* ₹{entry_price:.2f}\n"
        f"📈 *Current LTP:* ₹{current_ltp:.2f}\n"
        f"{pnl_emoji} *Unrealized P&L:* {pnl_sign}₹{unrealized_pnl:,.2f} ({pnl_sign}{unrealized_pct:.1f}%)\n"
        f"🏆 *Peak Gain:* +{peak_gain_pct:.1f}%\n"
        f"🛑 *Current SL:* ₹{stop_loss:.2f} ({sl_prefix}{sl_pct:.1f}%)\n"
        f"🎯 *Current Target:* ₹{target:.2f} (+{tgt_pct:.1f}%)\n"
        f"⏱️ *Duration Open:* {dur_str}\n"
        f"⏰ *Time:* {now_str} IST\n"
        f"━━━━━━━━━━━━━━━━━━\n"
        f"📱 *Market Live Trading Terminal*"
    )
    return _dispatch_alert_channels(
        msg,
        phone=phone,
        api_key=api_key,
        provider=provider,
        sync=sync,
        wa_enabled=wa_enabled,
        sms_enabled=sms_enabled,
        sms_phone=sms_phone,
    )


def send_oi_rolling_option_periodic_update(
    gateway: str,
    strategy: str,
    underlying: str,
    underlying_ltp: float,
    oi_strength_str: str = "0%",
    ce_symbol: Optional[str] = None,
    ce_strike: Optional[Any] = None,
    ce_ltp: Optional[float] = None,
    ce_signal: Optional[str] = None,
    ce_score: Optional[int] = None,
    pe_symbol: Optional[str] = None,
    pe_strike: Optional[Any] = None,
    pe_ltp: Optional[float] = None,
    pe_signal: Optional[str] = None,
    pe_score: Optional[int] = None,
    active_oi_symbol: Optional[str] = None,
    active_oi_option_type: Optional[str] = None,
    expiry_display: Optional[str] = None,
    weekday_adj_label: Optional[str] = None,
    session_status: str = "LIVE ACTIVE",
    direction_mode: Optional[str] = None,
    active_trade_symbol: Optional[str] = None,
    interval_minutes: int = 2,
    phone: Optional[str] = None,
    api_key: Optional[str] = None,
    provider: Optional[str] = None,
    sync: bool = False,
    account_name: Optional[str] = None,
    wa_enabled: Optional[bool] = None,
    sms_enabled: Optional[bool] = None,
    sms_phone: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Dispatches a periodic WhatsApp / Mobile SMS update (default every 2 minutes) summarizing the
    current OI rolling option CE/PE instrument(s) tracked in Live Studio.
    """
    now_str = datetime.now().strftime("%H:%M:%S")
    top_header = _format_account_top_header(gateway, account_name=account_name)
    gw_name = _format_gateway_name(gateway, account_name=account_name)
    interval_val = max(1, int(interval_minutes or 2))

    meta_parts = []
    if expiry_display:
        meta_parts.append(f"Expiry: {expiry_display}")
    if weekday_adj_label:
        meta_parts.append(f"Adj: {weekday_adj_label}")
    if direction_mode:
        meta_parts.append(f"Dir: {str(direction_mode).upper()}")
    meta_line = f"📅 *Setup:* {' | '.join(meta_parts)}\n" if meta_parts else ""

    open_sym_u = str(active_trade_symbol or "").strip().upper()

    def _fmt_leg(label_icon: str, label_name: str, sym: Optional[str], stk: Optional[Any], ltp: Optional[float], sig: Optional[str], score: Optional[int]) -> str:
        if not sym:
            return ""
        sym_clean = str(sym).strip()
        active_tag = " ⚡[OPEN TRADE]" if (open_sym_u and sym_clean.upper() == open_sym_u) else ""
        stk_txt = f" ({stk} {label_name})" if stk is not None and str(stk).strip() != "" else ""
        detail_bits = []
        if ltp is not None and float(ltp) > 0:
            detail_bits.append(f"LTP: ₹{float(ltp):,.2f}")
        if sig:
            detail_bits.append(f"Sig: {str(sig).upper()}")
        if score is not None:
            detail_bits.append(f"Score: {int(score):+d}")
        detail_line = f"   └ {' | '.join(detail_bits)}\n" if detail_bits else ""
        return f"{label_icon} *{label_name}:* `{sym_clean}`{stk_txt}{active_tag}\n{detail_line}"

    ce_block = _fmt_leg("🟢", "CE", ce_symbol, ce_strike, ce_ltp, ce_signal, ce_score)
    pe_block = _fmt_leg("🔴", "PE", pe_symbol, pe_strike, pe_ltp, pe_signal, pe_score)

    oi_bias_line = ""
    if active_oi_symbol:
        opt_t = str(active_oi_option_type or "").strip().upper()
        opt_suffix = f" ({opt_t})" if opt_t else ""
        oi_bias_line = f"🎯 *OI Active Instrument:* `{str(active_oi_symbol).strip()}`{opt_suffix}\n"

    spot_str = f"₹{float(underlying_ltp):,.2f}" if underlying_ltp and float(underlying_ltp) > 0 else "N/A"
    und_name = str(underlying or "NIFTY").strip().upper()

    msg = (
        f"{top_header}\n"
        f"📡 *OI ROLLING OPTION UPDATE (EVERY {interval_val} MINS)*\n"
        f"━━━━━━━━━━━━━━━━━━\n"
        f"🏦 *Broker:* {gw_name} Live Studio\n"
        f"📈 *Strategy:* {strategy} ({session_status})\n"
        f"📊 *{und_name} Spot:* {spot_str} | *OI Strength:* {oi_strength_str or '0%'}\n"
        f"{meta_line}"
        f"{ce_block}"
        f"{pe_block}"
        f"{oi_bias_line}"
        f"⏰ *Time:* {now_str} IST\n"
        f"━━━━━━━━━━━━━━━━━━\n"
        f"📱 *Market Live Trading Terminal*"
    )
    return _dispatch_alert_channels(
        msg,
        phone=phone,
        api_key=api_key,
        provider=provider,
        sync=sync,
        wa_enabled=wa_enabled,
        sms_enabled=sms_enabled,
        sms_phone=sms_phone,
    )


def send_standby_summary_alert(
    gateway: str,
    strategy: str,
    standby_from: str,
    standby_to: str,
    duration_str: str,
    status: str = "In Standby Mode",
    phone: Optional[str] = None,
    api_key: Optional[str] = None,
    provider: Optional[str] = None,
    sync: bool = True,
    account_name: Optional[str] = None,
    wa_enabled: Optional[bool] = None,
    sms_enabled: Optional[bool] = None,
    sms_phone: Optional[str] = None,
) -> Dict[str, Any]:
    """Sends an on-demand summary of the engine standby mode interval."""
    top_header = _format_account_top_header(gateway, account_name=account_name)
    gw_name = _format_gateway_name(gateway, account_name=account_name)
    msg = (
        f"{top_header}\n"
        f"💤 *LIVE TERMINAL STANDBY REPORT*\n"
        f"━━━━━━━━━━━━━━━━━━\n"
        f"🏦 *Broker:* {gw_name}\n"
        f"📈 *Strategy:* {strategy}\n"
        f"⏰ *Standby Window:* From {standby_from} to {standby_to} IST\n"
        f"⏳ *Total Standby Duration:* {duration_str}\n"
        f"⚡ *Current Status:* {status}\n"
        f"━━━━━━━━━━━━━━━━━━\n"
        f"📱 *Market Live Trading Terminal*"
    )
    return _dispatch_alert_channels(
        msg,
        phone=phone,
        api_key=api_key,
        provider=provider,
        sync=sync,
        wa_enabled=wa_enabled,
        sms_enabled=sms_enabled,
        sms_phone=sms_phone,
    )


def send_test_whatsapp_alert(
    phone: Optional[str] = None,
    api_key: Optional[str] = None,
    provider: Optional[str] = None,
    gateway: Optional[str] = None,
    account_name: Optional[str] = None,
) -> Dict[str, Any]:
    """Sends an immediate test message to verify WhatsApp connectivity."""
    target_phone = phone or DEFAULT_WHATSAPP_PHONE
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    top_line = f"{_format_account_top_header(gateway, account_name=account_name)}\n" if gateway else ""
    broker_line = f"🏦 *Broker:* {_format_gateway_name(gateway, account_name=account_name)}\n" if gateway else ""
    test_msg = (
        f"{top_line}"
        f"🧪 *TEST ALERT: Market Live Trading Studio*\n"
        f"━━━━━━━━━━━━━━━━━━\n"
        f"{broker_line}"
        f"✅ WhatsApp notifications are successfully connected!\n"
        f"📱 *Recipient:* {target_phone}\n"
        f"⏰ *Timestamp:* {now_str} IST\n"
        f"🚀 You will receive instant live trade trigger alerts here.\n"
        f"━━━━━━━━━━━━━━━━━━"
    )
    return send_whatsapp_message(test_msg, phone=target_phone, api_key=api_key, provider=provider, sync=True)

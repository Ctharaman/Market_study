"""
Windows Phone Link SMS Notification Service for Live Trading Triggers
---------------------------------------------------------------------
Sends normal mobile SMS alerts via the locally running Windows "Phone Link" app
(Microsoft.YourPhone / PhoneExperienceHost.exe) using Windows UI Automation
(UIAutomationClient via PowerShell — zero extra pip dependencies).

Mirrors all trade notifications designed for WhatsApp alerts:
- Live Trade Entry Triggers
- Live Trade Exit Completions
- Stop Loss / Target Modifications
- 3-Minute Active Trade Progress Updates
- 2-Minute OI Rolling CE/PE Updates
- Emergency Square Off Alerts
- Live Connected / Disconnected & Standby Reports
- Instant Test SMS Alerts

Non-blocking / Background:
Outgoing SMS alerts run in a daemon thread by default and serialize on the
shared desktop UI lock so WhatsApp Desktop and Phone Link never fight over
Windows focus. After sending, focus automatically returns to Live Studio.
"""

from __future__ import annotations

import base64
import json
import logging
import os
import re
import subprocess
import threading
import time
from datetime import datetime
from typing import Any, Dict, Optional

from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger(__name__)

DEFAULT_SMS_PHONE = "+919884123987"
DEFAULT_SMS_RETURN_DELAY_SECONDS = 1.5
DEFAULT_SMS_TIMEOUT_SECONDS = 25.0

_RUNTIME_SMS_CONFIG: Dict[str, Any] = {
    "mirror_active": False,
    "enabled": None,
    "phone": None,
}
_RUNTIME_SMS_LOCK = threading.Lock()
_FALLBACK_SMS_LOCK = threading.Lock()


def normalize_sms_phone(phone: Optional[str]) -> str:
    """Normalizes a phone number into international format (defaults to +919884123987)."""
    raw = str(phone or "").strip()
    if not raw:
        return DEFAULT_SMS_PHONE
    cleaned = re.sub(r"[\s\-()]+", "", raw)
    if not cleaned:
        return DEFAULT_SMS_PHONE
    if not cleaned.startswith("+"):
        digits = re.sub(r"\D", "", cleaned)
        if len(digits) == 10:
            return f"+91{digits}"
        if digits.startswith("91") and len(digits) == 12:
            return f"+{digits}"
        if digits:
            return f"+{digits}"
        return DEFAULT_SMS_PHONE
    return cleaned


def set_sms_runtime_config(
    enabled: Optional[bool] = None,
    phone: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Syncs Live Studio sidebar SMS settings into process-level runtime state so
    background engine alerts (LiveTradeEngine) also mirror to Phone Link SMS.
    """
    with _RUNTIME_SMS_LOCK:
        if enabled is not None:
            _RUNTIME_SMS_CONFIG["enabled"] = bool(enabled)
            _RUNTIME_SMS_CONFIG["mirror_active"] = bool(enabled)
        if phone is not None:
            cleaned = str(phone).strip()
            _RUNTIME_SMS_CONFIG["phone"] = normalize_sms_phone(cleaned) if cleaned else None
        return dict(_RUNTIME_SMS_CONFIG)


def is_sms_mirror_active() -> bool:
    """Returns True when Live Studio has activated runtime SMS mirroring."""
    with _RUNTIME_SMS_LOCK:
        return bool(_RUNTIME_SMS_CONFIG.get("mirror_active", False))


def get_sms_config() -> Dict[str, Any]:
    """Retrieves Mobile SMS (Phone Link) configuration from runtime state, env, or defaults."""
    env_phone = os.getenv("SMS_PHONE", DEFAULT_SMS_PHONE).strip() or DEFAULT_SMS_PHONE
    env_enabled = os.getenv("SMS_ENABLED", "True").strip().lower() in ("1", "true", "yes", "on")
    provider = os.getenv("SMS_PROVIDER", "phone_link").strip().lower() or "phone_link"
    try:
        return_delay = float(
            os.getenv("SMS_RETURN_DELAY_SECONDS", str(DEFAULT_SMS_RETURN_DELAY_SECONDS))
        )
    except Exception:
        return_delay = DEFAULT_SMS_RETURN_DELAY_SECONDS

    with _RUNTIME_SMS_LOCK:
        rt_enabled = _RUNTIME_SMS_CONFIG.get("enabled")
        rt_phone = _RUNTIME_SMS_CONFIG.get("phone")

    effective_enabled = env_enabled if rt_enabled is None else bool(rt_enabled)
    effective_phone = normalize_sms_phone(rt_phone or env_phone)

    return {
        "enabled": effective_enabled,
        "phone": effective_phone,
        "provider": provider,
        "return_delay_seconds": max(0.0, return_delay),
    }


def format_alert_for_sms(message: str) -> str:
    """
    Converts a WhatsApp-formatted trade alert into crisp, GSM-7-friendly plain mobile SMS text
    while preserving 100% of the alert's trading details.
    """
    if not message:
        return ""

    text = str(message)
    # Replace common trading symbols with clean ASCII equivalents for GSM-7 SMS
    replacements = {
        "₹": "Rs.",
        "➔": "->",
        "→": "->",
        "•": "|",
        "└": "-",
        "—": "-",
        "–": "-",
        "\u200b": "",
        "\ufe0f": "",
    }
    for src, dst in replacements.items():
        text = text.replace(src, dst)

    # Remove WhatsApp decorative divider lines (e.g. ━━━━━━━━━━)
    lines = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if re.fullmatch(r"[━─═\-_=]+", line):
            continue
        # Strip WhatsApp *bold* and `code` formatting
        line = re.sub(r"\*([^*\n]+)\*", r"\1", line)
        line = line.replace("`", "")
        # Remove non-ASCII characters (emojis etc.) so carriers deliver as compact GSM-7 SMS
        line = re.sub(r"[^\x20-\x7E]", "", line)
        # Collapse extra spaces left after stripping leading emojis
        line = re.sub(r"\s{2,}", " ", line).strip()
        if line:
            lines.append(line)

    return "\n".join(lines)


def _get_shared_desktop_lock() -> threading.Lock:
    """Shares the desktop UI lock with whatsapp_notifier so desktop apps never collide."""
    try:
        from app.notification.whatsapp_notifier import _LOCAL_DESKTOP_LOCK
        return _LOCAL_DESKTOP_LOCK
    except Exception:
        return _FALLBACK_SMS_LOCK


def _capture_foreground_window() -> tuple[Optional[int], str]:
    """Captures the currently focused Win32 window (hwnd, title) before automation."""
    if os.name != "nt":
        return None, ""
    try:
        import ctypes
        from app.notification.whatsapp_notifier import _get_window_title

        user32 = ctypes.windll.user32
        hwnd = int(user32.GetForegroundWindow() or 0) or None
        title = _get_window_title(user32, hwnd) if hwnd else ""
        return hwnd, title
    except Exception:
        return None, ""


def _restore_streamlit_window(prev_hwnd: Optional[int], prev_title: str) -> bool:
    """Restores focus back to the Streamlit Live Studio window after Phone Link SMS."""
    if os.name != "nt":
        return False
    try:
        from app.notification.whatsapp_notifier import _switch_back_to_streamlit_window

        return bool(_switch_back_to_streamlit_window(prev_hwnd=prev_hwnd, prev_title=prev_title))
    except Exception as e:
        logger.debug("Could not restore Streamlit window after Phone Link SMS: %s", e)
        return False


_PHONE_LINK_STATUS_PS = r"""
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName UIAutomationClient
Add-Type -AssemblyName UIAutomationTypes

$result = [ordered]@{
    running = $false
    connected = $false
    status_text = 'Not Running'
    device_name = ''
}

$root = [System.Windows.Automation.AutomationElement]::RootElement
$win = $root.FindFirst(
    [System.Windows.Automation.TreeScope]::Children,
    (New-Object System.Windows.Automation.PropertyCondition(
        [System.Windows.Automation.AutomationElement]::NameProperty, 'Phone Link'
    ))
)

if ($null -ne $win) {
    $result.running = $true
    $statusEl = $win.FindFirst(
        [System.Windows.Automation.TreeScope]::Descendants,
        (New-Object System.Windows.Automation.PropertyCondition(
            [System.Windows.Automation.AutomationElement]::AutomationIdProperty, 'ConnectivityStatusTextBlock'
        ))
    )
    if ($null -ne $statusEl) {
        $stText = [string]$statusEl.Current.Name
        $result.status_text = $stText
        if ($stText -match 'Connected') { $result.connected = $true }
    } else {
        $result.status_text = 'Open'
        $result.connected = $true
    }
    $devEl = $win.FindFirst(
        [System.Windows.Automation.TreeScope]::Descendants,
        (New-Object System.Windows.Automation.PropertyCondition(
            [System.Windows.Automation.AutomationElement]::AutomationIdProperty, 'PhoneNameTextBlock'
        ))
    )
    if ($null -ne $devEl) {
        $result.device_name = [string]$devEl.Current.Name
    }
}

$result | ConvertTo-Json -Compress
"""


_PHONE_LINK_SEND_PS = r"""
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName UIAutomationClient
Add-Type -AssemblyName UIAutomationTypes

Add-Type @"
using System;
using System.Runtime.InteropServices;
public class PhoneLinkWin32 {
    [DllImport("user32.dll")] public static extern bool SetForegroundWindow(IntPtr hWnd);
    [DllImport("user32.dll")] public static extern bool ShowWindow(IntPtr hWnd, int nCmdShow);
    [DllImport("user32.dll")] public static extern bool IsIconic(IntPtr hWnd);
    [DllImport("user32.dll")] public static extern bool BringWindowToTop(IntPtr hWnd);
    [DllImport("user32.dll")] public static extern void keybd_event(byte bVk, byte bScan, uint dwFlags, UIntPtr dwExtraInfo);
}
"@

$phone = [System.Text.Encoding]::UTF8.GetString([System.Convert]::FromBase64String($env:PL_SMS_PHONE_B64))
$body  = [System.Text.Encoding]::UTF8.GetString([System.Convert]::FromBase64String($env:PL_SMS_BODY_B64))
$phoneDigits = ($phone -replace '\D', '')
$last10 = if ($phoneDigits.Length -ge 10) { $phoneDigits.Substring($phoneDigits.Length - 10) } else { $phoneDigits }

function Find-PhoneLinkWindow {
    $root = [System.Windows.Automation.AutomationElement]::RootElement
    return $root.FindFirst(
        [System.Windows.Automation.TreeScope]::Children,
        (New-Object System.Windows.Automation.PropertyCondition(
            [System.Windows.Automation.AutomationElement]::NameProperty, 'Phone Link'
        ))
    )
}

function Find-ByAid($parent, $aid) {
    return $parent.FindFirst(
        [System.Windows.Automation.TreeScope]::Descendants,
        (New-Object System.Windows.Automation.PropertyCondition(
            [System.Windows.Automation.AutomationElement]::AutomationIdProperty, $aid
        ))
    )
}

function Ensure-PhoneLinkVisible($win, [bool]$bringToFront) {
    $hwnd = [IntPtr]$win.Current.NativeWindowHandle
    if ($hwnd -ne [IntPtr]::Zero) {
        if ([PhoneLinkWin32]::IsIconic($hwnd)) {
            [PhoneLinkWin32]::ShowWindow($hwnd, 9) | Out-Null
            Start-Sleep -Milliseconds 300
        } else {
            [PhoneLinkWin32]::ShowWindow($hwnd, 5) | Out-Null
        }
        if ($bringToFront) {
            [PhoneLinkWin32]::keybd_event(0x12, 0, 0, [UIntPtr]::Zero)
            [PhoneLinkWin32]::keybd_event(0x12, 0, 2, [UIntPtr]::Zero)
            [PhoneLinkWin32]::BringWindowToTop($hwnd) | Out-Null
            [PhoneLinkWin32]::SetForegroundWindow($hwnd) | Out-Null
            Start-Sleep -Milliseconds 200
        }
    }
}

$win = Find-PhoneLinkWindow
if ($null -eq $win) {
    Start-Process "ms-phone:"
    for ($i = 0; $i -lt 32; $i++) {
        Start-Sleep -Milliseconds 250
        $win = Find-PhoneLinkWindow
        if ($null -ne $win) { break }
    }
}
if ($null -eq $win) {
    @{ success = $false; error = 'Phone Link window could not be found or launched.' } | ConvertTo-Json -Compress
    exit 0
}

Ensure-PhoneLinkVisible $win $true

$deviceName = ''
$devEl = Find-ByAid $win 'PhoneNameTextBlock'
if ($null -ne $devEl) { $deviceName = [string]$devEl.Current.Name }

$connEl = Find-ByAid $win 'ConnectivityStatusTextBlock'
if ($null -ne $connEl) {
    $connText = [string]$connEl.Current.Name
    if ($connText -match 'Disconnected|Offline|Check your phone') {
        @{ success = $false; error = "Phone Link is not connected ($connText). Open Link to Windows on your phone."; device = $deviceName } | ConvertTo-Json -Compress
        exit 0
    }
}

# 1. Switch to Messages tab
$msgTab = Find-ByAid $win 'MessagingNodeAutomationId'
if ($null -ne $msgTab) {
    try {
        $sel = $msgTab.GetCurrentPattern([System.Windows.Automation.SelectionItemPattern]::Pattern)
        if (-not $sel.Current.IsSelected) {
            $sel.Select()
            Start-Sleep -Milliseconds 500
        }
    } catch {}
}

# 2. Click New Message button
$newBtn = $null
for ($i = 0; $i -lt 12; $i++) {
    $newBtn = Find-ByAid $win 'NewMessageButton'
    if ($null -ne $newBtn) { break }
    Start-Sleep -Milliseconds 250
}
if ($null -eq $newBtn) {
    @{ success = $false; error = 'Phone Link New Message button not found. Ensure Messages are enabled in Phone Link.' } | ConvertTo-Json -Compress
    exit 0
}
$newBtn.GetCurrentPattern([System.Windows.Automation.InvokePattern]::Pattern).Invoke()
Start-Sleep -Milliseconds 500

# 3. Locate the 'To' Edit box and enter the phone number
$toCond = New-Object System.Windows.Automation.AndCondition(
    (New-Object System.Windows.Automation.PropertyCondition(
        [System.Windows.Automation.AutomationElement]::ControlTypeProperty,
        [System.Windows.Automation.ControlType]::Edit
    )),
    (New-Object System.Windows.Automation.PropertyCondition(
        [System.Windows.Automation.AutomationElement]::NameProperty, 'To'
    ))
)
$toBox = $null
for ($i = 0; $i -lt 12; $i++) {
    $toBox = $win.FindFirst([System.Windows.Automation.TreeScope]::Descendants, $toCond)
    if ($null -ne $toBox) { break }
    Start-Sleep -Milliseconds 200
}
if ($null -eq $toBox) {
    @{ success = $false; error = 'Phone Link recipient (To) field not found.' } | ConvertTo-Json -Compress
    exit 0
}

$toVp = $toBox.GetCurrentPattern([System.Windows.Automation.ValuePattern]::Pattern)
$toVp.SetValue($phone)

# 4. Pick matching contact suggestion by digits, or press Enter for unsaved numbers
$picked = $null
$pickedName = ''
$listItemCond = New-Object System.Windows.Automation.PropertyCondition(
    [System.Windows.Automation.AutomationElement]::ControlTypeProperty,
    [System.Windows.Automation.ControlType]::ListItem
)
for ($attempt = 0; $attempt -lt 12; $attempt++) {
    Start-Sleep -Milliseconds 250
    $items = $win.FindAll([System.Windows.Automation.TreeScope]::Descendants, $listItemCond)
    foreach ($it in $items) {
        $nm = [string]$it.Current.Name
        if ($nm -match '^Conversation with|^Message from|^Conversation separator') { continue }
        $itemDigits = ($nm -replace '\D', '')
        if ($last10 -and $itemDigits -and $itemDigits.Contains($last10)) {
            $picked = $it
            $pickedName = $nm
            break
        }
    }
    if ($null -ne $picked) { break }
}

if ($null -ne $picked) {
    try {
        $picked.GetCurrentPattern([System.Windows.Automation.InvokePattern]::Pattern).Invoke()
    } catch {
        $picked.GetCurrentPattern([System.Windows.Automation.SelectionItemPattern]::Pattern).Select()
    }
    Start-Sleep -Milliseconds 800
} else {
    # Unsaved number: Phone Link expects ENTER in the To field
    Ensure-PhoneLinkVisible $win $true
    try { $toBox.SetFocus() } catch {}
    Start-Sleep -Milliseconds 150
    [PhoneLinkWin32]::keybd_event(0x0D, 0, 0, [UIntPtr]::Zero)
    Start-Sleep -Milliseconds 50
    [PhoneLinkWin32]::keybd_event(0x0D, 0, 2, [UIntPtr]::Zero)
    Start-Sleep -Milliseconds 800
}

# Wait briefly for conversation pane transition to complete so InputTextBox is live and focusable
for ($w = 0; $w -lt 10; $w++) {
    $stillTo = $win.FindFirst([System.Windows.Automation.TreeScope]::Descendants, $toCond)
    if ($null -eq $stillTo) { break }
    Start-Sleep -Milliseconds 150
}

# 5. Locate live message input box and populate message text (with retries across view transition)
$inp = $null
$populated = $false
for ($tryIdx = 0; $tryIdx -lt 6; $tryIdx++) {
    $inp = Find-ByAid $win 'InputTextBox'
    if ($null -ne $inp -and $inp.Current.IsEnabled -and (-not $inp.Current.IsOffscreen)) {
        try {
            $inpVp = $inp.GetCurrentPattern([System.Windows.Automation.ValuePattern]::Pattern)
            try { $inp.SetFocus() } catch {}
            Start-Sleep -Milliseconds 120
            $inpVp.SetValue($body)
            Start-Sleep -Milliseconds 250
            if ($inpVp.Current.Value) {
                $populated = $true
                break
            }
        } catch {}
    }
    Ensure-PhoneLinkVisible $win $true
    Start-Sleep -Milliseconds 300
}

if ($null -eq $inp) {
    @{ success = $false; error = 'Phone Link message input box not found after selecting recipient.' } | ConvertTo-Json -Compress
    exit 0
}

if (-not $populated) {
    @{ success = $false; error = 'Failed to populate SMS text into Phone Link message box.' } | ConvertTo-Json -Compress
    exit 0
}

# 6. Wait for Send button to enable and invoke it
$sendBtn = $null
$sendEnabled = $false
for ($i = 0; $i -lt 12; $i++) {
    $sendBtn = Find-ByAid $win 'SendMessageButton'
    if ($null -ne $sendBtn -and $sendBtn.Current.IsEnabled) {
        $sendEnabled = $true
        break
    }
    Start-Sleep -Milliseconds 200
}

if (-not $sendEnabled) {
    @{ success = $false; error = 'Phone Link Send button remained disabled (verify recipient and SIM connection).'; input_name = [string]$inp.Current.Name } | ConvertTo-Json -Compress
    exit 0
}

$inputName = [string]$inp.Current.Name
$sendBtn.GetCurrentPattern([System.Windows.Automation.InvokePattern]::Pattern).Invoke()
Start-Sleep -Milliseconds 400

@{
    success = $true
    provider = 'phone_link'
    phone = $phone
    device = $deviceName
    matched_contact = $pickedName
    composer_label = $inputName
    chars = $body.Length
} | ConvertTo-Json -Compress
"""


def _run_powershell_json(
    script: str,
    env_extra: Optional[Dict[str, str]] = None,
    timeout_seconds: float = DEFAULT_SMS_TIMEOUT_SECONDS,
) -> Dict[str, Any]:
    """Runs a Windows PowerShell snippet and parses its final JSON line."""
    if os.name != "nt":
        return {"success": False, "error": "Windows Phone Link SMS is only supported on Windows."}

    env = os.environ.copy()
    if env_extra:
        env.update(env_extra)

    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", script],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            timeout=timeout_seconds,
            creationflags=creationflags,
        )
    except subprocess.TimeoutExpired:
        return {"success": False, "error": f"Phone Link automation timed out after {timeout_seconds:.0f}s."}
    except Exception as e:
        return {"success": False, "error": str(e)}

    stdout = (proc.stdout or "").strip()
    stderr = (proc.stderr or "").strip()
    for line in reversed(stdout.splitlines()):
        candidate = line.strip()
        if candidate.startswith("{") and candidate.endswith("}"):
            try:
                return json.loads(candidate)
            except Exception:
                pass

    return {
        "success": False,
        "error": stderr or stdout or f"PowerShell exited with code {proc.returncode}",
        "returncode": proc.returncode,
    }


def check_phone_link_status(timeout_seconds: float = 8.0) -> Dict[str, Any]:
    """Checks whether Windows Phone Link is running and connected to the mobile device."""
    res = _run_powershell_json(_PHONE_LINK_STATUS_PS, timeout_seconds=timeout_seconds)
    if "running" not in res:
        return {
            "running": False,
            "connected": False,
            "status_text": res.get("error", "Unavailable"),
            "device_name": "",
        }
    return res


def _send_via_phone_link(
    phone: str,
    text: str,
    return_delay_seconds: Optional[float] = None,
    timeout_seconds: float = DEFAULT_SMS_TIMEOUT_SECONDS,
) -> Dict[str, Any]:
    """
    Sends an SMS through the local Windows Phone Link app via UI Automation,
    then restores focus to the Streamlit Live Studio window.
    """
    target_phone = normalize_sms_phone(phone)
    if return_delay_seconds is None:
        return_delay_seconds = get_sms_config().get(
            "return_delay_seconds", DEFAULT_SMS_RETURN_DELAY_SECONDS
        )
    return_delay_seconds = max(0.0, float(return_delay_seconds))

    phone_b64 = base64.b64encode(target_phone.encode("utf-8")).decode("ascii")
    body_b64 = base64.b64encode(text.encode("utf-8")).decode("ascii")

    lock = _get_shared_desktop_lock()
    try:
        with lock:
            prev_hwnd, prev_title = _capture_foreground_window()
            res = _run_powershell_json(
                _PHONE_LINK_SEND_PS,
                env_extra={
                    "PL_SMS_PHONE_B64": phone_b64,
                    "PL_SMS_BODY_B64": body_b64,
                },
                timeout_seconds=timeout_seconds,
            )
            if return_delay_seconds > 0:
                time.sleep(return_delay_seconds)
            returned_to_streamlit = _restore_streamlit_window(prev_hwnd, prev_title)

        res.setdefault("provider", "phone_link")
        res.setdefault("phone", target_phone)
        res["returned_to_streamlit"] = returned_to_streamlit

        if res.get("success"):
            logger.info("Mobile SMS alert dispatched via Phone Link to %s (%d chars)", target_phone, len(text))
        else:
            logger.warning("Phone Link SMS failed for %s: %s", target_phone, res.get("error"))
        return res
    except Exception as e:
        logger.error("Unexpected Phone Link SMS error: %s", e)
        return {"success": False, "provider": "phone_link", "phone": target_phone, "error": str(e)}


def send_sms_message(
    message: str,
    phone: Optional[str] = None,
    sync: bool = False,
    format_for_sms: bool = True,
    force_enabled: bool = False,
) -> Dict[str, Any]:
    """
    Sends a normal mobile SMS message via the Windows Phone Link app.
    Runs asynchronously in a daemon thread by default so it never blocks live trading.
    """
    cfg = get_sms_config()
    target_phone = normalize_sms_phone(phone or cfg["phone"] or DEFAULT_SMS_PHONE)

    if not force_enabled and not cfg["enabled"]:
        logger.debug("Mobile SMS alerts are disabled in config (SMS_ENABLED=False).")
        return {"success": False, "reason": "disabled", "provider": "phone_link", "phone": target_phone}

    sms_text = format_alert_for_sms(message) if format_for_sms else str(message or "").strip()
    if not sms_text:
        return {"success": False, "reason": "empty_message", "provider": "phone_link", "phone": target_phone}

    def _execute() -> Dict[str, Any]:
        return _send_via_phone_link(target_phone, sms_text)

    if sync:
        return _execute()

    thread = threading.Thread(target=_execute, daemon=True, name="PhoneLinkSMSThread")
    thread.start()
    return {
        "success": True,
        "status": "dispatched_async",
        "phone": target_phone,
        "provider": "phone_link",
    }


def send_test_sms_alert(
    phone: Optional[str] = None,
    gateway: Optional[str] = None,
    account_name: Optional[str] = None,
) -> Dict[str, Any]:
    """Sends an immediate test mobile SMS via Phone Link to verify connectivity."""
    from app.notification.whatsapp_notifier import _format_account_top_header, _format_gateway_name

    target_phone = normalize_sms_phone(phone or get_sms_config().get("phone") or DEFAULT_SMS_PHONE)
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    top_line = f"{_format_account_top_header(gateway, account_name=account_name)}\n" if gateway else ""
    broker_line = f"Broker: {_format_gateway_name(gateway, account_name=account_name)}\n" if gateway else ""
    test_msg = (
        f"{top_line}"
        f"TEST SMS ALERT: Market Live Trading Studio\n"
        f"{broker_line}"
        f"Mobile SMS notifications via Windows Phone Link are connected!\n"
        f"Recipient: {target_phone}\n"
        f"Timestamp: {now_str} IST\n"
        f"You will receive instant live trade trigger SMS alerts here."
    )
    return send_sms_message(
        test_msg,
        phone=target_phone,
        sync=True,
        format_for_sms=True,
        force_enabled=True,
    )

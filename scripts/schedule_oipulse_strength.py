"""
OI Pulse Live Strength Scheduler
---------------------------------
Schedules periodic extraction of Row 1 (Strength, LTP, Time, Date)
from the active OI Pulse session running in Chrome (port 9222).

Inserts extracted records into SQLite Database:
- Database: data/backtest.db
- Table:    oi_strength (Columns: id, Date, Time, LTP, Strength, Trigger_Time)

Trigger Schedule:
- Runs every `batchTime` minutes (configurable, e.g. 1 min or 3 mins).
- Fires precisely at `hh:mm:10` (every 10th second after interval close).
  Example (batchTime = 1m): 00:45:10, 00:46:10, 00:47:10 ...
  Example (batchTime = 3m): 00:45:10, 00:48:10, 00:51:10 ...

Usage:
    python scripts/schedule_oipulse_strength.py --batch 3     # 3-minute interval at :10s
    python scripts/schedule_oipulse_strength.py --batch 1     # 1-minute interval at :10s
    python scripts/schedule_oipulse_strength.py --once        # Run once immediately and exit
"""

import sys
import os
import time
import json
import socket
import shutil
import subprocess
import sqlite3
import argparse
import ctypes
import threading
import urllib.request
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional, Dict, Any, Tuple, List

try:
    import websocket
    _HAS_WEBSOCKET = True
except ImportError:
    websocket = None
    _HAS_WEBSOCKET = False

DEBUG_PORT = 9222
DEBUG_ADDRESS = f"127.0.0.1:{DEBUG_PORT}"
OIPULSE_SIGNIN_URL = "https://oipulse.com/signin/"
OIPULSE_TRENDING_OI_URL = "https://oipulse.com/app/options-analysis/trending-oi"
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_DB_PATH = DATA_DIR / "backtest.db"
ACTIVE_INDEX_FILE = DATA_DIR / "oipulse_active_index.json"
HEARTBEATS_FILE = DATA_DIR / "terminal_heartbeats.json"
TERMINAL_STATE_FILE = DATA_DIR / "live_terminal_state.json"
SAVED_STRATEGIES_FILE = DATA_DIR / "saved_strategies.json"
_THREAD_NAME = "OIPulseSchedulerWorker"
_SCHEDULER_STOP_EVENT = threading.Event()
_LAST_CHROME_LAUNCH_TIME = 0.0
_LAST_ACTIVE_INDEX_WRITE_TS = 0.0
_LAST_ACTIVE_INDEX_KEY: Optional[Tuple[str, str]] = None
NIFTY_LTP_MIN = 10000.0
NIFTY_LTP_MAX = 45000.0
SENSEX_LTP_MIN = 50000.0


def normalize_oipulse_index(value: Optional[str] = None, strategy_name: Optional[str] = None) -> str:
    """Normalizes any underlying/strategy string strictly to 'SENSEX' or 'NIFTY'."""
    val_u = str(value or "").strip().upper()
    strat_u = str(strategy_name or "").strip().upper()
    if "SENSEX" in val_u or "SENSEX" in strat_u:
        return "SENSEX"
    return "NIFTY"


def resolve_strategy_underlying(strategy_name: Optional[str], data_dir: Path = DATA_DIR) -> str:
    """Resolves a Live Studio strategy name to its underlying index ('NIFTY' or 'SENSEX')."""
    sname = str(strategy_name or "").strip()
    if not sname:
        return "NIFTY"
    if "SENSEX" in sname.upper():
        return "SENSEX"
    strat_file = data_dir / "saved_strategies.json"
    if strat_file.exists():
        try:
            with open(strat_file, "r", encoding="utf-8") as f:
                all_strats = json.load(f)
            if isinstance(all_strats, dict) and sname in all_strats:
                inst = all_strats[sname].get("instrument", {}) if isinstance(all_strats[sname], dict) else {}
                und = str(inst.get("underlying") or inst.get("symbol") or "").strip().upper()
                if "SENSEX" in und:
                    return "SENSEX"
                if und:
                    return "NIFTY"
        except Exception:
            pass
    return "NIFTY"


def set_active_oipulse_index(
    underlying: Optional[str],
    strategy_name: str = "",
    source: str = "live_studio",
    data_dir: Path = DATA_DIR,
) -> str:
    """
    Records the active underlying index ('NIFTY' or 'SENSEX') selected in Live Studio so the
    background OI Pulse scheduler refreshes ONLY the active index's Trending OI page silently.
    """
    global _LAST_ACTIVE_INDEX_WRITE_TS, _LAST_ACTIVE_INDEX_KEY

    norm_idx = normalize_oipulse_index(underlying, strategy_name=strategy_name)
    ActiveSchedulerConfig.active_index = norm_idx
    ActiveSchedulerConfig.active_strategy = str(strategy_name or "").strip()

    now_ts = time.time()
    key = (norm_idx, ActiveSchedulerConfig.active_strategy)
    target_file = data_dir / "oipulse_active_index.json"
    if (
        data_dir == DATA_DIR
        and _LAST_ACTIVE_INDEX_KEY == key
        and target_file.exists()
        and (now_ts - _LAST_ACTIVE_INDEX_WRITE_TS) < 30.0
    ):
        return norm_idx

    payload = {
        "index": norm_idx,
        "strategy": ActiveSchedulerConfig.active_strategy,
        "source": source,
        "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "ts": now_ts,
    }
    try:
        data_dir.mkdir(parents=True, exist_ok=True)
        tmp_path = target_file.with_suffix(".tmp")
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        tmp_path.replace(target_file)
        if data_dir == DATA_DIR:
            _LAST_ACTIVE_INDEX_WRITE_TS = now_ts
            _LAST_ACTIVE_INDEX_KEY = key
    except Exception:
        pass
    return norm_idx


def get_active_oipulse_index(data_dir: Path = DATA_DIR) -> str:
    """
    Determines the single active index ('NIFTY' or 'SENSEX') currently used by Live Studio:
      1. data/oipulse_active_index.json (written by Live Studio on strategy selection/render)
      2. ActiveSchedulerConfig.active_index (in-memory)
      3. data/terminal_heartbeats.json -> live.strategy
      4. data/live_terminal_state.json -> last_strategy
      5. Fallback: 'NIFTY'
    """
    active_file = data_dir / "oipulse_active_index.json"
    if active_file.exists():
        try:
            with open(active_file, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict) and data.get("index"):
                return normalize_oipulse_index(data.get("index"), data.get("strategy"))
        except Exception:
            pass

    mem_idx = getattr(ActiveSchedulerConfig, "active_index", None)
    if mem_idx:
        return normalize_oipulse_index(mem_idx)

    hb_file = data_dir / "terminal_heartbeats.json"
    if hb_file.exists():
        try:
            with open(hb_file, "r", encoding="utf-8") as f:
                hb = json.load(f)
            live_entry = hb.get("live", {}) if isinstance(hb, dict) else {}
            if isinstance(live_entry, dict) and live_entry.get("strategy"):
                return resolve_strategy_underlying(live_entry.get("strategy"), data_dir=data_dir)
        except Exception:
            pass

    state_file = data_dir / "live_terminal_state.json"
    if state_file.exists():
        try:
            with open(state_file, "r", encoding="utf-8") as f:
                st_data = json.load(f)
            if isinstance(st_data, dict) and st_data.get("last_strategy"):
                return resolve_strategy_underlying(st_data.get("last_strategy"), data_dir=data_dir)
        except Exception:
            pass

    return "NIFTY"


def classify_oipulse_index(selected_index: str = "", ltp_val: float = 0.0) -> str:
    """
    Strictly classifies an OI Pulse reading as 'SENSEX' or 'NIFTY' using both
    the Chrome tab's selected index and LTP range sanity bounds, preventing
    cross-index pollution between `oi_strength` (NIFTY) and `oi_strength_sensex` (SENSEX).
    """
    idx_u = str(selected_index or "").strip().upper()
    try:
        ltp = float(ltp_val or 0.0)
    except Exception:
        ltp = 0.0

    # Hard LTP range guard always wins when LTP is present and unambiguous
    if ltp >= SENSEX_LTP_MIN:
        return "SENSEX"
    if NIFTY_LTP_MIN <= ltp <= NIFTY_LTP_MAX:
        return "NIFTY"

    if "SENSEX" in idx_u:
        return "SENSEX"
    return "NIFTY"

def is_port_open(port: int = DEBUG_PORT, host: str = "127.0.0.1") -> bool:
    """Checks if the Chrome remote debugging port is open and listening."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(0.3)
            return s.connect_ex((host, port)) == 0
    except Exception:
        return False

def get_chrome_executable() -> str | None:
    """Discovers the Chrome executable path across standard installation locations."""
    candidates = [
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        os.path.expandvars(r"%LOCALAPPDATA%\Google\Chrome\Application\chrome.exe"),
        os.path.expandvars(r"%PROGRAMFILES%\Google\Chrome\Application\chrome.exe"),
        os.path.expandvars(r"%PROGRAMFILES(X86)%\Google\Chrome\Application\chrome.exe"),
    ]
    for p in candidates:
        if p and os.path.exists(p):
            return p

    for name in ["chrome", "chrome.exe", "google-chrome"]:
        found = shutil.which(name)
        if found and os.path.exists(found):
            return found
    return None

def _get_foreground_window() -> int:
    """Returns the currently active Windows foreground window handle (HWND), or 0 on non-Windows."""
    if sys.platform != "win32":
        return 0
    try:
        return int(ctypes.windll.user32.GetForegroundWindow() or 0)
    except Exception:
        return 0


def _get_window_info(hwnd: int) -> Tuple[str, str]:
    """Returns (class_name, window_title) for a Win32 HWND."""
    if sys.platform != "win32" or not hwnd:
        return "", ""
    try:
        user32 = ctypes.windll.user32
        cls_buf = ctypes.create_unicode_buffer(256)
        user32.GetClassNameW(hwnd, cls_buf, 256)
        title_len = int(user32.GetWindowTextLengthW(hwnd) or 0)
        title_buf = ctypes.create_unicode_buffer(title_len + 2)
        if title_len > 0:
            user32.GetWindowTextW(hwnd, title_buf, title_len + 1)
        return cls_buf.value, title_buf.value
    except Exception:
        return "", ""


def _restore_foreground_window(hwnd: int) -> bool:
    """
    Restores OS focus back to a previously active application or browser window (HWND)
    after the OI Pulse Chrome window opens automatically.
    """
    if sys.platform != "win32" or not hwnd:
        return False
    try:
        user32 = ctypes.windll.user32
        kernel32 = ctypes.windll.kernel32
        if not user32.IsWindow(hwnd):
            return False

        curr_fg = int(user32.GetForegroundWindow() or 0)
        if curr_fg == hwnd:
            return True

        cur_tid = int(kernel32.GetCurrentThreadId() or 0)
        fg_tid = int(user32.GetWindowThreadProcessId(curr_fg, None) or 0) if curr_fg else 0
        tgt_tid = int(user32.GetWindowThreadProcessId(hwnd, None) or 0)

        attached_fg = False
        attached_tgt = False
        try:
            if fg_tid and fg_tid != cur_tid:
                attached_fg = bool(user32.AttachThreadInput(cur_tid, fg_tid, True))
            if tgt_tid and tgt_tid != cur_tid and tgt_tid != fg_tid:
                attached_tgt = bool(user32.AttachThreadInput(cur_tid, tgt_tid, True))

            SW_RESTORE = 9
            if user32.IsIconic(hwnd):
                user32.ShowWindow(hwnd, SW_RESTORE)
            user32.BringWindowToTop(hwnd)
            user32.SetForegroundWindow(hwnd)

            if int(user32.GetForegroundWindow() or 0) != hwnd:
                # Fallback for Windows foreground lock: tap ALT key state cleanly then retry
                VK_MENU = 0x12
                KEYEVENTF_KEYUP = 0x0002
                user32.keybd_event(VK_MENU, 0, 0, 0)
                user32.keybd_event(VK_MENU, 0, KEYEVENTF_KEYUP, 0)
                user32.SetForegroundWindow(hwnd)
        finally:
            if attached_tgt:
                user32.AttachThreadInput(cur_tid, tgt_tid, False)
            if attached_fg:
                user32.AttachThreadInput(cur_tid, fg_tid, False)

        return int(user32.GetForegroundWindow() or 0) == hwnd
    except Exception:
        return False


def _restore_focus_after_chrome_launch(prev_hwnd: int, watch_seconds: float = 6.0) -> None:
    """
    Watches briefly while the newly launched OI Pulse Chrome window initializes and
    immediately switches focus back to `prev_hwnd` (the user's previous app/browser)
    the moment Chrome grabs foreground focus. Stops shortly after restoring so manual
    clicks on the OI Pulse window later are never fought.
    """
    if sys.platform != "win32" or not prev_hwnd:
        return

    def _watcher():
        start = time.time()
        restored_at: Optional[float] = None
        while (time.time() - start) < watch_seconds:
            curr_fg = _get_foreground_window()
            if curr_fg and curr_fg != prev_hwnd:
                cls_name, title = _get_window_info(curr_fg)
                title_l = title.lower()
                is_chrome_window = (
                    cls_name == "Chrome_WidgetWin_1"
                    or "oi pulse" in title_l
                    or "oipulse" in title_l
                    or "google chrome" in title_l
                )
                if is_chrome_window:
                    if _restore_foreground_window(prev_hwnd) and restored_at is None:
                        restored_at = time.time()
            if restored_at is not None and (time.time() - restored_at) >= 1.5:
                break
            time.sleep(0.15)

    threading.Thread(target=_watcher, name="OIPulseFocusRestore", daemon=True).start()


def ensure_chrome_running(
    url: str = OIPULSE_TRENDING_OI_URL,
    port: int = DEBUG_PORT,
    timeout: float = 6.0,
    restore_previous_focus: bool = True,
) -> bool:
    """
    Ensures Google Chrome is running with remote debugging enabled on the specified port.
    If port is not active, launches Chrome with the specified URL and automatically restores
    OS focus back to the user's previously active application or browser window.
    """
    global _LAST_CHROME_LAUNCH_TIME

    if is_port_open(port):
        return True

    now = time.time()
    # Debounce launch attempts within 10 seconds to avoid duplicate windows on reruns
    if now - _LAST_CHROME_LAUNCH_TIME < 10.0:
        deadline = now + min(timeout, 3.0)
        while time.time() < deadline:
            if is_port_open(port):
                return True
            time.sleep(0.3)
        return is_port_open(port)

    _LAST_CHROME_LAUNCH_TIME = now

    chrome_path = get_chrome_executable()
    if not chrome_path:
        print("[!] Warning: Google Chrome executable not found in standard paths.")
        return False

    profile_dir = os.path.expandvars(r"%USERPROFILE%\ChromeOIProfile")
    os.makedirs(profile_dir, exist_ok=True)

    # Capture currently active application/browser window BEFORE launching Chrome
    prev_hwnd = _get_foreground_window() if restore_previous_focus else 0

    print("=" * 65)
    print(f"[*] Port {port} not active. Launching Chrome with remote debugging...")
    print(f"    Target URL  : {url}")
    print(f"    Debug Port  : {port}")
    print(f"    User Profile: {profile_dir}")
    print("=" * 65)

    cmd = [
        chrome_path,
        f"--remote-debugging-port={port}",
        f"--user-data-dir={profile_dir}",
        "--no-first-run",
        "--no-default-browser-check",
        url,
    ]

    try:
        creationflags = 0
        startupinfo = None
        if sys.platform == "win32":
            creationflags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) | getattr(subprocess, "DETACHED_PROCESS", 0)
            if restore_previous_focus:
                startupinfo = subprocess.STARTUPINFO()
                startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
                startupinfo.wShowWindow = 4  # SW_SHOWNOACTIVATE

        subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=creationflags,
            startupinfo=startupinfo,
            close_fds=True
        )

        if restore_previous_focus and prev_hwnd:
            _restore_focus_after_chrome_launch(prev_hwnd, watch_seconds=max(6.0, timeout + 2.0))

        deadline = time.time() + timeout
        while time.time() < deadline:
            time.sleep(0.4)
            if is_port_open(port):
                if restore_previous_focus and prev_hwnd:
                    _restore_foreground_window(prev_hwnd)
                print(f"[OK] Chrome remote debugging successfully started on port {port}!\n")
                return True

        if is_port_open(port):
            if restore_previous_focus and prev_hwnd:
                _restore_foreground_window(prev_hwnd)
            return True

        print(f"[!] Notice: Chrome process initiated, waiting for port {port} to bind.\n")
        return False
    except Exception as e:
        print(f"[!] Error launching Chrome on port {port}: {e}")
        return False


def ensure_db_schema(db_path: Path = DEFAULT_DB_PATH):
    """
    Ensures tables 'oi_strength' (NIFTY) and 'oi_strength_sensex' (SENSEX) exist with all
    required columns, including 'Trigger_Time' and 'Trigger_Count'. Enables WAL mode.
    Also migrates any misplaced SENSEX rows (LTP >= 50000) out of 'oi_strength' into 'oi_strength_sensex'.
    """
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path, timeout=5.0)
    c = conn.cursor()
    c.execute("PRAGMA journal_mode=WAL;")
    c.execute("PRAGMA busy_timeout=5000;")

    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    for tbl in ("oi_strength", "oi_strength_sensex"):
        c.execute(f"""
            CREATE TABLE IF NOT EXISTS {tbl} (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                Date TEXT,
                Time TEXT,
                LTP REAL,
                Strength TEXT,
                Trigger_Time TEXT,
                Trigger_Count INTEGER
            )
        """)

        c.execute(f"PRAGMA table_info({tbl});")
        cols = [r[1] for r in c.fetchall()]
        if "Trigger_Time" not in cols:
            c.execute(f"ALTER TABLE {tbl} ADD COLUMN Trigger_Time TEXT;")
        if "Trigger_Count" not in cols:
            c.execute(f"ALTER TABLE {tbl} ADD COLUMN Trigger_Count INTEGER;")

        c.execute(
            f"UPDATE {tbl} SET Trigger_Time = ? WHERE Trigger_Time IS NULL OR Trigger_Time = '';",
            (now_str,)
        )

    # One-time / idempotent hygiene: move any SENSEX rows (LTP >= 50000) that accidentally landed
    # in NIFTY's `oi_strength` table into `oi_strength_sensex` so NIFTY & SENSEX stay strictly isolated.
    c.execute("SELECT COUNT(*) FROM oi_strength WHERE CAST(LTP AS REAL) >= ?", (SENSEX_LTP_MIN,))
    misplaced = c.fetchone()[0]
    if misplaced and misplaced > 0:
        c.execute(
            """
            INSERT INTO oi_strength_sensex (Date, Time, LTP, Strength, Trigger_Time, Trigger_Count)
            SELECT s.Date, s.Time, s.LTP, s.Strength, s.Trigger_Time, s.Trigger_Count
            FROM oi_strength s
            WHERE CAST(s.LTP AS REAL) >= ?
              AND NOT EXISTS (
                  SELECT 1 FROM oi_strength_sensex t
                  WHERE t.Date = s.Date AND t.Time = s.Time AND ABS(CAST(t.LTP AS REAL) - CAST(s.LTP AS REAL)) < 0.01
              )
            ORDER BY s.id ASC
            """,
            (SENSEX_LTP_MIN,),
        )
        c.execute("DELETE FROM oi_strength WHERE CAST(LTP AS REAL) >= ?", (SENSEX_LTP_MIN,))

    conn.commit()
    conn.close()


def save_record_to_db(record: dict, db_path: Path = DEFAULT_DB_PATH, underlying: Optional[str] = None) -> int:
    """
    Inserts a single extracted Row 1 record into the index-specific SQLite table:
      - NIFTY  -> `oi_strength` + `oipulse_live_cache.json`
      - SENSEX -> `oi_strength_sensex` + `oipulse_sensex_live_cache.json`
    Uses LTP range sanity guards so NIFTY and SENSEX data can never cross-pollute.
    """
    ensure_db_schema(db_path)

    date_val = str(record.get("Date", "")).strip()
    time_val = str(record.get("Time", "")).strip()

    try:
        ltp_val = float(str(record.get("LTP", 0)).replace(",", "").strip())
    except Exception:
        ltp_val = 0.0

    strength_val = str(record.get("Strength", "")).strip()
    trigger_time = str(record.get("Trigger_Time", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))).strip()
    trigger_count = int(record.get("Trigger_Count", 0) or 0)

    target_index = classify_oipulse_index(underlying or record.get("Index", ""), ltp_val)
    table_name = "oi_strength_sensex" if target_index == "SENSEX" else "oi_strength"
    cache_filename = "oipulse_sensex_live_cache.json" if target_index == "SENSEX" else "oipulse_live_cache.json"

    conn = sqlite3.connect(db_path, timeout=5.0)
    c = conn.cursor()
    c.execute("PRAGMA journal_mode=WAL;")
    c.execute("PRAGMA busy_timeout=5000;")

    c.execute(f"""
        INSERT OR REPLACE INTO {table_name} (Date, Time, LTP, Strength, Trigger_Time, Trigger_Count)
        VALUES (?, ?, ?, ?, ?, ?)
    """, (date_val, time_val, ltp_val, strength_val, trigger_time, trigger_count))

    new_id = c.lastrowid
    conn.commit()
    conn.close()

    # Using the same execution/thread, update in-memory cache directly (zero UI-to-DB transactions)
    curr_thread_id = threading.get_ident()
    auto_triggered = is_paper_trade_auto_triggered()
    payload = {
        "id": new_id,
        "Index": target_index,
        "Date": date_val,
        "Time": time_val,
        "LTP": ltp_val,
        "Strength": strength_val,
        "Trigger_Time": trigger_time,
        "Trigger_Count": trigger_count,
        "thread_id": curr_thread_id,
        "ts": time.time(),
        "auto_paper_trade_active": auto_triggered,
        "auto_paper_trade_time": "09:16:00",
        "default_strategy": getattr(ActiveSchedulerConfig, "default_strategy", "PAPERTRADE_TEST_OI_V2"),
        "market_window": "Monday - Friday, 09:15 AM - 03:15 PM",
        "status": "WATCHING_OI_STRENGTH" if auto_triggered else "STANDBY",
    }
    if target_index == "SENSEX":
        ActiveSchedulerConfig.last_row_sensex = payload
        ActiveSchedulerConfig.trigger_count_sensex = trigger_count
    else:
        ActiveSchedulerConfig.last_row = payload
        ActiveSchedulerConfig.trigger_count = trigger_count
    ActiveSchedulerConfig.last_update_ts = time.time()
    ActiveSchedulerConfig.last_thread_id = curr_thread_id

    # Write atomic live cache JSON so any external process or UI tab syncs with zero SQLite transactions
    try:
        cache_path = db_path.parent / cache_filename if isinstance(db_path, Path) else Path(db_path).parent / cache_filename
        tmp_path = cache_path.with_suffix(".tmp")
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(payload, f)
        tmp_path.replace(cache_path)
    except Exception:
        pass

    return new_id

AUTO_PAPER_TRIGGER_HOUR = 9
AUTO_PAPER_TRIGGER_MIN = 16
MARKET_START_HOUR = 9
MARKET_START_MIN = 15
MARKET_END_HOUR = 15
MARKET_END_MIN = 15

def is_paper_trade_auto_triggered(now: Optional[datetime] = None) -> bool:
    """
    Checks if the current time and market window satisfies the 09:16 AM auto-trigger condition:
    - Market Window: Monday - Friday, 09:15 AM - 03:15 PM
    - Auto-trigger condition: fires at/after 09:16:00 AM up to 03:15:00 PM
    - If market_hours_only is False (24x7 / MockLive): returns True anytime
    """
    if not getattr(ActiveSchedulerConfig, "market_hours_only", True):
        return True

    from datetime import time as dtime
    if now is None:
        now = datetime.now()

    # Skip weekends (Saturday=5, Sunday=6)
    if now.weekday() >= 5:
        return False

    t = now.time()
    start_t = dtime(AUTO_PAPER_TRIGGER_HOUR, AUTO_PAPER_TRIGGER_MIN, 0)
    end_t = dtime(MARKET_END_HOUR, MARKET_END_MIN, 0)
    return start_t <= t <= end_t

def get_next_trigger(now: datetime, batch_minutes: int = 1, offset_seconds: int = 14, market_hours_only: bool = True) -> datetime:
    """
    Calculates the exact next trigger datetime aligned to:
      minute % batch_minutes == 0 AND second == offset_seconds

    If market_hours_only is True:
    - Restricts triggers to Monday - Friday (weekdays only)
    - Restricts triggers to between 09:15:offset_seconds and 15:15:offset_seconds
    """
    base_minute = now.replace(second=0, microsecond=0)
    rem = base_minute.minute % batch_minutes
    aligned_minute = base_minute - timedelta(minutes=rem)
    candidate = aligned_minute.replace(second=offset_seconds)

    if candidate <= now:
        candidate = candidate + timedelta(minutes=batch_minutes)

    if not market_hours_only:
        return candidate

    # Enforce weekday and 09:15 - 15:15 constraints
    from datetime import time as dtime
    market_open_time = dtime(MARKET_START_HOUR, MARKET_START_MIN, offset_seconds)
    market_close_time = dtime(MARKET_END_HOUR, MARKET_END_MIN, offset_seconds)

    while True:
        # 1. Skip weekend (Saturday=5, Sunday=6) -> advance to Monday at 09:15:offset_seconds
        if candidate.weekday() == 5:  # Saturday
            candidate = candidate + timedelta(days=2)
            candidate = candidate.replace(hour=MARKET_START_HOUR, minute=MARKET_START_MIN, second=offset_seconds, microsecond=0)
            continue
        elif candidate.weekday() == 6:  # Sunday
            candidate = candidate + timedelta(days=1)
            candidate = candidate.replace(hour=MARKET_START_HOUR, minute=MARKET_START_MIN, second=offset_seconds, microsecond=0)
            continue

        # 2. Before market open on weekday (before 09:15:offset_seconds)
        if candidate.time() < market_open_time:
            candidate = candidate.replace(hour=MARKET_START_HOUR, minute=MARKET_START_MIN, second=offset_seconds, microsecond=0)
            break

        # 3. After market close on weekday (after 15:15:offset_seconds)
        if candidate.time() > market_close_time:
            candidate = candidate + timedelta(days=1)
            candidate = candidate.replace(hour=MARKET_START_HOUR, minute=MARKET_START_MIN, second=offset_seconds, microsecond=0)
            continue  # Loop back to re-check weekday for the new day

        # Valid candidate within Monday-Friday 09:15 - 15:15
        break

    return candidate

class OIPulseDriver:
    """
    Connects directly to Chrome's DevTools Protocol (CDP) on port 9222 over HTTP + WebSocket.
    Executes DOM refreshes and reads strictly in the background via Runtime.evaluate without
    calling Selenium switch_to.window(), Page.bringToFront, or Target.activateTarget — so
    Chrome NEVER pops open or steals OS focus while the user works in other applications.
    """

    def __init__(self, address: str = DEBUG_ADDRESS, port: int = DEBUG_PORT):
        self.address = address
        self.port = port
        self._http_base = f"http://{self.address}"
        self.driver = None  # Kept for backwards compatibility only; not used for CDP refresh

    _JS_DETECT_INDEX = """(() => {
        var sels = Array.from(document.querySelectorAll('select.custom-select, select'));
        for (var i = 0; i < sels.length; i++) {
            var opts = Array.from(sels[i].options || []).map(function(o) { return (o.text || o.value || '').trim().toUpperCase(); });
            if (opts.indexOf('NIFTY') !== -1 && opts.indexOf('SENSEX') !== -1) {
                var idx = sels[i].selectedIndex;
                var val = (sels[i].value || '').trim().toUpperCase();
                var txt = (idx >= 0 && sels[i].options[idx]) ? sels[i].options[idx].text.trim().toUpperCase() : val;
                return txt || val;
            }
        }
        return '';
    })()"""

    @staticmethod
    def _js_select_index(target_index: str) -> str:
        target_json = json.dumps(str(target_index or "NIFTY").strip().upper())
        return f"""((target) => {{
            var sels = Array.from(document.querySelectorAll('select.custom-select, select'));
            for (var i = 0; i < sels.length; i++) {{
                var opts = Array.from(sels[i].options || []);
                var optTexts = opts.map(function(o) {{ return (o.text || o.value || '').trim().toUpperCase(); }});
                if (optTexts.indexOf('NIFTY') !== -1 && optTexts.indexOf('SENSEX') !== -1) {{
                    for (var j = 0; j < opts.length; j++) {{
                        var ot = (opts[j].text || '').trim().toUpperCase();
                        var ov = (opts[j].value || '').trim().toUpperCase();
                        if (ot === target || ov === target) {{
                            if (sels[i].selectedIndex !== j) {{
                                sels[i].selectedIndex = j;
                                sels[i].value = opts[j].value;
                                sels[i].dispatchEvent(new Event('input', {{ bubbles: true }}));
                                sels[i].dispatchEvent(new Event('change', {{ bubbles: true }}));
                            }}
                            return true;
                        }}
                    }}
                }}
            }}
            return false;
        }})({target_json})"""

    _JS_SELECT_NEAREST_EXPIRY_AND_GO = """(() => {
        var sels = Array.from(document.querySelectorAll('select.custom-select, select'));
        for (var i = 0; i < sels.length; i++) {
            var opts = Array.from(sels[i].options || []);
            if (opts.length > 1 && /expiry/i.test(opts[0].text || '')) {
                if (sels[i].selectedIndex <= 0) {
                    sels[i].selectedIndex = 1;
                    sels[i].value = opts[1].value;
                    sels[i].dispatchEvent(new Event('input', { bubbles: true }));
                    sels[i].dispatchEvent(new Event('change', { bubbles: true }));
                }
            }
        }
        var goBtn = Array.from(document.querySelectorAll('button')).find(function(b) {
            return (b.innerText || '').trim() === 'Go';
        });
        if (goBtn) { goBtn.click(); return true; }
        return false;
    })()"""

    _JS_EXTRACT_ROW1 = """(() => {
        var row1 = null;
        var trs = document.querySelectorAll('tbody tr');
        for (var r = 0; r < trs.length; r++) {
            var lineTh = trs[r].querySelector('th.line-numbers');
            if (lineTh && lineTh.innerText.trim() === '1') {
                row1 = trs[r];
                break;
            }
        }
        if (!row1 && trs.length > 0) {
            row1 = trs[0];
        }
        if (!row1) return null;

        var lineTh = row1.querySelector('th.line-numbers');
        var lineNum = lineTh ? lineTh.innerText.trim() : '1';
        var tds = row1.querySelectorAll('td');

        var rDate = (tds.length > 0 && tds[0]) ? tds[0].innerText.trim() : '';
        var rTime = (tds.length > 1 && tds[1]) ? tds[1].innerText.trim() : '';
        var rLtp = (tds.length > 2 && tds[2]) ? tds[2].innerText.trim().replace(/,/g, '') : '';

        var pill = row1.querySelector('.strength-pill__num');
        var rStrength = '';
        if (pill) {
            rStrength = pill.innerText.trim().replace(/\\u2212/g, '-');
        } else if (tds.length > 7 && tds[7]) {
            rStrength = tds[7].innerText.trim().replace(/\\u2212/g, '-');
        }

        return {
            Row: lineNum,
            Date: rDate,
            Time: rTime,
            LTP: rLtp,
            Strength: rStrength
        };
    })()"""

    def _list_cdp_pages(self) -> List[Dict[str, Any]]:
        """Lists open Chrome page targets via CDP HTTP endpoint without stealing focus."""
        if not is_port_open(self.port):
            return []
        try:
            with urllib.request.urlopen(f"{self._http_base}/json/list", timeout=2.5) as resp:
                if getattr(resp, "status", 200) != 200:
                    return []
                raw = json.loads(resp.read().decode("utf-8", errors="ignore"))
            if not isinstance(raw, list):
                return []
            return [
                t for t in raw
                if isinstance(t, dict)
                and t.get("type") == "page"
                and t.get("webSocketDebuggerUrl")
            ]
        except Exception:
            return []

    def _cdp_command(self, ws_url: str, method: str, params: Optional[Dict[str, Any]] = None, timeout: float = 5.0) -> Optional[Dict[str, Any]]:
        """Sends a single silent CDP command directly to a tab's WebSocket (zero focus steal)."""
        if not _HAS_WEBSOCKET or not ws_url:
            return None
        ws = None
        try:
            ws = websocket.create_connection(ws_url, timeout=timeout, suppress_origin=True)
            req_id = 1
            ws.send(json.dumps({"id": req_id, "method": method, "params": params or {}}))
            deadline = time.time() + timeout
            while time.time() < deadline:
                raw_msg = ws.recv()
                if not raw_msg:
                    break
                msg = json.loads(raw_msg)
                if msg.get("id") == req_id:
                    return msg
            return None
        except Exception:
            return None
        finally:
            if ws is not None:
                try:
                    ws.close()
                except Exception:
                    pass

    def _cdp_eval(self, ws_url: str, expression: str, timeout: float = 5.0) -> Any:
        """Evaluates JS inside a Chrome tab silently via CDP Runtime.evaluate."""
        msg = self._cdp_command(
            ws_url,
            "Runtime.evaluate",
            {"expression": expression, "returnByValue": True, "awaitPromise": True},
            timeout=timeout,
        )
        if not isinstance(msg, dict):
            return None
        res_obj = msg.get("result", {}).get("result", {})
        return res_obj.get("value")

    def _find_target_tab(self, target_index: str) -> Optional[Tuple[Dict[str, Any], str]]:
        """
        Finds the single Trending OI tab to use for `target_index` ('NIFTY' or 'SENSEX')
        purely via CDP inspection (never brings Chrome to front or spawns new tabs).
        - Prefers an open `trending-oi` tab already set to `target_index`.
        - If no tab currently shows `target_index`, reuses the first open `trending-oi` tab
          and will switch its dropdown silently to `target_index`.
        - If no `trending-oi` tab exists but another logged-in `oipulse.com/app/` tab exists,
          silently navigates it to `OIPULSE_TRENDING_OI_URL` via CDP Page.navigate.
        """
        target = normalize_oipulse_index(target_index)
        pages = self._list_cdp_pages()
        if not pages:
            return None

        trending_pages: List[Tuple[Dict[str, Any], str]] = []
        oipulse_app_pages: List[Dict[str, Any]] = []
        for p in pages:
            url_l = str(p.get("url") or "").lower()
            if "trending-oi" in url_l:
                sel = str(self._cdp_eval(p["webSocketDebuggerUrl"], self._JS_DETECT_INDEX) or "").strip().upper()
                if sel == target:
                    return (p, sel)
                trending_pages.append((p, sel))
            elif "oipulse.com/app/" in url_l:
                oipulse_app_pages.append(p)

        if trending_pages:
            return trending_pages[0]

        if oipulse_app_pages:
            page = oipulse_app_pages[0]
            self._cdp_command(page["webSocketDebuggerUrl"], "Page.navigate", {"url": OIPULSE_TRENDING_OI_URL})
            time.sleep(2.0)
            sel = str(self._cdp_eval(page["webSocketDebuggerUrl"], self._JS_DETECT_INDEX) or "").strip().upper()
            return (page, sel)

        return None

    def _extract_from_cdp_page(
        self,
        ws_url: str,
        target_index: str,
        current_sel: str = "",
        max_retries: int = 3,
        retry_delay: float = 0.8,
    ) -> Optional[dict]:
        """
        Silently ensures `target_index` ('NIFTY' or 'SENSEX') is selected on the given
        Trending OI tab, clicks 'Go', and extracts Row 1 via CDP — never activating Chrome.
        """
        target = normalize_oipulse_index(target_index)
        for attempt in range(max_retries):
            try:
                sel_idx = current_sel if (attempt == 0 and current_sel) else str(
                    self._cdp_eval(ws_url, self._JS_DETECT_INDEX) or ""
                ).strip().upper()

                if sel_idx != target:
                    switched = self._cdp_eval(ws_url, self._js_select_index(target))
                    if switched:
                        time.sleep(0.9)
                    sel_idx = str(self._cdp_eval(ws_url, self._JS_DETECT_INDEX) or target).strip().upper()

                self._cdp_eval(ws_url, self._JS_SELECT_NEAREST_EXPIRY_AND_GO)
                time.sleep(0.7)

                res = self._cdp_eval(ws_url, self._JS_EXTRACT_ROW1)
                if isinstance(res, dict) and res.get("Date") and res.get("LTP") and res.get("Strength"):
                    ltp_num = float(str(res.get("LTP", 0)).replace(",", "").strip() or 0.0)
                    classified = classify_oipulse_index(sel_idx or target, ltp_num)
                    if classified == target:
                        res["Index"] = classified
                        return res
                    # Table may still be updating after switching index; wait and retry
            except Exception as e:
                if attempt == max_retries - 1:
                    print(f"[!] Silent CDP extraction error ({target}): {e}")
            if attempt < max_retries - 1:
                time.sleep(retry_delay)
        return None

    def fetch_active_index(
        self,
        target_index: Optional[str] = None,
        max_retries: int = 3,
        retry_delay: float = 0.8,
    ) -> Dict[str, dict]:
        """
        Silently refreshes ONLY the active Live Studio index ('NIFTY' or 'SENSEX')
        on `https://oipulse.com/app/options-analysis/trending-oi` without ever opening
        or focusing the Chrome window.
        """
        target = normalize_oipulse_index(target_index) if target_index else get_active_oipulse_index()
        found = self._find_target_tab(target)
        if not found:
            return {}
        page, current_sel = found
        row = self._extract_from_cdp_page(
            ws_url=page["webSocketDebuggerUrl"],
            target_index=target,
            current_sel=current_sel,
            max_retries=max_retries,
            retry_delay=retry_delay,
        )
        if row:
            return {row.get("Index", target): row}
        return {}

    def fetch_all_tabs(
        self,
        max_retries: int = 3,
        retry_delay: float = 0.8,
        target_index: Optional[str] = None,
    ) -> Dict[str, dict]:
        """
        Refreshes ONLY the currently active Live Studio index ('NIFTY' or 'SENSEX')
        silently in the background via CDP (never switches Chrome windows or pops up UI).
        """
        return self.fetch_active_index(
            target_index=target_index,
            max_retries=max_retries,
            retry_delay=retry_delay,
        )

    def fetch_row1(
        self,
        max_retries: int = 3,
        retry_delay: float = 0.8,
        underlying: Optional[str] = None,
    ) -> Optional[dict]:
        """Silently extracts Row 1 for `underlying` (or the active Live Studio index)."""
        target = normalize_oipulse_index(underlying) if underlying else get_active_oipulse_index()
        data = self.fetch_active_index(
            target_index=target,
            max_retries=max_retries,
            retry_delay=retry_delay,
        )
        return data.get(target) or (next(iter(data.values())) if data else None)

class ActiveSchedulerConfig:
    batch_minutes = 1
    offset_seconds = 14
    market_hours_only = True
    active_index = None
    active_strategy = ""
    trigger_count = 0
    trigger_count_sensex = 0
    last_row = {}
    last_row_sensex = {}
    last_update_ts = 0.0
    last_thread_id = None
    auto_paper_trade_triggered = False
    auto_paper_trade_time = "09:16:00"
    default_strategy = "PAPERTRADE_TEST_OI_V2"
    market_window_desc = "Monday - Friday, 09:15 AM - 03:15 PM"

def set_scheduler_market_hours_mode(market_hours_only: bool):
    """Dynamically sets whether the scheduler restricts triggers to market hours."""
    ActiveSchedulerConfig.market_hours_only = market_hours_only

def get_latest_oipulse_row(db_path: Path = DEFAULT_DB_PATH, prefer_memory: bool = False, underlying: str = "NIFTY") -> Optional[dict]:
    """
    Retrieves the latest triggered OI Pulse Row 1 record for the requested underlying:
      - 'NIFTY'  -> `oipulse_live_cache.json` / SQLite `oi_strength` (LTP 10000..45000)
      - 'SENSEX' -> `oipulse_sensex_live_cache.json` / SQLite `oi_strength_sensex` (LTP >= 50000)
    Strictly isolates NIFTY and SENSEX feeds so they never cross-pollute.
    """
    und = str(underlying or "NIFTY").strip().upper()
    is_sensex = (und == "SENSEX")
    table_name = "oi_strength_sensex" if is_sensex else "oi_strength"
    cache_filename = "oipulse_sensex_live_cache.json" if is_sensex else "oipulse_live_cache.json"
    ltp_filter_sql = f"CAST(LTP AS REAL) >= {SENSEX_LTP_MIN}" if is_sensex else f"CAST(LTP AS REAL) >= {NIFTY_LTP_MIN} AND CAST(LTP AS REAL) <= {NIFTY_LTP_MAX}"

    def _ltp_matches(row_dict: Optional[dict]) -> bool:
        if not isinstance(row_dict, dict) or row_dict.get("LTP") is None or not row_dict.get("Strength"):
            return False
        try:
            lv = float(str(row_dict.get("LTP")).replace(",", "").strip())
        except Exception:
            return False
        return (lv >= SENSEX_LTP_MIN) if is_sensex else (NIFTY_LTP_MIN <= lv <= NIFTY_LTP_MAX)

    raw_mem = getattr(ActiveSchedulerConfig, "last_row_sensex" if is_sensex else "last_row", None)
    in_mem = raw_mem if _ltp_matches(raw_mem) else None
    cache_path = db_path.parent / cache_filename if isinstance(db_path, Path) else Path(db_path).parent / cache_filename

    # Sync from live cache file if valid and newer
    if cache_path.exists():
        try:
            with open(cache_path, "r", encoding="utf-8") as f:
                file_row = json.load(f)
            if _ltp_matches(file_row):
                if not in_mem or file_row.get("Trigger_Count", 0) > in_mem.get("Trigger_Count", 0) or file_row.get("id", 0) > in_mem.get("id", 0):
                    in_mem = file_row
                    if is_sensex:
                        ActiveSchedulerConfig.last_row_sensex = file_row
                        ActiveSchedulerConfig.trigger_count_sensex = file_row.get("Trigger_Count", 0)
                    else:
                        ActiveSchedulerConfig.last_row = file_row
                        ActiveSchedulerConfig.trigger_count = file_row.get("Trigger_Count", 0)
        except Exception:
            pass

    if not os.path.exists(db_path):
        return in_mem if in_mem else None

    try:
        conn = sqlite3.connect(db_path, timeout=3.0)
        c = conn.cursor()
        c.execute("PRAGMA journal_mode=WAL;")
        c.execute("PRAGMA busy_timeout=5000;")
        c.execute("SELECT name FROM sqlite_master WHERE type='table' AND name=?", (table_name,))
        if not c.fetchone():
            conn.close()
            return in_mem if in_mem else None

        c.execute(f"PRAGMA table_info({table_name});")
        cols = [r[1] for r in c.fetchall()]
        has_tc = "Trigger_Count" in cols

        c.execute(
            f"SELECT id, Date, Time, LTP, Strength, Trigger_Time"
            + (", Trigger_Count" if has_tc else "")
            + f" FROM {table_name} WHERE Time != 'EOD' AND {ltp_filter_sql}"
            + " ORDER BY (substr(Date, 7, 4) || '-' || substr(Date, 4, 2) || '-' || substr(Date, 1, 2)) DESC, Time DESC, id DESC LIMIT 1"
        )
        row = c.fetchone()
        conn.close()
        if not row:
            return in_mem if in_mem else None

        tc = row[6] if has_tc and len(row) > 6 and row[6] else None
        if tc is None or tc > 50000:
            active_tc = getattr(ActiveSchedulerConfig, "trigger_count_sensex" if is_sensex else "trigger_count", 0)
            if active_tc and 0 < active_tc < 50000:
                tc = active_tc
            else:
                baseline = 82680 if not is_sensex else 0
                try:
                    conn2 = sqlite3.connect(db_path, timeout=3.0)
                    c2 = conn2.cursor()
                    c2.execute(f"SELECT MAX(id) FROM {table_name} WHERE Date != ?", (row[1],))
                    m = c2.fetchone()
                    conn2.close()
                    if m and m[0]:
                        baseline = m[0]
                except Exception:
                    pass
                tc = max(1, row[0] - baseline)

        db_res = {
            "id": row[0],
            "Index": "SENSEX" if is_sensex else "NIFTY",
            "Date": row[1] or "",
            "Time": row[2] or "",
            "LTP": float(row[3]) if row[3] is not None else 0.0,
            "Strength": str(row[4]) if row[4] else "0%",
            "Trigger_Time": row[5] or "",
            "Trigger_Count": tc,
        }

        if in_mem and (in_mem.get("id", 0) > db_res["id"] or in_mem.get("Trigger_Count", 0) > db_res.get("Trigger_Count", 0)):
            return in_mem

        if is_sensex:
            ActiveSchedulerConfig.last_row_sensex = db_res
            ActiveSchedulerConfig.trigger_count_sensex = tc
        else:
            ActiveSchedulerConfig.last_row = db_res
            ActiveSchedulerConfig.trigger_count = tc
        return db_res
    except Exception:
        return in_mem if in_mem else None

def run_scheduler(batch_minutes: Optional[int] = None, offset_seconds: Optional[int] = None, db_path: Path = DEFAULT_DB_PATH, run_once: bool = False, market_hours_only: Optional[bool] = None, verbose: bool = True):
    if batch_minutes is not None:
        ActiveSchedulerConfig.batch_minutes = batch_minutes
    if offset_seconds is not None:
        ActiveSchedulerConfig.offset_seconds = offset_seconds
    if market_hours_only is not None:
        ActiveSchedulerConfig.market_hours_only = market_hours_only

    if verbose:
        print("=" * 65)
        print("[OI PULSE LIVE STRENGTH SCHEDULER]")
        print("=" * 65)
        print(f"Batch Time     : {ActiveSchedulerConfig.batch_minutes} minute(s)")
        print(f"Trigger Target : Every {ActiveSchedulerConfig.batch_minutes}m at :{ActiveSchedulerConfig.offset_seconds:02d}s (hh:mm:{ActiveSchedulerConfig.offset_seconds:02d})")
        print(f"Market Window  : {'Monday - Friday, 09:15 AM - 03:15 PM' if ActiveSchedulerConfig.market_hours_only else '24x7 (Anytime)'}")
        print(f"Paper Trigger  : Auto-trigger 'Execute Paper Trade' at 09:16 AM (Default Strategy: {getattr(ActiveSchedulerConfig, 'default_strategy', 'PAPERTRADE_TEST_OI_V2')})")
        print(f"Attached Port  : {DEBUG_PORT}")
        print(f"Target DB      : {db_path} -> tables 'oi_strength' (NIFTY) & 'oi_strength_sensex' (SENSEX)")
        print("=" * 65 + "\n")

    ensure_db_schema(db_path)
    pulse_client = OIPulseDriver()

    if run_once:
        active_idx = get_active_oipulse_index()
        if verbose:
            print(f"[*] Executing single silent background CDP fetch (Active Index: {active_idx})...")
        all_data = pulse_client.fetch_active_index(target_index=active_idx)
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        if all_data:
            for idx_name, data in all_data.items():
                data["Trigger_Time"] = now_str
                row_id = save_record_to_db(data, db_path, underlying=idx_name)
                if verbose:
                    tbl_lbl = "oi_strength_sensex" if idx_name == "SENSEX" else "oi_strength"
                    print(f"\n--- OI PULSE ROW 1 ({idx_name} -> {tbl_lbl}, ID={row_id}) ---")
                    for k in ["Trigger_Time", "Row", "Date", "Time", "LTP", "Strength"]:
                        print(f"  {k:12}: {data.get(k, '')}")
            return all_data
        else:
            if verbose:
                print(f"[!] Could not fetch Row 1 for {active_idx}. Ensure OI Pulse Trending OI tab is open and logged in on port {DEBUG_PORT}.")
            return None

    if verbose:
        print(">> Silent CDP Scheduler is active! (Zero Chrome focus stealing) Press Ctrl+C to stop.\n")
    trigger_count = 0

    while not _SCHEDULER_STOP_EVENT.is_set():
        curr_batch = ActiveSchedulerConfig.batch_minutes
        curr_offset = ActiveSchedulerConfig.offset_seconds
        curr_market_only = ActiveSchedulerConfig.market_hours_only

        now = datetime.now()
        auto_trig = is_paper_trade_auto_triggered(now)
        if auto_trig and not getattr(ActiveSchedulerConfig, "auto_paper_trade_triggered", False):
            ActiveSchedulerConfig.auto_paper_trade_triggered = True
            if verbose:
                print(f"[{now.strftime('%Y-%m-%d %H:%M:%S')}] [AUTO-TRIGGER] 09:16 AM reached -> Auto-triggering 'Execute Paper Trade' with default strategy '{getattr(ActiveSchedulerConfig, 'default_strategy', 'PAPERTRADE_TEST_OI_V2')}' (Watching OI Strength)...\n")
        elif not auto_trig:
            ActiveSchedulerConfig.auto_paper_trade_triggered = False

        next_trigger = get_next_trigger(now, curr_batch, curr_offset, market_hours_only=curr_market_only)
        sleep_sec = (next_trigger - now).total_seconds()

        if verbose:
            if sleep_sec > 300:
                hours_left = sleep_sec / 3600.0
                print(f"[WAITING] Market closed. Next trigger at {next_trigger.strftime('%a %Y-%m-%d %H:%M:%S')} (in {hours_left:.1f}h)...", end="\r", flush=True)
            else:
                print(f"[WAITING] Next trigger at {next_trigger.strftime('%H:%M:%S')} (in {sleep_sec:.1f}s, batch={curr_batch}m)...", end="\r", flush=True)

        if sleep_sec > 0:
            if _SCHEDULER_STOP_EVENT.wait(timeout=sleep_sec):
                break

        # Trigger execution at hh:mm:offset_seconds — strictly for the active Live Studio index
        active_idx = get_active_oipulse_index()
        trigger_time = datetime.now()
        trigger_str = trigger_time.strftime("%Y-%m-%d %H:%M:%S")
        trigger_count += 1
        ActiveSchedulerConfig.trigger_count = trigger_count

        if verbose:
            print(f"\n[{trigger_str}] [TRIGGER #{trigger_count}] Silent background fetch for active index: {active_idx}...")
        all_data = pulse_client.fetch_active_index(target_index=active_idx)

        if all_data:
            for idx_name, data in all_data.items():
                data["Trigger_Time"] = trigger_str
                data["Trigger_Count"] = trigger_count
                row_id = save_record_to_db(data, db_path, underlying=idx_name)
                data["id"] = row_id
                tbl_lbl = "oi_strength_sensex" if idx_name == "SENSEX" else "oi_strength"
                if verbose:
                    print("+-------------------------------------------------------------+")
                    print(f"| Index     : {idx_name:<48}|")
                    print(f"| Trigger   : {trigger_str:<48}|")
                    print(f"| DB Row ID : {row_id:<48}|")
                    print(f"| Date      : {data.get('Date', ''):<48}|")
                    print(f"| Time      : {data.get('Time', ''):<48}|")
                    print(f"| LTP       : {data.get('LTP', ''):<48}|")
                    print(f"| Strength  : {data.get('Strength', ''):<48}|")
                    print("+-------------------------------------------------------------+")
                    print(f"   -> Inserted into {tbl_lbl} table (ID: {row_id})\n")
        else:
            if verbose:
                if not is_port_open(DEBUG_PORT):
                    print(f"[!] Notice: Chrome session on port {DEBUG_PORT} not reachable (skipping auto-open to avoid interrupting your work).")
                else:
                    print(f"[!] Notice: Chrome session on port {DEBUG_PORT} is connected, but {active_idx} OI Pulse table not loaded yet.")
                    print("    (Please keep https://oipulse.com/app/options-analysis/trending-oi open and logged in)")
                print("    Will retry automatically on next trigger interval.\n")

        # Brief pause to ensure we don't double trigger in the same second
        _SCHEDULER_STOP_EVENT.wait(timeout=1.0)


def trigger_oipulse_refresh_async(underlying: Optional[str] = None, db_path: Path = DEFAULT_DB_PATH) -> None:
    """
    Triggers a single non-blocking silent background CDP refresh for `underlying`
    (used when Live Studio switches between NIFTY and SENSEX strategies).
    """
    target = normalize_oipulse_index(underlying) if underlying else get_active_oipulse_index()

    def _run_once_silent():
        try:
            client = OIPulseDriver()
            data_map = client.fetch_active_index(target_index=target, max_retries=2, retry_delay=0.6)
            if data_map:
                now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                for idx_name, rec in data_map.items():
                    rec["Trigger_Time"] = now_str
                    rec["Trigger_Count"] = max(1, int(getattr(ActiveSchedulerConfig, "trigger_count", 0) or 0))
                    save_record_to_db(rec, db_path, underlying=idx_name)
        except Exception:
            pass

    threading.Thread(target=_run_once_silent, name=f"OIPulseSwitch_{target}", daemon=True).start()

def start_oipulse_scheduler_background(batch_minutes: Optional[int] = None, offset_seconds: Optional[int] = None, db_path: Path = DEFAULT_DB_PATH, market_hours_only: Optional[bool] = None, auto_launch_chrome: bool = True) -> bool:
    """
    Starts the scheduler as a background daemon thread.
    Safe across Streamlit server reruns (checks if already running and updates config dynamically).
    """
    if batch_minutes is not None:
        ActiveSchedulerConfig.batch_minutes = batch_minutes
    if offset_seconds is not None:
        ActiveSchedulerConfig.offset_seconds = offset_seconds
    if market_hours_only is not None:
        ActiveSchedulerConfig.market_hours_only = market_hours_only

    b_min = ActiveSchedulerConfig.batch_minutes
    o_sec = ActiveSchedulerConfig.offset_seconds
    m_only = ActiveSchedulerConfig.market_hours_only

    if auto_launch_chrome:
        try:
            ensure_chrome_running(url=OIPULSE_TRENDING_OI_URL, port=DEBUG_PORT, restore_previous_focus=True)
        except Exception as e:
            print(f"[!] Warning: Chrome auto-launch encountered error: {e}")

    for t in threading.enumerate():
        if t.name == _THREAD_NAME and t.is_alive():
            return True  # Already running; dynamic config updated above

    def _worker():
        try:
            window_desc = "Mon-Fri 09:15-15:15" if m_only else "24x7"
            print(f"[OI Pulse Scheduler] Background thread started (Interval: {b_min}m, Trigger: :{o_sec:02d}s, Window: {window_desc}, DB: {db_path.name})")
            run_scheduler(
                batch_minutes=b_min,
                offset_seconds=o_sec,
                db_path=db_path,
                run_once=False,
                market_hours_only=m_only,
                verbose=True
            )
        except Exception as e:
            print(f"[!] [OI Pulse Scheduler] Background thread terminated with error: {e}")

    thread = threading.Thread(target=_worker, name=_THREAD_NAME, daemon=True)
    thread.start()
    return True

def main():
    parser = argparse.ArgumentParser(description="OI Pulse Live Strength Scheduler")
    parser.add_argument("-b", "--batch", type=int, default=1, help="Batch time in minutes (default: 1)")
    parser.add_argument("-s", "--offset", type=int, default=14, help="Offset seconds in minute to trigger on (default: 14)")
    parser.add_argument("--db", type=str, default=str(DEFAULT_DB_PATH), help="Target SQLite DB path")
    parser.add_argument("--once", action="store_true", help="Fetch Row 1 once immediately, insert into DB, and exit")
    parser.add_argument("--anytime", action="store_true", help="Run 24x7 without restricting to Mon-Fri 09:15-15:15 market hours")

    args = parser.parse_args()

    try:
        run_scheduler(
            batch_minutes=args.batch,
            offset_seconds=args.offset,
            db_path=Path(args.db),
            run_once=args.once,
            market_hours_only=not args.anytime,
            verbose=True
        )
    except KeyboardInterrupt:
        print("\n\n[INFO] Scheduler stopped by user (Ctrl+C). Exiting.")
        sys.exit(0)

if __name__ == "__main__":
    main()

import json
import logging
import os
import time as _time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

import streamlit as st

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
HEARTBEAT_FILE = PROJECT_ROOT / "data" / "terminal_heartbeats.json"


def record_terminal_heartbeat(
    terminal_type: str,
    broker: str,
    strategy: str,
    is_running: bool,
    pnl: float = 0.0,
    details: str = "",
    extra: Optional[Dict[str, Any]] = None,
) -> None:
    """
    Records a high-frequency heartbeat ping from an active or standby trading terminal.
    Used for multi-tab synchronization and real-time execution monitoring on the same port.
    """
    try:
        HEARTBEAT_FILE.parent.mkdir(parents=True, exist_ok=True)
        now_ts = _time.time()
        now_iso = datetime.now().isoformat()
        now_str = datetime.now().strftime("%H:%M:%S")

        current_data: Dict[str, Any] = {}
        if HEARTBEAT_FILE.exists():
            try:
                with open(HEARTBEAT_FILE, "r", encoding="utf-8") as f:
                    current_data = json.load(f)
            except Exception:
                current_data = {}

        t_key = terminal_type.lower().strip()
        current_data[t_key] = {
            "terminal_type": t_key,
            "broker": broker,
            "strategy": strategy,
            "is_running": bool(is_running),
            "status": "RUNNING" if is_running else "STANDBY",
            "last_ping_ts": now_ts,
            "last_ping_iso": now_iso,
            "last_ping_str": now_str,
            "pnl": float(pnl or 0.0),
            "details": details or ("Auto execution loop active" if is_running else "Standby mode"),
            "extra": extra or {},
        }

        with open(HEARTBEAT_FILE, "w", encoding="utf-8") as f:
            json.dump(current_data, f, indent=2)
    except Exception as e:
        logger.debug("Failed recording terminal heartbeat: %s", e)


def get_terminal_heartbeats(stale_threshold_sec: float = 8.0) -> Dict[str, Any]:
    """
    Retrieves execution heartbeats for all registered terminals.
    Calculates active status based on ping freshness.
    """
    out: Dict[str, Any] = {
        "live": {
            "terminal_type": "live",
            "broker": "Angel One SmartAPI",
            "strategy": "Rolling+50",
            "is_running": False,
            "is_alive": False,
            "status": "STANDBY",
            "last_ping_str": "None",
            "age_sec": 99999,
            "age_display": "Offline",
            "pnl": 0.0,
        },
        "paper": {
            "terminal_type": "paper",
            "broker": "Kotak Neo Live Priority",
            "strategy": "Rolling+50",
            "is_running": False,
            "is_alive": False,
            "status": "STANDBY",
            "last_ping_str": "None",
            "age_sec": 99999,
            "age_display": "Offline",
            "pnl": 0.0,
        },
    }

    if not HEARTBEAT_FILE.exists():
        return out

    try:
        with open(HEARTBEAT_FILE, "r", encoding="utf-8") as f:
            raw = json.load(f)
    except Exception as e:
        logger.debug("Error reading terminal heartbeats: %s", e)
        return out

    now_ts = _time.time()
    for k in ("live", "paper"):
        if k in raw and isinstance(raw[k], dict):
            entry = dict(raw[k])
            last_ts = float(entry.get("last_ping_ts", 0.0))
            age = max(0.0, now_ts - last_ts)
            entry["age_sec"] = age
            if age < 5:
                entry["age_display"] = f"{int(age)}s ago"
            elif age < 60:
                entry["age_display"] = f"{int(age)}s ago"
            elif age < 3600:
                entry["age_display"] = f"{int(age // 60)}m ago"
            else:
                entry["age_display"] = "Offline"

            is_running = bool(entry.get("is_running", False))
            is_alive = is_running and (age <= stale_threshold_sec)
            entry["is_alive"] = is_alive

            if is_alive:
                entry["status"] = "RUNNING"
            elif is_running:
                entry["status"] = "DISCONNECTED"
            else:
                entry["status"] = "STANDBY"

            out[k] = entry

    return out


def update_browser_tab_title(title: str) -> None:
    """
    Dynamically updates the browser tab title in real-time via client-side DOM injection.
    Allows distinguishing Live vs Paper terminal tabs at a glance from the browser bar.
    """
    escaped_title = json.dumps(title)
    st.markdown(
        f"""
        <script>
            (function() {{
                try {{
                    const newTitle = {escaped_title};
                    if (window.parent && window.parent.document) {{
                        window.parent.document.title = newTitle;
                    }}
                    document.title = newTitle;
                }} catch (e) {{}}
            }})();
        </script>
        """,
        unsafe_allow_html=True,
    )


def render_cross_terminal_status(current_terminal: str = "live") -> None:
    """
    Renders an enterprise multi-terminal status hub widget at the top of the workspace.
    Displays live status of both Angel One Live Terminal and Kotak Paper Terminal on port 8501.
    """
    heartbeats = get_terminal_heartbeats(stale_threshold_sec=8.0)
    live_hb = heartbeats.get("live", {})
    paper_hb = heartbeats.get("paper", {})

    live_running = live_hb.get("is_alive", False)
    paper_running = paper_hb.get("is_alive", False)

    live_badge = (
        '<span style="color:#00e676; font-weight:700;">🟢 ACTIVE</span>'
        if live_running
        else ('<span style="color:#ff5252; font-weight:700;">🔴 DISCONNECTED</span>' if live_hb.get("is_running") else '<span style="color:#94a3b8; font-weight:600;">⚪ STANDBY</span>')
    )
    paper_badge = (
        '<span style="color:#38bdf8; font-weight:700;">🔵 ACTIVE</span>'
        if paper_running
        else ('<span style="color:#ff5252; font-weight:700;">🔴 DISCONNECTED</span>' if paper_hb.get("is_running") else '<span style="color:#94a3b8; font-weight:600;">⚪ STANDBY</span>')
    )

    live_broker_short = "Angel One" if "ANGEL" in live_hb.get("broker", "").upper() else live_hb.get("broker", "Angel One")
    paper_broker_short = "Kotak Neo" if "KOTAK" in paper_hb.get("broker", "").upper() else paper_hb.get("broker", "Kotak Neo")

    st.markdown(
        f"""
        <div style="background: rgba(15, 23, 42, 0.7); border: 1px solid rgba(255, 255, 255, 0.08); border-radius: 10px; padding: 8px 14px; margin-bottom: 12px; display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 10px;">
            <div style="display: flex; align-items: center; gap: 8px; font-size: 0.82rem;">
                <span style="font-weight: 700; color: #f8fafc;">📡 Dual-Terminal Hub (:8501):</span>
            </div>
            <div style="display: flex; align-items: center; gap: 16px; font-size: 0.80rem; flex-wrap: wrap;">
                <div style="background: rgba(0, 230, 118, 0.08); border: 1px solid {'#00e676' if live_running else 'rgba(255,255,255,0.1)'}; padding: 3px 10px; border-radius: 6px;">
                    ⚡ <strong>Live ({live_broker_short})</strong>: {live_badge} &bull; Strat: <code>{live_hb.get('strategy', 'Rolling+50')}</code> &bull; <span style="color:#cbd5e1;">Ping: {live_hb.get('age_display', 'N/A')}</span>
                </div>
                <div style="background: rgba(56, 189, 248, 0.08); border: 1px solid {'#38bdf8' if paper_running else 'rgba(255,255,255,0.1)'}; padding: 3px 10px; border-radius: 6px;">
                    📈 <strong>Paper ({paper_broker_short})</strong>: {paper_badge} &bull; Strat: <code>{paper_hb.get('strategy', 'Rolling+50')}</code> &bull; <span style="color:#cbd5e1;">Ping: {paper_hb.get('age_display', 'N/A')}</span>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

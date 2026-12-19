import logging
import math
import os
import re
import sys
import time as _time
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Ensure project root is in sys.path when executed via 'streamlit run'
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

try:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    HAS_PLOTLY = True
except ImportError:
    go = None
    make_subplots = None
    HAS_PLOTLY = False

from app.data.instrument_loader import (
    DEFAULT_INDEX_EXPIRIES,
    INDEX_LOT_SIZES,
    NIFTY_STANDARD_INSTRUMENTS,
    load_nse_equities,
)
from app.database.live_database import get_live_db
from app.gateways.gateway_factory import (
    LIVE_BROKER_ACCOUNTS,
    get_gateway,
    resolve_live_broker_account,
)
from app.monitoring.audit_logger import log_audit_event, record_session_visit
from app.risk.position_sizing import (
    BASE_CAPITAL_SLAB,
    BASE_RISK_PER_TRADE,
    BASE_TRADE_MARGIN_PCT,
    DEFAULT_MAX_DAILY_TARGETS,
    DEFAULT_MAX_TRADES_PER_DAY,
    NIFTY_DEFAULT_SL_POINTS,
    SHORT_DEFAULT_SL_PCT,
    calculate_nifty_or_pct_sl_target,
    calculate_slab_quantity,
    compute_capital_slab_multiplier,
    compute_slab_risk_profile,
    compute_trade_margin_budget,
    is_nifty_instrument,
    is_sensex_instrument,
    parse_manual_lots_input,
    resolve_manual_or_auto_quantity,
)
from app.strategy.custom_strategy import (
    CustomStrategyConfig,
    calculate_custom_indicators,
    evaluate_live_hh_ll_signal,
    generate_custom_signal,
    score_custom_row,
)
from app.strategy.strategy_store import get_strategy, list_strategy_names, save_strategy
from app.strategy.oipulse_resolver import (
    calculate_oipulse_strike_and_type,
    calculate_option_price,
    get_live_oipulse_status,
    get_or_fetch_active_option_candles,
    is_nifty_expiry_day,
    parse_oipulse_contract_symbol,
    resolve_dual_ce_pe_watchlist,
    resolve_nearest_expiry_date,
    resolve_oipulse_option,
    validate_oipulse_contract_symbol,
)
from app.notification.whatsapp_notifier import (
    get_whatsapp_config,
    send_emergency_square_off_alert,
    send_test_whatsapp_alert,
    send_trade_entry_alert,
    send_trade_exit_alert,
    send_trade_modification_alert,
    send_active_trade_periodic_update,
    send_oi_rolling_option_periodic_update,
    send_live_trade_connected_alert,
    send_live_trade_disconnected_alert,
    send_standby_summary_alert,
    get_terminal_state,
    update_terminal_state,
    format_duration,
)
from app.notification.phone_link_sms_notifier import (
    DEFAULT_SMS_PHONE,
    check_phone_link_status,
    get_sms_config,
    send_test_sms_alert,
    set_sms_runtime_config,
)
from app.monitoring.terminal_heartbeat import (
    record_terminal_heartbeat,
    update_browser_tab_title,
)
from app.ui.paper_trade_app import (
    build_indicator_detail_texts,
    build_score_details_html,
    evaluate_option_instrument_snapshot,
    get_completed_signal_candles,
    render_html_block,
    render_option_candlestick_chart,
    render_paper_trade_hud_and_watchtower,
    select_dual_option_long_entry,
    should_evaluate_signal_bar_close,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def check_market_trading_hours() -> tuple:
    """
    Validates regular Indian stock market hours (NSE/BSE).
    Market hours: Monday to Friday, 09:15:00 to 15:30:00 IST.
    Returns (is_open: bool, message: str).
    """
    now = datetime.now()
    if now.weekday() >= 5:
        day_name = "Saturday" if now.weekday() == 5 else "Sunday"
        return False, f"Market Closed ({day_name} - Weekend). Regular market hours: 09:15 to 15:30 IST (Mon - Fri)."
    now_time = now.time()
    if now_time < time(9, 15, 0):
        return False, f"Market Closed (Pre-market). Regular trading starts at 09:15:00 IST (Current time: {now.strftime('%H:%M:%S')})."
    if now_time > time(15, 30, 0):
        return False, f"Market Closed (Post-market). Regular trading ended at 15:30:00 IST (Current time: {now.strftime('%H:%M:%S')})."
    return True, "Market Open (09:15:00 to 15:30:00 IST)."


def parse_time_param(val, default_time: time) -> time:
    """Safely parses a string or time object into datetime.time."""
    if isinstance(val, time):
        return val
    if isinstance(val, str) and val.strip():
        try:
            parts = [int(p) for p in val.strip().split(":")]
            return time(parts[0], parts[1], parts[2] if len(parts) > 2 else 0)
        except Exception:
            return default_time
    return default_time


MIN_OPTION_LONG_SCORE = 5   # PE/CE Long trades strictly require Total Score > +5 (i.e. >= +6)
MAX_OPTION_SHORT_SCORE = -2  # PE/CE Short sell trades strictly require Total Score < -2 (i.e. <= -3)
SHORT_TRADE_SL_PCT = 15.0    # Short sell SL = 15% of entry LTP (Target +30% & multi-tier trailing unchanged)
OTM_HEDGE_LOTS = 5           # Buy 5 lots of far-OTM same-type hedge (LTP <= ₹2) first, reuse till 15:15
OTM_HEDGE_MAX_LTP = 2.0      # OTM hedge LTP ceiling (<= ₹2)
ALLOWED_STUDIO_STRATEGIES = ["Rolling+50", "Sensex-Momentum"]
LIVE_TRADE_DIRECTION_OPTIONS = [
    "🟢 LONG Only (Option Buying)",
    "🔴 SHORT Only (Option Selling + 5-Lot OTM Hedge)",
    "🟣 BOTH (LONG & SHORT)",
]
OI_ROLLING_WHATSAPP_INTERVAL_SECONDS = 120.0  # Every 2 minutes


def maybe_send_oi_rolling_whatsapp_update(
    session_state: Dict[str, Any],
    broker_key: str,
    gateway: str,
    strategy: str,
    underlying: str,
    underlying_ltp: float,
    oi_status: Optional[Dict[str, Any]] = None,
    dual_watchlist: Optional[Dict[str, Any]] = None,
    ce_snap: Optional[Dict[str, Any]] = None,
    pe_snap: Optional[Dict[str, Any]] = None,
    active_instrument: Optional[str] = None,
    live_ltp: Optional[float] = None,
    latest_signal: Optional[str] = None,
    latest_score: Optional[int] = None,
    active_open_trade: Optional[Dict[str, Any]] = None,
    is_live_running: bool = False,
    is_mkt_open: bool = True,
    direction_mode: Optional[str] = None,
    account_name: Optional[str] = None,
    interval_seconds: float = OI_ROLLING_WHATSAPP_INTERVAL_SECONDS,
    now_ts: Optional[float] = None,
    force: bool = False,
    notifier_fn: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    Dispatches a WhatsApp update every 2 minutes (120s) for the active OI rolling
    option instrument(s) (CE and/or PE) currently tracked in Live Studio.
    """
    if not force:
        if not session_state.get("wa_enabled", True):
            return {"sent": False, "reason": "wa_disabled"}
        if not session_state.get("wa_oi_rolling_enabled", True):
            return {"sent": False, "reason": "oi_rolling_wa_disabled"}
        if not (is_mkt_open or is_live_running):
            return {"sent": False, "reason": "market_closed"}

    oi_st = oi_status or {}
    dw = dual_watchlist or {}

    ce_sym = (ce_snap or {}).get("symbol") or dw.get("ce_symbol")
    ce_stk = (ce_snap or {}).get("strike") if ce_snap else dw.get("ce_strike")
    ce_ltp_val = (ce_snap or {}).get("live_ltp") if ce_snap else None
    ce_sig_val = ((ce_snap or {}).get("sig_disp") or (ce_snap or {}).get("latest_signal")) if ce_snap else None
    ce_score_val = (ce_snap or {}).get("latest_score") if ce_snap else None

    pe_sym = (pe_snap or {}).get("symbol") or dw.get("pe_symbol")
    pe_stk = (pe_snap or {}).get("strike") if pe_snap else dw.get("pe_strike")
    pe_ltp_val = (pe_snap or {}).get("live_ltp") if pe_snap else None
    pe_sig_val = ((pe_snap or {}).get("sig_disp") or (pe_snap or {}).get("latest_signal")) if pe_snap else None
    pe_score_val = (pe_snap or {}).get("latest_score") if pe_snap else None

    raw_oi_sym = str(
        oi_st.get("active_instrument")
        or oi_st.get("resolved_symbol")
        or active_instrument
        or ""
    ).strip()
    raw_oi_u = raw_oi_sym.upper()
    active_oi_sym = raw_oi_sym if (raw_oi_u.endswith("CE") or raw_oi_u.endswith("PE")) else None
    active_oi_opt_type = str(oi_st.get("option_type") or "").strip().upper() or (
        "CE" if (active_oi_sym and active_oi_sym.upper().endswith("CE"))
        else ("PE" if (active_oi_sym and active_oi_sym.upper().endswith("PE")) else None)
    )

    if not ce_sym and not pe_sym and active_oi_sym:
        if active_oi_sym.upper().endswith("CE"):
            ce_sym = active_oi_sym
            ce_stk = oi_st.get("strike")
            ce_ltp_val = live_ltp
            ce_sig_val = latest_signal
            ce_score_val = latest_score
        elif active_oi_sym.upper().endswith("PE"):
            pe_sym = active_oi_sym
            pe_stk = oi_st.get("strike")
            pe_ltp_val = live_ltp
            pe_sig_val = latest_signal
            pe_score_val = latest_score

    if not (ce_sym or pe_sym or active_oi_sym):
        return {"sent": False, "reason": "no_option_instrument"}

    timer_key = f"wa_last_oi_rolling_update_{broker_key}"
    curr_ts = float(now_ts if now_ts is not None else _time.time())
    last_ts = float(session_state.get(timer_key) or 0.0)
    interval_val = max(10.0, float(interval_seconds or OI_ROLLING_WHATSAPP_INTERVAL_SECONDS))
    if not force and last_ts > 0.0 and (curr_ts - last_ts) < interval_val:
        return {
            "sent": False,
            "reason": "throttled",
            "next_in_sec": round(interval_val - (curr_ts - last_ts), 1),
        }

    und_u = str(underlying or "NIFTY").strip().upper()
    expiry_disp = dw.get("expiry_display") or oi_st.get("expiry_display")
    adj_val = dw.get("adjustment", oi_st.get("adjustment"))
    if und_u == "SENSEX":
        adj_label = "ATM (0)"
    elif adj_val is not None:
        try:
            adj_int = int(adj_val)
            adj_label = f"{adj_int:+d} pts" if adj_int != 0 else "ATM (0 pts)"
        except Exception:
            adj_label = str(adj_val)
    else:
        adj_label = None

    sess_status = "🟢 LIVE ACTIVE" if is_live_running else "⏸️ STANDBY WATCH"
    open_sym = str((active_open_trade or {}).get("symbol") or "").strip() or None
    dispatch_fn = notifier_fn or send_oi_rolling_option_periodic_update
    channel_extra = {} if notifier_fn is not None else {"wa_enabled": True, "sms_enabled": False}

    res = dispatch_fn(
        gateway=gateway,
        strategy=strategy,
        underlying=und_u,
        underlying_ltp=float(underlying_ltp or 0.0),
        oi_strength_str=str(oi_st.get("strength_str") or "0%"),
        ce_symbol=ce_sym,
        ce_strike=ce_stk,
        ce_ltp=ce_ltp_val,
        ce_signal=ce_sig_val,
        ce_score=ce_score_val,
        pe_symbol=pe_sym,
        pe_strike=pe_stk,
        pe_ltp=pe_ltp_val,
        pe_signal=pe_sig_val,
        pe_score=pe_score_val,
        active_oi_symbol=active_oi_sym,
        active_oi_option_type=active_oi_opt_type,
        expiry_display=expiry_disp,
        weekday_adj_label=adj_label,
        session_status=sess_status,
        direction_mode=direction_mode,
        active_trade_symbol=open_sym,
        interval_minutes=max(1, int(round(interval_val / 60.0))),
        phone=session_state.get("wa_phone"),
        api_key=session_state.get("wa_apikey"),
        provider=session_state.get("wa_prov"),
        sync=bool(force),
        account_name=account_name,
        **channel_extra,
    )
    session_state[timer_key] = curr_ts
    return {
        "sent": True,
        "result": res,
        "ce_symbol": ce_sym,
        "pe_symbol": pe_sym,
        "active_oi_symbol": active_oi_sym,
    }


def any_live_alert_channel_enabled(session_state: Dict[str, Any]) -> bool:
    """Returns True if either WhatsApp or Mobile SMS (Phone Link) trade alerts are enabled."""
    wa_on = bool(session_state.get("wa_enabled", True))
    sms_default = bool(get_sms_config().get("enabled", True))
    sms_on = bool(session_state.get("sms_enabled", sms_default))
    return wa_on or sms_on


def build_live_alert_channel_kwargs(session_state: Dict[str, Any]) -> Dict[str, Any]:
    """Builds unified WhatsApp + Phone Link Mobile SMS channel arguments for Live Studio alerts."""
    sms_cfg = get_sms_config()
    return {
        "phone": session_state.get("wa_phone"),
        "api_key": session_state.get("wa_apikey"),
        "provider": session_state.get("wa_prov"),
        "wa_enabled": bool(session_state.get("wa_enabled", True)),
        "sms_enabled": bool(session_state.get("sms_enabled", sms_cfg.get("enabled", True))),
        "sms_phone": session_state.get("sms_phone") or sms_cfg.get("phone", DEFAULT_SMS_PHONE),
    }


def maybe_send_oi_rolling_sms_update(
    session_state: Dict[str, Any],
    broker_key: str,
    gateway: str,
    strategy: str,
    underlying: str,
    underlying_ltp: float,
    oi_status: Optional[Dict[str, Any]] = None,
    dual_watchlist: Optional[Dict[str, Any]] = None,
    ce_snap: Optional[Dict[str, Any]] = None,
    pe_snap: Optional[Dict[str, Any]] = None,
    active_instrument: Optional[str] = None,
    live_ltp: Optional[float] = None,
    latest_signal: Optional[str] = None,
    latest_score: Optional[int] = None,
    active_open_trade: Optional[Dict[str, Any]] = None,
    is_live_running: bool = False,
    is_mkt_open: bool = True,
    direction_mode: Optional[str] = None,
    account_name: Optional[str] = None,
    interval_seconds: float = OI_ROLLING_WHATSAPP_INTERVAL_SECONDS,
    now_ts: Optional[float] = None,
    force: bool = False,
    notifier_fn: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    Dispatches a Mobile SMS update (via Windows Phone Link) every 2 minutes (120s)
    for the active OI rolling option instrument(s) (CE and/or PE) tracked in Live Studio.
    """
    if not force:
        if not session_state.get("sms_enabled", True):
            return {"sent": False, "reason": "sms_disabled"}
        if not session_state.get("sms_oi_rolling_enabled", True):
            return {"sent": False, "reason": "oi_rolling_sms_disabled"}
        if not (is_mkt_open or is_live_running):
            return {"sent": False, "reason": "market_closed"}

    oi_st = oi_status or {}
    dw = dual_watchlist or {}

    ce_sym = (ce_snap or {}).get("symbol") or dw.get("ce_symbol")
    ce_stk = (ce_snap or {}).get("strike") if ce_snap else dw.get("ce_strike")
    ce_ltp_val = (ce_snap or {}).get("live_ltp") if ce_snap else None
    ce_sig_val = ((ce_snap or {}).get("sig_disp") or (ce_snap or {}).get("latest_signal")) if ce_snap else None
    ce_score_val = (ce_snap or {}).get("latest_score") if ce_snap else None

    pe_sym = (pe_snap or {}).get("symbol") or dw.get("pe_symbol")
    pe_stk = (pe_snap or {}).get("strike") if pe_snap else dw.get("pe_strike")
    pe_ltp_val = (pe_snap or {}).get("live_ltp") if pe_snap else None
    pe_sig_val = ((pe_snap or {}).get("sig_disp") or (pe_snap or {}).get("latest_signal")) if pe_snap else None
    pe_score_val = (pe_snap or {}).get("latest_score") if pe_snap else None

    raw_oi_sym = str(
        oi_st.get("active_instrument")
        or oi_st.get("resolved_symbol")
        or active_instrument
        or ""
    ).strip()
    raw_oi_u = raw_oi_sym.upper()
    active_oi_sym = raw_oi_sym if (raw_oi_u.endswith("CE") or raw_oi_u.endswith("PE")) else None
    active_oi_opt_type = str(oi_st.get("option_type") or "").strip().upper() or (
        "CE" if (active_oi_sym and active_oi_sym.upper().endswith("CE"))
        else ("PE" if (active_oi_sym and active_oi_sym.upper().endswith("PE")) else None)
    )

    if not ce_sym and not pe_sym and active_oi_sym:
        if active_oi_sym.upper().endswith("CE"):
            ce_sym = active_oi_sym
            ce_stk = oi_st.get("strike")
            ce_ltp_val = live_ltp
            ce_sig_val = latest_signal
            ce_score_val = latest_score
        elif active_oi_sym.upper().endswith("PE"):
            pe_sym = active_oi_sym
            pe_stk = oi_st.get("strike")
            pe_ltp_val = live_ltp
            pe_sig_val = latest_signal
            pe_score_val = latest_score

    if not (ce_sym or pe_sym or active_oi_sym):
        return {"sent": False, "reason": "no_option_instrument"}

    timer_key = f"sms_last_oi_rolling_update_{broker_key}"
    curr_ts = float(now_ts if now_ts is not None else _time.time())
    last_ts = float(session_state.get(timer_key) or 0.0)
    interval_val = max(10.0, float(interval_seconds or OI_ROLLING_WHATSAPP_INTERVAL_SECONDS))
    if not force and last_ts > 0.0 and (curr_ts - last_ts) < interval_val:
        return {
            "sent": False,
            "reason": "throttled",
            "next_in_sec": round(interval_val - (curr_ts - last_ts), 1),
        }

    und_u = str(underlying or "NIFTY").strip().upper()
    expiry_disp = dw.get("expiry_display") or oi_st.get("expiry_display")
    adj_val = dw.get("adjustment", oi_st.get("adjustment"))
    if und_u == "SENSEX":
        adj_label = "ATM (0)"
    elif adj_val is not None:
        try:
            adj_int = int(adj_val)
            adj_label = f"{adj_int:+d} pts" if adj_int != 0 else "ATM (0 pts)"
        except Exception:
            adj_label = str(adj_val)
    else:
        adj_label = None

    sess_status = "LIVE ACTIVE" if is_live_running else "STANDBY WATCH"
    open_sym = str((active_open_trade or {}).get("symbol") or "").strip() or None
    dispatch_fn = notifier_fn or send_oi_rolling_option_periodic_update

    res = dispatch_fn(
        gateway=gateway,
        strategy=strategy,
        underlying=und_u,
        underlying_ltp=float(underlying_ltp or 0.0),
        oi_strength_str=str(oi_st.get("strength_str") or "0%"),
        ce_symbol=ce_sym,
        ce_strike=ce_stk,
        ce_ltp=ce_ltp_val,
        ce_signal=ce_sig_val,
        ce_score=ce_score_val,
        pe_symbol=pe_sym,
        pe_strike=pe_stk,
        pe_ltp=pe_ltp_val,
        pe_signal=pe_sig_val,
        pe_score=pe_score_val,
        active_oi_symbol=active_oi_sym,
        active_oi_option_type=active_oi_opt_type,
        expiry_display=expiry_disp,
        weekday_adj_label=adj_label,
        session_status=sess_status,
        direction_mode=direction_mode,
        active_trade_symbol=open_sym,
        interval_minutes=max(1, int(round(interval_val / 60.0))),
        sync=bool(force),
        account_name=account_name,
        wa_enabled=False,
        sms_enabled=True,
        sms_phone=session_state.get("sms_phone") or DEFAULT_SMS_PHONE,
    )
    session_state[timer_key] = curr_ts
    return {
        "sent": True,
        "result": res,
        "ce_symbol": ce_sym,
        "pe_symbol": pe_sym,
        "active_oi_symbol": active_oi_sym,
    }


def normalize_live_direction_mode(label: Any) -> str:
    """Maps the Live Studio Trade Direction combo selection to 'LONG', 'SHORT', or 'BOTH'."""
    s = str(label or "LONG").strip().upper()
    if "BOTH" in s:
        return "BOTH"
    if "SHORT" in s:
        return "SHORT"
    return "LONG"


def is_option_short_signal_valid(
    opt_type: str,
    latest_signal: str,
    latest_score: int,
    max_short_score: int = MAX_OPTION_SHORT_SCORE,
) -> bool:
    """
    Validates whether a PE or CE Short (SELL) option trade entry is allowed:
    - Strictly requires latest_signal == "SHORT"
    - Strictly requires latest_score < max_short_score (-2, i.e. <= -3)
    """
    opt = str(opt_type or "").strip().upper()
    sig = str(latest_signal or "").strip().upper()
    if opt not in ("CE", "PE"):
        return False
    try:
        score_val = int(latest_score)
        max_sc = int(max_short_score)
    except Exception:
        return False
    return sig == "SHORT" and score_val < max_sc


def select_dual_option_short_entry(
    ce_eval: Optional[Dict[str, Any]],
    pe_eval: Optional[Dict[str, Any]],
    max_short_score: int = MAX_OPTION_SHORT_SCORE,
    oi_strength_val: float = 0.0,
    ce_strength: float = 20.0,
    pe_strength: float = -20.0,
) -> Optional[Dict[str, Any]]:
    """
    Watches BOTH CE and PE rolling OI option evaluations simultaneously and selects a SHORT (SELL)
    entry whenever EITHER CE or PE closes a Signal Bar with signal == 'SHORT' and score < -2 (<= -3).
    If BOTH qualify on the same bar close:
      1. More negative score wins.
      2. If tied, favor selling PE on strong bullish OI (> ce_strength) or selling CE on strong bearish OI (< pe_strength).
    """
    raw_indices = {"NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY", "SENSEX"}
    qualified: List[Dict[str, Any]] = []

    for leg_type, cand in (("CE", ce_eval), ("PE", pe_eval)):
        if not isinstance(cand, dict):
            continue
        sym = str(cand.get("symbol") or "").strip().upper()
        if not sym or sym in raw_indices or not sym.endswith(leg_type):
            continue
        # Allow immediate intrabar SHORT entry when live price crosses below previous 35-bar LOW
        # without waiting for the current 1-minute candle to close
        if not (cand.get("is_signal_bar_close", True) or cand.get("live_ll_breakdown", False)):
            continue
        ltp = float(cand.get("ltp") or cand.get("live_ltp") or 0.0)
        if ltp <= 0.0:
            continue
        sig = str(cand.get("signal") or cand.get("latest_signal") or "HOLD").strip().upper()
        score = int(cand.get("score") if cand.get("score") is not None else (cand.get("latest_score") or 0))
        if is_option_short_signal_valid(
            opt_type=leg_type,
            latest_signal=sig,
            latest_score=score,
            max_short_score=max_short_score,
        ):
            qualified.append({
                "option_type": leg_type,
                "symbol": sym,
                "signal": sig,
                "score": score,
                "ltp": ltp,
                "last_bar_str": cand.get("last_bar_str"),
            })

    if not qualified:
        return None
    if len(qualified) == 1:
        return qualified[0]

    ce_q = next(q for q in qualified if q["option_type"] == "CE")
    pe_q = next(q for q in qualified if q["option_type"] == "PE")
    if ce_q["score"] < pe_q["score"]:
        return ce_q
    if pe_q["score"] < ce_q["score"]:
        return pe_q
    if float(oi_strength_val or 0.0) > float(ce_strength):
        return pe_q
    if float(oi_strength_val or 0.0) < float(pe_strength):
        return ce_q
    return pe_q if float(oi_strength_val or 0.0) >= 0.0 else ce_q


def find_otm_hedge_contract(
    gateway: Any,
    underlying: str,
    option_type: str,
    main_strike: int,
    expiry_code: str,
    max_ltp: float = OTM_HEDGE_MAX_LTP,
    max_steps: int = 60,
) -> Optional[Dict[str, Any]]:
    """
    Finds the nearest far-OTM same-type option contract whose live LTP satisfies 0 < LTP <= max_ltp (₹2.00)
    to serve as a 5-lot margin-benefit hedge before short selling.
    - For CE short: searches outward to higher strikes (+step).
    - For PE short: searches outward to lower strikes (-step).
    Returns {'symbol', 'strike', 'option_type', 'expiry_code', 'ltp'} or None.
    """
    und = str(underlying or "NIFTY").strip().upper()
    opt = str(option_type or "").strip().upper()
    exp = str(expiry_code or "").strip().upper()
    if opt not in ("CE", "PE") or not exp or int(main_strike or 0) <= 0:
        return None

    step = 100 if und in ("BANKNIFTY", "SENSEX") else (25 if und == "MIDCPNIFTY" else 50)
    direction = 1 if opt == "CE" else -1
    ltp_cache: Dict[int, float] = {}

    def _probe(k: int) -> Tuple[Optional[str], int, float]:
        stk = int(main_strike) + direction * k * step
        if stk <= 0:
            return None, stk, 0.0
        sym = f"{und}{exp}{stk}{opt}"
        is_ok, _ = validate_oipulse_contract_symbol(sym, underlying=und)
        if not is_ok:
            return None, stk, 0.0
        if stk not in ltp_cache:
            try:
                val = float(gateway.get_ltp(sym) or 0.0)
            except Exception:
                val = 0.0
            ltp_cache[stk] = val
        return sym, stk, ltp_cache[stk]

    # Phase 1: Coarse outward scan to quickly bracket the first strike with 0 < LTP <= max_ltp
    coarse_stride = 4 if step >= 100 else 5
    bracket_hi_k: Optional[int] = None
    bracket_lo_k: int = 1

    k = coarse_stride
    while k <= max_steps:
        sym, stk, px = _probe(k)
        if sym and 0.0 < px <= float(max_ltp):
            bracket_hi_k = k
            break
        if sym and px > float(max_ltp):
            bracket_lo_k = k + 1
        k += coarse_stride

    # Phase 2: Fine search inside the bracket to pick the NEAREST OTM strike with 0 < LTP <= max_ltp
    best_candidate: Optional[Dict[str, Any]] = None
    if bracket_hi_k is not None:
        search_start = max(1, bracket_lo_k)
        search_end = bracket_hi_k
    else:
        # Fallback full linear scan if coarse probes missed a liquid strike
        search_start = 1
        search_end = min(max_steps, 25)

    for step_k in range(search_start, search_end + 1):
        sym, stk, px = _probe(step_k)
        if sym and 0.0 < px <= float(max_ltp):
            best_candidate = {
                "symbol": sym,
                "strike": stk,
                "option_type": opt,
                "expiry_code": exp,
                "ltp": round(px, 2),
            }
            break

    return best_candidate


def ensure_otm_hedge_for_short(
    gateway: Any,
    session_state: Any,
    broker_key: str,
    underlying: str,
    option_type: str,
    main_strike: int,
    expiry_code: str,
    lot_size: int,
    product: str,
    hedge_lots: int = OTM_HEDGE_LOTS,
    max_ltp: float = OTM_HEDGE_MAX_LTP,
    today_str: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Ensures a 5-lot same-type far-OTM hedge (LTP <= ₹2) is open BEFORE placing a SHORT SELL order.
    - Reuses today's already-open hedge of the same (underlying, expiry_code, option_type) until 15:15 square-off.
    - Otherwise finds nearest far-OTM strike with 0 < LTP <= ₹2 and places a BUY market order FIRST.
    - Returns {'status': 'BOUGHT' | 'REUSED' | 'ERROR', 'hedge': dict | None, 'message': str}.
    """
    und = str(underlying or "NIFTY").strip().upper()
    opt = str(option_type or "").strip().upper()
    exp = str(expiry_code or "").strip().upper()
    day_s = str(today_str or date.today())
    hedge_qty = max(1, int(hedge_lots or OTM_HEDGE_LOTS)) * max(1, int(lot_size or 1))
    state_key = f"live_active_otm_hedges_{broker_key}"
    hedge_slot = f"{und}_{exp}_{opt}"

    hedges_map = dict(session_state.get(state_key) or {}) if session_state is not None else {}
    existing = hedges_map.get(hedge_slot)
    if existing and str(existing.get("session_date")) == day_s and int(existing.get("quantity", 0)) >= hedge_qty:
        return {
            "status": "REUSED",
            "hedge": existing,
            "message": f"Reusing active {hedge_lots}-lot OTM hedge {existing['symbol']} ({existing['quantity']} qty @ ₹{existing.get('entry_price', 0.0):.2f})",
        }

    # Also inspect live broker positions to avoid duplicate hedge buys after a Streamlit refresh
    try:
        if hasattr(gateway, "get_positions"):
            for pos in gateway.get_positions() or []:
                p_sym = str(pos.get("tradingsymbol") or pos.get("symbol") or "").strip().upper()
                p_qty = int(float(pos.get("netqty") or pos.get("quantity") or pos.get("qty") or 0))
                if p_qty >= hedge_qty and p_sym.startswith(und) and p_sym.endswith(opt):
                    parsed_p = parse_oipulse_contract_symbol(p_sym, underlying=und)
                    if parsed_p and parsed_p.get("expiry_code") == exp:
                        p_stk = int(parsed_p.get("strike") or 0)
                        is_otm = (opt == "CE" and p_stk > int(main_strike)) or (opt == "PE" and p_stk < int(main_strike))
                        if is_otm:
                            reused_rec = {
                                "symbol": p_sym,
                                "strike": p_stk,
                                "option_type": opt,
                                "expiry_code": exp,
                                "quantity": hedge_qty,
                                "lots": int(hedge_lots or OTM_HEDGE_LOTS),
                                "entry_price": float(pos.get("buyavgprice") or pos.get("avg_price") or 0.0),
                                "entry_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                                "order_id": "BROKER-EXISTING",
                                "session_date": day_s,
                            }
                            hedges_map[hedge_slot] = reused_rec
                            if session_state is not None:
                                session_state[state_key] = hedges_map
                            return {
                                "status": "REUSED",
                                "hedge": reused_rec,
                                "message": f"Reusing existing broker {hedge_lots}-lot OTM hedge {p_sym} ({hedge_qty} qty)",
                            }
    except Exception as pos_err:
        logger.debug("OTM hedge broker position check note: %s", pos_err)

    cand = find_otm_hedge_contract(
        gateway=gateway,
        underlying=und,
        option_type=opt,
        main_strike=int(main_strike),
        expiry_code=exp,
        max_ltp=float(max_ltp),
    )
    if not cand:
        return {
            "status": "ERROR",
            "hedge": None,
            "message": f"No {und} {opt} OTM hedge contract found with LTP <= ₹{float(max_ltp):.2f} (expiry {exp}). Short sell aborted for margin safety.",
        }

    try:
        hedge_order = gateway.place_market_order(
            symbol=cand["symbol"],
            side="BUY",
            quantity=hedge_qty,
            reference_price=cand["ltp"],
            product=product,
        )
    except Exception as ord_err:
        return {
            "status": "ERROR",
            "hedge": None,
            "message": f"OTM hedge BUY order failed on {cand['symbol']}: {ord_err}",
        }

    h_oid = str(getattr(hedge_order, "order_id", "") or "")
    h_status = str(getattr(hedge_order, "status", "") or "").upper()
    if h_status == "REJECTED":
        return {
            "status": "ERROR",
            "hedge": None,
            "message": f"OTM hedge BUY order REJECTED on {cand['symbol']}: {getattr(hedge_order, 'reason', 'Rejected')}",
        }
    if getattr(gateway, "live_order_routing", False):
        oid_u = h_oid.upper()
        if not (oid_u.startswith("ANGEL-LIVE") or oid_u.startswith("KOTAK-LIVE") or oid_u.startswith("NEO-")):
            return {
                "status": "ERROR",
                "hedge": None,
                "message": f"OTM hedge BUY order on {cand['symbol']} was not confirmed by live broker API ({h_oid}). Short sell aborted.",
            }

    hedge_rec = {
        "symbol": cand["symbol"],
        "strike": cand["strike"],
        "option_type": opt,
        "expiry_code": exp,
        "quantity": hedge_qty,
        "lots": int(hedge_lots or OTM_HEDGE_LOTS),
        "entry_price": float(getattr(hedge_order, "fill_price", None) or cand["ltp"]),
        "entry_time": getattr(hedge_order, "fill_time", None) or datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "order_id": h_oid or "N/A",
        "session_date": day_s,
    }
    hedges_map[hedge_slot] = hedge_rec
    if session_state is not None:
        session_state[state_key] = hedges_map
    return {
        "status": "BOUGHT",
        "hedge": hedge_rec,
        "message": f"Bought {hedge_lots}-lot OTM hedge {hedge_rec['symbol']} ({hedge_qty} qty) @ ₹{hedge_rec['entry_price']:.2f} (Order: {hedge_rec['order_id']})",
    }


def square_off_open_otm_hedges(
    gateway: Any,
    session_state: Any,
    broker_key: str,
    product: str,
    reason: str = "SQUARE_OFF",
) -> List[Dict[str, Any]]:
    """
    Squares off all open 5-lot OTM hedge legs held for this broker account.
    MUST be called ONLY AFTER any open main SHORT position has been closed.
    """
    state_key = f"live_active_otm_hedges_{broker_key}"
    hedges_map = dict(session_state.get(state_key) or {}) if session_state is not None else {}
    if not hedges_map:
        return []

    closed_results: List[Dict[str, Any]] = []
    remaining: Dict[str, Any] = {}
    for slot, h in hedges_map.items():
        sym = str(h.get("symbol") or "")
        qty = int(h.get("quantity") or 0)
        if not sym or qty <= 0:
            continue
        try:
            ref_p = float(gateway.get_ltp(sym) or h.get("entry_price") or 1.0)
        except Exception:
            ref_p = float(h.get("entry_price") or 1.0)
        try:
            exit_ord = gateway.place_market_order(
                symbol=sym,
                side="SELL",
                quantity=qty,
                reference_price=ref_p,
                product=product,
            )
            if str(getattr(exit_ord, "status", "")).upper() == "REJECTED":
                remaining[slot] = h
                closed_results.append({"symbol": sym, "status": "REJECTED", "reason": getattr(exit_ord, "reason", "")})
            else:
                closed_results.append({
                    "symbol": sym,
                    "quantity": qty,
                    "exit_price": float(getattr(exit_ord, "fill_price", None) or ref_p),
                    "order_id": getattr(exit_ord, "order_id", "N/A"),
                    "status": "CLOSED",
                    "reason": reason,
                })
        except Exception as sq_err:
            logger.error("OTM hedge square-off error for %s: %s", sym, sq_err)
            remaining[slot] = h
            closed_results.append({"symbol": sym, "status": "ERROR", "reason": str(sq_err)})

    if session_state is not None:
        session_state[state_key] = remaining
    return closed_results


def is_option_long_signal_valid(
    opt_type: str,
    latest_signal: str,
    latest_score: int,
    long_th: int,
    side_val: str = "BOTH",
    min_long_score: int = MIN_OPTION_LONG_SCORE,
) -> bool:
    """
    Validates whether a PE or CE Long (BUY) option trade entry is allowed.
    - Strictly requires latest_signal == "LONG" (never allows SHORT/HOLD or negative scores).
    - Strictly requires latest_score > min_long_score (+5) and latest_score >= long_th.
    """
    opt = str(opt_type or "").strip().upper()
    sig = str(latest_signal or "").strip().upper()
    side = str(side_val or "BOTH").strip().upper()
    try:
        score_val = int(latest_score)
        req_th = int(long_th)
        min_sc = int(min_long_score)
    except Exception:
        return False

    if opt == "CE":
        if side not in ("BOTH", "LONG"):
            return False
    elif opt == "PE":
        if side not in ("BOTH", "SHORT"):
            return False
    else:
        return False

    return sig == "LONG" and score_val > min_sc and score_val >= req_th


def _normalize_naive_dt(val: Any) -> Optional[datetime]:
    """Converts a datetime/Timestamp/str into a naive Python datetime, or None if invalid."""
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return None
    try:
        ts = pd.to_datetime(val, errors="coerce")
        if pd.isna(ts):
            return None
        if getattr(ts, "tzinfo", None) is not None:
            ts = ts.tz_localize(None)
        return ts.to_pydatetime() if hasattr(ts, "to_pydatetime") else ts
    except Exception:
        return None


def record_live_trade_exit(
    session_state: Any,
    strategy_name: str,
    exit_dt: Optional[datetime] = None,
) -> datetime:
    """Records the most recent live trade exit timestamp in session state for snooze enforcement."""
    ts = _normalize_naive_dt(exit_dt) or datetime.now()
    session_state[f"live_last_exit_time_{strategy_name}"] = ts
    session_state["live_last_exit_time"] = ts
    return ts


def compute_live_snooze_state(
    risk_cfg: Optional[Dict[str, Any]],
    ind_cfg: Optional[Dict[str, Any]],
    real_trades: Optional[pd.DataFrame],
    active_open_trade: Optional[Dict[str, Any]],
    session_state: Optional[Any] = None,
    strategy_name: Optional[str] = None,
    now_dt: Optional[datetime] = None,
) -> Dict[str, Any]:
    """
    Computes Live Studio trade snooze / cooldown state after any closed trade exit.
    Uses the latest exit timestamp across session state and the live trades DataFrame
    (using max() so descending DB ordering cannot pick the oldest trade).
    """
    r_cfg = risk_cfg or {}
    i_cfg = ind_cfg or {}
    if r_cfg.get("snooze_minutes") is not None:
        snooze_min = int(r_cfg.get("snooze_minutes"))
    elif i_cfg.get("snooze_minutes") is not None:
        snooze_min = int(i_cfg.get("snooze_minutes"))
    else:
        snooze_min = 5

    now_curr = _normalize_naive_dt(now_dt) or datetime.now()
    strat_key = f"live_last_exit_time_{strategy_name}" if strategy_name else None

    if active_open_trade is not None:
        if session_state is not None:
            if strat_key:
                session_state[strat_key] = None
            session_state["live_last_exit_time"] = None
            session_state["live_last_sl_exit_time"] = None
        return {
            "snooze_min": snooze_min,
            "last_exit_dt": None,
            "snooze_active": False,
            "cooldown_str": None,
            "remaining_seconds": 0,
        }

    candidates: List[datetime] = []

    if session_state is not None:
        raw_sess_dt = (
            session_state.get(strat_key)
            if strat_key
            else session_state.get("live_last_exit_time")
        )
        s_dt = _normalize_naive_dt(raw_sess_dt)
        if s_dt is not None and s_dt.date() == now_curr.date():
            candidates.append(s_dt)

    if real_trades is not None and not real_trades.empty and "exit_time" in real_trades.columns:
        closed_df = real_trades
        if "status" in closed_df.columns:
            closed_df = closed_df[closed_df["status"].astype(str).str.upper() != "ACTIVE"]
        valid_exits = closed_df["exit_time"].dropna()
        if not valid_exits.empty:
            parsed_exits = pd.to_datetime(valid_exits, errors="coerce").dropna()
            if not parsed_exits.empty:
                try:
                    if getattr(parsed_exits.dt, "tz", None) is not None:
                        parsed_exits = parsed_exits.dt.tz_localize(None)
                except Exception:
                    pass
                today_exits = parsed_exits[parsed_exits.dt.date == now_curr.date()]
                if not today_exits.empty:
                    db_dt = _normalize_naive_dt(today_exits.max())
                    if db_dt is not None:
                        candidates.append(db_dt)

    last_exit_dt = max(candidates) if candidates else None

    snooze_active = False
    cooldown_str = None
    rem_sec = 0
    if snooze_min > 0 and last_exit_dt is not None:
        elapsed_sec = (now_curr - last_exit_dt).total_seconds()
        # Allow minor (-30s) broker/local clock skew without bypassing cooldown
        if -30.0 <= elapsed_sec < snooze_min * 60:
            clamped_elapsed = max(0.0, elapsed_sec)
            snooze_active = True
            rem_sec = max(1, int(snooze_min * 60 - clamped_elapsed))
            rem_m, rem_s = divmod(rem_sec, 60)
            cooldown_str = f"{rem_m:02d}m {rem_s:02d}s"

    return {
        "snooze_min": snooze_min,
        "last_exit_dt": last_exit_dt,
        "snooze_active": snooze_active,
        "cooldown_str": cooldown_str,
        "remaining_seconds": rem_sec,
    }


def normalize_live_broker_key(gateway_val: Any) -> str:
    """Normalizes any stored gateway label/name into a canonical Live Studio broker key."""
    return resolve_live_broker_account(str(gateway_val or "ANGELONE_SEETHA"))["key"]


def get_live_broker_starting_capital(
    risk_cfg: Optional[Dict[str, Any]],
    broker_key: str,
    default_capital: float = 100_000.0,
) -> float:
    """Returns the configured starting capital for a specific live broker account."""
    r_cfg = risk_cfg or {}
    fallback = float(r_cfg.get("capital", default_capital) or default_capital)
    broker_caps = r_cfg.get("broker_capitals")
    if isinstance(broker_caps, dict):
        norm_key = normalize_live_broker_key(broker_key)
        raw_val = broker_caps.get(norm_key, broker_caps.get(broker_key))
        if raw_val is not None:
            try:
                parsed = float(raw_val)
                if parsed > 0:
                    return parsed
            except Exception:
                pass
    return fallback


def compute_live_broker_risk_limits(
    account_capital: float,
    base_max_daily_loss: float = 2_000.0,
    max_sl_trades: int = 3,
    capital_step: float = 100_000.0,
    max_trades_per_day: int = DEFAULT_MAX_TRADES_PER_DAY,
    max_daily_targets: int = DEFAULT_MAX_DAILY_TARGETS,
) -> Dict[str, Any]:
    """
    Computes per-broker Live Studio daily risk limits & 20% trade margin budget
    using the unified capital-slab multiplier schedule:
    - Capital <= ₹1,50,000                -> 1X (20% margin = ₹20k at ₹1L, 20% of cap if < ₹1L; Max Daily Loss ₹2,000)
    - ₹1,50,000 < Capital <= ₹1,99,999    -> 2X (₹40k margin budget; Max Daily Loss ₹4,000)
    - ₹2,00,000 <= Capital <= ₹2,99,999   -> 3X (₹60k margin budget; Max Daily Loss ₹6,000)
    - ₹3,00,000 <= Capital <= ₹3,99,999   -> 4X (₹80k margin budget; Max Daily Loss ₹8,000)
    - ₹4,00,000 <= Capital <= ₹4,99,999   -> 5X (₹1,00k margin budget; Max Daily Loss ₹10,000)
    - Continues +1X per ₹1,00,000 slab while Max SL trades remains 3 per broker account.
    """
    cap = max(0.0, float(account_capital or 0.0))
    step = float(capital_step or BASE_CAPITAL_SLAB)
    base_loss = abs(float(base_max_daily_loss if base_max_daily_loss is not None else 2_000.0))
    if base_loss <= 0.0:
        base_loss = 2_000.0
    sl_limit = max(1, int(max_sl_trades or 3))
    max_tr_lim = max(1, int(max_trades_per_day or DEFAULT_MAX_TRADES_PER_DAY))
    max_tg_lim = max(1, int(max_daily_targets or DEFAULT_MAX_DAILY_TARGETS))

    risk_profile = compute_slab_risk_profile(
        cap,
        base_slab=step,
        margin_pct=BASE_TRADE_MARGIN_PCT,
        base_risk_per_trade=BASE_RISK_PER_TRADE,
        base_daily_loss=base_loss,
        max_consecutive_losses=sl_limit,
        max_trades_per_day=max_tr_lim,
        max_daily_targets=max_tg_lim,
    )
    risk_mult = risk_profile["slab_multiplier"]
    trade_margin_budget = risk_profile["trade_margin_budget"]
    eff_max_daily_loss = risk_profile["max_daily_loss"]
    max_risk_per_trade = risk_profile["max_risk_per_trade"]
    return {
        "account_capital": round(cap, 2),
        "daily_loss_mult": risk_mult,
        "trade_margin_budget": trade_margin_budget,
        "max_risk_per_trade": max_risk_per_trade,
        "base_max_daily_loss": round(base_loss, 2),
        "max_daily_loss": eff_max_daily_loss,
        "max_sl_trades": sl_limit,
        "max_consecutive_losses": sl_limit,
        "max_trades_per_day": max_tr_lim,
        "max_daily_targets": max_tg_lim,
    }


def compute_live_entry_quantity(
    current_capital: float,
    entry_price: float,
    lot_size: int,
    max_quantity: int = 5000,
    available_margin: Optional[float] = None,
    is_derivative: bool = True,
    symbol: Optional[str] = None,
    underlying: Optional[str] = None,
    lot_mode: str = "Auto",
    manual_lots_text: Any = "",
    stoploss_pct: Optional[float] = None,
) -> Tuple[int, int, float]:
    """Compute Live Terminal entry quantity honoring Manual lots input (if Manual & non-blank)
    or default system Auto capital-slab sizing (20% margin & ₹650×slab_mult risk cap for NIFTY/SENSEX)."""
    cap = max(0.0, float(current_capital or 0.0))
    avail = (
        float(available_margin)
        if available_margin is not None and float(available_margin) > 0.0
        else None
    )
    sizing_cap = min(cap, avail) if (avail is not None and cap > 0.0) else (avail if avail is not None else cap)
    qty, slab_mult, margin_budget, _, _ = resolve_manual_or_auto_quantity(
        lot_mode=lot_mode,
        manual_lots_text=manual_lots_text,
        lot_size=int(lot_size),
        current_capital=sizing_cap,
        entry_price=entry_price,
        max_quantity=int(max_quantity or 5000),
        available_cash=avail,
        is_derivative=bool(is_derivative),
        symbol=symbol,
        underlying=underlying,
        nifty_sl_points=NIFTY_DEFAULT_SL_POINTS,
        stoploss_pct=stoploss_pct,
    )
    return qty, slab_mult, margin_budget


def evaluate_live_broker_daily_risk(
    live_db: Any,
    broker_key: str,
    today_str: str,
    account_capital: float,
    base_max_daily_loss: float = 2_000.0,
    max_sl_trades: int = 3,
    gw_loss_trades_today: int = 0,
    broker_capitals: Optional[Dict[str, float]] = None,
    default_capital: float = 100_000.0,
    active_broker_keys: Optional[List[str]] = None,
    max_trades_per_day: int = DEFAULT_MAX_TRADES_PER_DAY,
    max_daily_targets: int = DEFAULT_MAX_DAILY_TARGETS,
) -> Dict[str, Any]:
    """
    Evaluates daily loss and SL trade limits strictly isolated per broker account in Live Studio.
    Also aggregates the combined daily risk across only the broker accounts active today
    (e.g., 2 accounts -> ₹4,000 combined; 3 accounts -> ₹6,000 combined for <= ₹1L capital each).
    """
    canon_key = normalize_live_broker_key(broker_key)
    day_str = str(today_str)[:10]

    today_rows: List[Dict[str, Any]] = []
    if live_db is not None:
        if hasattr(live_db, "get_trades_for_date"):
            today_rows = live_db.get_trades_for_date(day_str) or []
        elif hasattr(live_db, "get_trades"):
            all_rows = live_db.get_trades() or []
            for r in all_rows:
                r_date = str(r.get("session_date") or str(r.get("entry_time") or "")[:10])
                if r_date == day_str and str(r.get("status", "CLOSED")).upper() != "NO_TRADE":
                    today_rows.append(r)

    per_broker_closed: Dict[str, List[Dict[str, Any]]] = {}
    brokers_seen_today = set()
    for row in today_rows:
        st_val = str(row.get("status", "CLOSED")).upper()
        if st_val == "NO_TRADE":
            continue
        r_key = normalize_live_broker_key(row.get("gateway"))
        brokers_seen_today.add(r_key)
        if st_val != "ACTIVE":
            per_broker_closed.setdefault(r_key, []).append(row)

    active_keys = set(brokers_seen_today)
    active_keys.add(canon_key)
    if active_broker_keys:
        for k in active_broker_keys:
            if k:
                active_keys.add(normalize_live_broker_key(k))

    def _calc_account_stats(k: str, cap_val: float, ext_loss_cnt: int = 0) -> Dict[str, Any]:
        limits = compute_live_broker_risk_limits(
            account_capital=cap_val,
            base_max_daily_loss=base_max_daily_loss,
            max_sl_trades=max_sl_trades,
            max_trades_per_day=max_trades_per_day,
            max_daily_targets=max_daily_targets,
        )
        closed_rows = per_broker_closed.get(k, [])
        daily_loss = 0.0
        net_pnl_day = 0.0
        sl_cnt_db = 0
        targets_today = 0
        for tr in closed_rows:
            npnl = float(tr.get("net_pnl", 0.0) or 0.0)
            net_pnl_day += npnl
            if npnl < 0:
                daily_loss += abs(npnl)
            reason = str(tr.get("exit_reason") or "").strip().upper()
            if reason in ("STOP_LOSS", "SL", "STOPLOSS") or (not reason and npnl < 0):
                sl_cnt_db += 1
            if reason == "TARGET":
                targets_today += 1
        # Trailing consecutive losing trades count today (3 consecutive losses halts remaining trades for the day)
        ordered_closed = sorted(
            closed_rows,
            key=lambda x: (str(x.get("exit_time") or x.get("entry_time") or ""), int(x.get("id") or 0)),
        )
        consec_losses_today = 0
        for tr in reversed(ordered_closed):
            if float(tr.get("net_pnl", 0.0) or 0.0) < 0:
                consec_losses_today += 1
            else:
                break
        sl_cnt = max(sl_cnt_db, int(ext_loss_cnt or 0))
        daily_loss = round(daily_loss, 2)
        net_pnl_day = round(net_pnl_day, 2)
        max_loss_lim = limits["max_daily_loss"]
        max_sl_lim = limits["max_sl_trades"]
        max_trades_lim = limits["max_trades_per_day"]
        max_targets_lim = limits["max_daily_targets"]
        loss_hit = (daily_loss >= max_loss_lim) or (net_pnl_day <= -max_loss_lim)
        sl_hit = (sl_cnt >= max_sl_lim)
        consec_hit = (consec_losses_today >= max_sl_lim)
        max_trades_hit = (len(closed_rows) >= max_trades_lim)
        max_targets_hit = (targets_today >= max_targets_lim)
        return {
            **limits,
            "broker_key": k,
            "display_name": resolve_live_broker_account(k)["display_name"],
            "today_daily_loss": daily_loss,
            "today_net_pnl": net_pnl_day,
            "remaining_daily_risk": round(max(0.0, max_loss_lim - daily_loss), 2),
            "sl_trades_today": sl_cnt,
            "sl_trades_today_db": sl_cnt_db,
            "consecutive_losses_today": consec_losses_today,
            "targets_today": targets_today,
            "daily_loss_hit": loss_hit,
            "sl_limit_hit": sl_hit,
            "consec_losses_hit": consec_hit,
            "max_trades_hit": max_trades_hit,
            "max_targets_hit": max_targets_hit,
            "blocked": loss_hit or sl_hit or consec_hit or max_trades_hit or max_targets_hit,
            "closed_trades_today": len(closed_rows),
        }

    caps_map = broker_capitals if isinstance(broker_capitals, dict) else {}
    accounts_today: Dict[str, Dict[str, Any]] = {}
    for k in sorted(active_keys):
        if k == canon_key:
            k_cap = float(account_capital)
            ext_cnt = int(gw_loss_trades_today or 0)
        else:
            raw_c = caps_map.get(k, default_capital)
            k_cap = float(raw_c if raw_c is not None else default_capital)
            ext_cnt = 0
        accounts_today[k] = _calc_account_stats(k, k_cap, ext_loss_cnt=ext_cnt)

    current_stats = accounts_today[canon_key]
    combined_limit = round(sum(a["max_daily_loss"] for a in accounts_today.values()), 2)
    combined_used = round(sum(a["today_daily_loss"] for a in accounts_today.values()), 2)

    return {
        **current_stats,
        "accounts_today": accounts_today,
        "active_accounts_count": len(accounts_today),
        "combined_daily_risk_limit": combined_limit,
        "combined_daily_loss_used": combined_used,
    }


def evaluate_live_broker_connection_health(
    gw: Any,
    broker_key: str,
    session_state: Dict[str, Any],
    is_live_running: bool,
    now_ts: Optional[float] = None,
    reauth_cooldown_sec: float = 30.0,
    alert_cooldown_sec: float = 300.0,
    consecutive_failures_for_alert: int = 2,
) -> Dict[str, Any]:
    """
    Maintains live broker connectivity with automatic self-healing 2FA re-authentication
    and suppresses false-positive 'Broker API connection dropped' alerts:
    - If disconnected (e.g., after a module reload or token expiry), immediately attempts
      gw.ensure_authenticated() when previously connected, or every `reauth_cooldown_sec` seconds.
    - Only signals `should_alert_disconnect=True` when `is_live_running` is True, the broker
      was previously connected, auto-reauthentication fails for at least
      `consecutive_failures_for_alert` checks in a row, and `alert_cooldown_sec` has elapsed.
    """
    curr_ts = float(now_ts if now_ts is not None else _time.time())
    reauth_ts_key = f"live_last_auto_auth_ts_{broker_key}"
    fail_cnt_key = f"live_broker_disconnect_streak_{broker_key}"
    prev_broker_stat = session_state.get("live_prev_broker_stat")
    last_reauth_ts = float(session_state.get(reauth_ts_key, 0.0) or 0.0)
    reauth_attempted = False
    reauth_succeeded = False

    if not gw.is_connected():
        should_retry_auth = (
            (prev_broker_stat is True)
            or (last_reauth_ts <= 0.0)
            or ((curr_ts - last_reauth_ts) >= reauth_cooldown_sec)
        )
        if should_retry_auth:
            reauth_attempted = True
            session_state[reauth_ts_key] = curr_ts
            try:
                res = gw.ensure_authenticated()
                reauth_succeeded = bool(res or gw.is_connected())
            except Exception as _auth_ex:
                logger.warning("Live auto-reauth attempt for %s failed: %s", broker_key, _auth_ex)
                reauth_succeeded = False

    gw_info = gw.get_connection_info()
    is_broker_active = bool(gw.is_connected() or gw_info.get("connected"))
    should_alert_disconnect = False

    if is_broker_active:
        session_state[fail_cnt_key] = 0
        if is_live_running:
            session_state["live_prev_broker_stat"] = True
    else:
        streak = int(session_state.get(fail_cnt_key, 0) or 0) + 1
        session_state[fail_cnt_key] = streak
        if is_live_running:
            last_disc_alert = float(session_state.get("last_wa_broker_disconnect_ts", 0.0) or 0.0)
            if (
                prev_broker_stat is True
                and streak >= max(1, int(consecutive_failures_for_alert))
                and (curr_ts - last_disc_alert >= alert_cooldown_sec)
            ):
                should_alert_disconnect = True
                session_state["last_wa_broker_disconnect_ts"] = curr_ts
            # Keep live_prev_broker_stat=True while still below alert threshold so the next failed check can alert,
            # and flip to False only once alerted so we don't spam repeatedly until it reconnects.
            if should_alert_disconnect:
                session_state["live_prev_broker_stat"] = False

    return {
        "gw_info": gw_info,
        "is_broker_active": is_broker_active,
        "reauth_attempted": reauth_attempted,
        "reauth_succeeded": reauth_succeeded,
        "disconnect_streak": int(session_state.get(fail_cnt_key, 0) or 0),
        "should_alert_disconnect": should_alert_disconnect,
    }


def should_auto_resume_live_execution(
    term_state: Dict[str, Any],
    is_mkt_open: bool,
    now_dt: datetime,
    strategy_sq_time: time,
    auto_execute_env: bool = False,
    manual_stopped: bool = False,
) -> tuple[bool, str]:
    """
    Determines whether Live Trading Terminal should automatically start or resume execution
    on a fresh/reconnected browser session.
    Safety gates:
    - Never resumes if user manually stopped the session (either in-session or persisted today).
    - Never resumes outside NSE market hours or at/past the strategy square-off time.
    - Resumes if persisted state is CONNECTED for today OR AUTO_EXECUTE_LIVE_TERMINAL=TRUE.
    """
    if manual_stopped:
        return False, "manual_stop"
    if not is_mkt_open:
        return False, "market_closed"
    if now_dt.time() >= strategy_sq_time:
        return False, "past_square_off"

    today_str = now_dt.strftime("%Y-%m-%d")
    state = term_state if isinstance(term_state, dict) else {}

    if state.get("connection_state") == "CONNECTED":
        conn_iso = str(state.get("connected_start_time") or "")
        if conn_iso.startswith(today_str):
            return True, "recover_connected_session"

    if auto_execute_env:
        if str(state.get("auto_resume_blocked_date") or "") == today_str:
            return False, "manual_stop_today"
        return True, "auto_execute_enabled"

    return False, "standby"


def render_live_trade_module():
    # Record visit for auditing
    record_session_visit()

    live_db = get_live_db()
    # Ensure live Streamlit session picks up updated KotakGateway, volume indicator, and custom strategy without restart
    import importlib
    import app.indicators.volume as _vol_mod
    import app.indicators.hma as _hma_mod
    import app.strategy.custom_strategy as _cs_mod
    import app.strategy.oipulse_resolver as _oir_mod
    import app.gateways.kotak_gateway as _kg_mod
    import app.gateways.angel_gateway as _ag_mod
    import app.gateways.gateway_factory as _gf_mod
    import app.notification.whatsapp_notifier as _wa_mod
    import app.notification.phone_link_sms_notifier as _sms_mod
    import app.risk.position_sizing as _ps_mod
    import app.ui.paper_trade_app as _pt_mod
    if getattr(_cs_mod, "_VOL_FIX_VERSION", None) != "20261217_v17":
        importlib.reload(_vol_mod)
        importlib.reload(_hma_mod)
        importlib.reload(_cs_mod)
        _cs_mod._VOL_FIX_VERSION = "20261217_v17"
        importlib.reload(_oir_mod)
        importlib.reload(_kg_mod)
        importlib.reload(_ag_mod)
        importlib.reload(_sms_mod)
        importlib.reload(_wa_mod)
        importlib.reload(_ps_mod)
        importlib.reload(_pt_mod)
        _gf_mod.KotakGateway = _kg_mod.KotakGateway
        _gf_mod.AngelOneGateway = _ag_mod.AngelOneGateway
        # Preserve already-authenticated live gateway instances across hot-reloads;
        # only drop unauthenticated or incompatible cached instances.
        for _gk in list(_gf_mod._GATEWAY_INSTANCES.keys()):
            _g_obj = _gf_mod._GATEWAY_INSTANCES.get(_gk)
            if _g_obj is None or not getattr(_g_obj, "is_connected", lambda: False)():
                _gf_mod._GATEWAY_INSTANCES.pop(_gk, None)
        globals().update({
            "get_gateway": _gf_mod.get_gateway,
            "LIVE_BROKER_ACCOUNTS": _gf_mod.LIVE_BROKER_ACCOUNTS,
            "resolve_live_broker_account": _gf_mod.resolve_live_broker_account,
            "calculate_oipulse_strike_and_type": _oir_mod.calculate_oipulse_strike_and_type,
            "get_live_oipulse_status": _oir_mod.get_live_oipulse_status,
            "resolve_oipulse_option": _oir_mod.resolve_oipulse_option,
            "resolve_dual_ce_pe_watchlist": _oir_mod.resolve_dual_ce_pe_watchlist,
            "validate_oipulse_contract_symbol": _oir_mod.validate_oipulse_contract_symbol,
            "parse_oipulse_contract_symbol": _oir_mod.parse_oipulse_contract_symbol,
            "evaluate_option_instrument_snapshot": _pt_mod.evaluate_option_instrument_snapshot,
            "render_option_candlestick_chart": _pt_mod.render_option_candlestick_chart,
            "select_dual_option_long_entry": _pt_mod.select_dual_option_long_entry,
            "get_whatsapp_config": _wa_mod.get_whatsapp_config,
            "send_emergency_square_off_alert": _wa_mod.send_emergency_square_off_alert,
            "send_test_whatsapp_alert": _wa_mod.send_test_whatsapp_alert,
            "send_trade_entry_alert": _wa_mod.send_trade_entry_alert,
            "send_trade_exit_alert": _wa_mod.send_trade_exit_alert,
            "send_trade_modification_alert": _wa_mod.send_trade_modification_alert,
            "send_active_trade_periodic_update": _wa_mod.send_active_trade_periodic_update,
            "send_oi_rolling_option_periodic_update": _wa_mod.send_oi_rolling_option_periodic_update,
            "send_live_trade_connected_alert": _wa_mod.send_live_trade_connected_alert,
            "send_live_trade_disconnected_alert": _wa_mod.send_live_trade_disconnected_alert,
            "send_standby_summary_alert": _wa_mod.send_standby_summary_alert,
            "get_terminal_state": _wa_mod.get_terminal_state,
            "update_terminal_state": _wa_mod.update_terminal_state,
            "format_duration": _wa_mod.format_duration,
            "DEFAULT_SMS_PHONE": _sms_mod.DEFAULT_SMS_PHONE,
            "check_phone_link_status": _sms_mod.check_phone_link_status,
            "get_sms_config": _sms_mod.get_sms_config,
            "send_test_sms_alert": _sms_mod.send_test_sms_alert,
            "set_sms_runtime_config": _sms_mod.set_sms_runtime_config,
            "calculate_nifty_or_pct_sl_target": _ps_mod.calculate_nifty_or_pct_sl_target,
            "resolve_manual_or_auto_quantity": _ps_mod.resolve_manual_or_auto_quantity,
            "evaluate_live_hh_ll_signal": _cs_mod.evaluate_live_hh_ll_signal,
        })
    if getattr(_wa_mod, "_SMS_CHANNEL_VERSION", None) != "20261219_sms_v1":
        importlib.reload(_sms_mod)
        importlib.reload(_wa_mod)
        _wa_mod._SMS_CHANNEL_VERSION = "20261219_sms_v1"
        globals().update({
            "get_whatsapp_config": _wa_mod.get_whatsapp_config,
            "send_emergency_square_off_alert": _wa_mod.send_emergency_square_off_alert,
            "send_test_whatsapp_alert": _wa_mod.send_test_whatsapp_alert,
            "send_trade_entry_alert": _wa_mod.send_trade_entry_alert,
            "send_trade_exit_alert": _wa_mod.send_trade_exit_alert,
            "send_trade_modification_alert": _wa_mod.send_trade_modification_alert,
            "send_active_trade_periodic_update": _wa_mod.send_active_trade_periodic_update,
            "send_oi_rolling_option_periodic_update": _wa_mod.send_oi_rolling_option_periodic_update,
            "send_live_trade_connected_alert": _wa_mod.send_live_trade_connected_alert,
            "send_live_trade_disconnected_alert": _wa_mod.send_live_trade_disconnected_alert,
            "send_standby_summary_alert": _wa_mod.send_standby_summary_alert,
            "get_terminal_state": _wa_mod.get_terminal_state,
            "update_terminal_state": _wa_mod.update_terminal_state,
            "format_duration": _wa_mod.format_duration,
            "DEFAULT_SMS_PHONE": _sms_mod.DEFAULT_SMS_PHONE,
            "check_phone_link_status": _sms_mod.check_phone_link_status,
            "get_sms_config": _sms_mod.get_sms_config,
            "send_test_sms_alert": _sms_mod.send_test_sms_alert,
            "set_sms_runtime_config": _sms_mod.set_sms_runtime_config,
        })

    persisted_term_state = get_terminal_state() or {}
    env_default = os.getenv("LIVE_DEFAULT_BROKER", os.getenv("DEFAULT_BROKER", "ANGELONE_SEETHA")).upper()
    if (
        "live_selected_broker" not in st.session_state
        and persisted_term_state.get("connection_state") == "CONNECTED"
        and persisted_term_state.get("last_gateway")
    ):
        default_acct = resolve_live_broker_account(persisted_term_state["last_gateway"])
    else:
        default_acct = resolve_live_broker_account(env_default)
    raw_selected_broker = st.session_state.get("live_selected_broker", default_acct["label"])
    active_acct = resolve_live_broker_account(raw_selected_broker)
    selected_broker_label = active_acct["label"]
    if st.session_state.get("live_selected_broker") != selected_broker_label:
        st.session_state.live_selected_broker = selected_broker_label
    broker_key = active_acct["key"]
    gw_account_name = active_acct["account_name"]
    gw = get_gateway(broker_key)

    # Handle URL query parameter autorun
    if st.session_state.pop("autorun_from_qp", False) and not st.session_state.get("live_kotak_executing", False):
        st.session_state.live_kotak_executing = True
        st.session_state.live_kotak_start_time = datetime.now().strftime("%H:%M:%S")

    is_live_running = st.session_state.get("live_kotak_executing", False)
    # Synchronize live order routing: When live execution is active, route all orders to live Broker API
    gw.live_order_routing = bool(is_live_running)

    # ---------------- Custom CSS ----------------
    st.markdown("""
    <style>
        .metric-card {
            background: rgba(255, 255, 255, 0.04);
            border: 1px solid rgba(255, 255, 255, 0.1);
            border-radius: 10px;
            padding: 14px;
            margin-bottom: 10px;
        }
        .active-trade-box {
            background: linear-gradient(135deg, rgba(0, 230, 118, 0.15), rgba(38, 166, 154, 0.22));
            border: 2px solid #00e676;
            border-radius: 10px;
            padding: 14px 18px;
            margin-bottom: 16px;
            animation: pulse-border 2s infinite;
        }
        .active-trade-box-short {
            background: linear-gradient(135deg, rgba(255, 82, 82, 0.15), rgba(239, 83, 80, 0.22));
            border: 2px solid #ff5252;
            border-radius: 10px;
            padding: 14px 18px;
            margin-bottom: 16px;
            animation: pulse-border-red 2s infinite;
        }
        @keyframes pulse-border {
            0% { box-shadow: 0 0 0 0 rgba(0, 230, 118, 0.4); }
            70% { box-shadow: 0 0 0 10px rgba(0, 230, 118, 0); }
            100% { box-shadow: 0 0 0 0 rgba(0, 230, 118, 0); }
        }
        @keyframes pulse-border-red {
            0% { box-shadow: 0 0 0 0 rgba(255, 82, 82, 0.4); }
            70% { box-shadow: 0 0 0 10px rgba(255, 82, 82, 0); }
            100% { box-shadow: 0 0 0 0 rgba(255, 82, 82, 0); }
        }
    </style>
    """, unsafe_allow_html=True)

    # ---------------- 1. Sidebar Navigation Panel ----------------
    st.sidebar.title("⚡ Live Trading Terminal")
    st.sidebar.caption(f"{active_acct['display_name']} Algorithmic Execution Terminal")

    st.sidebar.markdown("### 🎯 Strategy Filter")
    saved_strats = list_strategy_names()
    db_strats = live_db.get_all_strategy_names()
    available_strats = set(saved_strats + db_strats)
    all_strats = [s for s in ALLOWED_STUDIO_STRATEGIES if s in available_strats] or list(ALLOWED_STUDIO_STRATEGIES)

    if "live_selected_strategy" not in st.session_state or st.session_state.live_selected_strategy not in all_strats:
        persisted_strat = persisted_term_state.get("last_strategy")
        if persisted_strat in all_strats:
            st.session_state.live_selected_strategy = persisted_strat
        else:
            st.session_state.live_selected_strategy = all_strats[0]
    if "live_sidebar_strat_select" in st.session_state and st.session_state.live_sidebar_strat_select not in all_strats:
        st.session_state.live_sidebar_strat_select = st.session_state.live_selected_strategy

    selected_strat = st.sidebar.selectbox(
        "Strategy Name",
        all_strats,
        index=all_strats.index(st.session_state.live_selected_strategy),
        key="live_sidebar_strat_select",
    )
    st.session_state.live_selected_strategy = selected_strat

    if st.sidebar.button("👁️ View Run", type="primary", use_container_width=True, key="live_btn_view_run"):
        st.session_state.live_selected_strategy = selected_strat
        st.rerun()

    st.sidebar.markdown("---")
    st.sidebar.markdown("### 🏦 Broker Account")
    supported_brokers = [acct["label"] for acct in LIVE_BROKER_ACCOUNTS]
    current_idx = supported_brokers.index(selected_broker_label) if selected_broker_label in supported_brokers else 0

    chosen_broker = st.sidebar.selectbox(
        "Select Broker Account",
        supported_brokers,
        index=current_idx,
        key="live_broker_choice_select",
        help="Choose the live trading account: ANGELONE - Seetha, ANGELONE - DEVILAKSHMI, or KOTAK - SEETHA.",
    )
    if chosen_broker != selected_broker_label:
        st.session_state.live_selected_broker = chosen_broker
        st.session_state.live_prev_broker_stat = None
        st.rerun()

    # Self-healing auto-authentication & broker connectivity health check
    conn_health = evaluate_live_broker_connection_health(
        gw=gw,
        broker_key=broker_key,
        session_state=st.session_state,
        is_live_running=is_live_running,
    )
    gw_info = conn_health["gw_info"]
    gw_display_name = active_acct["display_name"]
    broker_bal = None
    if gw.is_connected():
        try:
            broker_bal = gw.get_balance()
        except Exception as ex:
            logger.debug("Failed to query %s live balance: %s", gw_display_name, ex)

    if gw_info.get("connected"):
        margin_preview = f" (Margin: ₹{broker_bal.available_margin:,.0f})" if broker_bal and broker_bal.available_margin > 0 else ""
        st.sidebar.success(f"**{gw_display_name}**: Connected & Ready ({gw_info.get('latency_ms', 32)}ms{margin_preview})")
        acct_id = gw_info.get("client_id") or gw_info.get("ucc") or ""
        if broker_bal and broker_bal.available_margin > 0:
            st.sidebar.caption(f"💰 **{gw_display_name}** (`{acct_id}`): ₹{broker_bal.available_margin:,.2f}")
    else:
        st.sidebar.warning(f"**{gw_display_name}**: Standby / Awaiting 2FA (Click 'Re-authenticate 2FA' below to connect)")

    if not is_live_running:
        st.sidebar.checkbox(
            "🔄 Auto-Refresh Ticker (3s)",
            value=True,
            key="live_standby_ticker_refresh",
            help="Continuously refreshes live Option Tick (LTP) and consensus scanner metrics even in Standby mode.",
        )

    is_broker_active = conn_health["is_broker_active"]
    if conn_health["should_alert_disconnect"]:
        if any_live_alert_channel_enabled(st.session_state):
            send_live_trade_disconnected_alert(
                gateway=gw_display_name,
                strategy=selected_strat,
                disconnected_time=datetime.now().strftime("%H:%M:%S"),
                reason="Broker API connection dropped or session token invalidated (auto re-authentication failed)",
                account_name=gw_account_name,
                **build_live_alert_channel_kwargs(st.session_state),
            )

    # ---------------- High-Frequency Cross-Terminal Heartbeat & Tab Title ----------------
    record_terminal_heartbeat(
        terminal_type="live",
        broker=gw_display_name,
        strategy=selected_strat,
        is_running=is_live_running,
        pnl=float(st.session_state.get("live_current_total_pnl", 0.0)),
        details=f"{gw_display_name} Live Routing: {'ACTIVE' if is_live_running else 'STANDBY'}",
    )
    if is_live_running:
        update_browser_tab_title(f"🟢 [LIVE • {gw_display_name} • {selected_strat}]")
    else:
        update_browser_tab_title(f"⚪ [STANDBY: {gw_display_name}] Live Terminal")

    if is_live_running and getattr(gw, "live_order_routing", False):
        st.sidebar.success(f"🟢 **Live Order Routing**: ACTIVE (Real {gw_display_name} Orders)")
    else:
        st.sidebar.info(f"⚪ **Live Order Routing**: STANDBY (Routes to {gw_display_name} upon Execution)")

    if st.sidebar.button(f"🔐 Re-authenticate {gw_display_name} 2FA", use_container_width=True, help=f"Refreshes 2FA TOTP session token with {gw_display_name}"):
        with st.sidebar:
            with st.spinner(f"Connecting to {gw_display_name} 2FA..."):
                if gw.login():
                    st.success(f"✅ {gw_display_name} Authenticated!")
                    st.rerun()
                else:
                    st.error(f"❌ 2FA Login failed. Verify {gw_display_name} credentials in .env")

    # Dynamic product choices based on broker
    if broker_key.startswith("ANGELONE"):
        prod_options = [
            "CF (Carry Forward - Regular Order)",
            "BO (ROBO Single Bracket Order - All 3 in 1: Entry, SL, Target)",
            "INTRADAY (MIS)",
        ]
        prod_sel = st.sidebar.selectbox(
            "🏷️ Angel One Order Mode / Product",
            prod_options,
            index=0,
            key=f"live_angel_order_mode_{broker_key}",
            help="Defaults to 'CF (Carry Forward - Regular Order)' in Live Terminal (Market entry + GTT OCO SL/Target). You may also switch to 'BO (ROBO Single Bracket Order)' or 'INTRADAY (MIS)'.",
        )
        if "BO" in prod_sel or "ROBO" in prod_sel:
            product_choice = "BO"
        elif "INTRADAY" in prod_sel:
            product_choice = "INTRADAY"
        else:
            product_choice = "CARRYFORWARD"
    else:
        prod_options = ["NRML", "MIS"]
        prod_sel = st.sidebar.selectbox(
            f"🏷️ {gw.gateway_name} Product Type",
            prod_options,
            index=0,
            help=f"{gw.gateway_name} product type. 'NRML' is recommended for F&O contracts to avoid intraday margin/square-off constraints and RMS rejections. 'MIS' is Intraday.",
        )
        product_choice = prod_sel
    gw.default_product = product_choice

    # Load strategy configuration
    strat_def = get_strategy(selected_strat) or {}
    ind_cfg = strat_def.get("indicators", {})
    risk_cfg = strat_def.get("risk", {})
    cost_cfg = strat_def.get("cost", {})
    inst_cfg = strat_def.get("instrument", {})

    with st.sidebar.expander("💼 Account Capital & Risk Limits", expanded=False):
        cap_val = get_live_broker_starting_capital(risk_cfg, broker_key)
        custom_cap = st.number_input(
            f"Starting Capital — {gw_display_name} (₹)",
            min_value=1000.0,
            max_value=10_000_000.0,
            value=cap_val,
            step=10000.0,
            key=f"live_strat_capital_input_{broker_key}",
            help=f"Per-broker starting capital for {gw_display_name}. Capital <= ₹1,00,000 sets Max Daily Loss = ₹2,000 & 3 SL trades; Capital between ₹1,00,000 and ₹2,00,000 doubles Max Daily Loss = ₹4,000 & 3 SL trades.",
        )
        if custom_cap != cap_val:
            b_caps = dict(risk_cfg.get("broker_capitals") or {})
            b_caps[broker_key] = float(custom_cap)
            risk_cfg["broker_capitals"] = b_caps
            save_strategy(selected_strat, ind_cfg, risk_cfg, cost_cfg, instrument=inst_cfg)
            st.rerun()
        if broker_bal and broker_bal.available_margin > 0:
            if st.button(f"🔄 Sync with {gw_display_name} Margin", use_container_width=True, help=f"Set Starting Capital for {gw_display_name} to available margin: ₹{broker_bal.available_margin:,.2f}"):
                b_caps = dict(risk_cfg.get("broker_capitals") or {})
                b_caps[broker_key] = float(broker_bal.available_margin)
                risk_cfg["broker_capitals"] = b_caps
                save_strategy(selected_strat, ind_cfg, risk_cfg, cost_cfg, instrument=inst_cfg)
                st.rerun()
        _sb_base_loss = float(risk_cfg.get("max_daily_loss", 2000.0) or 2000.0)
        _sb_max_sl = int(risk_cfg.get("max_consecutive_losses", 3) or 3)
        _sb_max_tr = int(risk_cfg.get("max_trades_per_day", DEFAULT_MAX_TRADES_PER_DAY) or DEFAULT_MAX_TRADES_PER_DAY)
        _sb_max_tg = int(risk_cfg.get("max_daily_targets", DEFAULT_MAX_DAILY_TARGETS) or DEFAULT_MAX_DAILY_TARGETS)
        _sb_lim = compute_live_broker_risk_limits(
            cap_val,
            _sb_base_loss,
            _sb_max_sl,
            max_trades_per_day=_sb_max_tr,
            max_daily_targets=_sb_max_tg,
        )
        st.caption(
            f"🛡️ **{gw_display_name} Limits ({_sb_lim['daily_loss_mult']}X Slab):** "
            f"Margin/Trade (20%): **₹{_sb_lim['trade_margin_budget']:,.0f}** | "
            f"Max Risk/Trade: **₹{_sb_lim['max_risk_per_trade']:,.0f}** | "
            f"Max Daily Loss: **₹{_sb_lim['max_daily_loss']:,.0f}** | "
            f"Consec Loss Halt: **{_sb_lim['max_sl_trades']}** | "
            f"Max Trades/Day: **{_sb_lim['max_trades_per_day']}** | "
            f"Max Targets/Day: **{_sb_lim['max_daily_targets']}**"
        )

    st.sidebar.markdown("### 🎛️ Lot Size Selection")
    live_lot_mode = st.sidebar.radio(
        "Lot Sizing Mode",
        ["Auto (System Default)", "Manual"],
        index=0,
        horizontal=True,
        key=f"live_lot_size_mode_{broker_key}",
        help="Choose 'Auto (System Default)' to use the capital-slab default lot size, or 'Manual' to enter custom lots for today.",
    )
    live_manual_lots_text = ""
    if live_lot_mode == "Manual":
        live_manual_lots_text = st.sidebar.text_input(
            "How many lots to trade today?",
            value=st.session_state.get(f"live_manual_lots_text_{broker_key}", ""),
            placeholder="e.g. 1, 2, 3 (blank = Auto default)",
            key=f"live_manual_lots_text_{broker_key}",
            help="Enter number of lots to trade today. Leave blank to fall back to the default system Auto lot size.",
        )
        _parsed_live_lots = parse_manual_lots_input(live_manual_lots_text)
        if _parsed_live_lots is not None:
            st.sidebar.caption(f"✅ **Manual Override Active:** Trading **{_parsed_live_lots} lot(s)** per live entry.")
        elif str(live_manual_lots_text or "").strip():
            st.sidebar.warning("⚠️ Invalid lot input. Using default Auto system lot size.")
        else:
            st.sidebar.caption("ℹ️ Blank input — using default **Auto** system lot size.")
    else:
        st.sidebar.caption("🤖 **Auto Mode:** Uses system capital-slab lot sizing (20% margin & ₹650×slab risk cap for NIFTY 5% SL & SENSEX 10% SL).")

    # WhatsApp Alerts Section in Sidebar
    wa_cfg = get_whatsapp_config()
    with st.sidebar.expander("📱 WhatsApp Trade Alerts", expanded=False):
        wa_enabled = st.checkbox(
            "Enable WhatsApp Alerts",
            value=st.session_state.get("wa_enabled", wa_cfg.get("enabled", True)),
            key="wa_enabled_chk",
            help="Sends instant WhatsApp alerts on trade entry, targets, stop-loss, and emergency exits.",
        )
        st.session_state.wa_enabled = wa_enabled
        wa_oi_rolling_enabled = st.checkbox(
            "OI Rolling PE/CE Updates (Every 2 Mins)",
            value=st.session_state.get("wa_oi_rolling_enabled", True),
            key="wa_oi_rolling_enabled_chk",
            help="Automatically sends a WhatsApp snapshot every 2 minutes with the active OI rolling CE/PE option contract(s), LTP, signal, and score during Live Studio monitoring.",
        )
        st.session_state.wa_oi_rolling_enabled = wa_oi_rolling_enabled
        wa_phone = st.text_input(
            "WhatsApp Recipient Phone",
            value=st.session_state.get("wa_phone", wa_cfg.get("phone", "+919884123987")),
            key="wa_phone_inp",
            help="Mobile number in international format, e.g. +919884123987",
        )
        st.session_state.wa_phone = wa_phone

        wa_method_opts = [
            "💻 WhatsApp Desktop App (Local PC - No API Key)",
            "🌐 CallMeBot (Background Cloud API)",
            "⚡ Twilio / Webhook",
        ]
        curr_prov = wa_cfg.get("provider", "local_desktop")
        def_idx = 0 if "local" in curr_prov or "desktop" in curr_prov else (1 if "callmebot" in curr_prov else 2)
        wa_method = st.selectbox(
            "Alert Delivery Method",
            wa_method_opts,
            index=def_idx,
            key="wa_delivery_method_sel",
            help="Select 'WhatsApp Desktop App' to send directly through the WhatsApp application running on this laptop without any API key.",
        )
        if "Desktop" in wa_method:
            wa_prov = "local_desktop"
            st.caption("🟢 **Direct Desktop Mode:** Uses your running WhatsApp app on this laptop. No API key needed!")
            wa_apikey = ""
        elif "CallMeBot" in wa_method:
            wa_prov = "callmebot"
            wa_apikey = st.text_input(
                "CallMeBot API Key",
                value=st.session_state.get("wa_apikey", wa_cfg.get("api_key", "")),
                type="password",
                key="wa_apikey_inp",
                help="Free CallMeBot API Key. Send 'I allow callmebot to send me messages' to +34 941 12 11 20 on WhatsApp.",
            )
            if not wa_apikey:
                st.caption("ℹ️ Send `I allow callmebot to send me messages` to **+34 941 12 11 20** on WhatsApp to get your key.")
        else:
            wa_prov = "twilio"
            wa_apikey = ""

        st.session_state.wa_prov = wa_prov
        st.session_state.wa_apikey = wa_apikey

        if st.button("🧪 Send Test WhatsApp Alert", use_container_width=True, key="btn_test_whatsapp"):
            with st.spinner(f"Dispatching test alert via {wa_method.split('(')[0]}..."):
                t_res = send_test_whatsapp_alert(
                    phone=wa_phone,
                    api_key=wa_apikey,
                    provider=wa_prov,
                    gateway=gw_display_name,
                    account_name=gw_account_name,
                )
                if t_res.get("success"):
                    st.success(f"✅ Test alert sent to {wa_phone} via {wa_prov}!")
                elif t_res.get("reason") == "missing_api_key":
                    st.warning("⚠️ Enter your CallMeBot API Key or select 'WhatsApp Desktop App'.")
                else:
                    st.error(f"❌ Test failed: {t_res.get('error', t_res)}")

        if st.button("📡 Send OI Rolling PE/CE Update Now", use_container_width=True, key="btn_wa_oi_rolling_now"):
            st.session_state[f"wa_force_oi_rolling_now_{broker_key}"] = True
            st.info("📡 Dispatching current OI rolling CE/PE snapshot to WhatsApp...")

        if st.button("📊 Send Standby / Session Report", use_container_width=True, key="btn_wa_standby_report"):
            term_state = get_terminal_state()
            now_dt = datetime.now()
            c_state = term_state.get("connection_state", "STANDBY" if not is_live_running else "CONNECTED")
            if c_state == "STANDBY" or not is_live_running:
                s_iso = term_state.get("standby_start_time")
                if s_iso:
                    try:
                        s_dt = datetime.fromisoformat(s_iso)
                        s_from = s_dt.strftime("%H:%M:%S")
                        s_to = now_dt.strftime("%H:%M:%S")
                        dur = format_duration((now_dt - s_dt).total_seconds())
                    except Exception:
                        s_from = "Session Stop"
                        s_to = now_dt.strftime("%H:%M:%S")
                        dur = "Ongoing"
                else:
                    s_from = "Terminal Start"
                    s_to = now_dt.strftime("%H:%M:%S")
                    dur = "Ongoing"
                with st.spinner("Dispatching Standby Report to WhatsApp..."):
                    sb_res = send_standby_summary_alert(
                        gateway=gw_display_name,
                        strategy=selected_strat,
                        standby_from=s_from,
                        standby_to=s_to,
                        duration_str=dur,
                        status="Standby Mode (Awaiting Live Trade execution)",
                        phone=wa_phone,
                        api_key=wa_apikey,
                        provider=wa_prov,
                        account_name=gw_account_name,
                        wa_enabled=True,
                        sms_enabled=False,
                    )
                    if sb_res.get("success"):
                        st.success(f"✅ Standby Report sent to {wa_phone}!")
                    else:
                        st.error(f"❌ Failed: {sb_res.get('error', sb_res)}")
            else:
                c_iso = term_state.get("connected_start_time")
                if c_iso:
                    try:
                        c_dt = datetime.fromisoformat(c_iso)
                        c_from = c_dt.strftime("%H:%M:%S")
                        dur = format_duration((now_dt - c_dt).total_seconds())
                    except Exception:
                        c_from = st.session_state.get("live_kotak_start_time", "Unknown")
                        dur = "Active"
                else:
                    c_from = st.session_state.get("live_kotak_start_time", "Unknown")
                    dur = "Active"
                with st.spinner("Dispatching Live Status to WhatsApp..."):
                    sb_res = send_standby_summary_alert(
                        gateway=gw_display_name,
                        strategy=selected_strat,
                        standby_from=c_from,
                        standby_to=now_dt.strftime("%H:%M:%S"),
                        duration_str=dur,
                        status="🟢 CONNECTED (Live Order Routing ACTIVE)",
                        phone=wa_phone,
                        api_key=wa_apikey,
                        provider=wa_prov,
                        account_name=gw_account_name,
                        wa_enabled=True,
                        sms_enabled=False,
                    )
                    if sb_res.get("success"):
                        st.success(f"✅ Live Status Report sent to {wa_phone}!")
                    else:
                        st.error(f"❌ Failed: {sb_res.get('error', sb_res)}")

    # Mobile SMS Trade Alerts Section in Sidebar (Windows Phone Link App)
    sms_cfg = get_sms_config()
    with st.sidebar.expander("💬 Mobile SMS Trade Alerts (Phone Link)", expanded=False):
        sms_enabled = st.checkbox(
            "Enable Mobile SMS Alerts",
            value=st.session_state.get("sms_enabled", sms_cfg.get("enabled", True)),
            key="sms_enabled_chk",
            help="Mirrors all WhatsApp trade alerts (entry, exit, SL/Target updates, periodic updates, connected/disconnected & emergency exits) as normal mobile SMS via Windows Phone Link.",
        )
        st.session_state.sms_enabled = sms_enabled
        sms_oi_rolling_enabled = st.checkbox(
            "OI Rolling PE/CE SMS Updates (Every 2 Mins)",
            value=st.session_state.get("sms_oi_rolling_enabled", True),
            key="sms_oi_rolling_enabled_chk",
            help="Automatically sends a normal mobile SMS snapshot every 2 minutes with the active OI rolling CE/PE option contract(s), LTP, signal, and score via Phone Link.",
        )
        st.session_state.sms_oi_rolling_enabled = sms_oi_rolling_enabled
        sms_phone = st.text_input(
            "SMS Recipient Phone",
            value=st.session_state.get("sms_phone", sms_cfg.get("phone", DEFAULT_SMS_PHONE)),
            key="sms_phone_inp",
            help="Mobile number to receive SMS alerts via Phone Link, e.g. +919884123987",
        )
        st.session_state.sms_phone = sms_phone
        set_sms_runtime_config(enabled=sms_enabled, phone=sms_phone)

        st.caption(
            "📲 **Windows Phone Link Mode:** Sends normal mobile SMS directly through your connected "
            "**Phone Link** app on this PC (no API key required)."
        )

        if st.button("🔍 Check Phone Link Status", use_container_width=True, key="btn_check_phone_link"):
            with st.spinner("Checking Windows Phone Link connection..."):
                pl_st = check_phone_link_status()
                if pl_st.get("running") and pl_st.get("connected"):
                    dev_txt = f" ({pl_st.get('device_name')})" if pl_st.get("device_name") else ""
                    st.success(f"🟢 Phone Link Connected{dev_txt} — Ready to send SMS to {sms_phone}")
                elif pl_st.get("running"):
                    st.warning(f"⚠️ Phone Link is open but status is '{pl_st.get('status_text')}'. Open Link to Windows on your phone.")
                else:
                    st.warning("⚠️ Phone Link app is not running. It will auto-launch when sending an SMS.")

        if st.button("🧪 Send Test SMS Alert", use_container_width=True, key="btn_test_sms"):
            with st.spinner(f"Dispatching test SMS via Phone Link to {sms_phone}..."):
                sms_test_res = send_test_sms_alert(
                    phone=sms_phone,
                    gateway=gw_display_name,
                    account_name=gw_account_name,
                )
                if sms_test_res.get("success"):
                    dev_info = f" via {sms_test_res.get('device')}" if sms_test_res.get("device") else ""
                    st.success(f"✅ Test SMS sent to {sms_phone}{dev_info} via Phone Link!")
                else:
                    st.error(f"❌ SMS Test failed: {sms_test_res.get('error', sms_test_res)}")

        if st.button("📡 Send OI Rolling PE/CE SMS Now", use_container_width=True, key="btn_sms_oi_rolling_now"):
            st.session_state[f"sms_force_oi_rolling_now_{broker_key}"] = True
            st.info("📡 Dispatching current OI rolling CE/PE snapshot via Phone Link SMS...")

        if st.button("📊 Send Standby / Session SMS Report", use_container_width=True, key="btn_sms_standby_report"):
            term_state = get_terminal_state()
            now_dt = datetime.now()
            c_state = term_state.get("connection_state", "STANDBY" if not is_live_running else "CONNECTED")
            if c_state == "STANDBY" or not is_live_running:
                s_iso = term_state.get("standby_start_time")
                if s_iso:
                    try:
                        s_dt = datetime.fromisoformat(s_iso)
                        s_from = s_dt.strftime("%H:%M:%S")
                        s_to = now_dt.strftime("%H:%M:%S")
                        dur = format_duration((now_dt - s_dt).total_seconds())
                    except Exception:
                        s_from = "Session Stop"
                        s_to = now_dt.strftime("%H:%M:%S")
                        dur = "Ongoing"
                else:
                    s_from = "Terminal Start"
                    s_to = now_dt.strftime("%H:%M:%S")
                    dur = "Ongoing"
                with st.spinner("Dispatching Standby Report via Phone Link SMS..."):
                    sms_sb_res = send_standby_summary_alert(
                        gateway=gw_display_name,
                        strategy=selected_strat,
                        standby_from=s_from,
                        standby_to=s_to,
                        duration_str=dur,
                        status="Standby Mode (Awaiting Live Trade execution)",
                        account_name=gw_account_name,
                        wa_enabled=False,
                        sms_enabled=True,
                        sms_phone=sms_phone,
                    )
                    if sms_sb_res.get("success"):
                        st.success(f"✅ Standby SMS Report sent to {sms_phone}!")
                    else:
                        st.error(f"❌ SMS Failed: {sms_sb_res.get('error', sms_sb_res)}")
            else:
                c_iso = term_state.get("connected_start_time")
                if c_iso:
                    try:
                        c_dt = datetime.fromisoformat(c_iso)
                        c_from = c_dt.strftime("%H:%M:%S")
                        dur = format_duration((now_dt - c_dt).total_seconds())
                    except Exception:
                        c_from = st.session_state.get("live_kotak_start_time", "Unknown")
                        dur = "Active"
                else:
                    c_from = st.session_state.get("live_kotak_start_time", "Unknown")
                    dur = "Active"
                with st.spinner("Dispatching Live Status via Phone Link SMS..."):
                    sms_sb_res = send_standby_summary_alert(
                        gateway=gw_display_name,
                        strategy=selected_strat,
                        standby_from=c_from,
                        standby_to=now_dt.strftime("%H:%M:%S"),
                        duration_str=dur,
                        status="CONNECTED (Live Order Routing ACTIVE)",
                        account_name=gw_account_name,
                        wa_enabled=False,
                        sms_enabled=True,
                        sms_phone=sms_phone,
                    )
                    if sms_sb_res.get("success"):
                        st.success(f"✅ Live Status SMS Report sent to {sms_phone}!")
                    else:
                        st.error(f"❌ SMS Failed: {sms_sb_res.get('error', sms_sb_res)}")

    st.sidebar.markdown("---")
    with st.sidebar.expander("⚠️ Danger Zone", expanded=False):
        confirm_clear = st.checkbox("Confirm deletion of this live history", key="confirm_clear_strat_live")
        if st.button("🗑️ Clear History for this Strategy", disabled=not confirm_clear, use_container_width=True):
            live_db.clear_history_for_strategy(selected_strat)
            st.success(f"Cleared live history for {selected_strat}!")
            st.rerun()

    # ---------------- 2. Main Page: Cloned PaperTrade Results View ----------------
    capital = get_live_broker_starting_capital(risk_cfg, broker_key)
    strategy_sq_time = parse_time_param(risk_cfg.get("square_off_time"), time(15, 15))
    strategy_entry_start = parse_time_param(risk_cfg.get("entry_start"), time(9, 20))
    strategy_entry_end = parse_time_param(risk_cfg.get("entry_end"), time(15, 0))

    # Fetch accumulated live trades for this strategy (start_date="2026-01-01" captures all strategy executions till date)
    accumulated_trades_list = live_db.get_accumulated_trades_for_strategy(selected_strat, start_date="2026-01-01")
    trades = pd.DataFrame(accumulated_trades_list) if accumulated_trades_list else pd.DataFrame()

    active_open_trade = None
    if not trades.empty and "status" in trades.columns:
        open_rows = trades[trades["status"] == "ACTIVE"]
        if not open_rows.empty:
            if "gateway" in open_rows.columns:
                broker_open_rows = open_rows[
                    open_rows["gateway"].apply(
                        lambda g: (not g or pd.isna(g)) or (normalize_live_broker_key(g) == broker_key)
                    )
                ]
                if not broker_open_rows.empty:
                    active_open_trade = broker_open_rows.iloc[0].to_dict()
            else:
                active_open_trade = open_rows.iloc[0].to_dict()
            # Reconcile open position with live broker with safety grace period and symbol normalization
            if getattr(gw, "live_order_routing", False):
                try:
                    active_sym = str(active_open_trade.get("symbol", ""))
                    e_time_str = str(active_open_trade.get("entry_time") or "")
                    trade_age_sec = 999.0
                    if e_time_str:
                        try:
                            e_dt = pd.to_datetime(e_time_str)
                            if hasattr(e_dt, "tzinfo") and e_dt.tzinfo is not None:
                                e_dt = e_dt.tz_localize(None)
                            trade_age_sec = (datetime.now() - e_dt).total_seconds()
                        except Exception:
                            pass

                    # Only perform broker position reconciliation after 60s grace period to allow fill propagation
                    if trade_age_sec >= 60.0:
                        open_broker_positions = gw.get_positions()
                        angel_target = gw.to_angel_symbol(active_sym) if hasattr(gw, "to_angel_symbol") else active_sym

                        def _sym_match(s1: str, s2: str) -> bool:
                            c1 = re.sub(r"[\s\-_]", "", str(s1)).upper()
                            c2 = re.sub(r"[\s\-_]", "", str(s2)).upper()
                            if c1 == c2 or c1 in c2 or c2 in c1:
                                return True
                            nums1 = re.findall(r"\d{4,6}", c1)
                            nums2 = re.findall(r"\d{4,6}", c2)
                            t1 = "CE" if "CE" in c1 else ("PE" if "PE" in c1 else "")
                            t2 = "CE" if "CE" in c2 else ("PE" if "PE" in c2 else "")
                            return bool(nums1 and nums2 and nums1[-1] == nums2[-1] and t1 and t2 and t1 == t2)

                        broker_has_pos = any(
                            (_sym_match(p.symbol, active_sym) or _sym_match(p.symbol, angel_target)) and p.quantity != 0
                            for p in open_broker_positions
                        )

                        if broker_has_pos:
                            st.session_state["consec_missing_pos"] = 0
                        else:
                            st.session_state["consec_missing_pos"] = st.session_state.get("consec_missing_pos", 0) + 1

                        if not broker_has_pos and st.session_state.get("consec_missing_pos", 0) >= 3:
                            # Position was confirmed closed on the broker (e.g. SL or Target order filled)
                            cur_exit_p = gw.get_ltp(active_sym) or float(active_open_trade.get("entry_price", 0.0))
                            e_p = float(active_open_trade.get("entry_price", cur_exit_p))
                            q = int(active_open_trade.get("quantity", 65))
                            sd = active_open_trade.get("side", "LONG")
                            grs = (cur_exit_p - e_p) * q if sd == "LONG" else (e_p - cur_exit_p) * q

                            # Determine whether it hit SL, Target, or was squared off manually
                            trade_sl = float(active_open_trade.get("stop_loss", 0.0) or 0.0)
                            trade_tgt = float(active_open_trade.get("target", 0.0) or 0.0)
                            if sd == "LONG":
                                if trade_sl > 0 and cur_exit_p <= (trade_sl + 1.0):
                                    derived_exit_reason = "STOP_LOSS"
                                elif trade_tgt > 0 and cur_exit_p >= (trade_tgt - 1.0):
                                    derived_exit_reason = "TARGET"
                                else:
                                    derived_exit_reason = "MANUAL_SQUARE_OFF"
                            else:
                                if trade_sl > 0 and cur_exit_p >= (trade_sl - 1.0):
                                    derived_exit_reason = "STOP_LOSS"
                                elif trade_tgt > 0 and cur_exit_p <= (trade_tgt + 1.0):
                                    derived_exit_reason = "TARGET"
                                else:
                                    derived_exit_reason = "MANUAL_SQUARE_OFF"

                            live_db.close_active_trade(
                                trade_id_or_row_id=active_open_trade["id"],
                                exit_time=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                                exit_price=cur_exit_p,
                                exit_reason=derived_exit_reason,
                                gross_pnl=round(grs, 2),
                                charges=20.0,
                                peak_gain_pct=float(active_open_trade.get("peak_gain_pct", 0.0) or 0.0),
                            )
                            if any_live_alert_channel_enabled(st.session_state):
                                send_trade_exit_alert(
                                    gateway=gw_display_name,
                                    strategy=selected_strat,
                                    symbol=active_sym,
                                    side=str(sd),
                                    quantity=q,
                                    entry_price=e_p,
                                    exit_price=cur_exit_p,
                                    net_pnl=round(grs - 20.0, 2),
                                    exit_reason=derived_exit_reason,
                                    peak_gain_pct=float(active_open_trade.get("peak_gain_pct", 0.0) or 0.0),
                                    account_name=gw_account_name,
                                    **build_live_alert_channel_kwargs(st.session_state),
                                )
                            record_live_trade_exit(st.session_state, selected_strat)
                            st.session_state["consec_missing_pos"] = 0
                            active_open_trade = None
                            accumulated_trades_list = live_db.get_accumulated_trades_for_strategy(selected_strat, start_date="2026-01-01")
                            trades = pd.DataFrame(accumulated_trades_list) if accumulated_trades_list else pd.DataFrame()
                except Exception as _sync_err:
                    logger.debug("Live broker position sync note: %s", _sync_err)

    # Current date and previous 1 month date window (strictly 30 days)
    today = date.today()
    today_str = str(today)
    one_month_ago = today - timedelta(days=30)
    one_month_ago_str = str(one_month_ago)

    # Resolve active instrument
    fo_mode = inst_cfg.get("fo_mode", "Normal Mode")
    underlying_name = str(inst_cfg.get("underlying") or "NIFTY").strip()

    # Keep background OI Pulse Chrome refresh strictly scoped to Live Studio's active index (NIFTY or SENSEX)
    try:
        from scripts.schedule_oipulse_strength import (
            set_active_oipulse_index,
            trigger_oipulse_refresh_async,
        )
        prev_oi_idx = st.session_state.get("_live_active_oipulse_index")
        active_oi_idx = set_active_oipulse_index(
            underlying_name,
            strategy_name=selected_strat,
            source="live_studio",
        )
        st.session_state["_live_active_oipulse_index"] = active_oi_idx
        if prev_oi_idx is not None and prev_oi_idx != active_oi_idx:
            trigger_oipulse_refresh_async(active_oi_idx)
    except Exception as _oi_sync_err:
        logger.debug("OI Pulse active index sync note: %s", _oi_sync_err)

    ce_strength = float(inst_cfg.get("ce_strength", 20.0))
    pe_strength = float(inst_cfg.get("pe_strength", -20.0))
    sensex_live_spot = None
    if underlying_name.upper() == "SENSEX":
        try:
            s_gw = gw if broker_key.startswith("ANGELONE") else get_gateway("ANGELONE_SEETHA")
            q_spot = s_gw.get_ltp("SENSEX")
            if q_spot and float(q_spot) > 40000.0:
                sensex_live_spot = float(q_spot)
        except Exception:
            pass
    oi_status = get_live_oipulse_status(
        underlying=underlying_name,
        ce_strength=ce_strength,
        pe_strength=pe_strength,
        live_spot_ltp=sensex_live_spot,
    )

    # 10-Step Lifecycle:
    # If active open position exists (Step 7/8/9), Step 2 Strike Rotation is STOPPED!
    if active_open_trade is not None:
        active_instrument = str(active_open_trade.get("symbol"))
    elif fo_mode == "OIPulse Mode":
        # Step 1: Check OI Strength breakout (>ce_strength or <pe_strength)
        strength_val = float(oi_status.get("strength_val", 0.0) or 0.0)
        if strength_val > ce_strength or strength_val < pe_strength:
            # Step 2: Construct Active Instrument
            cand = oi_status.get("active_instrument")
            # Step 3: Validate check
            if cand:
                is_valid, _ = validate_oipulse_contract_symbol(cand, underlying=underlying_name)
                active_instrument = cand if is_valid else None
            else:
                active_instrument = None
        else:
            # Step 1: Standby (Neutral band)
            active_instrument = None
    elif fo_mode == "ATM Mode":
        if underlying_name == "SENSEX":
            from app.strategy.oipulse_resolver import resolve_sensex_atm_contract, get_sensex_atm_strike
            cur_spot = float(oi_status.get("ltp") or 0.0)
            if cur_spot <= 0.0:
                q_und = gw.get_ltp("SENSEX")
                cur_spot = float(q_und) if q_und and float(q_und) > 0 else 80000.0
            active_instrument, _, _ = resolve_sensex_atm_contract(cur_spot, option_type="CE", candle_date=today)
        else:
            cand = oi_status.get("active_instrument")
            active_instrument = cand
    else:
        raw_sym = inst_cfg.get("tradingsymbol") or inst_cfg.get("symbol")
        if raw_sym in ("NIFTY", "BANKNIFTY", None, ""):
            active_instrument = "NIFTY26OCT22500PE"
        elif raw_sym == "SENSEX":
            from app.strategy.oipulse_resolver import resolve_sensex_atm_contract
            cur_spot = float(oi_status.get("ltp") or 0.0)
            if cur_spot <= 0.0:
                q_und = gw.get_ltp("SENSEX")
                cur_spot = float(q_und) if q_und and float(q_und) > 0 else 80000.0
            active_instrument, _, _ = resolve_sensex_atm_contract(cur_spot, option_type="CE", candle_date=today)
        else:
            active_instrument = raw_sym

    # Strategy dates
    strat_from = str(inst_cfg.get("start_date") or inst_cfg.get("from_date") or inst_cfg.get("date_from") or today_str)
    strat_to = str(inst_cfg.get("end_date") or inst_cfg.get("to_date") or inst_cfg.get("date_to") or today_str)

    # Trailing Stoploss indicator text
    tsl_on = ind_cfg.get("trailing_sl_enabled") or risk_cfg.get("trailing_sl_enabled")
    tsl_runner = ind_cfg.get("trail_beyond_target") or risk_cfg.get("trail_beyond_target")
    tsl_info = " | Trailing SL: Model B Active" + (" (Runner)" if tsl_runner else "") if tsl_on else ""

    # Page Heading: Display "Strategy Name" as Heading
    if fo_mode == "OIPulse Mode":
        if active_open_trade is not None:
            st.header(f"Results: {selected_strat} ({active_instrument} — In Trade)")
        elif active_instrument:
            st.header(f"Results: {selected_strat} ({active_instrument})")
        else:
            st.header(f"Results: {selected_strat} ({underlying_name} Option Chain — Standby)")
    else:
        st.header(f"Results: {selected_strat} ({active_instrument})")
    st.caption(f"Strategy: `{selected_strat}` | Period: {one_month_ago_str} to {today_str} | Live {gw_display_name} Engine{tsl_info} | Square-off Time: **{strategy_sq_time.strftime('%H:%M')} IST**")

    # Notice
    st.warning("⚠️ **Notice:** Past results do not predict future results. Changing parameters after seeing results turns this data into in-sample data.")

    real_trades = (
        trades[trades["status"] != "NO_TRADE"].copy()
        if not trades.empty and "status" in trades.columns
        else trades.copy()
    )

    # Compute KPI performance metrics across accumulated trades
    num_trades = len(real_trades)
    net_pnl = float(real_trades["net_pnl"].sum()) if not real_trades.empty else 0.0
    gross_pnl = float(real_trades["gross_pnl"].sum()) if not real_trades.empty else 0.0
    total_costs = float(real_trades["charges"].sum()) if not real_trades.empty else 0.0
    return_pct = (net_pnl / capital * 100.0) if capital > 0 else 0.0

    wins = real_trades[real_trades["gross_pnl"] > 0] if not real_trades.empty else pd.DataFrame()
    losses = real_trades[real_trades["gross_pnl"] < 0] if not real_trades.empty else pd.DataFrame()
    win_rate = (len(wins) / num_trades * 100.0) if num_trades > 0 else 0.0

    sum_gains = float(wins["gross_pnl"].sum()) if not wins.empty else 0.0
    sum_losses = abs(float(losses["gross_pnl"].sum())) if not losses.empty else 0.0
    profit_factor = (sum_gains / sum_losses) if sum_losses > 0 else (99.0 if sum_gains > 0 else 0.0)
    pf_str = f"{profit_factor:.2f}" if sum_losses > 0 else ("∞ (No Losses)" if gross_pnl > 0 else "0.00")

    # Drawdown and Secondary Metrics
    if not real_trades.empty:
        cum_pnl = real_trades.sort_values("id")["net_pnl"].cumsum()
        peaks = np.maximum.accumulate(cum_pnl)
        dd = peaks - cum_pnl
        max_dd = float(dd.max()) if len(dd) > 0 else 0.0
        max_dd_pct = (max_dd / capital * 100.0) if capital > 0 else 0.0
    else:
        max_dd = 0.0
        max_dd_pct = 0.0

    tot_slip = float(real_trades["slippage_cost"].sum()) if "slippage_cost" in real_trades.columns else 0.0
    avg_tr = (net_pnl / num_trades) if num_trades > 0 else 0.0
    avg_win = float(wins["net_pnl"].mean()) if not wins.empty else 0.0
    avg_loss = abs(float(losses["net_pnl"].mean())) if not losses.empty else 0.0
    rr = (avg_win / avg_loss) if avg_loss > 0 else (avg_win if avg_win > 0 else None)
    rr_str = f"{rr:.2f}" if rr is not None else "N/A"

    # Loss streak
    loss_streak = 0
    cur_streak = 0
    if not real_trades.empty:
        for p in real_trades.sort_values("id")["net_pnl"]:
            if p < 0:
                cur_streak += 1
                loss_streak = max(loss_streak, cur_streak)
            else:
                cur_streak = 0

    # Sharpe ratio
    if len(real_trades) >= 3 and real_trades["net_pnl"].std() > 0:
        sh = (real_trades["net_pnl"].mean() / real_trades["net_pnl"].std()) * np.sqrt(252)
        sh_str = f"{sh:.2f}"
    else:
        sh_str = "N/A"

    starting_capital = get_live_broker_starting_capital(risk_cfg, broker_key)

    # Calculate live open position unrealized P&L if an active trade is open
    open_pnl = 0.0
    if active_open_trade is not None:
        act_entry_p = float(active_open_trade.get("entry_price", 0.0) or 0.0)
        act_qty = int(active_open_trade.get("quantity", 0) or 0)
        act_side = str(active_open_trade.get("side", "LONG")).upper()
        act_sym = str(active_open_trade.get("symbol", ""))
        act_ltp = float(gw.get_ltp(act_sym) or act_entry_p) if (gw.is_connected() and act_sym) else act_entry_p
        if act_entry_p > 0 and act_qty > 0:
            if "LONG" in act_side or "BUY" in act_side:
                open_pnl = (act_ltp - act_entry_p) * act_qty
            else:
                open_pnl = (act_entry_p - act_ltp) * act_qty

    total_net_pnl = net_pnl + open_pnl
    current_capital = starting_capital + total_net_pnl
    return_pct = (total_net_pnl / starting_capital * 100.0) if starting_capital > 0 else 0.0

    # Compute per-broker beginning-of-day capital & daily risk limits (isolated per broker account)
    today_iso = str(date.today())
    broker_prior_pnl = 0.0
    if not real_trades.empty and "net_pnl" in real_trades.columns:
        b_prior_df = real_trades
        if "gateway" in b_prior_df.columns:
            b_prior_df = b_prior_df[
                b_prior_df["gateway"].apply(lambda g: normalize_live_broker_key(g) == broker_key)
            ]
        if "status" in b_prior_df.columns:
            b_prior_df = b_prior_df[b_prior_df["status"].astype(str).str.upper() != "ACTIVE"]
        if not b_prior_df.empty:
            b_dates = (
                b_prior_df["session_date"].astype(str)
                if "session_date" in b_prior_df.columns
                else b_prior_df["entry_time"].astype(str).str[:10]
            )
            prior_only = b_prior_df[b_dates < today_iso]
            if not prior_only.empty:
                broker_prior_pnl = float(prior_only["net_pnl"].fillna(0.0).sum())
    broker_day_start_capital = max(0.0, starting_capital + broker_prior_pnl)
    base_max_daily_loss_cfg = float(risk_cfg.get("max_daily_loss", 2000.0) or 2000.0)
    max_sl_trades_cfg = int(risk_cfg.get("max_consecutive_losses", 3) or 3)
    max_trades_day_cfg = int(risk_cfg.get("max_trades_per_day", DEFAULT_MAX_TRADES_PER_DAY) or DEFAULT_MAX_TRADES_PER_DAY)
    max_daily_targets_cfg = int(risk_cfg.get("max_daily_targets", DEFAULT_MAX_DAILY_TARGETS) or DEFAULT_MAX_DAILY_TARGETS)
    broker_risk_overview = evaluate_live_broker_daily_risk(
        live_db=live_db,
        broker_key=broker_key,
        today_str=today_iso,
        account_capital=broker_day_start_capital,
        base_max_daily_loss=base_max_daily_loss_cfg,
        max_sl_trades=max_sl_trades_cfg,
        gw_loss_trades_today=0,
        broker_capitals=risk_cfg.get("broker_capitals") if isinstance(risk_cfg.get("broker_capitals"), dict) else None,
        default_capital=float(risk_cfg.get("capital", 100_000.0) or 100_000.0),
        max_trades_per_day=max_trades_day_cfg,
        max_daily_targets=max_daily_targets_cfg,
    )

    # Calculate Daily Net P&L for today / current trading session
    trade_dates = real_trades["session_date"].astype(str) if not real_trades.empty and "session_date" in real_trades.columns else (
        real_trades["entry_time"].astype(str).str[:10] if not real_trades.empty and "entry_time" in real_trades.columns else pd.Series(dtype=str)
    )
    if not trade_dates.empty and (trade_dates == today_iso).any():
        active_day_str = today_iso
        daily_label = f"Daily Net P&L ({active_day_str})"
    elif not trade_dates.empty and trade_dates.dropna().nunique() > 0:
        active_day_str = str(trade_dates.dropna().max())
        daily_label = f"Daily Net P&L ({active_day_str})"
    else:
        active_day_str = today_iso
        daily_label = "Daily Net P&L (Today)"

    daily_trades = real_trades[trade_dates == active_day_str] if not real_trades.empty and not trade_dates.empty else pd.DataFrame()
    daily_net_pnl = (float(daily_trades["net_pnl"].sum()) if not daily_trades.empty and "net_pnl" in daily_trades.columns else 0.0) + (open_pnl if active_day_str == today_iso else 0.0)
    daily_trades_count = len(daily_trades) + (1 if active_open_trade is not None and active_day_str == today_iso else 0)
    effective_cap_for_daily = current_capital if current_capital > 0 else starting_capital
    daily_return_pct = (daily_net_pnl / effective_cap_for_daily * 100.0) if effective_cap_for_daily > 0 else 0.0

    # Top Capital & Daily Performance Overview (Starting Capital: ₹100,000 baseline)
    st.markdown("##### 💼 Account Capital & Daily Performance")
    cap_c1, cap_c2, cap_c3, cap_c4 = st.columns(4)
    cap_c1.metric(
        "Starting Capital",
        f"₹{starting_capital:,.2f}",
        help=f"Starting capital for {gw_display_name} (baseline: ₹1,00,000)",
    )
    cap_mult, trade_margin_budget_kpi = compute_trade_margin_budget(current_capital)
    broker_note = f" • {gw_display_name} Margin: ₹{broker_bal.available_margin:,.0f}" if broker_bal and broker_bal.available_margin > 0 else ""
    cap_c2.metric(
        "Current Capital",
        f"₹{current_capital:,.2f}",
        delta=f"{total_net_pnl:+,.2f} ({return_pct:+.2f}%) • {cap_mult}x (₹{trade_margin_budget_kpi:,.0f}/trade){broker_note}",
        help=(
            f"Current Capital = Starting Capital (₹{starting_capital:,.0f}) + Cumulative Net P&L (₹{total_net_pnl:+,.2f}). "
            f"Active Slab Multiplier: {cap_mult}x | Trade Margin Budget (20% slab): ₹{trade_margin_budget_kpi:,.0f} | "
            f"{gw_display_name} Daily Loss Limit: ₹{broker_risk_overview['max_daily_loss']:,.0f} "
            f"({broker_risk_overview['daily_loss_mult']}x) & Max SL Trades: {broker_risk_overview['max_sl_trades']}"
        ),
    )
    cap_c3.metric(
        daily_label,
        f"₹{daily_net_pnl:+,.2f}",
        delta=f"{daily_return_pct:+.2f}% on capital ({daily_trades_count} trades)" if daily_trades_count > 0 else "0 trades today",
        help=f"Realized daily net profit and loss for {active_day_str} ({daily_return_pct:+.2f}% on Current Capital ₹{effective_cap_for_daily:,.2f})",
    )
    open_pnl_str = f" (Open MTM: ₹{open_pnl:+,.2f})" if active_open_trade is not None and abs(open_pnl) > 0 else ""
    cap_c4.metric(
        "Cumulative Net P&L",
        f"₹{total_net_pnl:+,.2f}",
        delta=f"{num_trades} total trades{open_pnl_str}",
        help="Total net profit and loss accumulated across all strategy executions till date (including live open position MTM)",
    )
    st.caption(
        f"🛡️ **Per-Broker Daily Risk ({gw_display_name}):** "
        f"Loss Used **₹{broker_risk_overview['today_daily_loss']:,.2f} / ₹{broker_risk_overview['max_daily_loss']:,.0f}** "
        f"(Remaining: **₹{broker_risk_overview['remaining_daily_risk']:,.2f}**) &nbsp;|&nbsp; "
        f"SL Trades: **{broker_risk_overview['sl_trades_today']} / {broker_risk_overview['max_sl_trades']}** &nbsp;|&nbsp; "
        f"Trades Today: **{broker_risk_overview['closed_trades_today']} / {broker_risk_overview['max_trades_per_day']}** &nbsp;|&nbsp; "
        f"Targets Today: **{broker_risk_overview['targets_today']} / {broker_risk_overview['max_daily_targets']}** &nbsp;|&nbsp; "
        f"Active Accounts ({broker_risk_overview['active_accounts_count']}): "
        f"Combined Risk **₹{broker_risk_overview['combined_daily_loss_used']:,.2f} / ₹{broker_risk_overview['combined_daily_risk_limit']:,.0f}**"
    )
    st.markdown("---")

    # KPI Metrics Row 1
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("Trades", num_trades)
    k2.metric("Net P&L (₹)", f"{net_pnl:,.2f}", f"{return_pct:.2f}%")
    k3.metric("Gross P&L (₹)", f"{gross_pnl:,.2f}")
    k4.metric("Total Costs (₹)", f"{total_costs:,.2f}")
    k5.metric("Win Rate", f"{win_rate:.1f}%")
    k6.metric("Profit Factor", pf_str)

    # KPI Metrics Row 2
    k7, k8, k9, k10, k11, k12 = st.columns(6)
    k7.metric("Max Drawdown", f"₹{max_dd:,.0f}", f"-{max_dd_pct:.1f}%")
    k8.metric("Total Slippage (₹)", f"{tot_slip:,.2f}")
    k9.metric("Avg Trade (₹)", f"{avg_tr:,.2f}")
    k10.metric("Reward/Risk", rr_str)
    k11.metric("Max Loss Streak", loss_streak)
    k12.metric("Sharpe Ratio", sh_str)

    # Strategy Calculated_Score Profile Metrics
    max_score_cfg = 0
    if ind_cfg.get("ema_enabled", False): max_score_cfg += ind_cfg.get("ema_weight", 2)
    if ind_cfg.get("rsi_enabled", False): max_score_cfg += ind_cfg.get("rsi_weight", 1)
    if ind_cfg.get("macd_enabled", False): max_score_cfg += ind_cfg.get("macd_weight", 2)
    if ind_cfg.get("vwap_enabled", False): max_score_cfg += ind_cfg.get("vwap_weight", 1)
    if ind_cfg.get("adx_enabled", False): max_score_cfg += ind_cfg.get("adx_weight", 1)
    if ind_cfg.get("volume_enabled", False): max_score_cfg += ind_cfg.get("volume_weight", 1)
    if ind_cfg.get("bollinger_enabled", False): max_score_cfg += ind_cfg.get("bollinger_weight", 1)
    if ind_cfg.get("stoch_enabled", False): max_score_cfg += ind_cfg.get("stoch_weight", 1)
    if ind_cfg.get("obv_enabled", False): max_score_cfg += ind_cfg.get("obv_weight", 1)
    if ind_cfg.get("higher_high_enabled", False): max_score_cfg += ind_cfg.get("higher_high_weight", 1)
    if ind_cfg.get("lower_low_enabled", False): max_score_cfg += ind_cfg.get("lower_low_weight", 1)
    if ind_cfg.get("hma_enabled", False): max_score_cfg += ind_cfg.get("hma_weight", 1)
    if ind_cfg.get("supertrend_enabled", False): max_score_cfg += ind_cfg.get("supertrend_weight", 1)
    max_score_cfg = max(max_score_cfg, 1)

    long_th = ind_cfg.get("long_threshold", 4)
    short_th = ind_cfg.get("short_threshold", -4)
    avg_score = real_trades["score"].mean() if not real_trades.empty and "score" in real_trades.columns else 0.0

    st.markdown("##### ⚡ Strategy Calculated_Score Profile")
    cs1, cs2, cs3, cs4 = st.columns(4)
    cs1.metric("Calculated_Score (Max)", f"{max_score_cfg} pts", help="Maximum possible consensus score from active indicators.")
    cs2.metric("LONG Threshold", f"≥ {long_th} pts", help="Score threshold that triggers LONG entries.")
    cs3.metric("SHORT Threshold", f"≤ {short_th} pts", help="Score threshold that triggers SHORT entries.")
    cs4.metric("Avg Trade Score", f"{avg_score:+.2f} pts" if not real_trades.empty else "N/A", help="Average Calculated_Score at entry across executed trades.")

    from app.risk.position_sizing import get_default_stoploss_pct
    _live_default_sl = int(get_default_stoploss_pct(
        symbol=active_instrument,
        underlying=underlying_name,
        strategy_name=selected_strat,
        default_non_sensex=5.0,
    ))
    tgt_val = ind_cfg.get("fixed_target_pct", risk_cfg.get("fixed_target_pct", 30))
    sl_val = ind_cfg.get("fixed_stoploss_pct", risk_cfg.get("fixed_stoploss_pct", _live_default_sl))
    side_val = ind_cfg.get("trade_side", "BOTH")
    snooze_val = ind_cfg.get("snooze_minutes", 0)
    tsl_flag = ind_cfg.get("trailing_sl_enabled", False)
    runner_flag = ind_cfg.get("trail_beyond_target", False)
    tsl_disp = f" | Trailing SL = **Model B Active{' (Runner)' if runner_flag else ''}**" if tsl_flag else ""
    short_lot_size = int(ind_cfg.get("short_lot_size", 1))
    short_lot_disp = f" | Short Lot Size = **{short_lot_size} Lot**" if side_val != "LONG" else ""
    snooze_disp = f" | Snooze = **{snooze_val} min**" if snooze_val > 0 else ""
    sl_level_disp = (
        f"NIFTY Initial SL = **{sl_val}%**"
        if is_nifty_instrument(active_instrument, underlying_name)
        else f"Fixed Stoploss = **{sl_val}%**"
    )
    st.caption(f"🎯 **Trade Levels:** Fixed Target = **{tgt_val}%** | {sl_level_disp}{tsl_disp} | Side = **{side_val}**{short_lot_disp}{snooze_disp}")

    # ==============================================================================
    # SECTION: Current Date Live Trade (Live Broker Engine)
    # ==============================================================================
    st.markdown("---")
    st.subheader(f"🔴 Current Date Live Trade ({gw_display_name} Engine)")

    # Check date settings against current date
    date_is_current = (strat_from == today_str and strat_to == today_str)
    is_mkt_open, mkt_msg = check_market_trading_hours()
    mkt_badge = "🟢 `OPEN` (09:15 - 15:30 IST)" if is_mkt_open else f"🔴 `CLOSED` ({mkt_msg})"

    pt_col1, pt_col2, pt_col3 = st.columns([3, 2, 2])
    with pt_col1:
        if fo_mode == "OIPulse Mode":
            is_exp_active = bool(oi_status.get("is_expiry_day"))
            exp_adj_label = "ATM Strike — No Day Offset" if underlying_name.upper() == "SENSEX" else "Adjustment: -100"
            exp_badge = (
                f" &nbsp;|&nbsp; <span style='background-color:#7f1d1d; color:#fca5a5; padding:2px 8px; border-radius:4px; font-weight:700;'>"
                f"{oi_status.get('expiry_tag', '🔥 Expiry Day')} ({exp_adj_label})</span>"
                if is_exp_active else (
                    " &nbsp;|&nbsp; <span style='background-color:#1e3a5f; color:#93c5fd; padding:2px 8px; border-radius:4px; font-weight:600;'>"
                    "Rolling ATM Strike (No Day Offset)</span>"
                    if underlying_name.upper() == "SENSEX" else ""
                )
            )
            _hdr_dw = resolve_dual_ce_pe_watchlist(
                ltp=float(oi_status.get("ltp") or 0.0),
                underlying=underlying_name,
                candle_date=today,
            )
            _hdr_ce = _hdr_dw.get("ce_symbol")
            _hdr_pe = _hdr_dw.get("pe_symbol")
            if _hdr_ce and _hdr_pe:
                str_str = oi_status.get("strength_str", "0%")
                st.markdown(
                    f"**Underlying:** `{underlying_name}` &nbsp;|&nbsp; "
                    f"**Dual CE/PE Watchlist:** 🟢 `{_hdr_ce}` ({_hdr_dw.get('ce_strike')} CE) &nbsp;&amp;&nbsp; "
                    f"🔴 `{_hdr_pe}` ({_hdr_dw.get('pe_strike')} PE){exp_badge} &nbsp;|&nbsp; "
                    f"**OI Strength:** `{str_str}` &nbsp;|&nbsp; **Mode:** `OIPulse Dual CE/PE Watch`",
                    unsafe_allow_html=True,
                )
            elif oi_status.get("has_active_instrument") and active_instrument:
                opt_typ = oi_status.get("option_type", "")
                stk = oi_status.get("strike", "")
                exp_d = oi_status.get("expiry_display", "")
                str_str = oi_status.get("strength_str", "0%")
                st.markdown(
                    f"**Underlying:** `{underlying_name}` &nbsp;|&nbsp; "
                    f"**Active Contract:** <span style='background-color:#1e3a5f; color:#38bdf8; padding:2px 8px; border-radius:4px; font-weight:600;'>{active_instrument}</span> &nbsp;|&nbsp; "
                    f"**Strike:** `{stk}` &nbsp;|&nbsp; **Option:** `{opt_typ}` &nbsp;|&nbsp; **Expiry:** `{exp_d}`{exp_badge} &nbsp;|&nbsp; "
                    f"**OI Strength:** <span style='color:{'#00e676' if 'CE' in opt_typ else '#ff5252'}; font-weight:700;'>{str_str}</span>",
                    unsafe_allow_html=True
                )
            else:
                inst_badge = f"*Dual CE/PE Watchlist Pending LTP* (OI Strength: `{oi_status.get('strength_str', '0%')}`){exp_badge}"
                st.markdown(f"**Underlying:** `{underlying_name}` &nbsp;|&nbsp; **Dual CE/PE Watchlist:** {inst_badge} &nbsp;|&nbsp; **Mode:** `OIPulse Dual CE/PE Watch`", unsafe_allow_html=True)
        elif underlying_name == "SENSEX" or fo_mode == "ATM Mode":
            from app.strategy.oipulse_resolver import get_sensex_atm_strike
            atm_stk = get_sensex_atm_strike(underlying_ltp or 80000.0)
            st.markdown(
                f"**Underlying:** `SENSEX` (BSE) &nbsp;|&nbsp; "
                f"**Active Contract:** <span style='background-color:#1e3a5f; color:#38bdf8; padding:2px 8px; border-radius:4px; font-weight:600;'>{active_instrument}</span> &nbsp;|&nbsp; "
                f"**ATM Strike:** `{atm_stk}` &nbsp;|&nbsp; **Lot Size:** `20` &nbsp;|&nbsp; "
                f"**Mode:** `ATM Momentum (1-min)`",
                unsafe_allow_html=True
            )
        else:
            st.markdown(f"**Active Instrument:** `{active_instrument}` &nbsp;|&nbsp; **Gateway:** `{selected_broker_label}`")
        st.caption(f"Strategy Dates: **{strat_from}** to **{strat_to}** | Today's Date: **{today_str}**")
    with pt_col2:
        date_badge = "🟢 Strategy Dates Validated (Current Date)" if date_is_current else "🔴 Date Mismatch (Update to Current Date)"
        st.markdown(f"**Validation Status:** {date_badge}")
        mkt_badge = "🟢 `OPEN` (09:15 - 15:30 IST)" if is_mkt_open else f"🔴 `CLOSED` ({mkt_msg})"
        st.markdown(f"**Market Status:** {mkt_badge}")
        st.caption(f"🛡️ **Auto Square-off Time:** `{strategy_sq_time.strftime('%H:%M')} IST` (RiskConfig)")
    with pt_col3:
        if not date_is_current:
            if st.button(f"📅 Set Dates to Current Date ({today_str})", key="quick_set_current_date_live", use_container_width=True):
                inst_cfg["start_date"] = today_str
                inst_cfg["end_date"] = today_str
                save_strategy(selected_strat, ind_cfg, risk_cfg, cost_cfg, instrument=inst_cfg)
                st.success(f"Updated {selected_strat} dates to current date ({today_str})!")
                st.rerun()

    # ---------------- Trade Direction Combo Selector (LONG / SHORT / BOTH) ----------------
    dir_col1, dir_col2 = st.columns([2, 3])
    with dir_col1:
        live_direction_label = st.selectbox(
            "🎯 Live Trade Direction Mode (Today)",
            LIVE_TRADE_DIRECTION_OPTIONS,
            index=0,
            key=f"live_trade_direction_combo_{broker_key}",
            help=(
                "Choose whether to execute LONG (Option Buying, Score > +5), "
                "SHORT (Option Selling when Score < -2 + 5-lot OTM Hedge <= ₹2 bought first, SL 15%, Target +30% & Multi-Tier Trailing), "
                "or BOTH directions today."
            ),
        )
        live_dir_mode = normalize_live_direction_mode(live_direction_label)
    with dir_col2:
        if live_dir_mode == "LONG":
            st.caption("🟢 **LONG Mode Active:** Option Buying (`BUY`) when Score `> +5` (`>= +6`) on completed 1m bar close.")
        elif live_dir_mode == "SHORT":
            st.caption(
                f"🔴 **SHORT Mode Active:** Option Selling (`SELL`) when Score `< {MAX_OPTION_SHORT_SCORE}` (`<= {MAX_OPTION_SHORT_SCORE - 1}`) on rolling OI option price. "
                f"Buys **{OTM_HEDGE_LOTS} lots** of same-type far-OTM hedge (`LTP <= ₹{OTM_HEDGE_MAX_LTP:.0f}`) **FIRST** & holds till `15:15`. "
                f"SL = **{SHORT_TRADE_SL_PCT:.0f}%**, Target = **+{tgt_val}%** + Multi-Tier Trailing."
            )
        else:
            st.caption(
                f"🟣 **BOTH Mode Active:** `BUY LONG` when Score `> +5` (`>= +6`) | "
                f"`SELL SHORT` when Score `< {MAX_OPTION_SHORT_SCORE}` (`<= {MAX_OPTION_SHORT_SCORE - 1}`) with **{OTM_HEDGE_LOTS}-lot OTM hedge (`LTP <= ₹{OTM_HEDGE_MAX_LTP:.0f}`)** & **{SHORT_TRADE_SL_PCT:.0f}% SL**."
            )

    # Display active 5-lot OTM hedge banner (reused across short trades until 15:15 square-off)
    _active_hedges_map = st.session_state.get(f"live_active_otm_hedges_{broker_key}") or {}
    if _active_hedges_map:
        _h_col1, _h_col2 = st.columns([4, 1])
        with _h_col1:
            _h_parts = [
                f"`{h.get('symbol')}` ({h.get('lots', OTM_HEDGE_LOTS)} lots / {h.get('quantity')} qty @ ₹{float(h.get('entry_price', 0.0)):.2f})"
                for h in _active_hedges_map.values()
            ]
            st.info(f"🛡️ **Active OTM Hedge(s) Held Until {strategy_sq_time.strftime('%H:%M')} IST:** " + " &nbsp;|&nbsp; ".join(_h_parts))
        with _h_col2:
            _can_close_hedge = (active_open_trade is None) or (str(active_open_trade.get("side", "")).upper() != "SHORT")
            if st.button(
                "🧹 Close OTM Hedge(s)",
                key=f"btn_close_otm_hedges_{broker_key}",
                disabled=not _can_close_hedge,
                help="Exit open OTM hedge leg(s). Disabled while a main SHORT trade is open for margin safety.",
                use_container_width=True,
            ):
                _prev_routing = gw.live_order_routing
                gw.live_order_routing = bool(is_live_running)
                _sq_h = square_off_open_otm_hedges(gw, st.session_state, broker_key, product_choice, reason="MANUAL_HEDGE_EXIT")
                gw.live_order_routing = _prev_routing
                st.toast(f"🧹 Closed {len(_sq_h)} OTM hedge leg(s).", icon="🧹")
                st.rerun()

    exec_col1, exec_col2, exec_col3 = st.columns([2, 3, 2])
    is_live_running = st.session_state.get("live_kotak_executing", False)
    gw.live_order_routing = bool(is_live_running)

    # Auto-resume / auto-execute live session on fresh/reconnected browser tabs during market hours
    term_state = get_terminal_state() or {}
    if not is_live_running and not st.session_state.get("_live_autoresume_checked", False):
        now_auto_dt = datetime.now()
        auto_exec_env = os.getenv("AUTO_EXECUTE_LIVE_TERMINAL", "").strip().upper() in ("1", "TRUE", "YES", "ON")
        should_resume, resume_reason = should_auto_resume_live_execution(
            term_state=term_state,
            is_mkt_open=is_mkt_open,
            now_dt=now_auto_dt,
            strategy_sq_time=strategy_sq_time,
            auto_execute_env=auto_exec_env,
            manual_stopped=bool(st.session_state.get("live_manual_stopped", False)),
        )
        st.session_state._live_autoresume_checked = True
        if should_resume:
            if not date_is_current:
                inst_cfg["start_date"] = today_str
                inst_cfg["end_date"] = today_str
                save_strategy(selected_strat, ind_cfg, risk_cfg, cost_cfg, instrument=inst_cfg)
                date_is_current = True
            if not gw.ensure_authenticated():
                gw.login()
            existing_conn_iso = term_state.get("connected_start_time")
            if resume_reason == "recover_connected_session" and existing_conn_iso:
                conn_start_iso = existing_conn_iso
                try:
                    start_time_str = datetime.fromisoformat(existing_conn_iso).strftime("%H:%M:%S")
                except Exception:
                    start_time_str = now_auto_dt.strftime("%H:%M:%S")
            else:
                conn_start_iso = now_auto_dt.isoformat()
                start_time_str = now_auto_dt.strftime("%H:%M:%S")
            update_terminal_state({
                "connection_state": "CONNECTED",
                "connected_start_time": conn_start_iso,
                "standby_start_time": None,
                "auto_resume_blocked_date": None,
                "last_gateway": broker_key,
                "last_strategy": selected_strat,
            })
            st.session_state.live_kotak_executing = True
            st.session_state.live_kotak_start_time = start_time_str
            st.session_state.live_manual_stopped = False
            gw.live_order_routing = True
            record_terminal_heartbeat(
                terminal_type="live",
                broker=gw_display_name,
                strategy=selected_strat,
                is_running=True,
                pnl=float(st.session_state.get("live_current_total_pnl", 0.0)),
                details=f"Live execution auto-resumed ({resume_reason})",
            )
            logger.info("Auto-resumed Live Trading Terminal (%s) for %s / %s", resume_reason, gw_display_name, selected_strat)
            st.rerun()

    # Initialize terminal standby state on startup if absent (without overwriting an active CONNECTED session)
    if not term_state.get("standby_start_time") and not is_live_running and term_state.get("connection_state") != "CONNECTED":
        update_terminal_state({
            "connection_state": "STANDBY",
            "standby_start_time": datetime.now().isoformat(),
            "last_gateway": broker_key,
            "last_strategy": selected_strat,
        })

    with exec_col1:
        if not is_live_running:
            if st.button("🚀 Execute Live Trade", type="primary", use_container_width=True, key="btn_run_kotak_live"):
                now_curr_time = datetime.now().time()
                if not date_is_current:
                    st.error(
                        f"❌ Date Validation Error: Strategy From Date ('{strat_from}') and To Date ('{strat_to}') "
                        f"must be set to current date ('{today_str}') for Live Trade execution. "
                        "Please click 'Set Dates to Current Date' above before executing."
                    )
                elif not is_mkt_open:
                    st.error(
                        f"🛑 **Market Hours Validation Failed:** {mkt_msg} "
                        "Live execution cannot be started after market hours (Regular trading: 09:15:00 to 15:30:00 IST)."
                    )
                elif now_curr_time >= strategy_sq_time:
                    st.error(
                        f"🛑 **Square-off Time Validation Failed:** Current time ({datetime.now().strftime('%H:%M:%S')}) is at/past the strategy Square-off Time ({strategy_sq_time.strftime('%H:%M')} IST) defined in Risk Parameters. "
                        "Live trade execution cannot be started past square-off time."
                    )
                else:
                    with st.spinner(f"Verifying {gw_display_name} Live Broker session..."):
                        if not gw.ensure_authenticated():
                            gw.login()
                    now_dt = datetime.now()
                    term_state = get_terminal_state()
                    sb_start_iso = term_state.get("standby_start_time")
                    sb_from = None
                    sb_to = None
                    sb_dur = None
                    if sb_start_iso:
                        try:
                            s_dt = datetime.fromisoformat(sb_start_iso)
                            sb_from = s_dt.strftime("%H:%M:%S")
                            sb_to = now_dt.strftime("%H:%M:%S")
                            sb_dur = format_duration((now_dt - s_dt).total_seconds())
                        except Exception:
                            pass

                    update_terminal_state({
                        "connection_state": "CONNECTED",
                        "connected_start_time": now_dt.isoformat(),
                        "standby_start_time": None,
                        "auto_resume_blocked_date": None,
                        "last_gateway": broker_key,
                        "last_strategy": selected_strat,
                    })

                    if any_live_alert_channel_enabled(st.session_state):
                        send_live_trade_connected_alert(
                            gateway=gw_display_name,
                            strategy=selected_strat,
                            connected_time=now_dt.strftime("%H:%M:%S"),
                            standby_from=sb_from,
                            standby_to=sb_to,
                            standby_duration_str=sb_dur,
                            account_name=gw_account_name,
                            **build_live_alert_channel_kwargs(st.session_state),
                        )

                    st.session_state.live_kotak_executing = True
                    st.session_state.live_kotak_start_time = now_dt.strftime("%H:%M:%S")
                    st.session_state.live_manual_stopped = False
                    gw.live_order_routing = True
                    record_terminal_heartbeat(
                        terminal_type="live",
                        broker=gw_display_name,
                        strategy=selected_strat,
                        is_running=True,
                        pnl=float(st.session_state.get("live_current_total_pnl", 0.0)),
                        details="Live execution started",
                    )
                    st.rerun()
        else:
            if st.button("⏹️ Stop Live Trade Session", type="secondary", use_container_width=True, key="btn_stop_kotak_live"):
                now_dt = datetime.now()
                term_state = get_terminal_state()
                conn_start_iso = term_state.get("connected_start_time")
                sess_from = None
                sess_to = None
                sess_dur = None
                if conn_start_iso:
                    try:
                        c_dt = datetime.fromisoformat(conn_start_iso)
                        sess_from = c_dt.strftime("%H:%M:%S")
                        sess_to = now_dt.strftime("%H:%M:%S")
                        sess_dur = format_duration((now_dt - c_dt).total_seconds())
                    except Exception:
                        pass

                update_terminal_state({
                    "connection_state": "STANDBY",
                    "connected_start_time": None,
                    "standby_start_time": now_dt.isoformat(),
                    "auto_resume_blocked_date": now_dt.strftime("%Y-%m-%d"),
                    "last_gateway": broker_key,
                    "last_strategy": selected_strat,
                })

                if any_live_alert_channel_enabled(st.session_state):
                    send_live_trade_disconnected_alert(
                        gateway=gw_display_name,
                        strategy=selected_strat,
                        disconnected_time=now_dt.strftime("%H:%M:%S"),
                        session_from=sess_from,
                        session_to=sess_to,
                        session_duration_str=sess_dur,
                        standby_started=now_dt.strftime("%H:%M:%S"),
                        reason="User manually stopped live session",
                        account_name=gw_account_name,
                        **build_live_alert_channel_kwargs(st.session_state),
                    )

                st.session_state.live_kotak_executing = False
                st.session_state.live_manual_stopped = True
                gw.live_order_routing = False
                record_terminal_heartbeat(
                    terminal_type="live",
                    broker=gw_display_name,
                    strategy=selected_strat,
                    is_running=False,
                    pnl=float(st.session_state.get("live_current_total_pnl", 0.0)),
                    details="Live execution stopped",
                )
                st.rerun()

    with exec_col2:
        if is_live_running:
            if underlying_name.upper() == "SENSEX":
                exp_text = " | **🎯 SENSEX Rolling ATM (No Day Offset)**"
            else:
                exp_text = " | **🔥 Expiry Mode (-100)**" if oi_status.get("is_expiry_day") else ""
            st.info(
                f"⚡ **{gw_display_name} Live Trade Active (REAL BROKER ORDERS):** Watching **{active_instrument}** | "
                f"Live Order Routing: **ENABLED**{exp_text} | Auto-refresh: **2 seconds** | Session Started: **{st.session_state.get('live_kotak_start_time', '')}**"
            )
        else:
            if underlying_name.upper() == "SENSEX":
                exp_hint = " | **🎯 SENSEX Rolling ATM Mode (No Day Offset)**"
            else:
                exp_hint = " | **🔥 Today is NIFTY Expiry Day (Holiday Preponed: Expiry Mode -100)**" if oi_status.get("is_expiry_day") else ""
            st.caption(f"Engine in Standby. Click **Execute Live Trade** during market hours (09:15 to 15:30 IST) to engage consensus signal scanner and live {gw_display_name} orders.{exp_hint}")

    with exec_col3:
        # Emergency Square Off Button
        if st.button("🚨 EMERGENCY SQUARE OFF", type="secondary", help=f"Immediately squares off all {gw_display_name} live positions via broker API", use_container_width=True, key="btn_emergency_sqoff_live"):
            with st.spinner(f"Triggering Emergency Square Off to {gw_display_name}..."):
                gw.live_order_routing = True
                now_ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                sq_resp = gw.emergency_square_off_all()

                # Close active trade in live database if open for this broker account
                open_trades = live_db.get_trades(strategy_name=selected_strat)
                for tr in open_trades:
                    tr_gw = tr.get("gateway")
                    if tr.get("status") == "ACTIVE" and ((not tr_gw) or normalize_live_broker_key(tr_gw) == broker_key):
                        ep = float(tr.get("entry_price", 0.0))
                        ltp = gw.get_ltp(active_instrument) or ep
                        qty = int(tr.get("quantity", 65))
                        sd = tr.get("side", "LONG")
                        gross = (ltp - ep) * qty if sd == "LONG" else (ep - ltp) * qty
                        live_db.close_active_trade(
                            trade_id_or_row_id=tr["id"],
                            exit_time=now_ts,
                            exit_price=ltp,
                            exit_reason="EMERGENCY_SQUARE_OFF",
                            gross_pnl=round(gross, 2),
                            charges=20.0,
                            peak_gain_pct=round(max(0.0, (ltp - ep) / ep * 100.0) if ep > 0 else 0.0, 2),
                        )
                        record_live_trade_exit(st.session_state, selected_strat)
                # Ensure any tracked OTM hedge legs are squared off / cleared after emergency square off
                square_off_open_otm_hedges(gw, st.session_state, broker_key, product_choice, reason="EMERGENCY_SQUARE_OFF")
                if any_live_alert_channel_enabled(st.session_state):
                    send_emergency_square_off_alert(
                        gateway=gw_display_name,
                        strategy=selected_strat,
                        details=f"{sq_resp.get('count', 0)} position(s) squared off via Emergency Button",
                        account_name=gw_account_name,
                        **build_live_alert_channel_kwargs(st.session_state),
                    )
                st.toast(f"🚨 {gw_display_name} Emergency Square Off executed successfully!", icon="🚨")
                st.success(f"Emergency Square Off Triggered: {sq_resp.get('count', 0)} position(s) closed.")
                st.rerun()

    # ---------------- Active Execution Engine & Live Kotak Chart ----------------
    timeframe_m = int(inst_cfg.get("timeframe", 1))
    active_inst_key = (
        str(inst_cfg.get("instrument_key") or inst_cfg.get("isin") or active_instrument)
        if (fo_mode != "OIPulse Mode" and active_open_trade is None)
        else str(active_instrument or "")
    )

    # Fetch underlying intraday candles from selected gateway (always prefer Angel One BSE/BFO feed for SENSEX)
    data_gw = gw
    if underlying_name.upper() == "SENSEX" and not broker_key.startswith("ANGELONE"):
        try:
            angel_gw = get_gateway("ANGELONE_SEETHA")
            if not angel_gw.is_connected():
                angel_gw.ensure_authenticated()
            if angel_gw.is_connected():
                data_gw = angel_gw
        except Exception as _s_err:
            logger.debug("Angel One BSE SENSEX live gateway fallback note: %s", _s_err)

    underlying_candles = data_gw.fetch_historical_candles(
        symbol=underlying_name,
        instrument_key=inst_cfg.get("instrument_key", ""),
        timeframe_minutes=timeframe_m,
        start_date=today,
        end_date=today,
    )

    if underlying_candles is None or underlying_candles.empty:
        base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        fb_list = [
            f"data/{underlying_name.lower()}_spot_{timeframe_m}m.csv",
            f"data/{underlying_name.lower()}_spot_1m.csv",
            f"data/{underlying_name.lower()}_{timeframe_m}m.csv",
            f"data/{underlying_name.lower()}_5m.csv",
        ]
        # Never load NIFTY CSV caches when the underlying is not NIFTY (prevents ~22k NIFTY data polluting ~83k SENSEX!)
        if underlying_name.upper() == "NIFTY":
            fb_list.extend(["data/nifty_spot_1m.csv", "data/nifty_5m.csv", "data/nifty_1m.csv"])
        for fb in fb_list:
            full_p = os.path.join(base_dir, fb) if not os.path.isabs(fb) else fb
            if os.path.exists(full_p):
                try:
                    df_fb = pd.read_csv(full_p)
                    if not df_fb.empty and "timestamp" in df_fb.columns:
                        underlying_candles = df_fb
                        break
                except Exception:
                    pass

    if underlying_candles is not None and not underlying_candles.empty:
        underlying_candles["timestamp"] = pd.to_datetime(underlying_candles["timestamp"])
        if underlying_candles["timestamp"].dt.tz is not None:
            underlying_candles["timestamp"] = underlying_candles["timestamp"].dt.tz_localize(None)
        underlying_candles = underlying_candles[
            (underlying_candles["timestamp"].dt.time >= time(9, 15, 0)) &
            (underlying_candles["timestamp"].dt.time <= time(15, 30, 0))
        ].reset_index(drop=True)
        if underlying_name.upper() == "SENSEX" and not underlying_candles.empty and "close" in underlying_candles.columns:
            med_close = float(pd.to_numeric(underlying_candles["close"], errors="coerce").median() or 0.0)
            if med_close < 40000.0:
                underlying_candles = pd.DataFrame()

    underlying_ltp = float(oi_status.get("ltp") or 0.0)
    if underlying_name.upper() == "SENSEX":
        q_und = data_gw.get_ltp("SENSEX")
        if q_und and float(q_und) > 40000.0:
            underlying_ltp = float(q_und)
        elif underlying_ltp <= 40000.0 and underlying_candles is not None and not underlying_candles.empty:
            underlying_ltp = float(underlying_candles.iloc[-1]["close"])
        # Always keep SENSEX OIPulse rolling strike strictly at ATM based on live SENSEX spot & OI strength
        # (never applying day-of-week or expiry-day offset concepts).
        if (
            fo_mode == "OIPulse Mode"
            and active_open_trade is None
            and underlying_ltp > 40000.0
            and str(oi_status.get("option_type") or "").upper() in ("CE", "PE")
        ):
            from app.strategy.oipulse_resolver import resolve_sensex_atm_contract
            atm_sym, atm_stk, atm_exp_disp = resolve_sensex_atm_contract(
                underlying_ltp,
                option_type=str(oi_status["option_type"]).upper(),
                candle_date=today,
            )
            if atm_sym:
                active_instrument = atm_sym
                oi_status["ltp"] = underlying_ltp
                oi_status["strike"] = atm_stk
                oi_status["expiry_display"] = atm_exp_disp
                oi_status["active_instrument"] = atm_sym
                oi_status["resolved_symbol"] = atm_sym
                oi_status["has_active_instrument"] = True
                oi_status["adjustment"] = 0
    else:
        from app.strategy.oipulse_resolver import is_valid_spot_for_underlying
        if not is_valid_spot_for_underlying(underlying_ltp, underlying_name):
            underlying_ltp = 0.0
        if underlying_ltp <= 0.0 and underlying_candles is not None and not underlying_candles.empty:
            cand_close = float(underlying_candles.iloc[-1]["close"])
            if is_valid_spot_for_underlying(cand_close, underlying_name):
                underlying_ltp = cand_close
        if underlying_ltp <= 0.0:
            q_und = data_gw.get_ltp(underlying_name)
            if q_und and is_valid_spot_for_underlying(float(q_und), underlying_name):
                underlying_ltp = float(q_und)

    # Evaluate Strategy Consensus Configuration (shared across CE/PE dual watchlist & single-instrument mode)
    custom_cfg = CustomStrategyConfig(
        name=selected_strat,
        ema_enabled=ind_cfg.get("ema_enabled", True), ema_fast=ind_cfg.get("ema_fast", 20), ema_slow=ind_cfg.get("ema_slow", 50), ema_weight=ind_cfg.get("ema_weight", 2),
        rsi_enabled=ind_cfg.get("rsi_enabled", True), rsi_period=ind_cfg.get("rsi_period", 14), rsi_bull_low=ind_cfg.get("rsi_bull_low", 55.0),
        rsi_bull_high=ind_cfg.get("rsi_bull_high", 70.0), rsi_bear_low=ind_cfg.get("rsi_bear_low", 30.0), rsi_bear_high=ind_cfg.get("rsi_bear_high", 45.0), rsi_weight=ind_cfg.get("rsi_weight", 1),
        macd_enabled=ind_cfg.get("macd_enabled", True), macd_fast=ind_cfg.get("macd_fast", 12), macd_slow=ind_cfg.get("macd_slow", 26), macd_signal=ind_cfg.get("macd_signal", 9), macd_weight=ind_cfg.get("macd_weight", 2),
        vwap_enabled=ind_cfg.get("vwap_enabled", True), vwap_weight=ind_cfg.get("vwap_weight", 1),
        atr_enabled=ind_cfg.get("atr_enabled", True), atr_period=ind_cfg.get("atr_period", 14), atr_stop_multiplier=risk_cfg.get("atr_stop_multiplier", 1.5), atr_reward_risk_ratio=risk_cfg.get("reward_risk_ratio", 2.0),
        adx_enabled=ind_cfg.get("adx_enabled", True), adx_period=ind_cfg.get("adx_period", 14), adx_min=ind_cfg.get("adx_min", 20.0), adx_weight=ind_cfg.get("adx_weight", 1),
        volume_enabled=ind_cfg.get("volume_enabled", True), volume_period=ind_cfg.get("volume_period", 20), volume_ratio_min=ind_cfg.get("volume_ratio_min", 1.0),
        volume_consecutive=int(ind_cfg.get("volume_consecutive", 3)), volume_weight=ind_cfg.get("volume_weight", 1),
        bollinger_enabled=ind_cfg.get("bollinger_enabled", False), bollinger_period=ind_cfg.get("bollinger_period", 20), bollinger_std_dev=ind_cfg.get("bollinger_std_dev", 2.0), bollinger_weight=ind_cfg.get("bollinger_weight", 1),
        stoch_enabled=ind_cfg.get("stoch_enabled", False), stoch_k=ind_cfg.get("stoch_k", 14), stoch_d=ind_cfg.get("stoch_d", 3), stoch_low=ind_cfg.get("stoch_low", 20.0), stoch_high=ind_cfg.get("stoch_high", 80.0), stoch_weight=ind_cfg.get("stoch_weight", 1),
        obv_enabled=ind_cfg.get("obv_enabled", False), obv_ma_period=ind_cfg.get("obv_ma_period", 20), obv_weight=ind_cfg.get("obv_weight", 1),
        higher_high_enabled=bool(ind_cfg.get("higher_high_enabled", False)), higher_high_period=int(ind_cfg.get("higher_high_period", 5)), higher_high_weight=int(ind_cfg.get("higher_high_weight", 1)),
        lower_low_enabled=bool(ind_cfg.get("lower_low_enabled", False)), lower_low_period=int(ind_cfg.get("lower_low_period", 5)), lower_low_weight=int(ind_cfg.get("lower_low_weight", 1)),
        hma_enabled=bool(ind_cfg.get("hma_enabled", False)), hma_period=int(ind_cfg.get("hma_period", 100)), hma_weight=int(ind_cfg.get("hma_weight", 1)),
        supertrend_enabled=bool(ind_cfg.get("supertrend_enabled", False)), supertrend_period=int(ind_cfg.get("supertrend_period", 10)),
        supertrend_mult_simple=float(ind_cfg.get("supertrend_mult_simple", 2.0)), supertrend_mult_complex=float(ind_cfg.get("supertrend_mult_complex", 4.0)),
        supertrend_weight=int(ind_cfg.get("supertrend_weight", 1)),
        long_threshold=long_th, short_threshold=short_th,
    )

    now_dt = datetime.now()
    tf_val = max(1, timeframe_m)
    seconds_past_hour = now_dt.minute * 60 + now_dt.second
    tf_seconds = tf_val * 60
    next_boundary_sec = ((seconds_past_hour // tf_seconds) + 1) * tf_seconds
    next_candle_dt = now_dt.replace(minute=0, second=0, microsecond=0) + timedelta(seconds=next_boundary_sec)
    rem_seconds = max(0, int((next_candle_dt - now_dt).total_seconds()))
    next_check_str = next_candle_dt.strftime("%H:%M:%S")

    # ---------------- Trade Cooldown / Snooze Period Check (All Trade Exits) ----------------
    snooze_state = compute_live_snooze_state(
        risk_cfg=risk_cfg,
        ind_cfg=ind_cfg,
        real_trades=real_trades,
        active_open_trade=active_open_trade,
        session_state=st.session_state,
        strategy_name=selected_strat,
    )
    snooze_min = snooze_state["snooze_min"]
    last_exit_dt = snooze_state["last_exit_dt"]
    snooze_active = snooze_state["snooze_active"]
    cooldown_str = snooze_state["cooldown_str"]

    is_dual_ce_pe_mode = (fo_mode == "OIPulse Mode")
    dual_watchlist: Optional[Dict[str, Any]] = None
    ce_snap: Optional[Dict[str, Any]] = None
    pe_snap: Optional[Dict[str, Any]] = None
    dual_view_choice = "Both CE & PE"

    if is_dual_ce_pe_mode:
        resolve_dual_fn = getattr(_oir_mod, "resolve_dual_ce_pe_watchlist", resolve_dual_ce_pe_watchlist)
        dual_watchlist = resolve_dual_fn(
            ltp=underlying_ltp,
            underlying=underlying_name,
            candle_date=today,
        )
        ce_sym = dual_watchlist.get("ce_symbol")
        pe_sym = dual_watchlist.get("pe_symbol")
        ce_strike_val = dual_watchlist.get("ce_strike")
        pe_strike_val = dual_watchlist.get("pe_strike")

        # Lock active open trade's leg so its strike/symbol does not rotate while trade is open
        if active_open_trade is not None:
            open_sym_u = str(active_open_trade.get("symbol") or "").strip().upper()
            if open_sym_u.endswith("CE"):
                ce_sym = open_sym_u
                parsed_open = parse_oipulse_contract_symbol(open_sym_u, underlying=underlying_name)
                if parsed_open:
                    ce_strike_val = parsed_open.get("strike")
            elif open_sym_u.endswith("PE"):
                pe_sym = open_sym_u
                parsed_open = parse_oipulse_contract_symbol(open_sym_u, underlying=underlying_name)
                if parsed_open:
                    pe_strike_val = parsed_open.get("strike")

        eval_snap_fn = getattr(_pt_mod, "evaluate_option_instrument_snapshot", evaluate_option_instrument_snapshot)
        ce_snap = eval_snap_fn(
            symbol=ce_sym,
            option_type="CE",
            underlying_name=underlying_name,
            underlying_candles=underlying_candles,
            underlying_ltp=underlying_ltp,
            data_gateway=data_gw,
            timeframe_m=timeframe_m,
            today=today,
            custom_cfg=custom_cfg,
            ind_cfg=ind_cfg,
            long_th=long_th,
            short_th=short_th,
            side_val=side_val,
            oir_mod=_oir_mod,
            cs_mod=_cs_mod,
            fallback_gateway=gw,
            active_open_trade=active_open_trade,
            strike=ce_strike_val,
        )
        pe_snap = eval_snap_fn(
            symbol=pe_sym,
            option_type="PE",
            underlying_name=underlying_name,
            underlying_candles=underlying_candles,
            underlying_ltp=underlying_ltp,
            data_gateway=data_gw,
            timeframe_m=timeframe_m,
            today=today,
            custom_cfg=custom_cfg,
            ind_cfg=ind_cfg,
            long_th=long_th,
            short_th=short_th,
            side_val=side_val,
            oir_mod=_oir_mod,
            cs_mod=_cs_mod,
            fallback_gateway=gw,
            active_open_trade=active_open_trade,
            strike=pe_strike_val,
        )

        open_snap = (
            ce_snap if (ce_snap and ce_snap.get("is_open_trade_leg"))
            else (pe_snap if (pe_snap and pe_snap.get("is_open_trade_leg")) else None)
        )
        primary_snap = open_snap or (pe_snap if str(oi_status.get("option_type", "")).upper() == "PE" else ce_snap)
        candles_df = primary_snap["candles_df"] if primary_snap else underlying_candles
        completed_candles_df = primary_snap["completed_candles_df"] if primary_snap else pd.DataFrame()
        scored_candles = primary_snap["scored_candles"] if primary_snap else pd.DataFrame()
        live_ltp = float(primary_snap["live_ltp"]) if primary_snap else underlying_ltp
        latest_score = int(primary_snap["latest_score"]) if primary_snap else 0
        latest_signal = str(primary_snap["latest_signal"]) if primary_snap else "HOLD"
        latest_components = primary_snap["latest_components"] if primary_snap else {}
        last_bar_str = (primary_snap["last_bar_str"] if primary_snap and primary_snap.get("last_bar_str") else now_dt.strftime("%Y-%m-%d %H:%M:%S"))
        bar_closed_at_str = primary_snap["bar_closed_at_str"] if primary_snap else now_dt.strftime("%H:%M:%S")
        sig_disp = primary_snap["sig_disp"] if primary_snap else "HOLD"
        sig_color = primary_snap["sig_color"] if primary_snap else "#ffd600"

        # Dual CE / PE Watchlist Header & Summary Comparison Strip
        dw_day = dual_watchlist.get("weekday", today.strftime("%A"))
        dw_adj = int(dual_watchlist.get("adjustment", 0))
        dw_adj_label = "ATM (0)" if underlying_name.upper() == "SENSEX" else (f"{dw_adj:+d} pts" if dw_adj != 0 else "ATM (0 pts)")
        dw_exp_disp = dual_watchlist.get("expiry_display", "")
        ce_ready_badge = (
            '<span style="background:rgba(16,185,129,0.22);color:#34d399;border:1px solid #10b981;padding:2px 8px;border-radius:4px;font-weight:700;font-size:0.76rem;">⚡ ACTIVE LIVE TRADE</span>'
            if ce_snap["is_open_trade_leg"]
            else (
                '<span style="background:rgba(16,185,129,0.22);color:#34d399;border:1px solid #10b981;padding:2px 8px;border-radius:4px;font-weight:700;font-size:0.76rem;">🟢 BUY LONG MATCH (&gt; +5)</span>'
                if ce_snap["long_trigger_ready"]
                else '<span style="background:rgba(59,130,246,0.16);color:#60a5fa;border:1px solid rgba(59,130,246,0.4);padding:2px 8px;border-radius:4px;font-weight:600;font-size:0.76rem;">📡 SCANNING</span>'
            )
        )
        pe_ready_badge = (
            '<span style="background:rgba(239,68,68,0.22);color:#f87171;border:1px solid #ef4444;padding:2px 8px;border-radius:4px;font-weight:700;font-size:0.76rem;">⚡ ACTIVE LIVE TRADE</span>'
            if pe_snap["is_open_trade_leg"]
            else (
                '<span style="background:rgba(16,185,129,0.22);color:#34d399;border:1px solid #10b981;padding:2px 8px;border-radius:4px;font-weight:700;font-size:0.76rem;">🟢 BUY LONG MATCH (&gt; +5)</span>'
                if pe_snap["long_trigger_ready"]
                else '<span style="background:rgba(59,130,246,0.16);color:#60a5fa;border:1px solid rgba(59,130,246,0.4);padding:2px 8px;border-radius:4px;font-weight:600;font-size:0.76rem;">📡 SCANNING</span>'
            )
        )
        render_html_block(f"""
        <div style="background: linear-gradient(135deg, rgba(15, 23, 42, 0.96), rgba(30, 41, 59, 0.96)); border: 1px solid rgba(56, 189, 248, 0.45); border-radius: 10px; padding: 14px 18px; margin: 10px 0 14px 0; font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;">
            <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px; margin-bottom: 10px; border-bottom: 1px solid rgba(148, 163, 184, 0.2); padding-bottom: 8px;">
                <div style="font-size: 0.98rem; font-weight: 700; color: #38bdf8;">
                    🧭 Dual CE &amp; PE Live Watchlist — {gw_display_name} ({underlying_name} Spot: ₹{underlying_ltp:,.2f} &bull; {dw_day} Adj: {dw_adj_label} &bull; Expiry: {dw_exp_disp})
                </div>
                <div style="font-size: 0.82rem; color: #cbd5e1;">
                    OI Strength: <b>{oi_status.get('strength_str', '0%')}</b> &nbsp;|&nbsp; Auto BUY Long Trigger: <b style="color: #00e676;">Either CE or PE Score &gt; +{MIN_OPTION_LONG_SCORE}</b> (with Trailing SL &amp; Target)
                </div>
            </div>
            <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 12px;">
                <div style="background: rgba(16, 185, 129, 0.08); border: 1px solid rgba(16, 185, 129, 0.35); border-radius: 8px; padding: 10px 14px;">
                    <div style="display: flex; justify-content: space-between; align-items: center; gap: 8px;">
                        <span style="color: #34d399; font-weight: 700; font-size: 0.92rem;">🟢 CALL (CE): {ce_snap['symbol'] or 'N/A'}</span>
                        {ce_ready_badge}
                    </div>
                    <div style="margin-top: 6px; font-size: 0.84rem; color: #cbd5e1;">
                        Strike: <b>{ce_snap.get('strike') or 'N/A'} CE</b> &nbsp;|&nbsp; LTP: <b>₹{ce_snap['live_ltp']:,.2f}</b> &nbsp;|&nbsp;
                        Signal: <b style="color: {ce_snap['sig_color']};">{ce_snap['sig_disp']}</b> &nbsp;|&nbsp;
                        Score: <b style="color: #38bdf8;">{ce_snap['latest_score']}</b>
                    </div>
                </div>
                <div style="background: rgba(239, 68, 68, 0.08); border: 1px solid rgba(239, 68, 68, 0.35); border-radius: 8px; padding: 10px 14px;">
                    <div style="display: flex; justify-content: space-between; align-items: center; gap: 8px;">
                        <span style="color: #f87171; font-weight: 700; font-size: 0.92rem;">🔴 PUT (PE): {pe_snap['symbol'] or 'N/A'}</span>
                        {pe_ready_badge}
                    </div>
                    <div style="margin-top: 6px; font-size: 0.84rem; color: #cbd5e1;">
                        Strike: <b>{pe_snap.get('strike') or 'N/A'} PE</b> &nbsp;|&nbsp; LTP: <b>₹{pe_snap['live_ltp']:,.2f}</b> &nbsp;|&nbsp;
                        Signal: <b style="color: {pe_snap['sig_color']};">{pe_snap['sig_disp']}</b> &nbsp;|&nbsp;
                        Score: <b style="color: #38bdf8;">{pe_snap['latest_score']}</b>
                    </div>
                </div>
            </div>
        </div>
        """)

        dual_view_choice = st.radio(
            "👁️ Live Watchlist Display Mode",
            ["Both CE & PE", "CE Only", "PE Only"],
            index=0,
            horizontal=True,
            key=f"live_dual_ce_pe_view_mode_{broker_key}",
            help="Displays Scanning for Signals, Score details of Signal Bar Close, Trade Watchtower, and Live Chart with Volume for both CE and PE contracts.",
        )

    else:
        # Step 4 (Single-Instrument Mode): fetch live candles & display Active Instrument chart
        if active_instrument:
            opt_candles_df = _oir_mod.get_or_fetch_active_option_candles(
                contract_symbol=active_instrument,
                underlying_candles=underlying_candles,
                gateway=data_gw,
                timeframe_minutes=timeframe_m,
                start_date=today,
                end_date=today,
                underlying=underlying_name,
                instrument_key=active_inst_key,
            )
            has_real_opt_candles = opt_candles_df is not None and not opt_candles_df.empty
            candles_df = opt_candles_df if has_real_opt_candles else underlying_candles

            opt_quote = data_gw.get_ltp(active_instrument, active_inst_key)
            if opt_quote and float(opt_quote) > 0:
                live_ltp = float(opt_quote)
            elif has_real_opt_candles:
                live_ltp = float(opt_candles_df.iloc[-1]["close"])
            else:
                parsed = parse_oipulse_contract_symbol(active_instrument, underlying=underlying_name)
                if parsed:
                    exp_dt, _ = resolve_nearest_expiry_date(datetime.now().date(), underlying=parsed["underlying"])
                    calc_p = calculate_option_price(
                        underlying_price=underlying_ltp,
                        strike_price=float(parsed["strike"]),
                        option_type=parsed["option_type"],
                        candle_dt=datetime.now(),
                        expiry_dt=exp_dt,
                    )
                    live_ltp = round(max(calc_p, 1.0), 2)
                elif candles_df is not None and not candles_df.empty:
                    live_ltp = float(candles_df.iloc[-1]["close"])
                else:
                    live_ltp = 100.0
        else:
            candles_df = underlying_candles
            live_ltp = underlying_ltp

        if candles_df is not None and not candles_df.empty:
            candles_df["timestamp"] = pd.to_datetime(candles_df["timestamp"])
            if candles_df["timestamp"].dt.tz is not None:
                candles_df["timestamp"] = candles_df["timestamp"].dt.tz_localize(None)
            today_mask = candles_df["timestamp"].dt.date == today
            if today_mask.any():
                candles_df = candles_df[today_mask]
            candles_df = candles_df[
                (candles_df["timestamp"].dt.time >= time(9, 15, 0)) &
                (candles_df["timestamp"].dt.time <= time(15, 30, 0))
            ].reset_index(drop=True)

        quote_target_sym = active_instrument or underlying_name
        quote_target_key = active_inst_key if active_instrument else inst_cfg.get("instrument_key", "")
        quote_ohlc = data_gw.get_quote_ohlc(quote_target_sym, quote_target_key) if (quote_target_sym and hasattr(data_gw, "get_quote_ohlc")) else {}
        q_high = float(quote_ohlc.get("high") or 0.0)
        q_low = float(quote_ohlc.get("low") or 0.0)

        if active_instrument:
            if q_high > 0 and q_low > 0:
                opt_c_high = float(candles_df["high"].max()) if (has_real_opt_candles and candles_df is not None and not candles_df.empty) else q_high
                opt_c_low = float(candles_df["low"].min()) if (has_real_opt_candles and candles_df is not None and not candles_df.empty) else q_low
                day_high_val = max(opt_c_high, q_high, live_ltp)
                day_low_val = min(opt_c_low, q_low, live_ltp)
            elif has_real_opt_candles and candles_df is not None and not candles_df.empty:
                day_high_val = max(float(candles_df["high"].max()), live_ltp)
                day_low_val = min(float(candles_df["low"].min()), live_ltp)
            else:
                day_high_val = live_ltp
                day_low_val = live_ltp
            c_count = len(candles_df) if (has_real_opt_candles and candles_df is not None) else 0
        else:
            if candles_df is not None and not candles_df.empty:
                c_high = float(candles_df["high"].max())
                c_low = float(candles_df["low"].min())
                day_high_val = max(c_high, q_high, live_ltp) if q_high > 0 else max(c_high, live_ltp)
                day_low_val = min(c_low, q_low, live_ltp) if q_low > 0 else min(c_low, live_ltp)
                c_count = len(candles_df)
            elif q_high > 0 and q_low > 0:
                day_high_val = max(q_high, live_ltp)
                day_low_val = min(q_low, live_ltp)
                c_count = 0
            else:
                day_high_val = live_ltp
                day_low_val = live_ltp
                c_count = 0

        bar35_price_val = 0.0
        bar35_time_str = ""
        c_source_35 = candles_df if (candles_df is not None and not candles_df.empty and "high" in candles_df.columns) else (underlying_candles if (underlying_candles is not None and not underlying_candles.empty and "high" in underlying_candles.columns) else None)
        if c_source_35 is not None and not c_source_35.empty and "high" in c_source_35.columns:
            c35_tail = c_source_35.tail(35).copy().reset_index(drop=True)
            if not c35_tail.empty:
                c35_tail["high"] = pd.to_numeric(c35_tail["high"], errors="coerce")
                valid_c35 = c35_tail.dropna(subset=["high"])
                if not valid_c35.empty:
                    max_pos = valid_c35["high"].idxmax()
                    bar35_price_val = float(valid_c35.loc[max_pos, "high"])
                    if "timestamp" in valid_c35.columns:
                        try:
                            ts_val = pd.to_datetime(valid_c35.loc[max_pos, "timestamp"])
                            bar35_time_str = ts_val.strftime("%H:%M")
                        except Exception:
                            pass

        if bar35_price_val <= 0.0:
            bar35_price_val = day_high_val if day_high_val > 0 else live_ltp
        if not bar35_time_str:
            bar35_time_str = datetime.now().strftime("%H:%M")

        bar35_price_str = f"₹{bar35_price_val:,.2f}"
        bar35_delta = f"Time: {bar35_time_str}"

        m_col1, m_col2, m_col3, m_col4, m_col5 = st.columns(5)
        if active_instrument:
            m_col1.metric("Option Tick (LTP)", f"₹{live_ltp:,.2f}", f"Contract: {active_instrument}")
        else:
            m_col1.metric("Underlying LTP", f"₹{live_ltp:,.2f}", f"OI Strength: {oi_status.get('strength_str', '0%')}")
        m_col2.metric("Day High", f"₹{day_high_val:,.2f}")
        m_col3.metric("35-bar High", bar35_price_str, bar35_delta, delta_color="off")
        m_col4.metric("Day Low", f"₹{day_low_val:,.2f}")
        m_col5.metric("Candles Today", f"{c_count} bars ({timeframe_m}m, capped @ 15:30)")

        latest_score = 0
        latest_signal = "HOLD"
        latest_components = {}
        single_live_hh_breakout = False
        single_live_ll_breakdown = False
        scored_candles = pd.DataFrame()
        signal_source_df = candles_df if (candles_df is not None and not candles_df.empty) else underlying_candles
        completed_candles_df = get_completed_signal_candles(signal_source_df, timeframe_m=timeframe_m)
        if completed_candles_df is not None and not completed_candles_df.empty:
            scored_candles = _cs_mod.calculate_custom_indicators(completed_candles_df, custom_cfg)
            if not scored_candles.empty:
                all_comp = [_cs_mod.score_custom_row(r, custom_cfg) for _, r in scored_candles.iterrows()]
                scored_candles["consensus_score"] = [int(sum(c.values())) for c in all_comp]
                _live_eval_fn = getattr(_cs_mod, "evaluate_live_hh_ll_signal", evaluate_live_hh_ll_signal)
                _live_eval = _live_eval_fn(
                    completed_candles_df=completed_candles_df,
                    scored_candles=scored_candles,
                    live_ltp=live_ltp,
                    symbol=active_instrument or underlying_name,
                    cfg=custom_cfg,
                )
                latest_score = int(_live_eval["score"])
                latest_signal = str(_live_eval["signal"])
                latest_components = _live_eval["components"] or (all_comp[-1] if all_comp else {})
                single_live_hh_breakout = bool(_live_eval.get("live_hh_breakout", False))
                single_live_ll_breakdown = bool(_live_eval.get("live_ll_breakdown", False))

        if completed_candles_df is not None and not completed_candles_df.empty:
            last_candle_row = completed_candles_df.iloc[-1]
            last_bar_dt = pd.to_datetime(last_candle_row["timestamp"])
            last_bar_str = last_bar_dt.strftime("%Y-%m-%d %H:%M:%S")
            bar_closed_at_str = (last_bar_dt + timedelta(minutes=tf_val)).strftime("%H:%M:%S")
        else:
            last_bar_dt = now_dt - timedelta(minutes=tf_val)
            last_bar_str = last_bar_dt.strftime("%Y-%m-%d %H:%M:%S")
            bar_closed_at_str = now_dt.strftime("%H:%M:%S")

        if latest_signal == "LONG":
            sig_disp = "LONG"
            sig_color = "#00e676"
        elif latest_signal == "SHORT":
            sig_disp = "SHORT"
            sig_color = "#ff5252"
        else:
            sig_disp = "HOLD"
            sig_color = "#ffd600"

    # Open trade current price & candles for Watchtower HUD, Trailing SL & Exit monitoring
    hud_trade_ltp = live_ltp
    open_trade_sym = str((active_open_trade or {}).get("symbol") or active_instrument or "")
    open_trade_candles_df = candles_df
    if active_open_trade is not None:
        open_sym = str(active_open_trade.get("symbol") or "")
        open_trade_sym = open_sym
        open_ep = float(active_open_trade.get("entry_price", live_ltp))
        matched_leg_snap = None
        if is_dual_ce_pe_mode:
            if ce_snap and ce_snap.get("is_open_trade_leg"):
                matched_leg_snap = ce_snap
            elif pe_snap and pe_snap.get("is_open_trade_leg"):
                matched_leg_snap = pe_snap
        if matched_leg_snap is not None:
            open_trade_candles_df = matched_leg_snap["candles_df"]
            hud_trade_ltp = float(matched_leg_snap["live_ltp"] or open_ep)
        else:
            opt_q = data_gw.get_ltp(open_sym) if hasattr(data_gw, "get_ltp") else None
            if not (opt_q and float(opt_q) > 0) and data_gw is not gw and hasattr(gw, "get_ltp"):
                opt_q = gw.get_ltp(open_sym)
            if opt_q and float(opt_q) > 0:
                hud_trade_ltp = float(opt_q)
            elif open_sym == active_instrument and live_ltp > 0:
                hud_trade_ltp = float(live_ltp)
            else:
                hud_trade_ltp = open_ep

    # ----------------------------------------------------------------------------------
    # 2-Minute Periodic WhatsApp & Mobile SMS Notifications for Live OI Rolling Option Instruments (CE/PE)
    # ----------------------------------------------------------------------------------
    _force_oi_wa_now = bool(st.session_state.pop(f"wa_force_oi_rolling_now_{broker_key}", False))
    _force_oi_sms_now = bool(st.session_state.pop(f"sms_force_oi_rolling_now_{broker_key}", False))
    _has_rolling_opt = (
        is_dual_ce_pe_mode
        or _force_oi_wa_now
        or _force_oi_sms_now
        or str(active_instrument or "").strip().upper().endswith(("CE", "PE"))
    )
    if _has_rolling_opt:
        _oi_wa_res = maybe_send_oi_rolling_whatsapp_update(
            session_state=st.session_state,
            broker_key=broker_key,
            gateway=gw_display_name,
            strategy=selected_strat,
            underlying=underlying_name,
            underlying_ltp=underlying_ltp,
            oi_status=oi_status,
            dual_watchlist=dual_watchlist,
            ce_snap=ce_snap,
            pe_snap=pe_snap,
            active_instrument=active_instrument,
            live_ltp=live_ltp,
            latest_signal=sig_disp,
            latest_score=latest_score,
            active_open_trade=active_open_trade,
            is_live_running=is_live_running,
            is_mkt_open=is_mkt_open,
            direction_mode=live_dir_mode,
            account_name=gw_account_name,
            force=_force_oi_wa_now,
        )
        if _force_oi_wa_now:
            if _oi_wa_res.get("sent") and (_oi_wa_res.get("result") or {}).get("success", True):
                st.toast("📡 OI Rolling CE/PE WhatsApp update sent!", icon="📱")
            else:
                st.toast(f"⚠️ OI Rolling WhatsApp update skipped/failed: {_oi_wa_res.get('reason') or _oi_wa_res.get('result')}", icon="⚠️")

        _oi_sms_res = maybe_send_oi_rolling_sms_update(
            session_state=st.session_state,
            broker_key=broker_key,
            gateway=gw_display_name,
            strategy=selected_strat,
            underlying=underlying_name,
            underlying_ltp=underlying_ltp,
            oi_status=oi_status,
            dual_watchlist=dual_watchlist,
            ce_snap=ce_snap,
            pe_snap=pe_snap,
            active_instrument=active_instrument,
            live_ltp=live_ltp,
            latest_signal=sig_disp,
            latest_score=latest_score,
            active_open_trade=active_open_trade,
            is_live_running=is_live_running,
            is_mkt_open=is_mkt_open,
            direction_mode=live_dir_mode,
            account_name=gw_account_name,
            force=_force_oi_sms_now,
        )
        if _force_oi_sms_now:
            if _oi_sms_res.get("sent") and (_oi_sms_res.get("result") or {}).get("success", True):
                st.toast("📡 OI Rolling CE/PE Mobile SMS update sent via Phone Link!", icon="💬")
            else:
                st.toast(f"⚠️ OI Rolling SMS update skipped/failed: {_oi_sms_res.get('reason') or _oi_sms_res.get('result')}", icon="⚠️")

    # Render Single-Instrument HUD/Watchtower immediately when NOT in Dual CE/PE mode
    if not is_dual_ce_pe_mode:
        _pt_mod.render_paper_trade_hud_and_watchtower(
            is_live_running=is_live_running,
            active_open_trade=active_open_trade,
            live_ltp=hud_trade_ltp,
            candles_df=candles_df,
            timeframe_m=timeframe_m,
            strategy_sq_time=strategy_sq_time,
            rem_seconds=rem_seconds,
            next_check_str=next_check_str,
            latest_score=latest_score,
            sig_disp=sig_disp,
            sig_color=sig_color,
            long_th=long_th,
            short_th=short_th,
            lot_size=int(inst_cfg.get("lot_size", 65)),
            selected_strat=selected_strat,
            active_instrument=active_instrument or underlying_name,
            snooze_min=snooze_min,
            last_exit_dt=last_exit_dt,
            indicator_scores=latest_components,
            ind_cfg=ind_cfg,
            bar_closed_at_str=bar_closed_at_str,
            indicator_details=build_indicator_detail_texts(scored_candles, ind_cfg),
            broker_name=gw_display_name,
        )

    # If live running, check market hours and strategy square-off time; if past square-off or market closed, auto square off and stop
    if is_live_running:
        now_time = datetime.now().time()
        if now_time >= strategy_sq_time or not is_mkt_open:
            now_dt = datetime.now()
            term_state = get_terminal_state()
            conn_start_iso = term_state.get("connected_start_time")
            sess_from = None
            sess_to = None
            sess_dur = None
            if conn_start_iso:
                try:
                    c_dt = datetime.fromisoformat(conn_start_iso)
                    sess_from = c_dt.strftime("%H:%M:%S")
                    sess_to = now_dt.strftime("%H:%M:%S")
                    sess_dur = format_duration((now_dt - c_dt).total_seconds())
                except Exception:
                    pass

            auto_reason = f"Strategy Square-off Time ({strategy_sq_time.strftime('%H:%M')} IST) reached" if now_time >= strategy_sq_time else "Market closed at 15:30:00 IST"

            update_terminal_state({
                "connection_state": "STANDBY",
                "connected_start_time": None,
                "standby_start_time": now_dt.isoformat(),
                "last_gateway": broker_key,
                "last_strategy": selected_strat,
            })

            if any_live_alert_channel_enabled(st.session_state):
                send_live_trade_disconnected_alert(
                    gateway=gw_display_name,
                    strategy=selected_strat,
                    disconnected_time=now_dt.strftime("%H:%M:%S"),
                    session_from=sess_from,
                    session_to=sess_to,
                    session_duration_str=sess_dur,
                    standby_started=now_dt.strftime("%H:%M:%S"),
                    reason=auto_reason,
                    account_name=gw_account_name,
                    **build_live_alert_channel_kwargs(st.session_state),
                )

            st.session_state.live_kotak_executing = False
            # Keep live_order_routing enabled until main trade AND open OTM hedges are squared off
            gw.live_order_routing = True
            if active_open_trade is not None:
                now_ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                e_p = float(active_open_trade.get("entry_price", live_ltp))
                e_side = active_open_trade.get("side", "LONG")
                gross = (live_ltp - e_p) * int(active_open_trade.get("quantity", 65)) if e_side == "LONG" else (e_p - live_ltp) * int(active_open_trade.get("quantity", 65))
                exit_reason = "SQUARE_OFF" if now_time >= strategy_sq_time else "MARKET_CLOSE_SQUARE_OFF"
                gw.emergency_square_off_all()
                live_db.close_active_trade(
                    trade_id_or_row_id=active_open_trade.get("id"),
                    exit_time=now_ts,
                    exit_price=live_ltp,
                    exit_reason=exit_reason,
                    gross_pnl=round(gross, 2),
                    charges=20.0,
                    peak_gain_pct=0.0,
                )
                if any_live_alert_channel_enabled(st.session_state):
                    send_trade_exit_alert(
                        gateway=gw_display_name,
                        strategy=selected_strat,
                        symbol=str(active_open_trade.get("symbol", active_instrument)),
                        side=str(active_open_trade.get("side", "LONG")),
                        quantity=int(active_open_trade.get("quantity", 65)),
                        entry_price=e_p,
                        exit_price=live_ltp,
                        net_pnl=round(gross - 20.0, 2),
                        exit_reason=exit_reason,
                        peak_gain_pct=0.0,
                        account_name=gw_account_name,
                        **build_live_alert_channel_kwargs(st.session_state),
                    )
                record_live_trade_exit(st.session_state, selected_strat)
            # Square off any open 5-lot OTM hedges AFTER main short position is closed (15:15 IST / market close)
            sq_hedge_reason = "SQUARE_OFF" if now_time >= strategy_sq_time else "MARKET_CLOSE_SQUARE_OFF"
            square_off_open_otm_hedges(gw, st.session_state, broker_key, product_choice, reason=sq_hedge_reason)
            gw.live_order_routing = False
            if now_time >= strategy_sq_time:
                st.warning(f"🔔 Strategy Square-off Time ({strategy_sq_time.strftime('%H:%M')} IST) reached from Risk Parameters. Live session ended and open positions squared off.")
            else:
                st.warning("🔔 Market closed at 15:30:00 IST. Live session ended and open positions squared off.")
            st.rerun()

        # Live Signal Check & Kotak Live Trade Execution
        lot_size = int(inst_cfg.get("lot_size", 65))
        now_time_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        # ---------------- RISK PARAMETERS CHECK PER BROKER ACCOUNT ----------------
        max_open_pos = int(risk_cfg.get("max_open_positions", 3))
        cur_open_pos = gw.get_open_positions_count()
        max_losses_today = int(risk_cfg.get("max_consecutive_losses", 3) or 3)
        gw_loss_trades_today = gw.get_loss_trades_today()
        capital_mult, trade_margin_budget = compute_trade_margin_budget(current_capital)
        live_avail_margin = (
            float(broker_bal.available_margin)
            if broker_bal is not None and float(getattr(broker_bal, "available_margin", 0.0) or 0.0) > 0.0
            else None
        )
        max_quantity_cfg = int(risk_cfg.get("max_quantity", 5000) or 5000)
        base_max_daily_loss = float(risk_cfg.get("max_daily_loss", 2000.0) or 2000.0)
        max_trades_day = int(risk_cfg.get("max_trades_per_day", DEFAULT_MAX_TRADES_PER_DAY) or DEFAULT_MAX_TRADES_PER_DAY)
        max_daily_targets = int(risk_cfg.get("max_daily_targets", DEFAULT_MAX_DAILY_TARGETS) or DEFAULT_MAX_DAILY_TARGETS)

        broker_risk = evaluate_live_broker_daily_risk(
            live_db=live_db,
            broker_key=broker_key,
            today_str=today_str,
            account_capital=broker_day_start_capital,
            base_max_daily_loss=base_max_daily_loss,
            max_sl_trades=max_losses_today,
            gw_loss_trades_today=gw_loss_trades_today,
            broker_capitals=risk_cfg.get("broker_capitals") if isinstance(risk_cfg.get("broker_capitals"), dict) else None,
            default_capital=float(risk_cfg.get("capital", 100_000.0) or 100_000.0),
            max_trades_per_day=max_trades_day,
            max_daily_targets=max_daily_targets,
        )
        eff_max_daily_loss = broker_risk["max_daily_loss"]
        daily_loss_mult = broker_risk["daily_loss_mult"]
        today_daily_loss = broker_risk["today_daily_loss"]
        today_net_pnl = broker_risk["today_net_pnl"]
        loss_trades_today = broker_risk["sl_trades_today"]

        risk_blocked = False
        if snooze_active and active_open_trade is None:
            st.info(f"⏳ **{snooze_min}-Minute Snooze Cooldown Active:** Waiting **{cooldown_str}** after previous trade exit ({snooze_min}m snooze period from strategy parameters). New entries are strictly blocked.")
            risk_blocked = True
        elif cur_open_pos >= max_open_pos and active_open_trade is None:
            st.warning(f"⚠️ **Risk Parameter Limit:** Max Open Positions ({max_open_pos}) reached on {gw_display_name}. New entries blocked.")
            risk_blocked = True
        elif broker_risk.get("consec_losses_hit") and active_open_trade is None:
            st.error(
                f"🛑 **Risk Parameter Limit ({gw_display_name}):** Consecutive Losses ({broker_risk.get('consecutive_losses_today', max_losses_today)}/{max_losses_today}) reached on "
                f"{gw_display_name} today. Remaining trades halted for the day."
            )
            risk_blocked = True
        elif broker_risk["sl_limit_hit"] and active_open_trade is None:
            st.error(
                f"🛑 **Risk Parameter Limit ({gw_display_name}):** Max SL Trades ({loss_trades_today}/{max_losses_today}) reached on "
                f"{gw_display_name} today. New entries blocked for this account only."
            )
            risk_blocked = True
        elif broker_risk["daily_loss_hit"] and active_open_trade is None:
            st.error(
                f"🛑 **Risk Parameter Limit ({gw_display_name}):** Max Daily Loss Limit (₹{eff_max_daily_loss:,.2f}, {daily_loss_mult}x) hit "
                f"on {gw_display_name} (Total Daily Losses: ₹{today_daily_loss:,.2f}). New entries blocked for this account only."
            )
            risk_blocked = True
        elif broker_risk.get("max_trades_hit") and active_open_trade is None:
            st.error(
                f"🛑 **Risk Parameter Limit ({gw_display_name}):** Max Trades Per Day ({broker_risk.get('closed_trades_today', max_trades_day)}/{max_trades_day}) reached on "
                f"{gw_display_name} today. New entries blocked for this account."
            )
            risk_blocked = True
        elif broker_risk.get("max_targets_hit") and active_open_trade is None:
            st.error(
                f"🛑 **Risk Parameter Limit ({gw_display_name}):** Max Daily Targets ({broker_risk.get('targets_today', max_daily_targets)}/{max_daily_targets}) reached on "
                f"{gw_display_name} today. New entries blocked for this account."
            )
            risk_blocked = True
        elif now_time < strategy_entry_start and active_open_trade is None:
            st.info(f"⏳ Current time ({now_time.strftime('%H:%M:%S')}) is before Strategy Entry Start ({strategy_entry_start.strftime('%H:%M')} IST) from Risk Parameters. Waiting for entry window.")
            risk_blocked = True
        elif (now_time >= strategy_sq_time or now_time > strategy_entry_end) and active_open_trade is None:
            st.info(f"⏳ Current time ({now_time.strftime('%H:%M:%S')}) is past Strategy Entry End ({strategy_entry_end.strftime('%H:%M')}) / Square-off ({strategy_sq_time.strftime('%H:%M')}) from Risk Parameters. New entries are blocked.")
            risk_blocked = True

        if active_open_trade is None and not risk_blocked:
            trade_symbol = active_instrument
            cand_bar_str = (
                pd.to_datetime(completed_candles_df.iloc[-1]["timestamp"]).strftime("%Y-%m-%d %H:%M:%S")
                if (completed_candles_df is not None and not completed_candles_df.empty)
                else None
            )
            is_signal_bar_close = should_evaluate_signal_bar_close(
                strategy_name=selected_strat,
                last_bar_str=cand_bar_str,
                session_state=st.session_state,
                state_prefix="live",
            )
            # Check for new entry signal strictly within market hours & strategy entry window on completed signal bar close
            if is_dual_ce_pe_mode:
                strength_val = float(oi_status.get("strength_val", 0.0) or 0.0)
                ce_is_bar_close = should_evaluate_signal_bar_close(
                    strategy_name=selected_strat,
                    last_bar_str=ce_snap.get("last_bar_str") if ce_snap else None,
                    session_state=st.session_state,
                    state_prefix=f"live_ce_{broker_key}",
                )
                pe_is_bar_close = should_evaluate_signal_bar_close(
                    strategy_name=selected_strat,
                    last_bar_str=pe_snap.get("last_bar_str") if pe_snap else None,
                    session_state=st.session_state,
                    state_prefix=f"live_pe_{broker_key}",
                )
                ce_eval_payload = (
                    {
                        "symbol": ce_snap["symbol"],
                        "option_type": "CE",
                        "signal": ce_snap["latest_signal"],
                        "score": ce_snap["latest_score"],
                        "ltp": ce_snap["live_ltp"],
                        "last_bar_str": ce_snap.get("last_bar_str"),
                        "is_signal_bar_close": ce_is_bar_close,
                        "live_hh_breakout": bool(ce_snap.get("live_hh_breakout", False)),
                        "live_ll_breakdown": bool(ce_snap.get("live_ll_breakdown", False)),
                    }
                    if ce_snap
                    else None
                )
                pe_eval_payload = (
                    {
                        "symbol": pe_snap["symbol"],
                        "option_type": "PE",
                        "signal": pe_snap["latest_signal"],
                        "score": pe_snap["latest_score"],
                        "ltp": pe_snap["live_ltp"],
                        "last_bar_str": pe_snap.get("last_bar_str"),
                        "is_signal_bar_close": pe_is_bar_close,
                        "live_hh_breakout": bool(pe_snap.get("live_hh_breakout", False)),
                        "live_ll_breakdown": bool(pe_snap.get("live_ll_breakdown", False)),
                    }
                    if pe_snap
                    else None
                )

                select_dual_fn = getattr(_pt_mod, "select_dual_option_long_entry", select_dual_option_long_entry)
                chosen_long = (
                    select_dual_fn(
                        ce_eval=ce_eval_payload,
                        pe_eval=pe_eval_payload,
                        long_th=long_th,
                        side_val=side_val,
                        min_long_score=MIN_OPTION_LONG_SCORE,
                        oi_strength_val=strength_val,
                        ce_strength=ce_strength,
                        pe_strength=pe_strength,
                    )
                    if live_dir_mode in ("LONG", "BOTH")
                    else None
                )
                chosen_short = (
                    select_dual_option_short_entry(
                        ce_eval=ce_eval_payload,
                        pe_eval=pe_eval_payload,
                        max_short_score=MAX_OPTION_SHORT_SCORE,
                        oi_strength_val=strength_val,
                        ce_strength=ce_strength,
                        pe_strength=pe_strength,
                    )
                    if live_dir_mode in ("SHORT", "BOTH")
                    else None
                )

                chosen_entry = None
                chosen_trade_side = "LONG"
                if chosen_long is not None and chosen_short is not None:
                    if abs(int(chosen_short["score"])) > abs(int(chosen_long["score"])):
                        chosen_entry = chosen_short
                        chosen_trade_side = "SHORT"
                    else:
                        chosen_entry = chosen_long
                        chosen_trade_side = "LONG"
                elif chosen_short is not None:
                    chosen_entry = chosen_short
                    chosen_trade_side = "SHORT"
                elif chosen_long is not None:
                    chosen_entry = chosen_long
                    chosen_trade_side = "LONG"

                if chosen_entry is not None:
                    opt_type = chosen_entry["option_type"]
                    trade_symbol = chosen_entry["symbol"]
                    chosen_score = int(chosen_entry["score"])
                    entry_p = float(chosen_entry["ltp"])
                    tick_size = float(risk_cfg.get("tick_size", 0.05))
                    next_tid = 6000 + len(real_trades) + 1
                    is_manual_lot = (
                        str(live_lot_mode).strip().lower().startswith("manual")
                        and parse_manual_lots_input(live_manual_lots_text) is not None
                    )
                    eff_sl_for_sizing = SHORT_TRADE_SL_PCT if chosen_trade_side == "SHORT" else sl_val
                    eff_qty, capital_mult, trade_margin_budget = compute_live_entry_quantity(
                        current_capital=current_capital,
                        entry_price=entry_p,
                        lot_size=lot_size,
                        max_quantity=max_quantity_cfg,
                        available_margin=live_avail_margin,
                        is_derivative=(fo_mode == "OIPulse Mode" or lot_size > 1),
                        symbol=trade_symbol,
                        underlying=underlying_name,
                        lot_mode=live_lot_mode,
                        manual_lots_text=live_manual_lots_text,
                        stoploss_pct=eff_sl_for_sizing,
                    )
                    if eff_qty <= 0:
                        st.warning(
                            f"⚠️ {gw_display_name} Live: Skipping {chosen_trade_side} {opt_type} on {trade_symbol} — "
                            f"insufficient margin for 1 lot (LTP ₹{entry_p:.2f} × {lot_size} = ₹{entry_p * lot_size:,.0f})."
                        )
                    else:
                        hedge_ok = True
                        hedge_note = ""
                        if chosen_trade_side == "SHORT":
                            parsed_short = parse_oipulse_contract_symbol(trade_symbol, underlying=underlying_name)
                            if not parsed_short:
                                hedge_ok = False
                                st.error(f"❌ Unable to parse contract symbol `{trade_symbol}` for 5-lot OTM hedge lookup. Short sell aborted.")
                            else:
                                hedge_res = ensure_otm_hedge_for_short(
                                    gateway=gw,
                                    session_state=st.session_state,
                                    broker_key=broker_key,
                                    underlying=parsed_short["underlying"],
                                    option_type=parsed_short["option_type"],
                                    main_strike=int(parsed_short["strike"]),
                                    expiry_code=parsed_short["expiry_code"],
                                    lot_size=lot_size,
                                    product=product_choice,
                                    hedge_lots=OTM_HEDGE_LOTS,
                                    max_ltp=OTM_HEDGE_MAX_LTP,
                                    today_str=today_str,
                                )
                                if hedge_res.get("status") == "ERROR":
                                    hedge_ok = False
                                    st.error(f"❌ {gw_display_name} OTM Hedge Pre-Step Failed: {hedge_res.get('message')}")
                                else:
                                    h_info = hedge_res.get("hedge") or {}
                                    hedge_note = f" | Hedge: {h_info.get('symbol')} ({OTM_HEDGE_LOTS}L @ ₹{float(h_info.get('entry_price', 0.0)):.2f}, {hedge_res.get('status')})"
                                    if hedge_res.get("status") == "BOUGHT":
                                        st.toast(f"🛡️ {gw_display_name} Bought 5-Lot OTM Hedge: {h_info.get('symbol')} @ ₹{float(h_info.get('entry_price', 0.0)):.2f}", icon="🛡️")

                        if hedge_ok:
                            if chosen_trade_side == "SHORT":
                                sl_p, tgt_p = calculate_nifty_or_pct_sl_target(
                                    side="SHORT",
                                    entry_price=entry_p,
                                    target_pct=tgt_val,
                                    stoploss_pct=SHORT_TRADE_SL_PCT,
                                    symbol=trade_symbol,
                                    underlying=underlying_name,
                                    quantity=eff_qty,
                                    current_capital=current_capital,
                                    tick_size=tick_size,
                                    force_pct_sl=True,
                                )
                                broker_order_side = "SELL"
                            else:
                                sl_p, tgt_p = calculate_nifty_or_pct_sl_target(
                                    side="LONG",
                                    entry_price=entry_p,
                                    target_pct=tgt_val,
                                    stoploss_pct=sl_val,
                                    symbol=trade_symbol,
                                    underlying=underlying_name,
                                    quantity=eff_qty,
                                    current_capital=current_capital,
                                    tick_size=tick_size,
                                    nifty_sl_points=NIFTY_DEFAULT_SL_POINTS,
                                    manual_lot_override=is_manual_lot,
                                )
                                broker_order_side = "BUY"
                            try:
                                # Trigger Regular/ROBO/OCO Order with automated SL (with Trailing SL) & Target
                                trade_exec_res = gw.place_regular_order_with_sl_target(
                                    symbol=trade_symbol,
                                    side=broker_order_side,
                                    quantity=eff_qty,
                                    stoploss_price=sl_p,
                                    target_price=tgt_p,
                                    reference_price=entry_p,
                                    product=product_choice,
                                )
                                entry_order = trade_exec_res.get("entry_order")
                                sl_order = trade_exec_res.get("sl_order")
                                tgt_order = trade_exec_res.get("target_order")

                                entry_fill_time = getattr(entry_order, "fill_time", None) or now_time_str
                                entry_fill_price = float(getattr(entry_order, "fill_price", None) or entry_p)

                                oco_rule_id = trade_exec_res.get("oco_rule_id")
                                st.session_state[f"last_broker_sl_{next_tid}"] = sl_p
                                st.session_state[f"last_broker_tgt_{next_tid}"] = tgt_p
                                st.session_state[f"wa_notified_sl_{next_tid}"] = sl_p
                                st.session_state[f"wa_notified_tgt_{next_tid}"] = tgt_p
                                if oco_rule_id:
                                    st.session_state[f"oco_rid_{next_tid}"] = str(oco_rule_id)
                                    st.session_state[f"sl_oid_{next_tid}"] = f"ANGEL-LIVE-OCO-{oco_rule_id}"
                                    st.session_state[f"tgt_oid_{next_tid}"] = f"ANGEL-LIVE-OCO-{oco_rule_id}"
                                else:
                                    if sl_order and getattr(sl_order, "order_id", None):
                                        st.session_state[f"sl_oid_{next_tid}"] = sl_order.order_id
                                    if tgt_order and getattr(tgt_order, "order_id", None):
                                        st.session_state[f"tgt_oid_{next_tid}"] = tgt_order.order_id

                                entry_oid_disp = getattr(entry_order, "order_id", "N/A")
                                if is_live_running:
                                    oid_str = str(entry_oid_disp).upper()
                                    if not (oid_str.startswith("ANGEL-LIVE") or oid_str.startswith("KOTAK-LIVE") or oid_str.startswith("NEO-")):
                                        raise RuntimeError(f"Live trade rejected: Broker order ID was not confirmed by {gw_display_name} API ({oid_str}). Trade not executed.")

                                live_db.save_active_trade(
                                    strategy_name=selected_strat,
                                    symbol=trade_symbol,
                                    session_date=today_str,
                                    trade_id=next_tid,
                                    side=chosen_trade_side,
                                    quantity=eff_qty,
                                    entry_time=entry_fill_time,
                                    entry_price=entry_fill_price,
                                    stop_loss=sl_p,
                                    target=tgt_p,
                                    score=chosen_score,
                                    regime="TRENDING",
                                    gateway=broker_key,
                                    index_ltp=underlying_ltp,
                                )
                                if any_live_alert_channel_enabled(st.session_state):
                                    send_trade_entry_alert(
                                        gateway=gw_display_name,
                                        strategy=selected_strat,
                                        symbol=trade_symbol,
                                        side=chosen_trade_side,
                                        quantity=eff_qty,
                                        entry_price=entry_fill_price,
                                        stop_loss=sl_p,
                                        target=tgt_p,
                                        score=chosen_score,
                                        index_ltp=underlying_ltp,
                                        order_id=f"{entry_oid_disp}{hedge_note}",
                                        product=product_choice,
                                        account_name=gw_account_name,
                                        **build_live_alert_channel_kwargs(st.session_state),
                                    )
                                st.session_state[f"wa_last_periodic_update_{next_tid}"] = _time.time()
                                toast_icon = "🟢" if chosen_trade_side == "LONG" else "🔴"
                                st.toast(
                                    f"{toast_icon} {gw_display_name} Live: Dual Watchlist Triggered {broker_order_side} {chosen_trade_side} {opt_type} Trade #{next_tid} on {trade_symbol} "
                                    f"(Score: {chosen_score:+d}, Qty: {eff_qty}) @ ₹{entry_fill_price:.2f}! "
                                    f"[SL: ₹{sl_p:.2f} (Trailing Active) | TGT: ₹{tgt_p:.2f}]{hedge_note}",
                                    icon=toast_icon,
                                )
                                st.rerun()
                            except Exception as ord_err:
                                logger.error("%s live order error: %s", gw_display_name, ord_err)
                                st.error(f"❌ {gw_display_name} Live Broker Order Placement Failed: {ord_err}")
                else:
                    if live_dir_mode == "LONG":
                        _dir_rule_txt = f"A live BUY LONG trade with Trailing SL &amp; Target initiates once either CE or PE closes a Signal Bar with **LONG** and **Score &gt; +{MIN_OPTION_LONG_SCORE}**."
                    elif live_dir_mode == "SHORT":
                        _dir_rule_txt = (
                            f"A live SELL SHORT trade (with **5-lot OTM hedge <= ₹{OTM_HEDGE_MAX_LTP:.0f}** bought first, **SL {SHORT_TRADE_SL_PCT:.0f}%**, Target +30% &amp; Trailing SL) "
                            f"initiates once either CE or PE closes a Signal Bar with **SHORT** and **Score &lt; {MAX_OPTION_SHORT_SCORE}**."
                        )
                    else:
                        _dir_rule_txt = (
                            f"Live **BUY LONG** triggers at **LONG &amp; Score &gt; +{MIN_OPTION_LONG_SCORE}**; "
                            f"live **SELL SHORT** (with 5-lot OTM hedge <= ₹{OTM_HEDGE_MAX_LTP:.0f} &amp; SL {SHORT_TRADE_SL_PCT:.0f}%) triggers at **SHORT &amp; Score &lt; {MAX_OPTION_SHORT_SCORE}**."
                        )
                    st.info(
                        f"📡 **Dual CE/PE Live Signal Scanner Active ({live_dir_mode}):** Watching **CE** `{ce_snap['symbol'] if ce_snap else 'N/A'}` "
                        f"(Signal: **{ce_snap['sig_disp'] if ce_snap else 'HOLD'}**, Score: **{ce_snap['latest_score'] if ce_snap else 0}**) &amp; "
                        f"**PE** `{pe_snap['symbol'] if pe_snap else 'N/A'}` "
                        f"(Signal: **{pe_snap['sig_disp'] if pe_snap else 'HOLD'}**, Score: **{pe_snap['latest_score'] if pe_snap else 0}**). "
                        f"{_dir_rule_txt}"
                    )

            elif is_signal_bar_close or (single_live_hh_breakout and latest_signal == "LONG") or (single_live_ll_breakdown and latest_signal == "SHORT"):
                # Normal Mode / ATM Mode (fo_mode != "OIPulse Mode"):
                trade_symbol = active_instrument
                opt_type = "CE"
                signal_matched = False
                if fo_mode == "ATM Mode" or (underlying_name == "SENSEX" and (not active_instrument or active_instrument == "SENSEX")):
                    from app.strategy.oipulse_resolver import resolve_sensex_atm_contract
                    if latest_signal == "LONG" and latest_score > MIN_OPTION_LONG_SCORE and latest_score >= long_th and side_val in ("BOTH", "LONG"):
                        opt_type = "CE"
                        cand_sym, _, _ = resolve_sensex_atm_contract(underlying_ltp, option_type="CE", candle_date=today)
                        if cand_sym:
                            trade_symbol = cand_sym
                            active_instrument = cand_sym
                            signal_matched = True
                    elif (
                        not (str(active_instrument or "").upper().endswith(("CE", "PE")))
                        and latest_signal == "SHORT"
                        and latest_score <= short_th
                        and side_val in ("BOTH", "SHORT")
                    ):
                        opt_type = "PE"
                        cand_sym, _, _ = resolve_sensex_atm_contract(underlying_ltp, option_type="PE", candle_date=today)
                        if cand_sym:
                            trade_symbol = cand_sym
                            active_instrument = cand_sym
                            signal_matched = True
                elif latest_signal == "LONG" and latest_score >= long_th and side_val in ("BOTH", "LONG"):
                    is_opt_contract = str(trade_symbol or "").upper().endswith(("CE", "PE"))
                    if (not is_opt_contract) or (latest_score > MIN_OPTION_LONG_SCORE):
                        signal_matched = True

                if signal_matched and live_dir_mode in ("LONG", "BOTH"):
                    entry_p = live_ltp
                    tick_size = float(risk_cfg.get("tick_size", 0.05))
                    next_tid = 6000 + len(real_trades) + 1
                    is_manual_lot = (
                        str(live_lot_mode).strip().lower().startswith("manual")
                        and parse_manual_lots_input(live_manual_lots_text) is not None
                    )
                    eff_qty, capital_mult, trade_margin_budget = compute_live_entry_quantity(
                        current_capital=current_capital,
                        entry_price=entry_p,
                        lot_size=lot_size,
                        max_quantity=max_quantity_cfg,
                        available_margin=live_avail_margin,
                        is_derivative=(lot_size > 1),
                        symbol=trade_symbol,
                        underlying=underlying_name,
                        lot_mode=live_lot_mode,
                        manual_lots_text=live_manual_lots_text,
                        stoploss_pct=sl_val,
                    )
                    if eff_qty <= 0:
                        st.warning(
                            f"⚠️ {gw_display_name} Live: Skipping LONG on {trade_symbol} — "
                            f"insufficient margin for 1 lot (LTP ₹{entry_p:.2f} × {lot_size} = ₹{entry_p * lot_size:,.0f})."
                        )
                    else:
                        sl_p, tgt_p = calculate_nifty_or_pct_sl_target(
                            side="LONG",
                            entry_price=entry_p,
                            target_pct=tgt_val,
                            stoploss_pct=sl_val,
                            symbol=trade_symbol,
                            underlying=underlying_name,
                            quantity=eff_qty,
                            current_capital=current_capital,
                            tick_size=tick_size,
                            nifty_sl_points=NIFTY_DEFAULT_SL_POINTS,
                            manual_lot_override=is_manual_lot,
                        )
                        try:
                            # Trigger Regular Order with automated SL & Target activation in a single trade placement workflow
                            trade_exec_res = gw.place_regular_order_with_sl_target(
                                symbol=trade_symbol,
                                side="BUY",
                                quantity=eff_qty,
                                stoploss_price=sl_p,
                                target_price=tgt_p,
                                reference_price=entry_p,
                                product=product_choice,
                            )
                            entry_order = trade_exec_res.get("entry_order")
                            sl_order = trade_exec_res.get("sl_order")
                            tgt_order = trade_exec_res.get("target_order")

                            entry_fill_time = getattr(entry_order, "fill_time", None) or now_time_str
                            entry_fill_price = float(getattr(entry_order, "fill_price", None) or entry_p)

                            oco_rule_id = trade_exec_res.get("oco_rule_id")
                            st.session_state[f"last_broker_sl_{next_tid}"] = sl_p
                            st.session_state[f"last_broker_tgt_{next_tid}"] = tgt_p
                            st.session_state[f"wa_notified_sl_{next_tid}"] = sl_p
                            st.session_state[f"wa_notified_tgt_{next_tid}"] = tgt_p
                            if oco_rule_id:
                                st.session_state[f"oco_rid_{next_tid}"] = str(oco_rule_id)
                                st.session_state[f"sl_oid_{next_tid}"] = f"ANGEL-LIVE-OCO-{oco_rule_id}"
                                st.session_state[f"tgt_oid_{next_tid}"] = f"ANGEL-LIVE-OCO-{oco_rule_id}"
                            else:
                                if sl_order and getattr(sl_order, "order_id", None):
                                    st.session_state[f"sl_oid_{next_tid}"] = sl_order.order_id
                                if tgt_order and getattr(tgt_order, "order_id", None):
                                    st.session_state[f"tgt_oid_{next_tid}"] = tgt_order.order_id

                            # Validate live broker order ID and add active record in Live Trade database
                            entry_oid_disp = getattr(entry_order, "order_id", "N/A")
                            if is_live_running:
                                oid_str = str(entry_oid_disp).upper()
                                if not (oid_str.startswith("ANGEL-LIVE") or oid_str.startswith("KOTAK-LIVE") or oid_str.startswith("NEO-")):
                                    raise RuntimeError(f"Live trade rejected: Broker order ID was not confirmed by {gw_display_name} API ({oid_str}). Trade not executed.")

                            live_db.save_active_trade(
                                strategy_name=selected_strat,
                                symbol=trade_symbol,
                                session_date=today_str,
                                trade_id=next_tid,
                                side="LONG",
                                quantity=eff_qty,
                                entry_time=entry_fill_time,
                                entry_price=entry_fill_price,
                                stop_loss=sl_p,
                                target=tgt_p,
                                score=latest_score,
                                regime="TRENDING",
                                gateway=broker_key,
                                index_ltp=underlying_ltp,
                            )
                            entry_oid_disp = getattr(entry_order, "order_id", "N/A")
                            if any_live_alert_channel_enabled(st.session_state):
                                send_trade_entry_alert(
                                    gateway=gw_display_name,
                                    strategy=selected_strat,
                                    symbol=trade_symbol,
                                    side="LONG",
                                    quantity=eff_qty,
                                    entry_price=entry_fill_price,
                                    stop_loss=sl_p,
                                    target=tgt_p,
                                    score=latest_score,
                                    index_ltp=underlying_ltp,
                                    order_id=entry_oid_disp,
                                    product=product_choice,
                                    account_name=gw_account_name,
                                    **build_live_alert_channel_kwargs(st.session_state),
                                )
                            st.session_state[f"wa_last_periodic_update_{next_tid}"] = _time.time()
                            st.toast(f"🟢 {gw_display_name} Live: Executed LONG Trade #{next_tid} on {trade_symbol} (Qty: {eff_qty}, {capital_mult}x) @ ₹{entry_fill_price:.2f}! (Order: {entry_oid_disp})", icon="🟢")
                            st.rerun()
                        except Exception as ord_err:
                            logger.error("%s live order error: %s", gw_display_name, ord_err)
                            st.error(f"❌ {gw_display_name} Live Broker Order Placement Failed: {ord_err}")

                elif live_dir_mode in ("SHORT", "BOTH") and latest_signal == "SHORT" and latest_score < MAX_OPTION_SHORT_SCORE and side_val in ("BOTH", "SHORT"):
                    entry_p = live_ltp
                    tick_size = float(risk_cfg.get("tick_size", 0.05))
                    next_tid = 6000 + len(real_trades) + 1
                    is_manual_lot = (
                        str(live_lot_mode).strip().lower().startswith("manual")
                        and parse_manual_lots_input(live_manual_lots_text) is not None
                    )
                    eff_qty, capital_mult, trade_margin_budget = compute_live_entry_quantity(
                        current_capital=current_capital,
                        entry_price=entry_p,
                        lot_size=lot_size,
                        max_quantity=max_quantity_cfg,
                        available_margin=live_avail_margin,
                        is_derivative=(lot_size > 1),
                        symbol=trade_symbol,
                        underlying=underlying_name,
                        lot_mode=live_lot_mode,
                        manual_lots_text=live_manual_lots_text,
                        stoploss_pct=SHORT_TRADE_SL_PCT,
                    )
                    if eff_qty <= 0:
                        st.warning(
                            f"⚠️ {gw_display_name} Live: Skipping SHORT on {trade_symbol} — "
                            f"insufficient margin for 1 lot (LTP ₹{entry_p:.2f} × {lot_size} = ₹{entry_p * lot_size:,.0f})."
                        )
                    else:
                        hedge_ok = True
                        parsed_short = parse_oipulse_contract_symbol(trade_symbol, underlying=underlying_name)
                        if parsed_short:
                            hedge_res = ensure_otm_hedge_for_short(
                                gateway=gw,
                                session_state=st.session_state,
                                broker_key=broker_key,
                                underlying=parsed_short["underlying"],
                                option_type=parsed_short["option_type"],
                                main_strike=int(parsed_short["strike"]),
                                expiry_code=parsed_short["expiry_code"],
                                lot_size=lot_size,
                                product=product_choice,
                                hedge_lots=OTM_HEDGE_LOTS,
                                max_ltp=OTM_HEDGE_MAX_LTP,
                                today_str=today_str,
                            )
                            if hedge_res.get("status") == "ERROR":
                                hedge_ok = False
                                st.error(f"❌ {gw_display_name} OTM Hedge Pre-Step Failed: {hedge_res.get('message')}")
                        if hedge_ok:
                            sl_p, tgt_p = calculate_nifty_or_pct_sl_target(
                                side="SHORT",
                                entry_price=entry_p,
                                target_pct=tgt_val,
                                stoploss_pct=SHORT_TRADE_SL_PCT,
                                symbol=trade_symbol,
                                underlying=underlying_name,
                                quantity=eff_qty,
                                current_capital=current_capital,
                                tick_size=tick_size,
                                force_pct_sl=True,
                            )
                            try:
                                # Trigger Regular Order with automated SL & Target activation in a single trade placement workflow
                                trade_exec_res = gw.place_regular_order_with_sl_target(
                                    symbol=trade_symbol,
                                    side="SELL",
                                    quantity=eff_qty,
                                    stoploss_price=sl_p,
                                    target_price=tgt_p,
                                    reference_price=entry_p,
                                    product=product_choice,
                                )
                                entry_order = trade_exec_res.get("entry_order")
                                sl_order = trade_exec_res.get("sl_order")
                                tgt_order = trade_exec_res.get("target_order")

                                entry_fill_time = getattr(entry_order, "fill_time", None) or now_time_str
                                entry_fill_price = float(getattr(entry_order, "fill_price", None) or entry_p)

                                oco_rule_id = trade_exec_res.get("oco_rule_id")
                                st.session_state[f"last_broker_sl_{next_tid}"] = sl_p
                                st.session_state[f"last_broker_tgt_{next_tid}"] = tgt_p
                                st.session_state[f"wa_notified_sl_{next_tid}"] = sl_p
                                st.session_state[f"wa_notified_tgt_{next_tid}"] = tgt_p
                                if oco_rule_id:
                                    st.session_state[f"oco_rid_{next_tid}"] = str(oco_rule_id)
                                    st.session_state[f"sl_oid_{next_tid}"] = f"ANGEL-LIVE-OCO-{oco_rule_id}"
                                    st.session_state[f"tgt_oid_{next_tid}"] = f"ANGEL-LIVE-OCO-{oco_rule_id}"
                                else:
                                    if sl_order and getattr(sl_order, "order_id", None):
                                        st.session_state[f"sl_oid_{next_tid}"] = sl_order.order_id
                                    if tgt_order and getattr(tgt_order, "order_id", None):
                                        st.session_state[f"tgt_oid_{next_tid}"] = tgt_order.order_id

                                # Validate live broker order ID and add active record in Live Trade database
                                entry_oid_disp = getattr(entry_order, "order_id", "N/A")
                                if is_live_running:
                                    oid_str = str(entry_oid_disp).upper()
                                    if not (oid_str.startswith("ANGEL-LIVE") or oid_str.startswith("KOTAK-LIVE") or oid_str.startswith("NEO-")):
                                        raise RuntimeError(f"Live trade rejected: Broker order ID was not confirmed by {gw_display_name} API ({oid_str}). Trade not executed.")

                                live_db.save_active_trade(
                                    strategy_name=selected_strat,
                                    symbol=trade_symbol,
                                    session_date=today_str,
                                    trade_id=next_tid,
                                    side="SHORT",
                                    quantity=eff_qty,
                                    entry_time=entry_fill_time,
                                    entry_price=entry_fill_price,
                                    stop_loss=sl_p,
                                    target=tgt_p,
                                    score=latest_score,
                                    regime="TRENDING",
                                    gateway=broker_key,
                                    index_ltp=underlying_ltp,
                                )
                                entry_oid_disp = getattr(entry_order, "order_id", "N/A")
                                if any_live_alert_channel_enabled(st.session_state):
                                    send_trade_entry_alert(
                                        gateway=gw_display_name,
                                        strategy=selected_strat,
                                        symbol=trade_symbol,
                                        side="SHORT",
                                        quantity=eff_qty,
                                        entry_price=entry_fill_price,
                                        stop_loss=sl_p,
                                        target=tgt_p,
                                        score=latest_score,
                                        index_ltp=underlying_ltp,
                                        order_id=entry_oid_disp,
                                        product=product_choice,
                                        account_name=gw_account_name,
                                        **build_live_alert_channel_kwargs(st.session_state),
                                    )
                                st.session_state[f"wa_last_periodic_update_{next_tid}"] = _time.time()
                                st.toast(f"🔴 {gw_display_name} Live: Executed SHORT Trade #{next_tid} on {trade_symbol} (Qty: {eff_qty}, {capital_mult}x) @ ₹{entry_fill_price:.2f}! (Order: {entry_oid_disp})", icon="🔴")
                                st.rerun()
                            except Exception as ord_err:
                                logger.error("%s live order error: %s", gw_display_name, ord_err)
                                st.error(f"❌ {gw_display_name} Live Broker Order Placement Failed: {ord_err}")

                st.rerun()

            elif not is_signal_bar_close:
                st.info(
                    f"⏳ **Signal Scanner Active:** Waiting for current 1-minute candle ({cand_bar_str or 'forming'}) to close before evaluating entry signal on {active_instrument}. "
                    "Live trades execute strictly at the close of a newly completed candle."
                )

        elif active_open_trade is not None:
            # Active trade is running: watch for Square-off Time, Target, or Stop Loss execution
            e_side = active_open_trade.get("side", "LONG")
            mon_ltp = float(hud_trade_ltp if hud_trade_ltp and hud_trade_ltp > 0 else live_ltp)
            mon_symbol = open_trade_sym or active_instrument
            mon_candles_df = open_trade_candles_df if (open_trade_candles_df is not None and not open_trade_candles_df.empty) else candles_df
            e_p = float(active_open_trade.get("entry_price", mon_ltp))
            tgt = float(active_open_trade.get("target") or 0.0)
            sl = float(active_open_trade.get("stop_loss") or 0.0)
            row_db_id = active_open_trade.get("id")
            tick_size = float(risk_cfg.get("tick_size", 0.05))

            # Continuously track true peak price and peak gain percentage across candles and live ticks
            cur_peak_p = e_p
            if mon_candles_df is not None and not mon_candles_df.empty:
                e_ts = pd.to_datetime(active_open_trade.get("entry_time"))
                if hasattr(e_ts, "tzinfo") and e_ts.tzinfo is not None:
                    e_ts = e_ts.replace(tzinfo=None)
                c_ts = pd.to_datetime(mon_candles_df["timestamp"])
                if c_ts.dt.tz is not None:
                    c_ts = c_ts.dt.tz_localize(None)
                t_mask = c_ts >= (e_ts - timedelta(minutes=1))
                c_sub = mon_candles_df.loc[t_mask]
                if not c_sub.empty:
                    if e_side == "LONG":
                        cur_peak_p = max(float(c_sub["high"].max()), mon_ltp, e_p)
                    else:
                        cur_peak_p = min(float(c_sub["low"].min()), mon_ltp, e_p)
                else:
                    cur_peak_p = max(mon_ltp, e_p) if e_side == "LONG" else min(mon_ltp, e_p)
            else:
                cur_peak_p = max(mon_ltp, e_p) if e_side == "LONG" else min(mon_ltp, e_p)

            if e_side == "LONG":
                cur_peak_pct = round(max(0.0, (cur_peak_p - e_p) / e_p * 100.0), 2) if e_p > 0 else 0.0
            else:
                cur_peak_pct = round(max(0.0, (e_p - cur_peak_p) / e_p * 100.0), 2) if e_p > 0 else 0.0

            c_gain_pct = 0.0
            if mon_candles_df is not None and not mon_candles_df.empty:
                last_c = float(mon_candles_df.iloc[-1]["close"])
                c_gain_pct = round(max(0.0, (last_c - e_p) / e_p * 100.0) if e_side == "LONG" else max(0.0, (e_p - last_c) / e_p * 100.0), 2) if e_p > 0 else 0.0

            stored_pk = float(active_open_trade.get("peak_gain_pct", 0.0) or 0.0)
            if cur_peak_pct > stored_pk:
                active_open_trade["peak_gain_pct"] = cur_peak_pct
                if hasattr(live_db, "update_trade_peak_gain"):
                    live_db.update_trade_peak_gain(row_db_id, cur_peak_pct)

            # Capture pre-update SL & Target BEFORE milestone trailing so every change is detected
            prev_sl = sl
            prev_tgt = tgt
            milestone_reason = None

            # Milestone protection & dynamic target trailing:
            # 1. Modify target from 30% to 45% once trade reaches 25% profit; trail SL to 15%
            # 2. Modify target to 60% when trade reaches 40% profit; trail SL to 30% from 15%
            # 3. Keep moving target 15% higher while trades move further to profit side; trail SL to next 15% level
            # 4. At 15% profit, trail stop loss to lock in 5% profit
            # 5. At 10% profit, trail stop loss to 0% (breakeven from -5%)
            gain_val = max(cur_peak_pct, c_gain_pct)
            if gain_val >= 25.0:
                n = int((gain_val - 25.0) // 15.0)
                new_tgt_pct = 45.0 + n * 15.0
                new_sl_pct = 15.0 + n * 15.0
                milestone_threshold = 25 + n * 15
                if e_side == "LONG":
                    trailed_tgt = round(round((e_p * (1.0 + new_tgt_pct / 100.0)) / tick_size) * tick_size, 2)
                    trailed_sl = round(round((e_p * (1.0 + new_sl_pct / 100.0)) / tick_size) * tick_size, 2)
                    if trailed_tgt > tgt:
                        tgt = trailed_tgt
                        active_open_trade["target"] = tgt
                    if trailed_sl > sl:
                        sl = trailed_sl
                        active_open_trade["stop_loss"] = sl
                        active_open_trade["trailing_active"] = True
                    if hasattr(live_db, "update_trade_peak_gain"):
                        live_db.update_trade_peak_gain(row_db_id, cur_peak_pct, stop_loss=sl, target=tgt)
                else:
                    trailed_tgt = max(tick_size, round(round((e_p * (1.0 - new_tgt_pct / 100.0)) / tick_size) * tick_size, 2))
                    trailed_sl = max(tick_size, round(round((e_p * (1.0 - new_sl_pct / 100.0)) / tick_size) * tick_size, 2))
                    if trailed_tgt < tgt:
                        tgt = trailed_tgt
                        active_open_trade["target"] = tgt
                    if trailed_sl < sl:
                        sl = trailed_sl
                        active_open_trade["stop_loss"] = sl
                        active_open_trade["trailing_active"] = True
                    if hasattr(live_db, "update_trade_peak_gain"):
                        live_db.update_trade_peak_gain(row_db_id, cur_peak_pct, stop_loss=sl, target=tgt)
                milestone_reason = f"Milestone +{milestone_threshold}% Profit (Target ➔ +{new_tgt_pct:.0f}%, SL ➔ +{new_sl_pct:.0f}%)"
            elif gain_val >= 15.0:
                if e_side == "LONG":
                    trail_5pct_sl = round(round((e_p * 1.05) / tick_size) * tick_size, 2)
                    if trail_5pct_sl > sl:
                        sl = trail_5pct_sl
                        active_open_trade["stop_loss"] = sl
                        active_open_trade["trailing_active"] = True
                        if hasattr(live_db, "update_trade_peak_gain"):
                            live_db.update_trade_peak_gain(row_db_id, cur_peak_pct, stop_loss=sl)
                else:
                    trail_5pct_sl = round(round((e_p * 0.95) / tick_size) * tick_size, 2)
                    if trail_5pct_sl < sl:
                        sl = trail_5pct_sl
                        active_open_trade["stop_loss"] = sl
                        active_open_trade["trailing_active"] = True
                        if hasattr(live_db, "update_trade_peak_gain"):
                            live_db.update_trade_peak_gain(row_db_id, cur_peak_pct, stop_loss=sl)
                milestone_reason = "Milestone +15% Profit (SL Trailed to Lock +5%)"
            elif gain_val >= 10.0:
                trail_0pct_sl = round(round((e_p * 1.0) / tick_size) * tick_size, 2)
                if e_side == "LONG":
                    if trail_0pct_sl > sl:
                        sl = trail_0pct_sl
                        active_open_trade["stop_loss"] = sl
                        active_open_trade["trailing_active"] = True
                        if hasattr(live_db, "update_trade_peak_gain"):
                            live_db.update_trade_peak_gain(row_db_id, cur_peak_pct, stop_loss=sl)
                else:
                    if trail_0pct_sl < sl:
                        sl = trail_0pct_sl
                        active_open_trade["stop_loss"] = sl
                        active_open_trade["trailing_active"] = True
                        if hasattr(live_db, "update_trade_peak_gain"):
                            live_db.update_trade_peak_gain(row_db_id, cur_peak_pct, stop_loss=sl)
                milestone_reason = "Milestone +10% Profit (SL Trailed to Breakeven 0%)"

            # Broker-side dynamic order modification (real-time trailing SL and target update)
            trade_ref_id = active_open_trade.get("trade_id") or row_db_id
            trade_qty = int(active_open_trade.get("quantity", lot_size) or lot_size)
            old_stored_sl = float(st.session_state.get(f"last_broker_sl_{trade_ref_id}") or prev_sl or 0.0)
            old_stored_tgt = float(st.session_state.get(f"last_broker_tgt_{trade_ref_id}") or prev_tgt or 0.0)
            sl_oid = st.session_state.get(f"sl_oid_{active_open_trade.get('trade_id')}") or st.session_state.get(f"sl_oid_{row_db_id}")
            tgt_oid = st.session_state.get(f"tgt_oid_{active_open_trade.get('trade_id')}") or st.session_state.get(f"tgt_oid_{row_db_id}")
            oco_rid = st.session_state.get(f"oco_rid_{active_open_trade.get('trade_id')}") or st.session_state.get(f"oco_rid_{row_db_id}")

            broker_mod_attempted = False
            broker_mod_succeeded = False
            if oco_rid and (abs(sl - old_stored_sl) >= 0.05 or abs(tgt - old_stored_tgt) >= 0.05) and hasattr(gw, "modify_oco_rule"):
                try:
                    # In LONG trades: Ensure SL is below mon_ltp and Target is above mon_ltp before submitting modify to avoid broker rejection
                    can_modify_oco = (e_side == "LONG" and sl < mon_ltp and (tgt <= 0 or tgt > mon_ltp)) or (e_side == "SHORT" and sl > mon_ltp and (tgt <= 0 or tgt < mon_ltp))
                    if can_modify_oco:
                        broker_mod_attempted = True
                        mod_success = gw.modify_oco_rule(
                            rule_id=str(oco_rid),
                            symbol=mon_symbol,
                            quantity=trade_qty,
                            stoploss_price=sl,
                            target_price=tgt,
                            product=product_choice,
                        )
                        if mod_success:
                            broker_mod_succeeded = True
                            st.session_state[f"last_broker_sl_{trade_ref_id}"] = sl
                            st.session_state[f"last_broker_tgt_{trade_ref_id}"] = tgt
                            active_open_trade["_last_broker_sl"] = sl
                            active_open_trade["_last_broker_tgt"] = tgt
                            logger.info("%s GTT OCO order dynamically modified: rule_id=%s, SL=%.2f, TG=%.2f", gw_display_name, oco_rid, sl, tgt)
                except Exception as me:
                    logger.warning("Broker GTT OCO modification notice: %s", me)
            else:
                if sl > 0 and abs(sl - old_stored_sl) >= 0.05 and sl_oid and hasattr(gw, "modify_order"):
                    sl_lmt = round(round((sl * 0.98 if e_side == "LONG" else sl * 1.02) / tick_size) * tick_size, 2)
                    try:
                        broker_mod_attempted = True
                        sl_mod_ok = gw.modify_order(
                            order_id=sl_oid,
                            price=sl_lmt,
                            trigger_price=sl,
                            symbol=mon_symbol,
                            quantity=trade_qty,
                            product=product_choice,
                        )
                        if sl_mod_ok:
                            broker_mod_succeeded = True
                            st.session_state[f"last_broker_sl_{trade_ref_id}"] = sl
                            active_open_trade["_last_broker_sl"] = sl
                    except Exception as me:
                        logger.warning("Broker order SL modification notice: %s", me)

                if tgt > 0 and abs(tgt - old_stored_tgt) >= 0.05 and tgt_oid and hasattr(gw, "modify_order"):
                    try:
                        broker_mod_attempted = True
                        tgt_mod_ok = gw.modify_order(
                            order_id=tgt_oid,
                            price=tgt,
                            symbol=mon_symbol,
                            quantity=trade_qty,
                            product=product_choice,
                        )
                        if tgt_mod_ok:
                            broker_mod_succeeded = True
                            st.session_state[f"last_broker_tgt_{trade_ref_id}"] = tgt
                            active_open_trade["_last_broker_tgt"] = tgt
                    except Exception as me:
                        logger.warning("Broker order Target modification notice: %s", me)

            # ----------------------------------------------------------------------------------
            # Instant WhatsApp Alert on SL Update and/or Target Update (All 3 Broker Accounts)
            # ----------------------------------------------------------------------------------
            wa_prev_sl = float(st.session_state.get(f"wa_notified_sl_{trade_ref_id}") or prev_sl or 0.0)
            wa_prev_tgt = float(st.session_state.get(f"wa_notified_tgt_{trade_ref_id}") or prev_tgt or 0.0)
            sl_updated_for_wa = sl > 0 and abs(sl - wa_prev_sl) >= 0.05
            tgt_updated_for_wa = tgt > 0 and abs(tgt - wa_prev_tgt) >= 0.05
            if (sl_updated_for_wa or tgt_updated_for_wa) and any_live_alert_channel_enabled(st.session_state):
                send_trade_modification_alert(
                    gateway=gw_display_name,
                    strategy=selected_strat,
                    symbol=str(active_open_trade.get("symbol", mon_symbol)),
                    new_sl=sl if sl_updated_for_wa else None,
                    new_target=tgt if tgt_updated_for_wa else None,
                    old_sl=wa_prev_sl if sl_updated_for_wa else None,
                    old_target=wa_prev_tgt if tgt_updated_for_wa else None,
                    current_ltp=mon_ltp,
                    reason=milestone_reason or "Dynamic Trailing SL / Target Milestone Update",
                    trade_id=trade_ref_id,
                    entry_price=e_p,
                    side=e_side,
                    quantity=trade_qty,
                    peak_gain_pct=cur_peak_pct,
                    order_mode=product_choice,
                    broker_synced=broker_mod_succeeded if broker_mod_attempted else None,
                    account_name=gw_account_name,
                    **build_live_alert_channel_kwargs(st.session_state),
                )
                st.session_state[f"wa_notified_sl_{trade_ref_id}"] = sl
                st.session_state[f"wa_notified_tgt_{trade_ref_id}"] = tgt
                logger.info(
                    "WhatsApp/SMS SL/Target update alert sent for Trade #%s (%s): SL %.2f->%.2f, TGT %.2f->%.2f",
                    trade_ref_id, gw_display_name, wa_prev_sl, sl, wa_prev_tgt, tgt,
                )

            # ----------------------------------------------------------------------------------
            # 3-Minute Periodic WhatsApp & Mobile SMS Progress Update (Strictly once every 3 mins while open)
            # ----------------------------------------------------------------------------------
            wa_timer_key = f"wa_last_periodic_update_{trade_ref_id}"
            last_update_ts = float(
                st.session_state.get(wa_timer_key)
                or st.session_state.get(f"wa_last_periodic_update_{row_db_id}")
                or 0.0
            )
            curr_ts = _time.time()
            if (curr_ts - last_update_ts) >= 180.0 and any_live_alert_channel_enabled(st.session_state):
                send_active_trade_periodic_update(
                    gateway=gw_display_name,
                    strategy=selected_strat,
                    symbol=str(active_open_trade.get("symbol", mon_symbol)),
                    side=e_side,
                    quantity=trade_qty,
                    entry_price=e_p,
                    current_ltp=mon_ltp,
                    stop_loss=sl,
                    target=tgt,
                    peak_gain_pct=cur_peak_pct,
                    entry_time=active_open_trade.get("entry_time"),
                    account_name=gw_account_name,
                    **build_live_alert_channel_kwargs(st.session_state),
                )
                st.session_state[wa_timer_key] = curr_ts

            now_time = datetime.now().time()
            exit_triggered = None
            if now_time >= strategy_sq_time or (mon_candles_df is not None and not mon_candles_df.empty and pd.to_datetime(mon_candles_df.iloc[-1]["timestamp"]).time() >= strategy_sq_time):
                exit_triggered = "SQUARE_OFF"
            elif e_side == "LONG":
                if tgt > 0 and mon_ltp >= tgt:
                    exit_triggered = "TARGET"
                elif sl > 0 and mon_ltp <= sl:
                    exit_triggered = "STOP_LOSS"
            else:
                if tgt > 0 and mon_ltp <= tgt:
                    exit_triggered = "TARGET"
                elif sl > 0 and mon_ltp >= sl:
                    exit_triggered = "STOP_LOSS"

            if exit_triggered:
                # Cancel pending broker-side Target or Stop Loss orders / OCO rules
                seen_cancel_ids = set()
                for ord_k in (
                    f"tgt_oid_{row_db_id}", f"sl_oid_{row_db_id}",
                    f"tgt_oid_{active_open_trade.get('trade_id')}", f"sl_oid_{active_open_trade.get('trade_id')}",
                    f"oco_rid_{row_db_id}", f"oco_rid_{active_open_trade.get('id')}", f"oco_rid_{active_open_trade.get('trade_id')}",
                ):
                    pending_oid = st.session_state.get(ord_k)
                    if pending_oid and str(pending_oid) not in seen_cancel_ids:
                        seen_cancel_ids.add(str(pending_oid))
                        try:
                            gw.cancel_order(pending_oid, symbol=mon_symbol)
                        except TypeError:
                            try:
                                gw.cancel_order(pending_oid)
                            except Exception:
                                pass
                        except Exception:
                            pass

                opp_exit_side = "SELL" if e_side == "LONG" else "BUY"
                exit_succeeded = False
                exit_fill_time = now_time_str
                exit_fill_price = mon_ltp
                try:
                    exit_order = gw.place_market_order(
                        symbol=mon_symbol,
                        side=opp_exit_side,
                        quantity=int(active_open_trade.get("quantity", lot_size)),
                        reference_price=mon_ltp,
                        product=product_choice,
                    )
                    if getattr(exit_order, "status", "") == "REJECTED":
                        st.error(f"❌ {gw_display_name} Exit Order REJECTED: {getattr(exit_order, 'reason', 'Order rejected')}. Position remains OPEN on broker!")
                        logger.error("%s exit order rejected: %s", gw_display_name, getattr(exit_order, "reason", ""))
                    else:
                        exit_succeeded = True
                        exit_fill_time = exit_order.fill_time or now_time_str
                        exit_fill_price = float(exit_order.fill_price or mon_ltp)
                except Exception as ex:
                    logger.error("%s Live exit market order error: %s", gw_display_name, ex)
                    st.error(f"❌ {gw_display_name} Live Exit Order Failed: {ex}. Broker position remains OPEN!")

                if exit_succeeded:
                    exit_qty = int(active_open_trade.get("quantity", lot_size) or lot_size)
                    gross = (exit_fill_price - e_p) * exit_qty if e_side == "LONG" else (e_p - exit_fill_price) * exit_qty
                    peak_pct = max(0.0, (exit_fill_price - e_p) / e_p * 100.0) if e_side == "LONG" else max(0.0, (e_p - exit_fill_price) / e_p * 100.0)
                    highest_pk = max(float(active_open_trade.get("peak_gain_pct", 0.0) or 0.0), cur_peak_pct, peak_pct)
                    final_peak_pct = round(highest_pk, 2)

                    is_trail_exit = (exit_triggered == "STOP_LOSS") and (
                        bool(active_open_trade.get("trailing_active"))
                        or (e_side == "LONG" and sl >= e_p)
                        or (e_side == "SHORT" and sl <= e_p)
                    )
                    save_exit_reason = "TRAILING_STOP" if is_trail_exit else exit_triggered

                    live_db.close_active_trade(
                        trade_id_or_row_id=row_db_id,
                        exit_time=exit_fill_time,
                        exit_price=exit_fill_price,
                        exit_reason=save_exit_reason,
                        gross_pnl=round(gross, 2),
                        charges=20.0,
                        peak_gain_pct=final_peak_pct,
                    )
                    if any_live_alert_channel_enabled(st.session_state):
                        send_trade_exit_alert(
                            gateway=gw_display_name,
                            strategy=selected_strat,
                            symbol=str(active_open_trade.get("symbol", active_instrument)),
                            side=str(active_open_trade.get("side", e_side)),
                            quantity=int(active_open_trade.get("quantity", lot_size)),
                            entry_price=float(active_open_trade.get("entry_price", e_p)),
                            exit_price=exit_fill_price,
                            net_pnl=round(gross - 20.0, 2),
                            exit_reason=save_exit_reason,
                            peak_gain_pct=final_peak_pct,
                            account_name=gw_account_name,
                            **build_live_alert_channel_kwargs(st.session_state),
                        )
                    record_live_trade_exit(st.session_state, selected_strat)
                    if exit_triggered == "SQUARE_OFF":
                        st.session_state.live_kotak_executing = False
                        st.toast(f"🔔 {gw_display_name} Live: Strategy Square-off ({strategy_sq_time.strftime('%H:%M')}) triggered! Position closed.", icon="⏹️")
                    else:
                        st.toast(f"⏹️ {gw_display_name} Live: Trade exited via {save_exit_reason} at ₹{exit_fill_price:.2f}! Net P&L: ₹{gross - 20:,.2f}", icon="⏹️")
                    st.rerun()

    # Display Dual CE & PE Full Panels (Scanning, Score Details, Trade Watchtower, Live Chart + Volume)
    chart_render_fn = getattr(_pt_mod, "render_option_candlestick_chart", render_option_candlestick_chart)
    if is_dual_ce_pe_mode:
        legs_to_render = []
        if dual_view_choice in ("Both CE & PE", "CE Only") and ce_snap:
            legs_to_render.append(("CE", ce_snap))
        if dual_view_choice in ("Both CE & PE", "PE Only") and pe_snap:
            legs_to_render.append(("PE", pe_snap))

        for leg_idx, (leg_code, leg_snap) in enumerate(legs_to_render):
            leg_sym = leg_snap["symbol"] or f"{underlying_name} ({leg_code})"
            leg_color = "#10b981" if leg_code == "CE" else "#ef4444"
            leg_icon = "🟢" if leg_code == "CE" else "🔴"
            leg_label = "CALL (CE)" if leg_code == "CE" else "PUT (PE)"
            leg_open_trade = active_open_trade if leg_snap.get("is_open_trade_leg") else None
            other_open_sym = (
                str(active_open_trade.get("symbol"))
                if (active_open_trade is not None and not leg_snap.get("is_open_trade_leg"))
                else None
            )

            if leg_idx > 0:
                st.markdown("---")
            st.markdown(
                f"""
                <div style="border-left: 4px solid {leg_color}; padding: 6px 12px; margin: 8px 0 10px 0; background: rgba(30, 41, 59, 0.55); border-radius: 0 8px 8px 0;">
                    <span style="font-size: 1.05rem; font-weight: 800; color: {leg_color};">{leg_icon} {leg_label} Live Watchlist Panel &mdash; {leg_sym}</span>
                    <span style="font-size: 0.84rem; color: #94a3b8; margin-left: 10px;">
                        Strike: <b>{leg_snap.get('strike') or 'N/A'} {leg_code}</b> &bull; Day: <b>{dual_watchlist.get('weekday', today.strftime('%A'))}</b>
                    </span>
                </div>
                """,
                unsafe_allow_html=True,
            )

            lm1, lm2, lm3, lm4, lm5 = st.columns(5)
            lm1.metric(f"{leg_code} Option Tick (LTP)", f"₹{leg_snap['live_ltp']:,.2f}", f"Contract: {leg_sym}")
            lm2.metric("Day High", f"₹{leg_snap['day_high']:,.2f}")
            lm3.metric("35-bar High", f"₹{leg_snap['bar35_price']:,.2f}", f"Time: {leg_snap['bar35_time']}", delta_color="off")
            lm4.metric("Day Low", f"₹{leg_snap['day_low']:,.2f}")
            lm5.metric("Candles Today", f"{leg_snap['candle_count']} bars ({timeframe_m}m, capped @ 15:30)")

            _pt_mod.render_paper_trade_hud_and_watchtower(
                is_live_running=is_live_running,
                active_open_trade=leg_open_trade,
                live_ltp=float(hud_trade_ltp if leg_open_trade is not None else leg_snap["live_ltp"]),
                candles_df=leg_snap["candles_df"],
                timeframe_m=timeframe_m,
                strategy_sq_time=strategy_sq_time,
                rem_seconds=rem_seconds,
                next_check_str=next_check_str,
                latest_score=leg_snap["latest_score"],
                sig_disp=leg_snap["sig_disp"],
                sig_color=leg_snap["sig_color"],
                long_th=long_th,
                short_th=short_th,
                lot_size=int(inst_cfg.get("lot_size", 65)),
                selected_strat=selected_strat,
                active_instrument=leg_sym,
                snooze_min=snooze_min,
                last_exit_dt=last_exit_dt,
                indicator_scores=leg_snap["latest_components"],
                ind_cfg=ind_cfg,
                bar_closed_at_str=leg_snap["bar_closed_at_str"],
                indicator_details=leg_snap["indicator_details"],
                broker_name=gw_display_name,
                other_open_trade_symbol=other_open_sym,
            )

            chart_render_fn(
                candles_df=leg_snap["candles_df"],
                completed_candles_df=leg_snap["completed_candles_df"],
                instrument_name=leg_sym,
                timeframe_m=timeframe_m,
                ind_cfg=ind_cfg,
                active_open_trade=leg_open_trade,
                chart_key=f"live_dual_chart_{broker_key}_{leg_code.lower()}_{leg_sym}",
                title_prefix=f"📈 Live {gw_display_name} {leg_code} Chart",
            )
    else:
        chart_render_fn(
            candles_df=candles_df,
            completed_candles_df=completed_candles_df,
            instrument_name=active_instrument if active_instrument else f"{underlying_name} (Standby)",
            timeframe_m=timeframe_m,
            ind_cfg=ind_cfg,
            active_open_trade=active_open_trade,
            chart_key=f"live_single_chart_{broker_key}_{active_instrument or underlying_name}",
            title_prefix=f"📈 Live Current Date {gw_display_name} Chart" if active_instrument else "📈 Standby Chart",
        )

    # ---------------- Active Open Trade Highlight Card ----------------
    if active_open_trade:
        side_act = active_open_trade.get("side", "LONG")
        box_class = "active-trade-box" if side_act == "LONG" else "active-trade-box-short"
        entry_p = float(active_open_trade.get("entry_price", 0.0))
        open_card_sym = str(active_open_trade.get("symbol") or active_instrument or "")
        cur_ltp = float(hud_trade_ltp if hud_trade_ltp and hud_trade_ltp > 0 else (data_gw.get_ltp(open_card_sym) or data_gw.get_live_market_depth(open_card_sym).get("ltp") or entry_p))
        qty = int(active_open_trade.get("quantity", 65))
        unrealized_pnl = (cur_ltp - entry_p) * qty if side_act == "LONG" else (entry_p - cur_ltp) * qty
        gain_pct = (unrealized_pnl / (entry_p * qty) * 100.0) if entry_p > 0 else 0.0

        st.markdown(f"""
        <div class="{box_class}">
            <div style="font-size: 1.15rem; font-weight: 800; color: {'#00e676' if side_act=='LONG' else '#ff5252'};">
                ⚡ ACTIVE OPEN LIVE {side_act} TRADE #{active_open_trade.get('trade_id')} &nbsp;|&nbsp; Symbol: {active_open_trade.get('symbol')}
            </div>
            <div style="margin-top: 6px; font-size: 0.95rem; color: #fff;">
                Entry Price: <b>₹{entry_p:.2f}</b> &nbsp;|&nbsp; Current LTP: <b>₹{cur_ltp:.2f}</b> &nbsp;|&nbsp;
                Live MTM P&L: <b style="color: {'#00e676' if unrealized_pnl>=0 else '#ff5252'};">₹{unrealized_pnl:+,.2f} ({gain_pct:+.2f}%)</b> &nbsp;|&nbsp;
                Target: <b>₹{float(active_open_trade.get('target', 0)):.2f}</b> &nbsp;|&nbsp; Stop Loss: <b>₹{float(active_open_trade.get('stop_loss', 0)):.2f}</b>
            </div>
        </div>
        """, unsafe_allow_html=True)

        btn_c1, btn_c2 = st.columns([2, 3])
        with btn_c1:
            if st.button("⏹️ Force Square Off Active Trade Now", key="force_sq_off_btn_live", use_container_width=True):
                now_ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                opp_side = "SELL" if side_act == "LONG" else "BUY"
                # Cancel pending broker target / SL orders / OCO rules
                seen_manual_cancel = set()
                for ord_k in (
                    f"tgt_oid_{active_open_trade.get('id')}", f"sl_oid_{active_open_trade.get('id')}",
                    f"tgt_oid_{active_open_trade.get('trade_id')}", f"sl_oid_{active_open_trade.get('trade_id')}",
                    f"oco_rid_{active_open_trade.get('id')}", f"oco_rid_{active_open_trade.get('trade_id')}",
                ):
                    p_oid = st.session_state.get(ord_k)
                    if p_oid and str(p_oid) not in seen_manual_cancel:
                        seen_manual_cancel.add(str(p_oid))
                        try:
                            gw.cancel_order(p_oid, symbol=open_card_sym)
                        except TypeError:
                            try:
                                gw.cancel_order(p_oid)
                            except Exception:
                                pass
                        except Exception:
                            pass
                try:
                    gw.live_order_routing = True
                    sq_order = gw.place_market_order(symbol=open_card_sym, side=opp_side, quantity=qty, reference_price=cur_ltp, product=product_choice)
                    if getattr(sq_order, "status", "") == "REJECTED":
                        st.error(f"❌ Square off order REJECTED: {getattr(sq_order, 'reason', 'Order rejected')}. Position remains OPEN on broker!")
                    else:
                        live_db.close_active_trade(
                            trade_id_or_row_id=active_open_trade.get("id"),
                            exit_time=now_ts,
                            exit_price=cur_ltp,
                            exit_reason="MANUAL_SQUARE_OFF",
                            gross_pnl=round(unrealized_pnl, 2),
                            charges=20.0,
                            peak_gain_pct=round(max(0.0, gain_pct), 2),
                        )
                        if any_live_alert_channel_enabled(st.session_state):
                            send_trade_exit_alert(
                                gateway=gw_display_name,
                                strategy=selected_strat,
                                symbol=str(active_open_trade.get("symbol", active_instrument)),
                                side=str(active_open_trade.get("side", side_act)),
                                quantity=int(active_open_trade.get("quantity", qty)),
                                entry_price=float(active_open_trade.get("entry_price", entry_p)),
                                exit_price=cur_ltp,
                                net_pnl=round(unrealized_pnl - 20.0, 2),
                                exit_reason="MANUAL_SQUARE_OFF",
                                peak_gain_pct=round(max(0.0, gain_pct), 2),
                                account_name=gw_account_name,
                                **build_live_alert_channel_kwargs(st.session_state),
                            )
                        record_live_trade_exit(st.session_state, selected_strat)
                        st.toast(f"⏹️ Squared off Trade #{active_open_trade.get('trade_id')} on {gw_display_name} Live!", icon="⏹️")
                        st.rerun()
                except Exception as e:
                    logger.error("Square off order error: %s", e)
                    st.error(f"❌ Square off order failed: {e}. Position remains OPEN on broker!")

        with btn_c2:
            if not is_mkt_open or datetime.now().time() >= strategy_sq_time:
                sq_btn_label = f"⏹️ Auto Square-off Position (Past {strategy_sq_time.strftime('%H:%M')} Square-off Time)" if datetime.now().time() >= strategy_sq_time else "⏹️ Close Position (Market Closed at 15:30)"
                if st.button(sq_btn_label, key="mkt_closed_sq_off_live_btn", type="primary", use_container_width=True):
                    opp_side = "SELL" if side_act == "LONG" else "BUY"
                    # Cancel pending broker target / SL orders / OCO rules
                    seen_close_cancel = set()
                    for ord_k in (
                        f"tgt_oid_{active_open_trade.get('id')}", f"sl_oid_{active_open_trade.get('id')}",
                        f"tgt_oid_{active_open_trade.get('trade_id')}", f"sl_oid_{active_open_trade.get('trade_id')}",
                        f"oco_rid_{active_open_trade.get('id')}", f"oco_rid_{active_open_trade.get('trade_id')}",
                    ):
                        p_oid = st.session_state.get(ord_k)
                        if p_oid and str(p_oid) not in seen_close_cancel:
                            seen_close_cancel.add(str(p_oid))
                            try:
                                gw.cancel_order(p_oid, symbol=open_card_sym)
                            except TypeError:
                                try:
                                    gw.cancel_order(p_oid)
                                except Exception:
                                    pass
                            except Exception:
                                pass
                    try:
                        gw.live_order_routing = True
                        sq_order = gw.place_market_order(symbol=open_card_sym, side=opp_side, quantity=qty, reference_price=cur_ltp, product=product_choice)
                        if getattr(sq_order, "status", "") == "REJECTED":
                            st.error(f"❌ Square off order REJECTED: {getattr(sq_order, 'reason', 'Order rejected')}. Position remains OPEN on broker!")
                        else:
                            exit_reason = "SQUARE_OFF" if datetime.now().time() >= strategy_sq_time else "MARKET_CLOSE_SQUARE_OFF"
                            live_db.close_active_trade(
                                trade_id_or_row_id=active_open_trade.get("id"),
                                exit_time=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                                exit_price=cur_ltp,
                                exit_reason=exit_reason,
                                gross_pnl=round(unrealized_pnl, 2),
                                charges=20.0,
                                peak_gain_pct=round(max(0.0, gain_pct), 2),
                            )
                            if any_live_alert_channel_enabled(st.session_state):
                                send_trade_exit_alert(
                                    gateway=gw_display_name,
                                    strategy=selected_strat,
                                    symbol=str(active_open_trade.get("symbol", active_instrument)),
                                    side=str(active_open_trade.get("side", side_act)),
                                    quantity=int(active_open_trade.get("quantity", qty)),
                                    entry_price=float(active_open_trade.get("entry_price", entry_p)),
                                    exit_price=cur_ltp,
                                    net_pnl=round(unrealized_pnl - 20.0, 2),
                                    exit_reason=exit_reason,
                                    peak_gain_pct=round(max(0.0, gain_pct), 2),
                                    account_name=gw_account_name,
                                    **build_live_alert_channel_kwargs(st.session_state),
                                )
                            record_live_trade_exit(st.session_state, selected_strat)
                            st.success(f"Live Position #{active_open_trade.get('trade_id')} squared off successfully!")
                            st.rerun()
                    except Exception as e:
                        logger.error("Square off order note: %s", e)
                        st.error(f"❌ Square off order failed: {e}. Position remains OPEN on broker!")

    # ==============================================================================
    # Equity Curve and Daily Net P&L Charts
    # ==============================================================================
    if not real_trades.empty:
        ch1, ch2, ch3 = st.columns(3)
        with ch1:
            st.subheader("Equity Curve")
            time_col = "exit_time" if "exit_time" in real_trades.columns else ("entry_time" if "entry_time" in real_trades.columns else None)
            if time_col is not None and not real_trades.empty:
                sort_cols = [c for c in [time_col, "entry_time", "id"] if c in real_trades.columns]
                trades_chrono = real_trades.sort_values(sort_cols, ascending=True).copy()
                dt_series = pd.to_datetime(trades_chrono[time_col], errors="coerce")
                cum_eq = capital + trades_chrono["net_pnl"].fillna(0.0).cumsum()

                first_dt = pd.to_datetime(
                    trades_chrono["entry_time"].iloc[0] if "entry_time" in trades_chrono.columns else dt_series.iloc[0],
                    errors="coerce"
                )
                if pd.isna(first_dt):
                    first_dt = dt_series.dropna().iloc[0] if not dt_series.dropna().empty else None

                if first_dt is not None:
                    start_dt = first_dt - pd.Timedelta(minutes=1)
                    idx_times = [start_dt] + list(dt_series)
                    eq_vals = [capital] + list(cum_eq.values)
                else:
                    idx_times = list(dt_series)
                    eq_vals = list(cum_eq.values)

                eq_df = pd.DataFrame({"Equity (₹)": eq_vals}, index=pd.to_datetime(idx_times))
                eq_df = eq_df[~eq_df.index.duplicated(keep="last")]
                st.line_chart(eq_df["Equity (₹)"])
            else:
                eq = pd.concat([pd.Series([capital]), capital + real_trades.sort_values("id")["net_pnl"].cumsum()], ignore_index=True)
                st.line_chart(eq.rename("Equity (₹)"))

        with ch2:
            st.subheader("Daily Net P&L")
            if "session_date" in real_trades.columns:
                daily_pnl = real_trades.groupby("session_date")["net_pnl"].sum()
                st.bar_chart(daily_pnl)
            elif "exit_time" in real_trades.columns:
                real_trades["day"] = pd.to_datetime(real_trades["exit_time"]).dt.date
                daily_pnl = real_trades.groupby("day")["net_pnl"].sum()
                st.bar_chart(daily_pnl)

        with ch3:
            st.subheader("Monthly Net P&L")
            date_src = real_trades["session_date"] if "session_date" in real_trades.columns else (real_trades["exit_time"] if "exit_time" in real_trades.columns else None)
            if date_src is not None:
                dt = pd.to_datetime(date_src.astype(str).str.slice(0, 10), errors="coerce")
                m_df = real_trades.assign(
                    month_key=dt.dt.strftime("%Y-%m"),
                    month_label=dt.dt.strftime("%b %Y")
                ).dropna(subset=["month_key"])
                if not m_df.empty:
                    monthly_pnl = m_df.groupby(["month_key", "month_label"])["net_pnl"].sum().reset_index()
                    monthly_pnl = monthly_pnl.sort_values("month_key").set_index("month_label")["net_pnl"]
                    st.bar_chart(monthly_pnl)

        import sqlite3
        db_oi_file = PROJECT_ROOT / "data" / "backtest.db"
        oi_conn = None
        if os.path.exists(db_oi_file):
            try:
                oi_conn = sqlite3.connect(db_oi_file)
            except Exception:
                oi_conn = None
        oi_cur = oi_conn.cursor() if oi_conn else None

        c_ts_map = {}
        if candles_df is not None and not candles_df.empty and "timestamp" in candles_df.columns:
            for _, c_row in candles_df.iterrows():
                ts_key = str(c_row["timestamp"])[:19]
                val = c_row.get("ltp", c_row.get("close"))
                if val is not None and pd.notna(val):
                    c_ts_map[ts_key] = float(val)

        underlying_name = str(inst_cfg.get("underlying") or "NIFTY").strip()
        def get_trade_instrument_and_opt_type(row):
            # 1. Resolve active constructed instrument name
            sym = str(row.get("symbol") or "").strip()
            if not sym or sym.lower() in ("none", "nan", ""):
                sym = str(active_instrument or inst_cfg.get("tradingsymbol") or inst_cfg.get("symbol") or underlying_name or "").strip()

            cfg_sym = str(inst_cfg.get("tradingsymbol") or inst_cfg.get("symbol") or "").strip()
            cfg_eq = str(inst_cfg.get("equity_name") or active_instrument or "").strip()

            if sym in ("NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY"):
                if cfg_sym and cfg_sym not in ("NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY") and re.search(r"(?:\d+[\s\-_]?|\b)(CE|PE)$", cfg_sym.upper()):
                    sym = cfg_sym
                elif cfg_eq and re.search(r"(?:\d+[\s\-_]?|\b)(CE|PE)$", cfg_eq.upper()) and "OIPulse" not in cfg_eq:
                    sym = cfg_eq

            # 2. Resolve Index-LTP from oi_strength table
            idx_ltp = np.nan
            for k in ("index_ltp", "Index-LTP", "index_price"):
                if k in row and pd.notna(row[k]):
                    try:
                        idx_ltp = round(float(row[k]), 2)
                        break
                    except Exception:
                        pass

            if pd.isna(idx_ltp):
                e_ts = row.get("entry_time") or row.get("signal_time")
                if e_ts and pd.notna(e_ts):
                    try:
                        dt = pd.to_datetime(e_ts)
                        d_str = dt.strftime("%d-%m-%Y")
                        t_str = dt.strftime("%H:%M:%S")

                        if oi_cur:
                            row_is_sensex_l = sym.upper().startswith("SENSEX") or underlying_name.upper() == "SENSEX"
                            q_tbl_l = "oi_strength_sensex" if row_is_sensex_l else "oi_strength"
                            q_ltp_l = "CAST(LTP AS REAL) >= 50000.0" if row_is_sensex_l else "CAST(LTP AS REAL) >= 10000.0 AND CAST(LTP AS REAL) <= 45000.0"
                            oi_cur.execute("SELECT name FROM sqlite_master WHERE type='table' AND name=?", (q_tbl_l,))
                            if oi_cur.fetchone():
                                oi_cur.execute(f"SELECT LTP FROM {q_tbl_l} WHERE Date = ? AND Time = ? AND {q_ltp_l} LIMIT 1", (d_str, t_str))
                                r_ltp = oi_cur.fetchone()
                                if not r_ltp:
                                    oi_cur.execute(f"SELECT LTP FROM {q_tbl_l} WHERE Date = ? AND Time <= ? AND {q_ltp_l} ORDER BY Time DESC LIMIT 1", (d_str, t_str))
                                    r_ltp = oi_cur.fetchone()
                                if not r_ltp:
                                    oi_cur.execute(f"SELECT LTP FROM {q_tbl_l} WHERE Date = ? AND Time >= ? AND {q_ltp_l} ORDER BY Time ASC LIMIT 1", (d_str, t_str))
                                    r_ltp = oi_cur.fetchone()
                                if r_ltp and r_ltp[0] is not None:
                                    idx_ltp = round(float(r_ltp[0]), 2)
                    except Exception:
                        pass

                    if pd.isna(idx_ltp):
                        ts_k = str(e_ts)[:19]
                        if ts_k in c_ts_map:
                            idx_ltp = round(c_ts_map[ts_k], 2)

            # 3. Resolve Option Type (CE or PE)
            opt_t = ""
            for k in ("opt_type", "option_type", "Option Type"):
                if k in row and pd.notna(row[k]) and str(row[k]).strip() and str(row[k]).strip().lower() != "none":
                    opt_t = str(row[k]).strip().upper()
                    break

            if not opt_t or opt_t == "-":
                sym_upper = sym.upper()
                m_sym = re.search(r"(?:^|[_\-\s\d])(CE|PE)$", sym_upper) or re.search(r"\b(CE|PE)\b", sym_upper)
                if m_sym:
                    opt_t = m_sym.group(1)
                elif sym in (underlying_name, "NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY"):
                    cfg_opt = str(inst_cfg.get("option_type") or "").upper()
                    cfg_eq_upper = cfg_eq.upper()
                    m_eq = re.search(r"(?:\d+[\s\-_]?|\b)(CE|PE)$", cfg_eq_upper)
                    if "CE" in cfg_opt:
                        opt_t = "CE"
                    elif "PE" in cfg_opt:
                        opt_t = "PE"
                    elif m_eq:
                        opt_t = m_eq.group(1)
                    else:
                        opt_t = "-"
                else:
                    opt_t = "-"

            return pd.Series([sym, idx_ltp, opt_t], index=["Instrument", "Index-LTP", "Option Type"])

        if not real_trades.empty:
            real_trades[["Instrument", "Index-LTP", "Option Type"]] = real_trades.apply(get_trade_instrument_and_opt_type, axis=1)
        if not trades.empty:
            trades[["Instrument", "Index-LTP", "Option Type"]] = trades.apply(get_trade_instrument_and_opt_type, axis=1)

        if oi_conn:
            try:
                oi_conn.close()
            except Exception:
                pass

        # Breakdowns
        b1, b2, b3 = st.columns(3)
        with b1:
            st.subheader("By Exit Reason")
            if not real_trades.empty and "exit_reason" in real_trades.columns and real_trades["exit_reason"].dropna().nunique() > 0:
                by_exit = real_trades.groupby("exit_reason")["net_pnl"].agg(
                    Trades="count", Net_PnL="sum", Avg_Trade="mean"
                ).round(2)
                st.dataframe(by_exit, width="stretch")
            else:
                empty_exit = pd.DataFrame(columns=["Trades", "Net_PnL", "Avg_Trade"])
                empty_exit.index.name = "exit_reason"
                st.dataframe(empty_exit, width="stretch")

        with b2:
            st.subheader("Option Type PE: By Exit Reason")
            pe_trades = real_trades[real_trades["Option Type"].astype(str).str.upper() == "PE"] if "Option Type" in real_trades.columns else pd.DataFrame()
            if not pe_trades.empty and "exit_reason" in pe_trades.columns and pe_trades["exit_reason"].dropna().nunique() > 0:
                by_exit_pe = pe_trades.groupby("exit_reason")["net_pnl"].agg(
                    Trades="count", Net_PnL="sum", Avg_Trade="mean"
                ).round(2)
                st.dataframe(by_exit_pe, width="stretch")
            else:
                empty_pe = pd.DataFrame(columns=["Trades", "Net_PnL", "Avg_Trade"])
                empty_pe.index.name = "exit_reason"
                st.dataframe(empty_pe, width="stretch")

        with b3:
            st.subheader("Option Type CE: By Exit Reason")
            ce_trades = real_trades[real_trades["Option Type"].astype(str).str.upper() == "CE"] if "Option Type" in real_trades.columns else pd.DataFrame()
            if not ce_trades.empty and "exit_reason" in ce_trades.columns and ce_trades["exit_reason"].dropna().nunique() > 0:
                by_exit_ce = ce_trades.groupby("exit_reason")["net_pnl"].agg(
                    Trades="count", Net_PnL="sum", Avg_Trade="mean"
                ).round(2)
                st.dataframe(by_exit_ce, width="stretch")
            else:
                empty_ce = pd.DataFrame(columns=["Trades", "Net_PnL", "Avg_Trade"])
                empty_ce.index.name = "exit_reason"
                st.dataframe(empty_ce, width="stretch")

    # ==============================================================================
    # Trade Audit Trail (All Executions)
    # ==============================================================================
    st.markdown("---")
    st.subheader("Trade Audit Trail (All Executions)")

    if not trades.empty:
        df_trail = trades.copy()

        # Format Calculated_Score and Margin used
        if "score" in df_trail.columns and "Calculated_Score" not in df_trail.columns:
            df_trail["Calculated_Score"] = df_trail["score"]
        if "quantity" in df_trail.columns and "entry_price" in df_trail.columns:
            df_trail["Margin used"] = (df_trail["quantity"] * df_trail["entry_price"]).round(2)

        # Peak gain calculation
        if "peak_gain_pct" in df_trail.columns:
            df_trail["peak_gain"] = df_trail.apply(
                lambda r: f"{int(float(r['peak_gain_pct']) // 5) * 5}% (+{float(r['peak_gain_pct']):.1f}%)"
                if float(r.get("peak_gain_pct", 0.0) or 0.0) >= 5.0
                else f"0% (+{float(r.get('peak_gain_pct', 0.0) or 0.0):.1f}%)",
                axis=1,
            )
        else:
            df_trail["peak_gain"] = "0% (+0.0%)"

        # Slabs 5%, 10%, 15%, 20%, 25%, 30%
        slabs = [5, 10, 15, 20, 25, 30]
        slab_cols = [f"{s}%" for s in slabs]
        for c in slab_cols:
            df_trail[c] = "-"

        for idx, r_tr in df_trail.iterrows():
            if str(r_tr.get("status")) == "NO_TRADE":
                continue
            pk = float(r_tr.get("peak_gain_pct", 0.0) or 0.0)
            sc = int(r_tr.get("score", 0) or 0)
            sc_str = f"+{sc}" if sc > 0 else str(sc)
            for s, c_name in zip(slabs, slab_cols):
                if pk >= s:
                    df_trail.at[idx, c_name] = sc_str

        # Format Trade id column for presentation (e.g. Trade id-5000)
        def format_trade_id_display(r):
            tid = r.get("trade_id")
            s_date = str(r.get("session_date") or str(r.get("entry_time", ""))[:10])
            side = str(r.get("side", ""))
            if str(r.get("status")) == "NO_TRADE" or side == "No Trade":
                return f"No Trade ({s_date})"
            return f"Trade id-{tid}"

        df_trail["Display_ID"] = df_trail.apply(format_trade_id_display, axis=1)

        # Calculate progressive Current Capital (Starting Capital + Cumulative Net P&L till date)
        if not df_trail.empty and "net_pnl" in df_trail.columns:
            if active_open_trade is not None and "status" in df_trail.columns:
                df_trail.loc[df_trail["status"] == "ACTIVE", "net_pnl"] = round(open_pnl, 2)
            sort_cols = [c for c in ["session_date", "entry_time", "id"] if c in df_trail.columns]
            if sort_cols:
                df_chrono = df_trail.sort_values(sort_cols, ascending=True)
            else:
                df_chrono = df_trail.sort_index(ascending=True)
            running_cum_pnl = df_chrono["net_pnl"].fillna(0.0).cumsum()
            df_trail.loc[df_chrono.index, "Current Capital"] = (starting_capital + running_cum_pnl).round(2)
        else:
            df_trail["Current Capital"] = starting_capital

        # Compute 'day' and 'Nifty_Expiry'
        from app.reporting.audit_trail_reporter import (
            compute_trade_day_and_nifty_expiry,
            get_oi_pulse_daily_summary,
            get_studio_connection_timeline,
        )
        days_list = []
        nifty_exp_list = []
        for _, r_row in df_trail.iterrows():
            d_val, exp_val = compute_trade_day_and_nifty_expiry(
                r_row.get("entry_time"), session_date_val=r_row.get("session_date")
            )
            days_list.append(d_val)
            nifty_exp_list.append(exp_val)
        df_trail["day"] = days_list
        df_trail["Nifty_Expiry"] = nifty_exp_list

        cols_wanted = [
            "Display_ID", "Instrument", "Index-LTP", "day", "Nifty_Expiry", "session_date", "entry_time", "exit_time",
            "quantity", "entry_price", "exit_price", "stop_loss", "target", "exit_reason",
            "Margin used", "peak_gain", "gross_pnl", "charges", "net_pnl", "Current Capital", "status",
            "Option Type", "side", "regime", "Calculated_Score",
            "5%", "10%", "15%", "20%", "25%", "30%",
        ]
        display_cols = [c for c in cols_wanted if c in df_trail.columns]

        # Row highlighting logic: Highlight active records alone with colors!
        def highlight_active_rows(row):
            st_val = str(row.get("status", "")).upper()
            sd_val = str(row.get("side", "")).upper()
            if st_val == "ACTIVE":
                if "LONG" in sd_val or "BUY" in sd_val:
                    return ["background-color: rgba(0, 230, 118, 0.35); color: #00e676; font-weight: 700; border-left: 5px solid #00e676;"] * len(row)
                else:
                    return ["background-color: rgba(255, 82, 82, 0.35); color: #ff5252; font-weight: 700; border-left: 5px solid #ff5252;"] * len(row)
            elif st_val == "NO_TRADE" or "NO TRADE" in sd_val:
                return ["color: #888888; font-style: italic; background-color: rgba(255, 255, 255, 0.02);"] * len(row)
            return [""] * len(row)

        format_dict = {
            "entry_price": "₹{:.2f}",
            "exit_price": "₹{:.2f}",
            "gross_pnl": "₹{:+,.2f}",
            "charges": "₹{:.2f}",
            "net_pnl": "₹{:+,.2f}",
            "Current Capital": "₹{:,.2f}",
            "Margin used": "₹{:,.2f}",
            "stop_loss": "₹{:.2f}",
            "target": "₹{:.2f}",
            "Index-LTP": "{:.2f}",
        }
        styled_trail = df_trail[display_cols].style.apply(highlight_active_rows, axis=1).format(format_dict, na_rep="-")

        st.dataframe(
            styled_trail,
            width="stretch",
            hide_index=True,
            column_config={
                "Display_ID": st.column_config.TextColumn("Trade Identifier", help="Daily live trade run identifier mapped to Strategy Name"),
                "day": st.column_config.TextColumn("day", help="Weekday name of trade entry (e.g. Monday, Tuesday...)"),
                "Nifty_Expiry": st.column_config.TextColumn("Nifty_Expiry", help="NIFTY Expiry day indicator (yes/no). Weekly Tuesday expiry; if Tuesday is an exchange holiday, preponed to Monday."),
                "Instrument": st.column_config.TextColumn("Instrument", help="Active constructed instrument / contract symbol (option chain name)"),
                "Index-LTP": st.column_config.NumberColumn("Index-LTP", help="Underlying Index LTP from oi_strength table at trade entry (used to validate constructed option strike)", format="%.2f"),
                "Option Type": st.column_config.TextColumn("Option Type", help="Option contract type: CE (Call) or PE (Put)"),
                "Current Capital": st.column_config.NumberColumn(
                    "Current Capital",
                    help=f"Current Capital till date = Starting Capital (₹{starting_capital:,.2f}) + Cumulative Net P&L",
                    format="₹%.2f",
                ),
                "session_date": st.column_config.TextColumn("Session Date"),
                "status": st.column_config.TextColumn("Status", help="ACTIVE (Open), CLOSED, or NO_TRADE"),
                "Margin used": st.column_config.TextColumn("Margin used", help="Margin used per trade = Quantity × Entry Price"),
                "peak_gain": st.column_config.TextColumn("peak_gain", help="Crossed profit slab reached before reversing to exit / Stop."),
            },
        )

        # ==============================================================================
        # Trade Audit Trail-2 (Candle Progression: C1 to C360)
        # Dynamic Auto-Increment Population for each 1m/3m/5m candle at live market
        # ==============================================================================
        st.markdown("---")
        st.subheader("Trade Audit Trail-2 (Candle Progression: C1 to C360)")
        st.caption(
            "Candle-by-candle multi-factor confluence score and percentage gain from entry until exit. "
            "Format: Score(Gain%) e.g. +5(+10.0%), +4(+1.3%). "
            "Auto-increments for each 1m/3m candle in real time; active records highlighted in color."
        )

        c_cols = [f"C{i}" for i in range(1, 361)]
        c_data = {col: ["-"] * len(df_trail) for col in c_cols}

        for row_i, (_, r_tr) in enumerate(df_trail.iterrows()):
            if str(r_tr.get("status")) == "NO_TRADE":
                continue

            e_str = str(r_tr.get("entry_time", ""))
            x_str = str(r_tr.get("exit_time", ""))
            e_p = float(r_tr.get("entry_price", 0.0) or 0.0)
            side = str(r_tr.get("side", "LONG")).upper()
            tr_status = str(r_tr.get("status", "CLOSED")).upper()

            candles_matched = []
            if scored_candles is not None and not scored_candles.empty and e_str:
                try:
                    e_dt = pd.to_datetime(e_str)
                    if e_dt.tzinfo is not None:
                        e_dt = e_dt.tz_localize(None)

                    # Match candles after entry_time
                    m = scored_candles["timestamp"] >= e_dt
                    if tr_status == "CLOSED" and x_str:
                        x_dt = pd.to_datetime(x_str)
                        if x_dt.tzinfo is not None:
                            x_dt = x_dt.tz_localize(None)
                        m = m & (scored_candles["timestamp"] <= x_dt)

                    sub_candles = scored_candles[m]
                    if not sub_candles.empty:
                        candles_matched = sub_candles.to_dict("records")
                except Exception as ex:
                    logger.debug("Candle match error for trade %s: %s", r_tr.get("trade_id"), ex)

            if candles_matched:
                for k, c_row in enumerate(candles_matched[:360]):
                    c_close = float(c_row.get("close", e_p))
                    c_score = int(c_row.get("consensus_score", r_tr.get("score", 0)))
                    sc_str = f"+{c_score}" if c_score > 0 else str(c_score)
                    if e_p > 0:
                        if "LONG" in side or "BUY" in side:
                            pct = round((c_close - e_p) / e_p * 100.0, 1)
                        else:
                            pct = round((e_p - c_close) / e_p * 100.0, 1)
                    else:
                        pct = 0.0
                    pct_str = f"+{pct:.1f}%" if pct >= 0 else f"{pct:.1f}%"
                    c_data[f"C{k+1}"][row_i] = f"{sc_str}({pct_str})"
            else:
                # Fallback synthesized progression based on peak gain and entry score
                pk_val = float(r_tr.get("peak_gain_pct", 0.0) or 0.0)
                sc_val = int(r_tr.get("score", 0) or 0)
                sc_txt = f"+{sc_val}" if sc_val > 0 else str(sc_val)
                steps = min(10, max(1, int(pk_val // 1.5))) if pk_val > 0 else 1
                for k in range(steps):
                    pct_step = round((k + 1) * (pk_val / max(1, steps)), 1)
                    c_data[f"C{k+1}"][row_i] = f"{sc_txt}(+{pct_step}%)"

        c_df = pd.DataFrame(c_data, index=df_trail.index)
        base_cols_2 = [c for c in display_cols if c in df_trail.columns]
        trades_2 = pd.concat([df_trail[base_cols_2], c_df], axis=1)

        col_a, col_b = st.columns([3, 1])
        with col_b:
            st.download_button(
                label="📥 Export Trail-2 CSV",
                data=trades_2.to_csv(index=False).encode("utf-8"),
                file_name=f"live_trade_audit_trail_2_{selected_strat}.csv",
                mime="text/csv",
                key="dl_trade_audit_trail_2_live",
                width="stretch",
            )

        styled_trail_2 = trades_2.style.apply(highlight_active_rows, axis=1)
        st.dataframe(
            styled_trail_2,
            width="stretch",
            hide_index=True,
            column_config={
                "Display_ID": st.column_config.TextColumn("Trade Identifier", help="Daily live trade run identifier mapped to Strategy Name"),
                "day": st.column_config.TextColumn("day", help="Weekday name of trade entry (e.g. Monday, Tuesday...)"),
                "Nifty_Expiry": st.column_config.TextColumn("Nifty_Expiry", help="NIFTY Expiry day indicator (yes/no). Weekly Tuesday expiry; if Tuesday is an exchange holiday, preponed to Monday."),
                "Instrument": st.column_config.TextColumn("Instrument", help="Active constructed instrument / contract symbol (option chain name)"),
                "Index-LTP": st.column_config.NumberColumn("Index-LTP", help="Underlying Index LTP from oi_strength table at trade entry (used to validate constructed option strike)", format="%.2f"),
                "Option Type": st.column_config.TextColumn("Option Type", help="Option contract type: CE (Call) or PE (Put)"),
                "Current Capital": st.column_config.NumberColumn(
                    "Current Capital",
                    help=f"Current Capital till date = Starting Capital (₹{capital:,.2f}) + Cumulative Net P&L",
                    format="₹%.2f",
                ),
            },
        )

        # ==============================================================================
        # 1. OI Pulse Daily Data Capture Report
        # ==============================================================================
        st.markdown("---")
        st.subheader("📊 OI Pulse Daily Data Capture Report")
        st.caption("Daily record counts captured in SQLite `oi_strength` database with weekday and NIFTY expiry day indicators.")

        df_oi_summary_live = get_oi_pulse_daily_summary(
            db_path="data/backtest.db",
            date_from=strat_from if strat_from else None,
            date_to=strat_to if strat_to else None,
            underlying=underlying_name,
        )

        if not df_oi_summary_live.empty:
            col_oi1, col_oi2 = st.columns([3, 1])
            with col_oi1:
                st.caption(f"Showing **{len(df_oi_summary_live)} trading day(s)** captured within strategy evaluation range.")
            with col_oi2:
                st.download_button(
                    label="📥 Export OI Pulse Summary CSV",
                    data=df_oi_summary_live.to_csv(index=False).encode("utf-8"),
                    file_name=f"oi_pulse_daily_summary_live_{selected_strat}.csv",
                    mime="text/csv",
                    key="dl_oi_pulse_summary_live",
                    use_container_width=True,
                )
            st.dataframe(
                df_oi_summary_live,
                width="stretch",
                hide_index=True,
                column_config={
                    "Date": st.column_config.TextColumn("Date", help="Trading date (DD-MM-YYYY)"),
                    "Day": st.column_config.TextColumn("Day", help="Weekday name"),
                    "Nifty_Expiry": st.column_config.TextColumn(
                        "Nifty_Expiry",
                        help="NIFTY Expiry day indicator (yes/no). Tuesday normal weekly expiry; if Tuesday is NSE holiday, Monday is expiry.",
                    ),
                    "rows_captured": st.column_config.NumberColumn(
                        "Rows Captured",
                        help="Total discrete 1-minute OI pulse readings recorded for the date",
                        format="%d",
                    ),
                    "start_time": st.column_config.TextColumn("First Time", help="Earliest timestamp recorded"),
                    "end_time": st.column_config.TextColumn("Last Time", help="Latest timestamp recorded"),
                },
            )
        else:
            st.info("No OI Pulse data found for the selected date range.")

        # ==============================================================================
        # 2. Live Studio Connection & Operational Status Timeline Report
        # ==============================================================================
        st.markdown("---")
        st.subheader("📡 Live Studio Connection & Operational Status Timeline")
        st.caption("Historical & real-time log of when Live Studio was in Standby, Connected, or Disconnected for this strategy.")

        df_conn_timeline_live = get_studio_connection_timeline(
            strategy_name=selected_strat,
            date_from=strat_from if strat_from else None,
            date_to=strat_to if strat_to else None,
            studio_type="Live Studio",
        )

        if not df_conn_timeline_live.empty:
            col_c1, col_c2 = st.columns([3, 1])
            with col_c1:
                st.caption(f"Timeline intervals for strategy **`{selected_strat}`** ({len(df_conn_timeline_live)} entries).")
            with col_c2:
                st.download_button(
                    label="📥 Export Connection Status CSV",
                    data=df_conn_timeline_live.to_csv(index=False).encode("utf-8"),
                    file_name=f"live_studio_connection_timeline_{selected_strat}.csv",
                    mime="text/csv",
                    key="dl_live_studio_connection_timeline",
                    use_container_width=True,
                )
            st.dataframe(
                df_conn_timeline_live,
                width="stretch",
                hide_index=True,
                column_config={
                    "Date": st.column_config.TextColumn("Date"),
                    "Studio": st.column_config.TextColumn("Studio"),
                    "Strategy": st.column_config.TextColumn("Strategy"),
                    "From": st.column_config.TextColumn("From", help="Start time of status"),
                    "To": st.column_config.TextColumn("To", help="End time of status"),
                    "Status": st.column_config.TextColumn("Status", help="STANDBY / CONNECTED / DISCONNECTED"),
                    "Duration": st.column_config.TextColumn("Duration"),
                    "Details": st.column_config.TextColumn("Activity Details"),
                },
            )
        else:
            st.info(f"No connection log entries found for strategy `{selected_strat}`.")

    else:
        st.info(f"No live trades recorded yet for strategy `{selected_strat}` within the previous one month.")

    # ---------------- 2-Second Live Auto Refresh Loop ----------------
    if is_live_running:
        record_terminal_heartbeat(
            terminal_type="live",
            broker=gw_display_name,
            strategy=selected_strat,
            is_running=True,
            pnl=float(st.session_state.get("live_current_total_pnl", 0.0)),
            details="Active live execution loop",
        )
        _time.sleep(2.0)
        st.rerun()
    elif st.session_state.get("live_standby_ticker_refresh", True):
        # Auto-refresh Standby Ticker & Option Tick LTP every 3 seconds during market hours
        if is_mkt_open:
            record_terminal_heartbeat(
                terminal_type="live",
                broker=gw_display_name,
                strategy=selected_strat,
                is_running=False,
                pnl=float(st.session_state.get("live_current_total_pnl", 0.0)),
                details="Standby ticker monitor",
            )
            _time.sleep(3.0)
            st.rerun()


if __name__ == "__main__":
    st.set_page_config(
        page_title="Live Trading Terminal",
        page_icon="⚡",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    render_live_trade_module()

import logging
import os
import sys
import time as _time
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional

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
from app.gateways.gateway_factory import get_gateway
from app.monitoring.audit_logger import log_audit_event, record_session_visit
from app.strategy.custom_strategy import (
    CustomStrategyConfig,
    calculate_custom_indicators,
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
    send_live_trade_connected_alert,
    send_live_trade_disconnected_alert,
    send_standby_summary_alert,
    get_terminal_state,
    update_terminal_state,
    format_duration,
)
from app.monitoring.terminal_heartbeat import (
    record_terminal_heartbeat,
    update_browser_tab_title,
)
from app.ui.paper_trade_app import (
    build_indicator_detail_texts,
    build_score_details_html,
    get_completed_signal_candles,
    render_html_block,
    render_paper_trade_hud_and_watchtower,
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


MIN_OPTION_LONG_SCORE = 6  # PE/CE Long trades strictly require Total Score > +6 (i.e. >= +7)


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
    - Strictly requires latest_score > min_long_score (+6) and latest_score >= long_th.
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
    import app.ui.paper_trade_app as _pt_mod
    if getattr(_cs_mod, "_VOL_FIX_VERSION", None) != "20261202_v8":
        importlib.reload(_vol_mod)
        importlib.reload(_hma_mod)
        importlib.reload(_cs_mod)
        _cs_mod._VOL_FIX_VERSION = "20261202_v8"
        importlib.reload(_oir_mod)
        importlib.reload(_kg_mod)
        importlib.reload(_ag_mod)
        importlib.reload(_gf_mod)
        importlib.reload(_pt_mod)
        _gf_mod.KotakGateway = _kg_mod.KotakGateway
        _gf_mod.AngelOneGateway = _ag_mod.AngelOneGateway
        _gf_mod._GATEWAY_INSTANCES.clear()

    env_default = os.getenv("LIVE_DEFAULT_BROKER", os.getenv("DEFAULT_BROKER", "ANGEL")).upper()
    if "KOTAK" in env_default:
        default_broker_label = "🔵 Kotak Neo Live API"
    elif "UPSTOX" in env_default:
        default_broker_label = "🟢 Upstox Pro v2"
    else:
        default_broker_label = "🔴 Angel One SmartAPI"
    selected_broker_label = st.session_state.get("live_selected_broker", default_broker_label)
    broker_key = "KOTAK" if "KOTAK" in selected_broker_label.upper() else ("ANGELONE" if "ANGEL" in selected_broker_label.upper() else "UPSTOX")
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
    st.sidebar.caption(f"{gw.get_connection_info().get('gateway', 'Broker API')} Algorithmic Execution Terminal")

    st.sidebar.markdown("### 🎯 Strategy Filter")
    saved_strats = list_strategy_names()
    db_strats = live_db.get_all_strategy_names()
    all_strats = sorted(list(set(saved_strats + db_strats)))
    if not all_strats:
        all_strats = ["ADX", "EMA_RSI_MACD_Balanced"]

    if "live_selected_strategy" not in st.session_state or st.session_state.live_selected_strategy not in all_strats:
        st.session_state.live_selected_strategy = "Rolling+50" if "Rolling+50" in all_strats else ("ADX" if "ADX" in all_strats else all_strats[0])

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
    st.sidebar.markdown("### 🏦 Broker Gateway")
    supported_brokers = ["🔵 Kotak Neo Live API", "🔴 Angel One SmartAPI", "🟢 Upstox Pro v2"]
    current_idx = 0
    for idx, b_name in enumerate(supported_brokers):
        if (broker_key == "KOTAK" and "KOTAK" in b_name) or (broker_key == "ANGELONE" and "ANGEL" in b_name) or (broker_key == "UPSTOX" and "UPSTOX" in b_name):
            current_idx = idx
            break

    chosen_broker = st.sidebar.selectbox(
        "Select Broker Gateway",
        supported_brokers,
        index=current_idx,
        key="live_broker_choice_select",
        help="Choose the live execution broker. Strategy indicators, OI Pulse strike resolver, risk checks, and trade logs run identically on all brokers.",
    )
    if chosen_broker != selected_broker_label:
        st.session_state.live_selected_broker = chosen_broker
        st.rerun()

    # Auto-authenticate session if credentials exist in .env and session not yet active
    auto_auth_key = f"live_auto_auth_attempted_{broker_key}"
    if not gw.is_connected() and not st.session_state.get(auto_auth_key, False):
        st.session_state[auto_auth_key] = True
        try:
            gw.ensure_authenticated()
        except Exception as _auth_ex:
            logger.debug("Live auto-auth attempt for %s notice: %s", broker_key, _auth_ex)

    gw_info = gw.get_connection_info()
    gw_display_name = gw_info.get("gateway", "Broker API")
    broker_bal = None
    if gw.is_connected():
        try:
            broker_bal = gw.get_balance()
        except Exception as ex:
            logger.debug("Failed to query %s live balance: %s", gw_display_name, ex)

    if gw_info.get("connected"):
        margin_preview = f" (Margin: ₹{broker_bal.available_margin:,.0f})" if broker_bal and broker_bal.available_margin > 0 else ""
        st.sidebar.success(f"**{gw_display_name}**: Connected & Ready ({gw_info.get('latency_ms', 32)}ms{margin_preview})")
        if broker_bal and broker_bal.available_margin > 0:
            st.sidebar.caption(f"💰 **Master ({gw_info.get('client_id')})**: ₹{broker_bal.available_margin:,.2f}")

        # Account 2 (Child Copy Trading) status card
        copy_meta = gw_info.get("copy_trading", {})
        if copy_meta.get("enabled"):
            ip_caption = f" | **IP**: `{gw_info.get('client_public_ip')}`" if gw_info.get("client_public_ip") else ""
            if copy_meta.get("connected"):
                c_bal = gw.get_child_balance() if hasattr(gw, "get_child_balance") else None
                c_margin_str = f"₹{c_bal.available_margin:,.2f}" if c_bal and c_bal.available_margin > 0 else "Connected"
                st.sidebar.info(f"⚡ **Copy Trading (Child 1)**: Active\n\n👤 **{copy_meta.get('child_name')}** (`{copy_meta.get('child_client_id')}`)\n\n💰 **Margin**: {c_margin_str} | **Scale**: {copy_meta.get('multiplier', 1.0)}x{ip_caption}")
                if copy_meta.get("last_error"):
                    st.sidebar.error(f"⚠️ Child Last Error: {copy_meta.get('last_error')}")
            else:
                st.sidebar.warning(f"⚡ **Copy Trading (Child 1)**: Awaiting 2FA / Disconnected\n\n👤 **{copy_meta.get('child_name')}** (`{copy_meta.get('child_client_id')}`){ip_caption}")
                if copy_meta.get("last_error"):
                    st.sidebar.error(f"⚠️ Child Last Error: {copy_meta.get('last_error')}")
                if st.sidebar.button("🔐 Authenticate Child Account 2FA", use_container_width=True, key="btn_auth_child_now"):
                    with st.sidebar:
                        with st.spinner("Authenticating Child Account 2FA..."):
                            if hasattr(gw, "login_child") and gw.login_child():
                                st.success("✅ Child Account Authenticated!")
                                st.rerun()
                            else:
                                st.error("❌ Child 2FA Failed. Verify ANGEL_CHILD1_* in .env")
    else:
        st.sidebar.warning(f"**{gw_display_name}**: Standby / Awaiting 2FA (Click 'Re-authenticate 2FA' below to connect)")

    if not is_live_running:
        st.sidebar.checkbox(
            "🔄 Auto-Refresh Ticker (3s)",
            value=True,
            key="live_standby_ticker_refresh",
            help="Continuously refreshes live Option Tick (LTP) and consensus scanner metrics even in Standby mode.",
        )

    is_broker_active = bool(gw.is_connected() or gw_info.get("connected"))
    if is_live_running:
        prev_broker_stat = st.session_state.get("live_prev_broker_stat")
        last_disc_alert = float(st.session_state.get("last_wa_broker_disconnect_ts", 0.0) or 0.0)
        curr_now_sec = _time.time()
        if prev_broker_stat is True and not is_broker_active and (curr_now_sec - last_disc_alert >= 300.0):
            send_live_trade_disconnected_alert(
                gateway=gw_display_name,
                strategy=selected_strat,
                disconnected_time=datetime.now().strftime("%H:%M:%S"),
                reason="Broker API connection dropped or session token invalidated",
                phone=st.session_state.get("wa_phone"),
                api_key=st.session_state.get("wa_apikey"),
                provider=st.session_state.get("wa_prov"),
            )
            st.session_state["last_wa_broker_disconnect_ts"] = curr_now_sec
        st.session_state.live_prev_broker_stat = is_broker_active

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

    if st.sidebar.button(f"🔐 Re-authenticate {gw.gateway_name} 2FA", use_container_width=True, help=f"Refreshes 2FA TOTP session token with {gw_display_name}"):
        with st.sidebar:
            with st.spinner(f"Connecting to {gw_display_name} 2FA..."):
                if gw.login():
                    child_info_msg = ""
                    if getattr(gw, "copy_enabled", False):
                        if gw.is_child_connected():
                            child_info_msg = f" & Copy Account 2 ({gw.child_client_code})"
                    st.success(f"✅ {gw_display_name} Authenticated{child_info_msg}!")
                    st.rerun()
                else:
                    st.error(f"❌ 2FA Login failed. Verify {gw.gateway_name} credentials in .env")

    # Dynamic product choices based on broker
    if broker_key == "ANGELONE":
        prod_options = [
            "BO (ROBO Single Bracket Order - All 3 in 1: Entry, SL, Target)",
            "CF (Carry Forward - Regular Order)",
            "INTRADAY (MIS)",
        ]
        curr_gw_prod = getattr(gw, "default_product", "BO")
        def_idx = 0 if curr_gw_prod == "BO" else (1 if curr_gw_prod == "CARRYFORWARD" else 2)
        prod_sel = st.sidebar.selectbox(
            "🏷️ Angel One Order Mode / Product",
            prod_options,
            index=def_idx,
            help="Select 'BO (ROBO Single Bracket Order)' to submit Entry, Stop Loss, and Target together in 1 single order, with dynamic trailing SL and milestone target modification.",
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

    with st.sidebar.expander("💼 Account Capital Settings", expanded=False):
        cap_val = float(risk_cfg.get("capital", 100_000.0) or 100_000.0)
        custom_cap = st.number_input(
            "Starting Capital (₹)",
            min_value=1000.0,
            max_value=10_000_000.0,
            value=cap_val,
            step=10000.0,
            key="live_strat_capital_input",
            help="Starting capital for Day-1 baseline calculations.",
        )
        if custom_cap != cap_val:
            risk_cfg["capital"] = custom_cap
            save_strategy(selected_strat, ind_cfg, risk_cfg, cost_cfg, instrument=inst_cfg)
            st.rerun()
        if broker_bal and broker_bal.available_margin > 0:
            if st.button(f"🔄 Sync with {gw_display_name} Margin", use_container_width=True, help=f"Set Starting Capital to {gw_display_name} available margin: ₹{broker_bal.available_margin:,.2f}"):
                risk_cfg["capital"] = float(broker_bal.available_margin)
                save_strategy(selected_strat, ind_cfg, risk_cfg, cost_cfg, instrument=inst_cfg)
                st.rerun()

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
                t_res = send_test_whatsapp_alert(phone=wa_phone, api_key=wa_apikey, provider=wa_prov)
                if t_res.get("success"):
                    st.success(f"✅ Test alert sent to {wa_phone} via {wa_prov}!")
                elif t_res.get("reason") == "missing_api_key":
                    st.warning("⚠️ Enter your CallMeBot API Key or select 'WhatsApp Desktop App'.")
                else:
                    st.error(f"❌ Test failed: {t_res.get('error', t_res)}")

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
                    )
                    if sb_res.get("success"):
                        st.success(f"✅ Live Status Report sent to {wa_phone}!")
                    else:
                        st.error(f"❌ Failed: {sb_res.get('error', sb_res)}")

    st.sidebar.markdown("---")
    with st.sidebar.expander("⚠️ Danger Zone", expanded=False):
        confirm_clear = st.checkbox("Confirm deletion of this live history", key="confirm_clear_strat_live")
        if st.button("🗑️ Clear History for this Strategy", disabled=not confirm_clear, use_container_width=True):
            live_db.clear_history_for_strategy(selected_strat)
            st.success(f"Cleared live history for {selected_strat}!")
            st.rerun()

    # ---------------- 2. Main Page: Cloned PaperTrade Results View ----------------
    capital = float(risk_cfg.get("capital", 100_000.0) or 100_000.0)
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
                            if st.session_state.get("wa_enabled", True):
                                send_trade_exit_alert(
                                    gateway=broker_key,
                                    strategy=selected_strat,
                                    symbol=active_sym,
                                    side=str(sd),
                                    quantity=q,
                                    entry_price=e_p,
                                    exit_price=cur_exit_p,
                                    net_pnl=round(grs - 20.0, 2),
                                    exit_reason=derived_exit_reason,
                                    peak_gain_pct=float(active_open_trade.get("peak_gain_pct", 0.0) or 0.0),
                                    phone=st.session_state.get("wa_phone"),
                                    api_key=st.session_state.get("wa_apikey"),
                                    provider=st.session_state.get("wa_prov"),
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
    ce_strength = float(inst_cfg.get("ce_strength", 20.0))
    pe_strength = float(inst_cfg.get("pe_strength", -20.0))
    oi_status = get_live_oipulse_status(underlying=underlying_name, ce_strength=ce_strength, pe_strength=pe_strength)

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

    starting_capital = float(risk_cfg.get("capital", 100_000.0) or 100_000.0)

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

    # Calculate Daily Net P&L for today / current trading session
    today_iso = str(date.today())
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
        help="Starting capital as of Day-1 (January 1, 2026 baseline: ₹1,00,000)",
    )
    cap_mult = max(1, int(current_capital // (starting_capital if starting_capital > 0 else 100_000.0)))
    broker_note = f" • {gw_display_name} Margin: ₹{broker_bal.available_margin:,.0f}" if broker_bal and broker_bal.available_margin > 0 else ""
    cap_c2.metric(
        "Current Capital",
        f"₹{current_capital:,.2f}",
        delta=f"{total_net_pnl:+,.2f} ({return_pct:+.2f}%) • {cap_mult}x Sizing{broker_note}",
        help=f"Current Capital = Starting Capital (₹{starting_capital:,.0f}) + Cumulative Net P&L (₹{total_net_pnl:+,.2f}). Active Sizing Multiplier: {cap_mult}x (Risk/Trade: ₹{1000*cap_mult:,.0f}, Daily Loss Limit: ₹{2000*cap_mult:,.0f})",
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

    tgt_val = ind_cfg.get("fixed_target_pct", 3)
    sl_val = ind_cfg.get("fixed_stoploss_pct", 2)
    side_val = ind_cfg.get("trade_side", "BOTH")
    snooze_val = ind_cfg.get("snooze_minutes", 0)
    tsl_flag = ind_cfg.get("trailing_sl_enabled", False)
    runner_flag = ind_cfg.get("trail_beyond_target", False)
    tsl_disp = f" | Trailing SL = **Model B Active{' (Runner)' if runner_flag else ''}**" if tsl_flag else ""
    short_lot_size = int(ind_cfg.get("short_lot_size", 1))
    short_lot_disp = f" | Short Lot Size = **{short_lot_size} Lot**" if side_val != "LONG" else ""
    snooze_disp = f" | Snooze = **{snooze_val} min**" if snooze_val > 0 else ""
    st.caption(f"🎯 **Trade Levels:** Fixed Target = **{tgt_val}%** | Fixed Stoploss = **{sl_val}%**{tsl_disp} | Side = **{side_val}**{short_lot_disp}{snooze_disp}")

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
            exp_badge = (
                f" &nbsp;|&nbsp; <span style='background-color:#7f1d1d; color:#fca5a5; padding:2px 8px; border-radius:4px; font-weight:700;'>"
                f"{oi_status.get('expiry_tag', '🔥 Expiry Day')} (Adjustment: -100)</span>"
                if is_exp_active else ""
            )
            if oi_status.get("has_active_instrument") and active_instrument:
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
                sv = float(oi_status.get("strength_val", 0.0) or 0.0)
                if sv > ce_strength or sv < pe_strength:
                    inst_badge = f"*Standby* (Contract Validation Pending &bull; OI Strength: `{oi_status.get('strength_str', '0%')}`){exp_badge}"
                else:
                    inst_badge = f"*Standby* (Neutral OI Strength: `{oi_status.get('strength_str', '0%')}` &bull; Waiting for >{ce_strength:.0f}% or <{pe_strength:.0f}%){exp_badge}"
                st.markdown(f"**Underlying:** `{underlying_name}` &nbsp;|&nbsp; **Constructed Active Instrument:** {inst_badge} &nbsp;|&nbsp; **Mode:** `OIPulse Mode`", unsafe_allow_html=True)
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

    exec_col1, exec_col2, exec_col3 = st.columns([2, 3, 2])
    is_live_running = st.session_state.get("live_kotak_executing", False)
    gw.live_order_routing = bool(is_live_running)

    # Initialize terminal standby state on startup if absent
    term_state = get_terminal_state()
    if not term_state.get("standby_start_time") and not is_live_running:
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
                        "last_gateway": broker_key,
                        "last_strategy": selected_strat,
                    })

                    send_live_trade_connected_alert(
                        gateway=gw_display_name,
                        strategy=selected_strat,
                        connected_time=now_dt.strftime("%H:%M:%S"),
                        standby_from=sb_from,
                        standby_to=sb_to,
                        standby_duration_str=sb_dur,
                        phone=st.session_state.get("wa_phone"),
                        api_key=st.session_state.get("wa_apikey"),
                        provider=st.session_state.get("wa_prov"),
                    )

                    st.session_state.live_kotak_executing = True
                    st.session_state.live_kotak_start_time = now_dt.strftime("%H:%M:%S")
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
                    "last_gateway": broker_key,
                    "last_strategy": selected_strat,
                })

                send_live_trade_disconnected_alert(
                    gateway=gw_display_name,
                    strategy=selected_strat,
                    disconnected_time=now_dt.strftime("%H:%M:%S"),
                    session_from=sess_from,
                    session_to=sess_to,
                    session_duration_str=sess_dur,
                    standby_started=now_dt.strftime("%H:%M:%S"),
                    reason="User manually stopped live session",
                    phone=st.session_state.get("wa_phone"),
                    api_key=st.session_state.get("wa_apikey"),
                    provider=st.session_state.get("wa_prov"),
                )

                st.session_state.live_kotak_executing = False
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
            exp_text = " | **🔥 Expiry Mode (-100)**" if oi_status.get("is_expiry_day") else ""
            st.info(
                f"⚡ **{gw.gateway_name} Live Trade Active (REAL BROKER ORDERS):** Watching **{active_instrument}** | "
                f"Live Order Routing: **ENABLED**{exp_text} | Auto-refresh: **2 seconds** | Session Started: **{st.session_state.get('live_kotak_start_time', '')}**"
            )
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

                # Close active trade in live database if open
                open_trades = live_db.get_trades(strategy_name=selected_strat)
                for tr in open_trades:
                    if tr.get("status") == "ACTIVE":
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
                send_emergency_square_off_alert(
                    gateway=gw_display_name,
                    strategy=selected_strat,
                    details=f"{sq_resp.get('count', 0)} position(s) squared off via Emergency Button",
                    phone=st.session_state.get("wa_phone"),
                    api_key=st.session_state.get("wa_apikey"),
                    provider=st.session_state.get("wa_prov"),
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

    # Fetch underlying intraday candles from selected gateway (or Angel One BSE fallback for SENSEX)
    data_gw = gw
    underlying_candles = gw.fetch_historical_candles(
        symbol=underlying_name,
        instrument_key=inst_cfg.get("instrument_key", ""),
        timeframe_minutes=timeframe_m,
        start_date=today,
        end_date=today,
    )
    if (underlying_candles is None or underlying_candles.empty) and underlying_name.upper() == "SENSEX" and broker_key != "ANGELONE":
        try:
            angel_gw = get_gateway("ANGELONE")
            if not angel_gw.is_connected():
                angel_gw.ensure_authenticated()
            if angel_gw.is_connected():
                data_gw = angel_gw
                underlying_candles = angel_gw.fetch_historical_candles(
                    symbol=underlying_name,
                    instrument_key=inst_cfg.get("instrument_key", "BSE_INDEX|SENSEX"),
                    timeframe_minutes=timeframe_m,
                    start_date=today,
                    end_date=today,
                )
        except Exception as _s_err:
            logger.debug("Angel One BSE SENSEX live candle fallback note: %s", _s_err)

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
    if underlying_ltp <= 0.0 and underlying_candles is not None and not underlying_candles.empty:
        underlying_ltp = float(underlying_candles.iloc[-1]["close"])
    if underlying_ltp <= 0.0:
        q_und = data_gw.get_ltp(underlying_name)
        if q_und and float(q_und) > 0:
            underlying_ltp = float(q_und)

    # Step 4: After finding Active Instrument is valid (or in active trade), fetch live candles & display Active Instrument chart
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
        # Step 1: Standby (Neutral Band) - Display underlying index
        candles_df = underlying_candles
        live_ltp = underlying_ltp

    # Strictly filter candles to regular market trading hours (09:15:00 to 15:30:00 IST) and current date if present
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

    # Display Live Ticker & Order Book metrics
    quote_target_sym = active_instrument or underlying_name
    quote_target_key = active_inst_key if active_instrument else inst_cfg.get("instrument_key", "")
    quote_ohlc = data_gw.get_quote_ohlc(quote_target_sym, quote_target_key) if (quote_target_sym and hasattr(data_gw, "get_quote_ohlc")) else {}
    q_high = float(quote_ohlc.get("high") or 0.0)
    q_low = float(quote_ohlc.get("low") or 0.0)

    # Compute Day High and Day Low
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

    # Calculate last 35-bar High price and timestamp of listing instrument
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
        m_col2.metric("Day High", f"₹{day_high_val:,.2f}")
        m_col3.metric("35-bar High", bar35_price_str, bar35_delta, delta_color="off")
        m_col4.metric("Day Low", f"₹{day_low_val:,.2f}")
        m_col5.metric("Candles Today", f"{c_count} bars ({timeframe_m}m, capped @ 15:30)")
    else:
        m_col1.metric("Underlying LTP", f"₹{live_ltp:,.2f}", f"OI Strength: {oi_status.get('strength_str', '0%')}")
        m_col2.metric("Day High", f"₹{day_high_val:,.2f}")
        m_col3.metric("35-bar High", bar35_price_str, bar35_delta, delta_color="off")
        m_col4.metric("Day Low", f"₹{day_low_val:,.2f}")
        m_col5.metric("Candles Today", f"{c_count} bars ({timeframe_m}m, capped @ 15:30)")

    # Evaluate Strategy Consensus on Candles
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

    latest_score = 0
    latest_signal = "HOLD"
    latest_components: Dict[str, int] = {}
    scored_candles = pd.DataFrame()
    signal_source_df = candles_df if (candles_df is not None and not candles_df.empty) else underlying_candles
    completed_candles_df = get_completed_signal_candles(signal_source_df, timeframe_m=timeframe_m)
    if completed_candles_df is not None and not completed_candles_df.empty:
        scored_candles = _cs_mod.calculate_custom_indicators(completed_candles_df, custom_cfg)
        if not scored_candles.empty:
            all_comp = [_cs_mod.score_custom_row(r, custom_cfg) for _, r in scored_candles.iterrows()]
            scored_candles["consensus_score"] = [int(sum(c.values())) for c in all_comp]
            latest_sig_obj = _cs_mod.generate_custom_signal(
                scored_candles.iloc[-1],
                active_instrument or underlying_name,
                custom_cfg,
            )
            latest_score = int(latest_sig_obj.score)
            latest_signal = str(latest_sig_obj.signal)
            latest_components = latest_sig_obj.components or (all_comp[-1] if all_comp else {})

    # Constant Display of Both Trigger & Signal Bar Check Sections during active live session and standby
    now_dt = datetime.now()
    tf_val = max(1, timeframe_m)
    seconds_past_hour = now_dt.minute * 60 + now_dt.second
    tf_seconds = tf_val * 60
    next_boundary_sec = ((seconds_past_hour // tf_seconds) + 1) * tf_seconds
    next_candle_dt = now_dt.replace(minute=0, second=0, microsecond=0) + timedelta(seconds=next_boundary_sec)
    rem_seconds = max(0, int((next_candle_dt - now_dt).total_seconds()))
    next_check_str = next_candle_dt.strftime("%H:%M:%S")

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

    # Open trade current price for Watchtower HUD & lifecycle tracking
    hud_trade_ltp = live_ltp
    if active_open_trade is not None:
        open_sym = str(active_open_trade.get("symbol") or "")
        open_ep = float(active_open_trade.get("entry_price", live_ltp))
        opt_q = gw.get_ltp(open_sym) if hasattr(gw, "get_ltp") else None
        if opt_q and float(opt_q) > 0:
            hud_trade_ltp = float(opt_q)
        elif open_sym == active_instrument and live_ltp > 0:
            hud_trade_ltp = float(live_ltp)
        else:
            hud_trade_ltp = open_ep

    # Render Hybrid Option 1 (HUD Ribbon) & Collapsible Option 2 (Trade Watchtower)
    render_paper_trade_hud_and_watchtower(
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

            send_live_trade_disconnected_alert(
                gateway=gw_display_name,
                strategy=selected_strat,
                disconnected_time=now_dt.strftime("%H:%M:%S"),
                session_from=sess_from,
                session_to=sess_to,
                session_duration_str=sess_dur,
                standby_started=now_dt.strftime("%H:%M:%S"),
                reason=auto_reason,
                phone=st.session_state.get("wa_phone"),
                api_key=st.session_state.get("wa_apikey"),
                provider=st.session_state.get("wa_prov"),
            )

            st.session_state.live_kotak_executing = False
            gw.live_order_routing = False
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
                send_trade_exit_alert(
                    gateway=broker_key,
                    strategy=selected_strat,
                    symbol=str(active_open_trade.get("symbol", active_instrument)),
                    side=str(active_open_trade.get("side", "LONG")),
                    quantity=int(active_open_trade.get("quantity", 65)),
                    entry_price=e_p,
                    exit_price=live_ltp,
                    net_pnl=round(gross - 20.0, 2),
                    exit_reason=exit_reason,
                    peak_gain_pct=0.0,
                    phone=st.session_state.get("wa_phone"),
                    api_key=st.session_state.get("wa_apikey"),
                    provider=st.session_state.get("wa_prov"),
                )
                record_live_trade_exit(st.session_state, selected_strat)
            if now_time >= strategy_sq_time:
                st.warning(f"🔔 Strategy Square-off Time ({strategy_sq_time.strftime('%H:%M')} IST) reached from Risk Parameters. Live session ended and open positions squared off.")
            else:
                st.warning("🔔 Market closed at 15:30:00 IST. Live session ended and open positions squared off.")
            st.rerun()

        # Live Signal Check & Kotak Live Trade Execution
        lot_size = int(inst_cfg.get("lot_size", 65))
        now_time_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        # ---------------- RISK PARAMETERS CHECK AGAINST KOTAK LIVE API ----------------
        max_open_pos = int(risk_cfg.get("max_open_positions", 3))
        cur_open_pos = gw.get_open_positions_count()
        max_losses_today = int(risk_cfg.get("max_consecutive_losses", 3))
        loss_trades_today = gw.get_loss_trades_today()
        base_capital = starting_capital if starting_capital > 0 else 100_000.0
        capital_mult = max(1, int(current_capital // base_capital))
        eff_qty = lot_size * capital_mult
        base_max_daily_loss = float(risk_cfg.get("max_daily_loss", 2000.0))
        eff_max_daily_loss = base_max_daily_loss * capital_mult
        today_net_pnl = net_pnl

        today_trades = pd.DataFrame()
        if not real_trades.empty:
            if "session_date" in real_trades.columns:
                today_trades = real_trades[real_trades["session_date"].astype(str) == today_str]
            elif "exit_time" in real_trades.columns:
                today_trades = real_trades[real_trades["exit_time"].astype(str).str.startswith(today_str)]
        today_losses = today_trades[today_trades["net_pnl"] < 0] if not today_trades.empty and "net_pnl" in today_trades.columns else pd.DataFrame()
        today_daily_loss = abs(float(today_losses["net_pnl"].sum())) if not today_losses.empty else 0.0

        risk_blocked = False
        if snooze_active and active_open_trade is None:
            st.info(f"⏳ **{snooze_min}-Minute Snooze Cooldown Active:** Waiting **{cooldown_str}** after previous trade exit ({snooze_min}m snooze period from strategy parameters). New entries are strictly blocked.")
            risk_blocked = True
        elif cur_open_pos >= max_open_pos and active_open_trade is None:
            st.warning(f"⚠️ **Risk Parameter Limit:** Max Open Positions ({max_open_pos}) reached on {gw_display_name}. New entries blocked.")
            risk_blocked = True
        elif loss_trades_today >= max_losses_today and active_open_trade is None:
            st.error(f"🛑 **Risk Parameter Limit:** Max Consecutive Losses ({max_losses_today}) reached on {gw_display_name} today. New entries blocked.")
            risk_blocked = True
        elif (today_daily_loss >= eff_max_daily_loss or today_net_pnl <= -eff_max_daily_loss) and active_open_trade is None:
            st.error(f"🛑 **Risk Parameter Limit:** Max Daily Loss Limit (₹{eff_max_daily_loss:,.2f}, {capital_mult}x) hit (Total Daily Losses: ₹{today_daily_loss:,.2f}). New entries blocked.")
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
            if fo_mode == "OIPulse Mode":
                strength_val = float(oi_status.get("strength_val", 0.0) or 0.0)

                # Step 1: If OI strength is not crossed >ce_strength or <pe_strength (neutral band), BLOCK TRADE!
                # Trade must NEVER be executed using NIFTY instrument directly.
                if not (strength_val > ce_strength or strength_val < pe_strength):
                    st.info(
                        f"📡 **Step 1: Standby (Neutral Band):** Real-time OI Strength is **{oi_status.get('strength_str', '0%')}** "
                        f"(within neutral band {pe_strength:.0f}% to +{ce_strength:.0f}%). Trade entry blocked: Waiting for momentum breakout "
                        f"(> +{ce_strength:.0f}% for CE, < {pe_strength:.0f}% for PE) before constructing active option contract from {underlying_name} Option Chain. "
                        f"Underlying '{underlying_name}' will NOT be traded directly."
                    )
                elif not active_instrument or active_instrument in (underlying_name, "NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY"):
                    st.error(f"🛑 Cannot execute trade: Active instrument '{active_instrument}' is invalid or is raw index.")
                elif is_signal_bar_close:
                    opt_type = str(oi_status.get("option_type", "")).upper()
                    trade_symbol = active_instrument

                    # Step 5 & Step 7: Check strategy conditions on live candle close
                    # PE/CE Long (BUY) trades strictly require signal == LONG and Total Score > +6 (and >= long_th).
                    # Never allow SHORT / negative scores (e.g. -5 / -6) on the PE option chart to trigger a PE Long trade.
                    signal_matched = is_option_long_signal_valid(
                        opt_type=opt_type,
                        latest_signal=latest_signal,
                        latest_score=latest_score,
                        long_th=long_th,
                        side_val=side_val,
                    )
                    if not signal_matched:
                        st.info(
                            f"🚫 **Entry Blocked ({opt_type} Long):** Signal is **{latest_signal}** with Total Score **{latest_score:+d}**. "
                            f"PE/CE Long trades are only taken when Signal is **LONG** and Total Score is strictly **above +{MIN_OPTION_LONG_SCORE}** (≥ {max(int(long_th), MIN_OPTION_LONG_SCORE + 1)})."
                        )

                    if signal_matched:
                        entry_p = live_ltp
                        tgt_p = round(entry_p * (1.0 + tgt_val / 100.0), 2)
                        sl_p = round(entry_p * (1.0 - sl_val / 100.0), 2)
                        next_tid = 6000 + len(real_trades) + 1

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

                            child_oco_id = trade_exec_res.get("child_oco_rule_id")
                            if child_oco_id:
                                st.session_state[f"child_oco_rid_{next_tid}"] = str(child_oco_id)
                            child_robo_id = trade_exec_res.get("child_robo_order_id")
                            if child_robo_id:
                                st.session_state[f"child_robo_oid_{next_tid}"] = str(child_robo_id)
                            if trade_exec_res.get("child_error"):
                                st.warning(f"⚠️ Copy Trading (Child Account) Warning: {trade_exec_res['child_error']}")

                            # Step 7 & 8: Validate live broker order ID and add active record in Live Trade database
                            entry_oid_disp = getattr(entry_order, "order_id", "N/A")
                            if is_live_running:
                                oid_str = str(entry_oid_disp).upper()
                                if not (oid_str.startswith("ANGEL-LIVE") or oid_str.startswith("KOTAK-LIVE") or oid_str.startswith("NEO-")):
                                    raise RuntimeError(f"Live trade rejected: Broker order ID was not confirmed by {gw.gateway_name} API ({oid_str}). Trade not executed.")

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
                            send_trade_entry_alert(
                                gateway=broker_key,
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
                                phone=st.session_state.get("wa_phone"),
                                api_key=st.session_state.get("wa_apikey"),
                                provider=st.session_state.get("wa_prov"),
                            )
                            st.session_state[f"wa_last_periodic_update_{next_tid}"] = _time.time()
                            st.toast(f"🟢 {gw.gateway_name} Live: Executed LONG {opt_type} Trade #{next_tid} on {trade_symbol} @ ₹{entry_fill_price:.2f}! (Order: {entry_oid_disp})", icon="🟢")
                            st.rerun()
                        except Exception as ord_err:
                            logger.error("%s live order error: %s", gw.gateway_name, ord_err)
                            st.error(f"❌ {gw.gateway_name} Live Broker Order Placement Failed: {ord_err}")
                else:
                    st.info(
                        f"⏳ **Signal Scanner Active:** Waiting for current 1-minute candle ({cand_bar_str or 'forming'}) to close before evaluating entry signal on {trade_symbol or active_instrument}. "
                        "Live trades execute strictly at the close of a newly completed candle."
                    )

            elif is_signal_bar_close:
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

                if signal_matched:
                    entry_p = live_ltp
                    tgt_p = round(entry_p * (1.0 + tgt_val / 100.0), 2)
                    sl_p = round(entry_p * (1.0 - sl_val / 100.0), 2)
                    next_tid = 6000 + len(real_trades) + 1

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

                        child_oco_id = trade_exec_res.get("child_oco_rule_id")
                        if child_oco_id:
                            st.session_state[f"child_oco_rid_{next_tid}"] = str(child_oco_id)
                        child_robo_id = trade_exec_res.get("child_robo_order_id")
                        if child_robo_id:
                            st.session_state[f"child_robo_oid_{next_tid}"] = str(child_robo_id)
                        if trade_exec_res.get("child_error"):
                            st.warning(f"⚠️ Copy Trading (Child Account) Warning: {trade_exec_res['child_error']}")

                        # Validate live broker order ID and add active record in Live Trade database
                        entry_oid_disp = getattr(entry_order, "order_id", "N/A")
                        if is_live_running:
                            oid_str = str(entry_oid_disp).upper()
                            if not (oid_str.startswith("ANGEL-LIVE") or oid_str.startswith("KOTAK-LIVE") or oid_str.startswith("NEO-")):
                                raise RuntimeError(f"Live trade rejected: Broker order ID was not confirmed by {gw.gateway_name} API ({oid_str}). Trade not executed.")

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
                        send_trade_entry_alert(
                            gateway=broker_key,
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
                            phone=st.session_state.get("wa_phone"),
                            api_key=st.session_state.get("wa_apikey"),
                            provider=st.session_state.get("wa_prov"),
                        )
                        st.session_state[f"wa_last_periodic_update_{next_tid}"] = _time.time()
                        st.toast(f"🟢 {gw.gateway_name} Live: Executed LONG Trade #{next_tid} on {trade_symbol} @ ₹{entry_fill_price:.2f}! (Order: {entry_oid_disp})", icon="🟢")
                        st.rerun()
                    except Exception as ord_err:
                        logger.error("%s live order error: %s", gw.gateway_name, ord_err)
                        st.error(f"❌ {gw.gateway_name} Live Broker Order Placement Failed: {ord_err}")

                elif latest_signal == "SHORT" and latest_score <= short_th and side_val in ("BOTH", "SHORT"):
                    entry_p = live_ltp
                    tgt_p = round(entry_p * (1.0 - tgt_val / 100.0), 2)
                    sl_p = round(entry_p * (1.0 + sl_val / 100.0), 2)
                    next_tid = 6000 + len(real_trades) + 1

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

                        child_oco_id = trade_exec_res.get("child_oco_rule_id")
                        if child_oco_id:
                            st.session_state[f"child_oco_rid_{next_tid}"] = str(child_oco_id)
                        child_robo_id = trade_exec_res.get("child_robo_order_id")
                        if child_robo_id:
                            st.session_state[f"child_robo_oid_{next_tid}"] = str(child_robo_id)
                        if trade_exec_res.get("child_error"):
                            st.warning(f"⚠️ Copy Trading (Child Account) Warning: {trade_exec_res['child_error']}")

                        # Validate live broker order ID and add active record in Live Trade database
                        entry_oid_disp = getattr(entry_order, "order_id", "N/A")
                        if is_live_running:
                            oid_str = str(entry_oid_disp).upper()
                            if not (oid_str.startswith("ANGEL-LIVE") or oid_str.startswith("KOTAK-LIVE") or oid_str.startswith("NEO-")):
                                raise RuntimeError(f"Live trade rejected: Broker order ID was not confirmed by {gw.gateway_name} API ({oid_str}). Trade not executed.")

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
                        send_trade_entry_alert(
                            gateway=broker_key,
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
                            phone=st.session_state.get("wa_phone"),
                            api_key=st.session_state.get("wa_apikey"),
                            provider=st.session_state.get("wa_prov"),
                        )
                        st.session_state[f"wa_last_periodic_update_{next_tid}"] = _time.time()
                        st.toast(f"🔴 {gw.gateway_name} Live: Executed SHORT Trade #{next_tid} on {trade_symbol} @ ₹{entry_fill_price:.2f}! (Order: {entry_oid_disp})", icon="🔴")
                        st.rerun()
                    except Exception as ord_err:
                        logger.error("%s live order error: %s", gw.gateway_name, ord_err)
                        st.error(f"❌ {gw.gateway_name} Live Broker Order Placement Failed: {ord_err}")

                st.rerun()

            elif not is_signal_bar_close:
                st.info(
                    f"⏳ **Signal Scanner Active:** Waiting for current 1-minute candle ({cand_bar_str or 'forming'}) to close before evaluating entry signal on {active_instrument}. "
                    "Live trades execute strictly at the close of a newly completed candle."
                )

        elif active_open_trade is not None:
            # Active trade is running: watch for Square-off Time, Target, or Stop Loss execution
            e_side = active_open_trade.get("side", "LONG")
            e_p = float(active_open_trade.get("entry_price", live_ltp))
            tgt = float(active_open_trade.get("target") or 0.0)
            sl = float(active_open_trade.get("stop_loss") or 0.0)
            row_db_id = active_open_trade.get("id")
            tick_size = float(risk_cfg.get("tick_size", 0.05))

            # Continuously track true peak price and peak gain percentage across candles and live ticks
            cur_peak_p = e_p
            if candles_df is not None and not candles_df.empty:
                e_ts = pd.to_datetime(active_open_trade.get("entry_time"))
                if hasattr(e_ts, "tzinfo") and e_ts.tzinfo is not None:
                    e_ts = e_ts.replace(tzinfo=None)
                c_ts = pd.to_datetime(candles_df["timestamp"])
                if c_ts.dt.tz is not None:
                    c_ts = c_ts.dt.tz_localize(None)
                t_mask = c_ts >= (e_ts - timedelta(minutes=1))
                c_sub = candles_df.loc[t_mask]
                if not c_sub.empty:
                    if e_side == "LONG":
                        cur_peak_p = max(float(c_sub["high"].max()), live_ltp, e_p)
                    else:
                        cur_peak_p = min(float(c_sub["low"].min()), live_ltp, e_p)
                else:
                    cur_peak_p = max(live_ltp, e_p) if e_side == "LONG" else min(live_ltp, e_p)
            else:
                cur_peak_p = max(live_ltp, e_p) if e_side == "LONG" else min(live_ltp, e_p)

            if e_side == "LONG":
                cur_peak_pct = round(max(0.0, (cur_peak_p - e_p) / e_p * 100.0), 2) if e_p > 0 else 0.0
            else:
                cur_peak_pct = round(max(0.0, (e_p - cur_peak_p) / e_p * 100.0), 2) if e_p > 0 else 0.0

            c_gain_pct = 0.0
            if candles_df is not None and not candles_df.empty:
                last_c = float(candles_df.iloc[-1]["close"])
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
                    trailed_tgt = round(round((e_p * (1.0 - new_tgt_pct / 100.0)) / tick_size) * tick_size, 2)
                    trailed_sl = round(round((e_p * (1.0 - new_sl_pct / 100.0)) / tick_size) * tick_size, 2)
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
            child_oco_rid = st.session_state.get(f"child_oco_rid_{active_open_trade.get('trade_id')}") or st.session_state.get(f"child_oco_rid_{row_db_id}")
            child_robo_oid = st.session_state.get(f"child_robo_oid_{active_open_trade.get('trade_id')}") or st.session_state.get(f"child_robo_oid_{row_db_id}")

            broker_mod_attempted = False
            broker_mod_succeeded = False
            if oco_rid and (abs(sl - old_stored_sl) >= 0.05 or abs(tgt - old_stored_tgt) >= 0.05) and hasattr(gw, "modify_oco_rule"):
                try:
                    # In LONG trades: Ensure SL is below live_ltp and Target is above live_ltp before submitting modify to avoid broker rejection
                    can_modify_oco = (e_side == "LONG" and sl < live_ltp and (tgt <= 0 or tgt > live_ltp)) or (e_side == "SHORT" and sl > live_ltp and (tgt <= 0 or tgt < live_ltp))
                    if can_modify_oco:
                        broker_mod_attempted = True
                        mod_success = gw.modify_oco_rule(
                            rule_id=str(oco_rid),
                            symbol=active_instrument,
                            quantity=trade_qty,
                            stoploss_price=sl,
                            target_price=tgt,
                            product=product_choice,
                            child_rule_id=child_oco_rid,
                        )
                        if mod_success:
                            broker_mod_succeeded = True
                            st.session_state[f"last_broker_sl_{trade_ref_id}"] = sl
                            st.session_state[f"last_broker_tgt_{trade_ref_id}"] = tgt
                            active_open_trade["_last_broker_sl"] = sl
                            active_open_trade["_last_broker_tgt"] = tgt
                            logger.info("Angel One GTT OCO order dynamically modified: rule_id=%s, SL=%.2f, TG=%.2f", oco_rid, sl, tgt)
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
                            symbol=active_instrument,
                            quantity=trade_qty,
                            product=product_choice,
                            child_robo_order_id=child_robo_oid,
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
                            symbol=active_instrument,
                            quantity=trade_qty,
                            product=product_choice,
                            child_robo_order_id=child_robo_oid,
                        )
                        if tgt_mod_ok:
                            broker_mod_succeeded = True
                            st.session_state[f"last_broker_tgt_{trade_ref_id}"] = tgt
                            active_open_trade["_last_broker_tgt"] = tgt
                    except Exception as me:
                        logger.warning("Broker order Target modification notice: %s", me)

            # ----------------------------------------------------------------------------------
            # Instant WhatsApp Alert on SL Update and/or Target Update (All Brokers: Angel/Kotak/Upstox)
            # ----------------------------------------------------------------------------------
            wa_prev_sl = float(st.session_state.get(f"wa_notified_sl_{trade_ref_id}") or prev_sl or 0.0)
            wa_prev_tgt = float(st.session_state.get(f"wa_notified_tgt_{trade_ref_id}") or prev_tgt or 0.0)
            sl_updated_for_wa = sl > 0 and abs(sl - wa_prev_sl) >= 0.05
            tgt_updated_for_wa = tgt > 0 and abs(tgt - wa_prev_tgt) >= 0.05
            if (sl_updated_for_wa or tgt_updated_for_wa) and st.session_state.get("wa_enabled", True):
                send_trade_modification_alert(
                    gateway=broker_key,
                    strategy=selected_strat,
                    symbol=str(active_open_trade.get("symbol", active_instrument)),
                    new_sl=sl if sl_updated_for_wa else None,
                    new_target=tgt if tgt_updated_for_wa else None,
                    old_sl=wa_prev_sl if sl_updated_for_wa else None,
                    old_target=wa_prev_tgt if tgt_updated_for_wa else None,
                    current_ltp=live_ltp,
                    reason=milestone_reason or "Dynamic Trailing SL / Target Milestone Update",
                    trade_id=trade_ref_id,
                    entry_price=e_p,
                    side=e_side,
                    quantity=trade_qty,
                    peak_gain_pct=cur_peak_pct,
                    order_mode=product_choice,
                    broker_synced=broker_mod_succeeded if broker_mod_attempted else None,
                    phone=st.session_state.get("wa_phone"),
                    api_key=st.session_state.get("wa_apikey"),
                    provider=st.session_state.get("wa_prov"),
                )
                st.session_state[f"wa_notified_sl_{trade_ref_id}"] = sl
                st.session_state[f"wa_notified_tgt_{trade_ref_id}"] = tgt
                logger.info(
                    "WhatsApp SL/Target update alert sent for Trade #%s (%s): SL %.2f->%.2f, TGT %.2f->%.2f",
                    trade_ref_id, broker_key, wa_prev_sl, sl, wa_prev_tgt, tgt,
                )

            # ----------------------------------------------------------------------------------
            # 3-Minute Periodic WhatsApp Progress Update (Strictly once every 3 mins while open)
            # ----------------------------------------------------------------------------------
            wa_timer_key = f"wa_last_periodic_update_{trade_ref_id}"
            last_update_ts = float(
                st.session_state.get(wa_timer_key)
                or st.session_state.get(f"wa_last_periodic_update_{row_db_id}")
                or 0.0
            )
            curr_ts = _time.time()
            if (curr_ts - last_update_ts) >= 180.0 and st.session_state.get("wa_enabled", True):
                send_active_trade_periodic_update(
                    gateway=broker_key,
                    strategy=selected_strat,
                    symbol=str(active_open_trade.get("symbol", active_instrument)),
                    side=e_side,
                    quantity=trade_qty,
                    entry_price=e_p,
                    current_ltp=live_ltp,
                    stop_loss=sl,
                    target=tgt,
                    peak_gain_pct=cur_peak_pct,
                    entry_time=active_open_trade.get("entry_time"),
                    phone=st.session_state.get("wa_phone"),
                    api_key=st.session_state.get("wa_apikey"),
                    provider=st.session_state.get("wa_prov"),
                )
                st.session_state[wa_timer_key] = curr_ts

            now_time = datetime.now().time()
            exit_triggered = None
            if now_time >= strategy_sq_time or (not candles_df.empty and pd.to_datetime(candles_df.iloc[-1]["timestamp"]).time() >= strategy_sq_time):
                exit_triggered = "SQUARE_OFF"
            elif e_side == "LONG":
                if tgt > 0 and live_ltp >= tgt:
                    exit_triggered = "TARGET"
                elif sl > 0 and live_ltp <= sl:
                    exit_triggered = "STOP_LOSS"
            else:
                if tgt > 0 and live_ltp <= tgt:
                    exit_triggered = "TARGET"
                elif sl > 0 and live_ltp >= sl:
                    exit_triggered = "STOP_LOSS"

            if exit_triggered:
                # Cancel pending broker-side Target or Stop Loss orders / OCO rules (Master & Child)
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
                            gw.cancel_order(pending_oid, symbol=active_instrument)
                        except TypeError:
                            try:
                                gw.cancel_order(pending_oid)
                            except Exception:
                                pass
                        except Exception:
                            pass
                for c_ord_k in (
                    f"child_oco_rid_{row_db_id}", f"child_oco_rid_{active_open_trade.get('id')}", f"child_oco_rid_{active_open_trade.get('trade_id')}",
                ):
                    c_oid = st.session_state.get(c_ord_k)
                    if c_oid and hasattr(gw, "cancel_child_oco_rule"):
                        try:
                            gw.cancel_child_oco_rule(rule_id=str(c_oid), symbol=active_instrument)
                        except Exception:
                            pass

                opp_exit_side = "SELL" if e_side == "LONG" else "BUY"
                exit_succeeded = False
                exit_fill_time = now_time_str
                exit_fill_price = live_ltp
                try:
                    exit_order = gw.place_market_order(
                        symbol=active_instrument,
                        side=opp_exit_side,
                        quantity=int(active_open_trade.get("quantity", lot_size)),
                        reference_price=live_ltp,
                        product=product_choice,
                    )
                    # Exit Child Account 2 in parallel
                    if hasattr(gw, "place_child_market_order") and getattr(gw, "copy_enabled", False):
                        try:
                            gw.place_child_market_order(
                                symbol=active_instrument,
                                side=opp_exit_side,
                                quantity=int(active_open_trade.get("quantity", lot_size)),
                                product=product_choice,
                            )
                        except Exception as ce:
                            logger.error("Child account exit order note: %s", ce)
                    if getattr(exit_order, "status", "") == "REJECTED":
                        st.error(f"❌ {gw.gateway_name} Exit Order REJECTED: {getattr(exit_order, 'reason', 'Order rejected')}. Position remains OPEN on broker!")
                        logger.error("%s exit order rejected: %s", gw.gateway_name, getattr(exit_order, "reason", ""))
                    else:
                        exit_succeeded = True
                        exit_fill_time = exit_order.fill_time or now_time_str
                        exit_fill_price = float(exit_order.fill_price or live_ltp)
                except Exception as ex:
                    logger.error("%s Live exit market order error: %s", gw.gateway_name, ex)
                    st.error(f"❌ {gw.gateway_name} Live Exit Order Failed: {ex}. Broker position remains OPEN!")

                if exit_succeeded:
                    gross = (exit_fill_price - e_p) * lot_size if e_side == "LONG" else (e_p - exit_fill_price) * lot_size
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
                    send_trade_exit_alert(
                        gateway=broker_key,
                        strategy=selected_strat,
                        symbol=str(active_open_trade.get("symbol", active_instrument)),
                        side=str(active_open_trade.get("side", e_side)),
                        quantity=int(active_open_trade.get("quantity", lot_size)),
                        entry_price=float(active_open_trade.get("entry_price", e_p)),
                        exit_price=exit_fill_price,
                        net_pnl=round(gross - 20.0, 2),
                        exit_reason=save_exit_reason,
                        peak_gain_pct=final_peak_pct,
                        phone=st.session_state.get("wa_phone"),
                        api_key=st.session_state.get("wa_apikey"),
                        provider=st.session_state.get("wa_prov"),
                    )
                    record_live_trade_exit(st.session_state, selected_strat)
                    if exit_triggered == "SQUARE_OFF":
                        st.session_state.live_kotak_executing = False
                        st.toast(f"🔔 {gw.gateway_name} Live: Strategy Square-off ({strategy_sq_time.strftime('%H:%M')}) triggered! Position closed.", icon="⏹️")
                    else:
                        st.toast(f"⏹️ {gw.gateway_name} Live: Trade exited via {save_exit_reason} at ₹{exit_fill_price:.2f}! Net P&L: ₹{gross - 20:,.2f}", icon="⏹️")
                    st.rerun()

    # Display Interactive Plotly Candlestick Chart (Current Date - strictly up to 15:30)
    if candles_df is not None and not candles_df.empty and HAS_PLOTLY:
        fig = make_subplots(
            rows=2, cols=1,
            shared_xaxes=True,
            vertical_spacing=0.04,
            subplot_titles=(
                f"📈 Live Current Date {gw.gateway_name} Chart: {active_instrument} ({timeframe_m}m - Market Hours 09:15 to 15:30)"
                if active_instrument
                else f"📈 Standby Chart: {underlying_name} Underlying Index (Waiting for OI Breakout >50 or <-50)",
                "📊 Volume",
            ),
            row_heights=[0.75, 0.25],
        )
        chart_source_df = completed_candles_df if (completed_candles_df is not None and not completed_candles_df.empty) else candles_df
        plot_slice = chart_source_df.tail(60).copy()
        chart_inst_name = active_instrument if active_instrument else f"{underlying_name} (Standby)"
        fig.add_trace(go.Candlestick(
            x=plot_slice["timestamp"].astype(str),
            open=plot_slice["open"],
            high=plot_slice["high"],
            low=plot_slice["low"],
            close=plot_slice["close"],
            name=chart_inst_name,
            increasing_line_color="#00e676",
            decreasing_line_color="#ff5252",
        ), row=1, col=1)

        # Fast / Slow EMA overlays
        fig.add_trace(go.Scatter(
            x=plot_slice["timestamp"].astype(str),
            y=plot_slice["close"].ewm(span=9, adjust=False).mean(),
            mode="lines",
            name="EMA 9",
            line=dict(color="#00e5ff", width=1.5),
        ), row=1, col=1)
        fig.add_trace(go.Scatter(
            x=plot_slice["timestamp"].astype(str),
            y=plot_slice["close"].ewm(span=21, adjust=False).mean(),
            mode="lines",
            name="EMA 21",
            line=dict(color="#ffd600", width=1.5),
        ), row=1, col=1)

        # If active trade open, draw entry, target, and stop loss lines
        if active_open_trade:
            ep = float(active_open_trade.get("entry_price", 0.0))
            fig.add_hline(y=ep, line_dash="dash", line_color="#2979ff", annotation_text=f"Entry: ₹{ep:.2f}", row=1, col=1)
            if active_open_trade.get("stop_loss"):
                fig.add_hline(y=float(active_open_trade["stop_loss"]), line_dash="dot", line_color="#ff5252", annotation_text="SL", row=1, col=1)
            if active_open_trade.get("target"):
                fig.add_hline(y=float(active_open_trade["target"]), line_dash="dot", line_color="#00e676", annotation_text="TP", row=1, col=1)

        bar_colors = ["#00e676" if c >= o else "#ff5252" for c, o in zip(plot_slice["close"], plot_slice["open"])]
        fig.add_trace(go.Bar(
            x=plot_slice["timestamp"].astype(str),
            y=plot_slice["volume"],
            marker_color=bar_colors,
            name="Volume",
            opacity=0.6,
        ), row=2, col=1)
        vol_ma_period = max(1, int(ind_cfg.get("volume_period", 20)))
        vol_ma_series = pd.to_numeric(plot_slice["volume"], errors="coerce").fillna(0.0).rolling(window=vol_ma_period, min_periods=1).mean()
        fig.add_trace(go.Scatter(
            x=plot_slice["timestamp"].astype(str),
            y=vol_ma_series,
            mode="lines",
            name=f"Vol MA ({vol_ma_period})",
            line=dict(color="#38bdf8", width=1.5),
        ), row=2, col=1)

        fig.update_layout(
            template="plotly_dark",
            height=420,
            margin=dict(l=10, r=10, t=30, b=10),
            xaxis_rangeslider_visible=False,
            xaxis2_rangeslider_visible=False,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig, use_container_width=True)

    # ---------------- Active Open Trade Highlight Card ----------------
    if active_open_trade:
        side_act = active_open_trade.get("side", "LONG")
        box_class = "active-trade-box" if side_act == "LONG" else "active-trade-box-short"
        entry_p = float(active_open_trade.get("entry_price", 0.0))
        cur_ltp = float(gw.get_live_market_depth(active_instrument).get("ltp") or entry_p)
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
                # Cancel pending broker target / SL orders / OCO rules (Master & Child)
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
                            gw.cancel_order(p_oid, symbol=active_instrument)
                        except TypeError:
                            try:
                                gw.cancel_order(p_oid)
                            except Exception:
                                pass
                        except Exception:
                            pass
                for c_ord_k in (f"child_oco_rid_{active_open_trade.get('id')}", f"child_oco_rid_{active_open_trade.get('trade_id')}"):
                    c_oid = st.session_state.get(c_ord_k)
                    if c_oid and hasattr(gw, "cancel_child_oco_rule"):
                        try:
                            gw.cancel_child_oco_rule(rule_id=str(c_oid), symbol=active_instrument)
                        except Exception:
                            pass
                try:
                    gw.live_order_routing = True
                    sq_order = gw.place_market_order(symbol=active_instrument, side=opp_side, quantity=qty, reference_price=cur_ltp, product=product_choice)
                    if hasattr(gw, "place_child_market_order") and getattr(gw, "copy_enabled", False):
                        try:
                            gw.place_child_market_order(symbol=active_instrument, side=opp_side, quantity=qty, product=product_choice)
                        except Exception as ce:
                            logger.error("Child account square-off order note: %s", ce)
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
                        if st.session_state.get("wa_enabled", True):
                            send_trade_exit_alert(
                                gateway=broker_key,
                                strategy=selected_strat,
                                symbol=str(active_open_trade.get("symbol", active_instrument)),
                                side=str(active_open_trade.get("side", side_act)),
                                quantity=int(active_open_trade.get("quantity", qty)),
                                entry_price=float(active_open_trade.get("entry_price", entry_p)),
                                exit_price=cur_ltp,
                                net_pnl=round(unrealized_pnl - 20.0, 2),
                                exit_reason="MANUAL_SQUARE_OFF",
                                peak_gain_pct=round(max(0.0, gain_pct), 2),
                                phone=st.session_state.get("wa_phone"),
                                api_key=st.session_state.get("wa_apikey"),
                                provider=st.session_state.get("wa_prov"),
                            )
                        record_live_trade_exit(st.session_state, selected_strat)
                        st.toast(f"⏹️ Squared off Trade #{active_open_trade.get('trade_id')} on {gw.gateway_name} Live!", icon="⏹️")
                        st.rerun()
                except Exception as e:
                    logger.error("Square off order error: %s", e)
                    st.error(f"❌ Square off order failed: {e}. Position remains OPEN on broker!")

        with btn_c2:
            if not is_mkt_open or datetime.now().time() >= strategy_sq_time:
                sq_btn_label = f"⏹️ Auto Square-off Position (Past {strategy_sq_time.strftime('%H:%M')} Square-off Time)" if datetime.now().time() >= strategy_sq_time else "⏹️ Close Position (Market Closed at 15:30)"
                if st.button(sq_btn_label, key="mkt_closed_sq_off_live_btn", type="primary", use_container_width=True):
                    opp_side = "SELL" if side_act == "LONG" else "BUY"
                    # Cancel pending broker target / SL orders / OCO rules (Master & Child)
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
                                gw.cancel_order(p_oid, symbol=active_instrument)
                            except TypeError:
                                try:
                                    gw.cancel_order(p_oid)
                                except Exception:
                                    pass
                            except Exception:
                                pass
                    for c_ord_k in (f"child_oco_rid_{active_open_trade.get('id')}", f"child_oco_rid_{active_open_trade.get('trade_id')}"):
                        c_oid = st.session_state.get(c_ord_k)
                        if c_oid and hasattr(gw, "cancel_child_oco_rule"):
                            try:
                                gw.cancel_child_oco_rule(rule_id=str(c_oid), symbol=active_instrument)
                            except Exception:
                                pass
                    try:
                        gw.live_order_routing = True
                        sq_order = gw.place_market_order(symbol=active_instrument, side=opp_side, quantity=qty, reference_price=cur_ltp, product=product_choice)
                        if hasattr(gw, "place_child_market_order") and getattr(gw, "copy_enabled", False):
                            try:
                                gw.place_child_market_order(symbol=active_instrument, side=opp_side, quantity=qty, product=product_choice)
                            except Exception as ce:
                                logger.error("Child account square-off order note: %s", ce)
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
                            if st.session_state.get("wa_enabled", True):
                                send_trade_exit_alert(
                                    gateway=broker_key,
                                    strategy=selected_strat,
                                    symbol=str(active_open_trade.get("symbol", active_instrument)),
                                    side=str(active_open_trade.get("side", side_act)),
                                    quantity=int(active_open_trade.get("quantity", qty)),
                                    entry_price=float(active_open_trade.get("entry_price", entry_p)),
                                    exit_price=cur_ltp,
                                    net_pnl=round(unrealized_pnl - 20.0, 2),
                                    exit_reason=exit_reason,
                                    peak_gain_pct=round(max(0.0, gain_pct), 2),
                                    phone=st.session_state.get("wa_phone"),
                                    api_key=st.session_state.get("wa_apikey"),
                                    provider=st.session_state.get("wa_prov"),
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

        import re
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
                            oi_cur.execute("SELECT LTP FROM oi_strength WHERE Date = ? AND Time = ? LIMIT 1", (d_str, t_str))
                            r_ltp = oi_cur.fetchone()
                            if not r_ltp:
                                oi_cur.execute("SELECT LTP FROM oi_strength WHERE Date = ? AND Time <= ? ORDER BY Time DESC LIMIT 1", (d_str, t_str))
                                r_ltp = oi_cur.fetchone()
                            if not r_ltp:
                                oi_cur.execute("SELECT LTP FROM oi_strength WHERE Date = ? AND Time >= ? ORDER BY Time ASC LIMIT 1", (d_str, t_str))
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

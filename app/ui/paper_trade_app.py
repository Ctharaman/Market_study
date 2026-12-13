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

from app.data.historical_data import load_csv
from app.data.instrument_loader import (
    DEFAULT_INDEX_EXPIRIES,
    INDEX_LOT_SIZES,
    NIFTY_STANDARD_INSTRUMENTS,
    load_nse_equities,
)
from app.database.paper_database import get_paper_db
from app.gateways.gateway_factory import get_gateway
from app.monitoring.audit_logger import log_audit_event, record_session_visit
from app.risk.position_sizing import (
    BASE_CAPITAL_SLAB,
    BASE_RISK_PER_TRADE,
    BASE_TRADE_MARGIN_PCT,
    NIFTY_DEFAULT_SL_POINTS,
    calculate_nifty_or_pct_sl_target,
    calculate_slab_quantity,
    compute_slab_risk_profile,
    compute_trade_margin_budget,
    is_nifty_instrument,
    parse_manual_lots_input,
    resolve_manual_or_auto_quantity,
)
from app.strategy.custom_strategy import (
    CustomStrategyConfig,
    calculate_custom_indicators,
    generate_custom_signal,
    score_custom_row,
)
from app.strategy.strategy_store import get_strategy, list_strategy_names, save_strategy
from app.monitoring.terminal_heartbeat import (
    record_terminal_heartbeat,
    update_browser_tab_title,
)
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

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

MIN_OPTION_LONG_SCORE = 5  # CE/PE Long (BUY) trades strictly require Total Score > +5 (i.e. >= +6)


def is_option_long_signal_valid(
    opt_type: str,
    latest_signal: str,
    latest_score: int,
    long_th: int = 1,
    side_val: str = "BOTH",
    min_long_score: int = MIN_OPTION_LONG_SCORE,
) -> bool:
    """
    Validates whether a CE or PE Long (BUY) option trade entry is allowed:
    - Strictly requires latest_signal == "LONG"
    - Strictly requires latest_score > min_long_score (+5, i.e. >= +6) and latest_score >= long_th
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


def select_dual_option_long_entry(
    ce_eval: Optional[Dict[str, Any]],
    pe_eval: Optional[Dict[str, Any]],
    long_th: int = 1,
    side_val: str = "BOTH",
    min_long_score: int = MIN_OPTION_LONG_SCORE,
    oi_strength_val: float = 0.0,
    ce_strength: float = 20.0,
    pe_strength: float = -20.0,
) -> Optional[Dict[str, Any]]:
    """
    Watches BOTH CE and PE option evaluations simultaneously and selects a BUY LONG entry
    whenever EITHER CE or PE satisfies signal == "LONG" and score > MIN_OPTION_LONG_SCORE (+5)
    (and >= long_th) on a completed Signal Bar Close, regardless of OI Strength bias.

    If BOTH CE and PE qualify on the same bar close:
      1. Higher score wins.
      2. If tied on score, prefer the side aligned with OI Strength.
    """
    raw_indices = {"NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY", "SENSEX"}
    qualified: List[Dict[str, Any]] = []

    for leg_type, cand in (("CE", ce_eval), ("PE", pe_eval)):
        if not isinstance(cand, dict):
            continue
        sym = str(cand.get("symbol") or "").strip().upper()
        if not sym or sym in raw_indices or not sym.endswith(leg_type):
            continue
        if not cand.get("is_signal_bar_close", True):
            continue
        ltp = float(cand.get("ltp") or cand.get("live_ltp") or 0.0)
        if ltp <= 0.0:
            continue
        sig = str(cand.get("signal") or cand.get("latest_signal") or "HOLD").strip().upper()
        score = int(cand.get("score") if cand.get("score") is not None else (cand.get("latest_score") or 0))
        if is_option_long_signal_valid(
            opt_type=leg_type,
            latest_signal=sig,
            latest_score=score,
            long_th=long_th,
            side_val=side_val,
            min_long_score=min_long_score,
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

    # Both CE and PE qualified: pick higher score; break ties using OI strength direction
    ce_q = next(q for q in qualified if q["option_type"] == "CE")
    pe_q = next(q for q in qualified if q["option_type"] == "PE")
    if ce_q["score"] > pe_q["score"]:
        return ce_q
    if pe_q["score"] > ce_q["score"]:
        return pe_q
    if float(oi_strength_val or 0.0) < float(pe_strength):
        return pe_q
    if float(oi_strength_val or 0.0) > float(ce_strength):
        return ce_q
    return ce_q if float(oi_strength_val or 0.0) >= 0.0 else pe_q


def evaluate_option_instrument_snapshot(
    symbol: Optional[str],
    option_type: str,
    underlying_name: str,
    underlying_candles: Optional[pd.DataFrame],
    underlying_ltp: float,
    data_gateway: Any,
    timeframe_m: int,
    today: date,
    custom_cfg: CustomStrategyConfig,
    ind_cfg: Dict[str, Any],
    long_th: int,
    short_th: int,
    side_val: str = "BOTH",
    oir_mod: Any = None,
    cs_mod: Any = None,
    fallback_gateway: Any = None,
    active_open_trade: Optional[Dict[str, Any]] = None,
    strike: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Fetches/builds intraday candles, live LTP, Day High/Low, 35-bar High, and Signal Bar Close
    strategy consensus scores for a single option contract (CE or PE).
    """
    opt_type = str(option_type or "").strip().upper()
    sym = str(symbol or "").strip()
    now_dt = datetime.now()
    tf_val = max(1, int(timeframe_m or 1))

    candles_df = pd.DataFrame()
    live_ltp = 0.0

    if sym:
        fetch_fn = getattr(oir_mod, "get_or_fetch_active_option_candles", get_or_fetch_active_option_candles) if oir_mod is not None else get_or_fetch_active_option_candles
        opt_candles_df = fetch_fn(
            contract_symbol=sym,
            underlying_candles=underlying_candles,
            gateway=data_gateway,
            timeframe_minutes=tf_val,
            start_date=today,
            end_date=today,
            underlying=underlying_name,
            instrument_key=sym,
        )
        has_real_opt_candles = opt_candles_df is not None and not opt_candles_df.empty
        candles_df = opt_candles_df.copy() if has_real_opt_candles else pd.DataFrame()

        opt_quote = data_gateway.get_ltp(sym, sym) if hasattr(data_gateway, "get_ltp") else None
        if not (opt_quote and float(opt_quote) > 0) and fallback_gateway is not None and fallback_gateway is not data_gateway:
            try:
                opt_quote = fallback_gateway.get_ltp(sym, sym)
            except Exception:
                opt_quote = None
        if opt_quote and float(opt_quote) > 0:
            live_ltp = float(opt_quote)
        elif has_real_opt_candles:
            live_ltp = float(opt_candles_df.iloc[-1]["close"])
        else:
            parsed = parse_oipulse_contract_symbol(sym, underlying=underlying_name)
            if parsed and underlying_ltp > 0:
                exp_dt, _ = resolve_nearest_expiry_date(today, underlying=parsed["underlying"])
                calc_p = calculate_option_price(
                    underlying_price=underlying_ltp,
                    strike_price=float(parsed["strike"]),
                    option_type=parsed["option_type"],
                    candle_dt=now_dt,
                    expiry_dt=exp_dt,
                )
                live_ltp = round(max(calc_p, 1.0), 2)
            else:
                live_ltp = 100.0

    # Strictly filter candles to regular market hours (09:15 to 15:30 IST) and current date if present
    if candles_df is not None and not candles_df.empty and "timestamp" in candles_df.columns:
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

    quote_ohlc = data_gateway.get_quote_ohlc(sym, sym) if (sym and hasattr(data_gateway, "get_quote_ohlc")) else {}
    q_high = float((quote_ohlc or {}).get("high") or 0.0)
    q_low = float((quote_ohlc or {}).get("low") or 0.0)

    if candles_df is not None and not candles_df.empty:
        c_high = float(candles_df["high"].max())
        c_low = float(candles_df["low"].min())
        day_high_val = max(c_high, q_high, live_ltp) if q_high > 0 else max(c_high, live_ltp)
        day_low_val = min(c_low, q_low, live_ltp) if q_low > 0 else min(c_low, live_ltp)
        candle_count_val = len(candles_df)
    elif q_high > 0 and q_low > 0:
        day_high_val = max(q_high, live_ltp)
        day_low_val = min(q_low, live_ltp)
        candle_count_val = 0
    else:
        day_high_val = live_ltp
        day_low_val = live_ltp
        candle_count_val = 0

    bar35_price_val = 0.0
    bar35_time_str = ""
    if candles_df is not None and not candles_df.empty and "high" in candles_df.columns:
        c35_tail = candles_df.tail(35).copy().reset_index(drop=True)
        c35_tail["high"] = pd.to_numeric(c35_tail["high"], errors="coerce")
        valid_c35 = c35_tail.dropna(subset=["high"])
        if not valid_c35.empty:
            max_pos = valid_c35["high"].idxmax()
            bar35_price_val = float(valid_c35.loc[max_pos, "high"])
            if "timestamp" in valid_c35.columns:
                try:
                    bar35_time_str = pd.to_datetime(valid_c35.loc[max_pos, "timestamp"]).strftime("%H:%M")
                except Exception:
                    pass
    if bar35_price_val <= 0.0:
        bar35_price_val = day_high_val if day_high_val > 0 else live_ltp
    if not bar35_time_str:
        bar35_time_str = now_dt.strftime("%H:%M")

    # Strategy scoring on completed Signal Bar Close candles
    calc_ind_fn = getattr(cs_mod, "calculate_custom_indicators", calculate_custom_indicators) if cs_mod is not None else calculate_custom_indicators
    score_row_fn = getattr(cs_mod, "score_custom_row", score_custom_row) if cs_mod is not None else score_custom_row
    gen_sig_fn = getattr(cs_mod, "generate_custom_signal", generate_custom_signal) if cs_mod is not None else generate_custom_signal

    latest_score = 0
    latest_signal = "HOLD"
    latest_components: Dict[str, int] = {}
    scored_candles = pd.DataFrame()
    completed_candles_df = get_completed_signal_candles(candles_df, timeframe_m=tf_val)
    if completed_candles_df is not None and not completed_candles_df.empty:
        scored_candles = calc_ind_fn(completed_candles_df, custom_cfg)
        if not scored_candles.empty:
            all_comp = [score_row_fn(r, custom_cfg) for _, r in scored_candles.iterrows()]
            scored_candles["consensus_score"] = [int(sum(c.values())) for c in all_comp]
            latest_sig_obj = gen_sig_fn(scored_candles.iloc[-1], sym or underlying_name, custom_cfg)
            latest_score = int(latest_sig_obj.score)
            latest_signal = str(latest_sig_obj.signal)
            latest_components = latest_sig_obj.components or (all_comp[-1] if all_comp else {})

    if completed_candles_df is not None and not completed_candles_df.empty:
        last_bar_dt = pd.to_datetime(completed_candles_df.iloc[-1]["timestamp"])
        last_bar_str = last_bar_dt.strftime("%Y-%m-%d %H:%M:%S")
        bar_closed_at_str = (last_bar_dt + timedelta(minutes=tf_val)).strftime("%H:%M:%S")
    else:
        last_bar_dt = now_dt - timedelta(minutes=tf_val)
        last_bar_str = None
        bar_closed_at_str = now_dt.strftime("%H:%M:%S")

    if latest_signal == "LONG":
        sig_disp, sig_color = "LONG", "#00e676"
    elif latest_signal == "SHORT":
        sig_disp, sig_color = "SHORT", "#ff5252"
    else:
        sig_disp, sig_color = "HOLD", "#ffd600"

    open_sym = str((active_open_trade or {}).get("symbol") or "").strip().upper()
    is_open_leg = bool(active_open_trade is not None and sym and open_sym == sym.upper())
    long_trigger_ready = is_option_long_signal_valid(
        opt_type=opt_type,
        latest_signal=latest_signal,
        latest_score=latest_score,
        long_th=long_th,
        side_val=side_val,
        min_long_score=MIN_OPTION_LONG_SCORE,
    )

    if strike is None and sym:
        parsed_s = parse_oipulse_contract_symbol(sym, underlying=underlying_name)
        if parsed_s:
            strike = parsed_s.get("strike")

    return {
        "symbol": sym,
        "option_type": opt_type,
        "strike": strike,
        "candles_df": candles_df,
        "completed_candles_df": completed_candles_df,
        "scored_candles": scored_candles,
        "live_ltp": live_ltp,
        "ltp": live_ltp,
        "day_high": day_high_val,
        "day_low": day_low_val,
        "bar35_price": bar35_price_val,
        "bar35_time": bar35_time_str,
        "candle_count": candle_count_val,
        "latest_score": latest_score,
        "score": latest_score,
        "latest_signal": latest_signal,
        "signal": latest_signal,
        "latest_components": latest_components,
        "indicator_details": build_indicator_detail_texts(scored_candles, ind_cfg),
        "last_bar_str": last_bar_str,
        "bar_closed_at_str": bar_closed_at_str,
        "sig_disp": sig_disp,
        "sig_color": sig_color,
        "long_trigger_ready": long_trigger_ready,
        "is_open_trade_leg": is_open_leg,
    }


def render_option_candlestick_chart(
    candles_df: Optional[pd.DataFrame],
    completed_candles_df: Optional[pd.DataFrame],
    instrument_name: str,
    timeframe_m: int,
    ind_cfg: Dict[str, Any],
    active_open_trade: Optional[Dict[str, Any]] = None,
    chart_key: Optional[str] = None,
    title_prefix: str = "📈 Live Current Date Chart",
):
    """Renders an interactive Plotly Candlestick + EMA 9/21 + Volume + Vol MA chart for an instrument."""
    if candles_df is None or candles_df.empty or not HAS_PLOTLY:
        st.info(f"📊 Waiting for intraday candles to render chart for `{instrument_name}`...")
        return

    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.04,
        subplot_titles=(
            f"{title_prefix}: {instrument_name} ({timeframe_m}m - Market Hours 09:15 to 15:30)",
            "📊 Volume",
        ),
        row_heights=[0.75, 0.25],
    )
    chart_source_df = completed_candles_df if (completed_candles_df is not None and not completed_candles_df.empty) else candles_df
    plot_slice = chart_source_df.tail(60).copy()
    fig.add_trace(go.Candlestick(
        x=plot_slice["timestamp"].astype(str),
        open=plot_slice["open"],
        high=plot_slice["high"],
        low=plot_slice["low"],
        close=plot_slice["close"],
        name=instrument_name,
        increasing_line_color="#00e676",
        decreasing_line_color="#ff5252",
    ), row=1, col=1)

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

    if active_open_trade:
        ep = float(active_open_trade.get("entry_price", 0.0))
        fig.add_hline(y=ep, line_dash="dash", line_color="#2979ff", annotation_text=f"Entry: ₹{ep:.2f}", row=1, col=1)
        if active_open_trade.get("stop_loss"):
            sl_line_val = float(active_open_trade["stop_loss"])
            sl_lbl = f"TSL: ₹{sl_line_val:.2f}" if sl_line_val >= ep else f"SL: ₹{sl_line_val:.2f}"
            fig.add_hline(y=sl_line_val, line_dash="dot", line_color="#ff5252", annotation_text=sl_lbl, row=1, col=1)
        if active_open_trade.get("target"):
            tp_line_val = float(active_open_trade["target"])
            fig.add_hline(y=tp_line_val, line_dash="dot", line_color="#00e676", annotation_text=f"TP: ₹{tp_line_val:.2f}", row=1, col=1)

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
    if chart_key:
        st.plotly_chart(fig, use_container_width=True, key=chart_key)
    else:
        st.plotly_chart(fig, use_container_width=True)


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


def should_evaluate_signal_bar_close(
    strategy_name: str,
    last_bar_str: Optional[str],
    session_state: Any,
    state_prefix: str = "paper",
) -> bool:
    """
    Ensures trade entry signals are evaluated strictly ONCE at the close of a new completed
    signal bar, and NEVER instantly upon strategy initiation/selection on a pre-existing candle.
    """
    if not strategy_name or not last_bar_str:
        return False

    baseline_key = f"{state_prefix}_baseline_bar_map"
    checked_key = f"{state_prefix}_last_checked_bar_map"
    active_strat_key = f"{state_prefix}_active_strategy_tracker"

    if baseline_key not in session_state or not isinstance(session_state[baseline_key], dict):
        session_state[baseline_key] = {}
    if checked_key not in session_state or not isinstance(session_state[checked_key], dict):
        session_state[checked_key] = {}

    baseline_map = session_state[baseline_key]
    checked_map = session_state[checked_key]
    prev_active_strat = session_state.get(active_strat_key)

    # When initiating or switching strategies, baseline the existing latest bar so we wait for the next bar close
    if prev_active_strat != strategy_name or strategy_name not in baseline_map:
        session_state[active_strat_key] = strategy_name
        baseline_map[strategy_name] = last_bar_str
        checked_map[strategy_name] = last_bar_str
        return False

    prev_checked_bar = checked_map.get(strategy_name)
    if prev_checked_bar is None:
        checked_map[strategy_name] = last_bar_str
        return False

    if last_bar_str > prev_checked_bar:
        checked_map[strategy_name] = last_bar_str
        return True

    return False


def get_completed_signal_candles(
    candles_df: Optional[pd.DataFrame],
    timeframe_m: int = 1,
    now_dt: Optional[datetime] = None,
) -> pd.DataFrame:
    """
    Returns completed intraday candles by excluding any trailing unclosed / in-progress
    forming candle (where bar_timestamp + timeframe > now_dt on the current session date,
    or where trailing bar volume is 0 while earlier bars have positive volume).
    Ensures Volume and all strategy indicators evaluate on the last completed Signal Bar Close.
    """
    if candles_df is None or candles_df.empty or len(candles_df) <= 1:
        return candles_df if candles_df is not None else pd.DataFrame()

    df = candles_df.copy()
    tf_val = max(1, int(timeframe_m or 1))
    ref_now = now_dt or datetime.now()

    while len(df) > 1:
        last_row = df.iloc[-1]
        try:
            last_ts = pd.to_datetime(last_row["timestamp"])
            if getattr(last_ts, "tzinfo", None) is not None:
                last_ts = last_ts.tz_localize(None)
        except Exception:
            break

        bar_close_dt = last_ts + timedelta(minutes=tf_val)
        is_unclosed_time = (last_ts.date() == ref_now.date()) and (bar_close_dt > ref_now)

        last_vol = float(pd.to_numeric(last_row.get("volume", 0), errors="coerce") or 0.0)
        prev_vols = pd.to_numeric(df.iloc[:-1]["volume"], errors="coerce").fillna(0.0)
        is_trailing_zero_vol = (last_vol <= 0.0) and bool((prev_vols > 0.0).any())

        if is_unclosed_time or is_trailing_zero_vol:
            df = df.iloc[:-1].reset_index(drop=True)
        else:
            break

    return df



def build_indicator_detail_texts(scored_candles: Optional[pd.DataFrame], ind_cfg: Optional[Dict[str, Any]]) -> Dict[str, str]:
    """
    Builds human-readable actual values for the completed Signal Bar (last row of scored_candles)
    so the 'Score details of Signal Bar Close' card shows WHY each indicator scored tick / cross
    (e.g. RSI value vs configured bands, Volume ratio vs min ratio and consecutive close trend).
    Display only - does not change any scoring condition.
    """
    out: Dict[str, str] = {}
    if scored_candles is None or scored_candles.empty:
        return out
    cfg = ind_cfg or {}
    row = scored_candles.iloc[-1]

    # 1. EMA
    try:
        if "ema20" in scored_candles.columns and "ema50" in scored_candles.columns:
            fast_p = int(cfg.get("ema_fast", 20))
            slow_p = int(cfg.get("ema_slow", 50))
            e_fast = row.get(f"ema{fast_p}") if f"ema{fast_p}" in row else row.get("ema20")
            e_slow = row.get(f"ema{slow_p}") if f"ema{slow_p}" in row else row.get("ema50")
            c_val = float(row.get("close", 0.0))
            if pd.notna(e_fast) and pd.notna(e_slow):
                out["ema"] = f"Close {c_val:.2f} | EMA({fast_p}) = {float(e_fast):.2f}, EMA({slow_p}) = {float(e_slow):.2f}"
            elif pd.notna(e_fast):
                out["ema"] = f"Close {c_val:.2f} | EMA({fast_p}) = {float(e_fast):.2f}"
    except Exception:
        pass

    # 2. RSI
    try:
        rsi_col = "rsi14" if "rsi14" in scored_candles.columns else ("rsi" if "rsi" in scored_candles.columns else None)
        if rsi_col is not None and pd.notna(row.get(rsi_col)):
            out["rsi"] = (
                f"RSI({int(cfg.get('rsi_period', 14))}) = {float(row[rsi_col]):.2f} | "
                f"Bull {float(cfg.get('rsi_bull_low', 55)):g}-{float(cfg.get('rsi_bull_high', 85)):g}, "
                f"Bear {float(cfg.get('rsi_bear_low', 30)):g}-{float(cfg.get('rsi_bear_high', 45)):g}"
            )
    except Exception:
        pass

    # 3. MACD
    try:
        if "macd" in scored_candles.columns and "macd_signal" in scored_candles.columns:
            m_val = row.get("macd")
            s_val = row.get("macd_signal")
            h_val = row.get("macd_hist")
            if pd.notna(m_val) and pd.notna(s_val):
                h_f = float(h_val) if pd.notna(h_val) else (float(m_val) - float(s_val))
                out["macd"] = f"MACD = {float(m_val):.2f}, Signal = {float(s_val):.2f}, Hist = {h_f:+.2f}"
    except Exception:
        pass

    # 4. VWAP
    try:
        if "vwap" in scored_candles.columns and pd.notna(row.get("vwap")):
            v_val = float(row.get("vwap", 0.0))
            c_val = float(row.get("close", 0.0))
            out["vwap"] = f"VWAP = {v_val:.2f} | Close = {c_val:.2f} ({'Above' if c_val > v_val else 'Below'})"
    except Exception:
        pass

    # 5. ADX
    try:
        if "adx" in scored_candles.columns and pd.notna(row.get("adx")):
            adx_val = float(row.get("adx", 0.0))
            p_di = float(row.get("plus_di", 0.0))
            m_di = float(row.get("minus_di", 0.0))
            min_adx = float(cfg.get("adx_min", 20.0))
            out["adx"] = f"ADX({int(cfg.get('adx_period', 14))}) = {adx_val:.2f} (min {min_adx:g}) | +DI = {p_di:.2f}, -DI = {m_di:.2f}"
    except Exception:
        pass

    # 6. Volume
    try:
        if "volume_ratio" in scored_candles.columns and pd.notna(row.get("volume_ratio")):
            k = max(1, int(cfg.get("volume_consecutive", 2)))
            closes = pd.to_numeric(scored_candles["close"], errors="coerce").tail(k + 1).tolist()
            arrows = "".join("+" if b > a else ("-" if b < a else "=") for a, b in zip(closes[:-1], closes[1:]))
            out["volume"] = (
                f"Vol {float(row.get('volume', 0)):,.0f} / MA{int(cfg.get('volume_period', 20))} "
                f"{float(row.get('volume_ma', 0) or 0):,.0f} = {float(row['volume_ratio']):.2f}x "
                f"(min {float(cfg.get('volume_ratio_min', 1.2)):g}x) | {k}-bar trend: {arrows}"
            )
    except Exception:
        pass

    # 7. Higher High
    try:
        if bool(cfg.get("higher_high_enabled", False)):
            period_hh = int(cfg.get("higher_high_period", 35))
            c_val = float(row.get("close", 0.0))
            if len(scored_candles) >= period_hh + 1:
                hh_val = float(scored_candles["high"].iloc[-(period_hh + 1):-1].max())
            else:
                hh_val = float(scored_candles["high"].iloc[:-1].max()) if len(scored_candles) > 1 else c_val
            out["higher_high"] = f"Close {c_val:.2f} vs {period_hh}-bar High {hh_val:.2f} ({'Breakout' if c_val > hh_val else 'Below High'})"
    except Exception:
        pass

    # 8. Lower Low
    try:
        if bool(cfg.get("lower_low_enabled", False)):
            period_ll = int(cfg.get("lower_low_period", 35))
            c_val = float(row.get("close", 0.0))
            if len(scored_candles) >= period_ll + 1:
                ll_val = float(scored_candles["low"].iloc[-(period_ll + 1):-1].min())
            else:
                ll_val = float(scored_candles["low"].iloc[:-1].min()) if len(scored_candles) > 1 else c_val
            out["lower_low"] = f"Close {c_val:.2f} vs {period_ll}-bar Low {ll_val:.2f} ({'Breakdown' if c_val < ll_val else 'Above Low'})"
    except Exception:
        pass

    # 9. HMA
    try:
        if "hma" in scored_candles.columns and pd.notna(row.get("hma")):
            h_val = float(row.get("hma", 0.0))
            c_val = float(row.get("close", 0.0))
            h_period = int(cfg.get("hma_period", 100))
            out["hma"] = f"HMA({h_period}) = {h_val:.2f} | Close = {c_val:.2f} ({'Above' if c_val > h_val else 'Below'})"
    except Exception:
        pass

    # 10. Supertrend
    try:
        if "supertrend_simple" in scored_candles.columns and pd.notna(row.get("supertrend_simple")):
            st_s = float(row.get("supertrend_simple", 0.0))
            st_c = float(row.get("supertrend_complex", st_s))
            c_val = float(row.get("close", 0.0))
            st_p = int(cfg.get("supertrend_period", 10))
            st_m_s = float(cfg.get("supertrend_mult_simple", 2.0))
            st_m_c = float(cfg.get("supertrend_mult_complex", 4.0))
            is_bull = c_val > st_s and c_val > st_c
            is_bear = c_val < st_s and c_val < st_c
            st_status = "Bullish" if is_bull else ("Bearish" if is_bear else "Neutral")
            out["supertrend"] = f"ST({st_p},{st_m_s:g}) = {st_s:.2f}, ST({st_p},{st_m_c:g}) = {st_c:.2f} | {st_status}"
    except Exception:
        pass

    # 11. Bollinger
    try:
        if "bb_mid" in scored_candles.columns and pd.notna(row.get("bb_mid")):
            b_mid = float(row.get("bb_mid", 0.0))
            b_up = float(row.get("bb_upper", 0.0))
            b_low = float(row.get("bb_lower", 0.0))
            out["bollinger"] = f"BB Mid = {b_mid:.2f}, Upper = {b_up:.2f}, Lower = {b_low:.2f}"
    except Exception:
        pass

    # 12. Stochastic
    try:
        if "stoch_k" in scored_candles.columns and pd.notna(row.get("stoch_k")):
            s_k = float(row.get("stoch_k", 0.0))
            s_d = float(row.get("stoch_d", 0.0))
            out["stochastic"] = f"%K = {s_k:.2f}, %D = {s_d:.2f}"
    except Exception:
        pass

    # 13. OBV
    try:
        if "obv" in scored_candles.columns and pd.notna(row.get("obv")):
            o_val = float(row.get("obv", 0.0))
            o_ma = float(row.get("obv_ma", 0.0))
            out["obv"] = f"OBV = {o_val:,.0f}, OBV MA = {o_ma:,.0f}"
    except Exception:
        pass

    return out


def render_html_block(html_content: str):
    """
    Renders raw HTML safely in Streamlit without triggering Markdown's code block parser
    or stripping positioned progress-bar styles. Uses st.html() on Streamlit >= 1.33 with
    safe fallback to st.markdown(..., unsafe_allow_html=True).
    """
    cleaned_lines = [line.strip() for line in html_content.strip().splitlines() if line.strip()]
    cleaned_html = "".join(cleaned_lines)
    if hasattr(st, "html"):
        st.html(cleaned_html)
    else:
        st.markdown(cleaned_html, unsafe_allow_html=True)


def compute_cushion_ribbon_metrics(
    e_side: str,
    e_p: float,
    live_ltp: float,
    sl: float,
    tgt: float,
    trade_qty: int,
    charges: float = 40.0,
) -> Dict[str, Any]:
    """Computes live HUD cushion ribbon progress, entry marker position, risk cushion, and P&L phase."""
    side_u = str(e_side or "LONG").upper()
    gross_pnl = (live_ltp - e_p) * trade_qty if side_u == "LONG" else (e_p - live_ltp) * trade_qty
    pnl_pct = ((live_ltp - e_p) / e_p * 100.0) if (e_p > 0 and side_u == "LONG") else (((e_p - live_ltp) / e_p * 100.0) if e_p > 0 else 0.0)
    net_pnl = gross_pnl - charges

    if side_u == "LONG":
        dist_tgt_pts = max(0.0, tgt - live_ltp) if tgt > 0 else 0.0
        dist_sl_pts = max(0.0, live_ltp - sl) if sl > 0 else 0.0
        span = (tgt - sl) if (tgt > sl and sl > 0) else 0.0
        prog_pct = max(0.0, min(100.0, ((live_ltp - sl) / span) * 100.0)) if span > 0 else 50.0
        entry_pct = max(0.0, min(100.0, ((e_p - sl) / span) * 100.0)) if span > 0 else 15.0
        sl_locked_profit = sl > 0 and e_p > 0 and sl >= e_p
        locked_pct = ((sl - e_p) / e_p * 100.0) if sl_locked_profit else 0.0
    else:
        dist_tgt_pts = max(0.0, live_ltp - tgt) if tgt > 0 else 0.0
        dist_sl_pts = max(0.0, sl - live_ltp) if sl > 0 else 0.0
        span = (sl - tgt) if (sl > tgt and tgt > 0) else 0.0
        prog_pct = max(0.0, min(100.0, ((sl - live_ltp) / span) * 100.0)) if span > 0 else 50.0
        entry_pct = max(0.0, min(100.0, ((sl - e_p) / span) * 100.0)) if span > 0 else 15.0
        sl_locked_profit = sl > 0 and e_p > 0 and sl <= e_p
        locked_pct = ((e_p - sl) / e_p * 100.0) if sl_locked_profit else 0.0

    dist_tgt_pct = (dist_tgt_pts / live_ltp * 100.0) if live_ltp > 0 else 0.0
    dist_sl_pct = (dist_sl_pts / live_ltp * 100.0) if live_ltp > 0 else 0.0
    rr_ratio = abs(tgt - e_p) / abs(e_p - sl) if abs(e_p - sl) > 0.01 else 2.0

    if net_pnl > 0:
        phase_badge = "🟢 PROFIT RUNNING"
        phase_color = "#00e676"
        bar_grad = "linear-gradient(90deg, #0ea5e9 0%, #10b981 100%)" if not sl_locked_profit else "linear-gradient(90deg, #10b981 0%, #34d399 100%)"
        dot_color = "#00e676"
    elif gross_pnl > 0:
        phase_badge = "🟡 COVERING CHARGES"
        phase_color = "#fbbf24"
        bar_grad = "linear-gradient(90deg, #f59e0b 0%, #38bdf8 100%)"
        dot_color = "#fbbf24"
    elif abs(gross_pnl) < 1.0:
        phase_badge = "🟡 AT BREAKEVEN"
        phase_color = "#ffd600"
        bar_grad = "linear-gradient(90deg, #f59e0b 0%, #3b82f6 100%)"
        dot_color = "#ffd600"
    else:
        phase_badge = "🔴 UNDER WATER"
        phase_color = "#ff5252"
        bar_grad = "linear-gradient(90deg, #dc2626 0%, #f97316 100%)"
        dot_color = "#ff5252"

    return {
        "gross_pnl": gross_pnl,
        "net_pnl": net_pnl,
        "pnl_pct": pnl_pct,
        "charges": charges,
        "dist_tgt_pts": dist_tgt_pts,
        "dist_tgt_pct": dist_tgt_pct,
        "dist_sl_pts": dist_sl_pts,
        "dist_sl_pct": dist_sl_pct,
        "prog_pct": prog_pct,
        "entry_pct": entry_pct,
        "rr_ratio": rr_ratio,
        "sl_locked_profit": sl_locked_profit,
        "locked_pct": locked_pct,
        "phase_badge": phase_badge,
        "phase_color": phase_color,
        "bar_grad": bar_grad,
        "dot_color": dot_color,
    }


def build_score_details_html(
    strategy_name: str,
    indicator_scores: Optional[Dict[str, int]] = None,
    ind_cfg: Optional[Dict[str, Any]] = None,
    latest_score: int = 0,
    bar_closed_at_str: Optional[str] = None,
    long_th: int = 1,
    short_th: int = -1,
    indicator_details: Optional[Dict[str, str]] = None,
    broker_name: str = "Live Broker",
    instrument_symbol: Optional[str] = None,
) -> str:
    """
    Renders the 'Score details of Signal Bar Close' section displaying all enabled indicators
    of the active strategy, each indicator's score level with (green tick) / (red cross),
    and the total consensus score.
    """
    scores = indicator_scores or {}
    details = indicator_details or {}
    cfg = ind_cfg or {}
    if not cfg and strategy_name:
        strat_def = get_strategy(strategy_name)
        if strat_def:
            cfg = strat_def.get("indicators", {})

    indicator_specs = [
        ("ema", "ema_enabled", "EMA", True),
        ("rsi", "rsi_enabled", "RSI", True),
        ("macd", "macd_enabled", "MACD", True),
        ("vwap", "vwap_enabled", "VWAP", True),
        ("adx", "adx_enabled", "ADX", True),
        ("volume", "volume_enabled", "Volume", True),
        ("higher_high", "higher_high_enabled", "Higher High", False),
        ("lower_low", "lower_low_enabled", "Lower Low", False),
        ("supertrend", "supertrend_enabled", "Supertrend", False),
        ("hma", "hma_enabled", "HMA", False),
        ("bollinger", "bollinger_enabled", "Bollinger", False),
        ("stochastic", "stoch_enabled", "Stochastic", False),
        ("obv", "obv_enabled", "OBV", False),
    ]

    active_items = []
    for comp_key, enable_key, label, default_on in indicator_specs:
        is_enabled = bool(cfg.get(enable_key, default_on))
        if is_enabled or comp_key in scores:
            score_val = int(scores.get(comp_key, 0))
            if score_val > 0:
                score_str = f"{score_val} (green tick)"
                icon = "✅"
                badge_color = "#10b981"
                badge_bg = "rgba(16, 185, 129, 0.15)"
                badge_border = "rgba(16, 185, 129, 0.35)"
            elif score_val == 0:
                score_str = f"0 (red cross)"
                icon = "❌"
                badge_color = "#ef4444"
                badge_bg = "rgba(239, 68, 68, 0.12)"
                badge_border = "rgba(239, 68, 68, 0.3)"
            else:
                score_str = f"{score_val} (red cross)"
                icon = "❌"
                badge_color = "#f59e0b"
                badge_bg = "rgba(245, 158, 11, 0.15)"
                badge_border = "rgba(245, 158, 11, 0.35)"
            active_items.append({
                "label": label,
                "score": score_val,
                "score_str": score_str,
                "icon": icon,
                "color": badge_color,
                "bg": badge_bg,
                "border": badge_border,
                "detail": details.get(comp_key, ""),
            })

    items_html = ""
    for item in active_items:
        items_html += f"""
        <div style="background: rgba(30, 41, 59, 0.7); border: 1px solid {item['border']}; border-radius: 6px; padding: 7px 12px; display: flex; justify-content: space-between; align-items: center;">
            <span style="color: #cbd5e1; font-weight: 600; font-size: 0.88rem;">{item['label']}:{f'<br><span style="color: #94a3b8; font-weight: 400; font-size: 0.74rem;">{item["detail"]}</span>' if item.get('detail') else ''}</span>
            <span style="color: {item['color']}; font-weight: 700; font-size: 0.88rem; background: {item['bg']}; border: 1px solid {item['border']}; padding: 2px 8px; border-radius: 4px;">
                {item['score_str']} {item['icon']}
            </span>
        </div>
        """

    time_sub = f"Bar Closed at <b>{bar_closed_at_str}</b>" if bar_closed_at_str else "Latest Candle Close"
    inst_badge_html = ""
    if instrument_symbol:
        sym_u = str(instrument_symbol).strip().upper()
        if sym_u.endswith("PE"):
            ib_bg, ib_fg, ib_bd, ib_icon = "rgba(239, 68, 68, 0.16)", "#f87171", "rgba(239, 68, 68, 0.45)", "🔴"
        elif sym_u.endswith("CE"):
            ib_bg, ib_fg, ib_bd, ib_icon = "rgba(16, 185, 129, 0.16)", "#34d399", "rgba(16, 185, 129, 0.45)", "🟢"
        else:
            ib_bg, ib_fg, ib_bd, ib_icon = "rgba(148, 163, 184, 0.16)", "#e2e8f0", "rgba(148, 163, 184, 0.35)", "📌"
        inst_badge_html = (
            f'<span style="background: {ib_bg}; color: {ib_fg}; border: 1px solid {ib_bd}; '
            f'padding: 3px 10px; border-radius: 4px; font-size: 0.82rem; font-weight: 700;">'
            f'{ib_icon} {instrument_symbol}</span>'
        )

    opt_long_req = max(int(long_th), MIN_OPTION_LONG_SCORE + 1)
    score_meets_opt_long = int(latest_score) > MIN_OPTION_LONG_SCORE and int(latest_score) >= int(long_th)
    opt_trigger_badge = (
        f'<span style="background: rgba(16, 185, 129, 0.2); color: #34d399; border: 1px solid rgba(16, 185, 129, 0.45); '
        f'padding: 2px 8px; border-radius: 4px; font-size: 0.78rem; font-weight: 700; margin-left: 8px;">'
        f'✅ BUY LONG MATCH (&gt; +{MIN_OPTION_LONG_SCORE})</span>'
        if score_meets_opt_long
        else f'<span style="font-size: 0.78rem; color: #94a3b8; margin-left: 8px;">(BUY Long Trigger: Score &gt; +{MIN_OPTION_LONG_SCORE}, i.e. &ge; +{opt_long_req})</span>'
    )

    html = f"""
    <div style="background: linear-gradient(135deg, rgba(15, 23, 42, 0.96), rgba(30, 41, 59, 0.96)); border: 1px solid rgba(16, 185, 129, 0.45); border-radius: 10px; padding: 14px 18px; margin: 0 0 16px 0; box-shadow: 0 4px 20px rgba(0, 0, 0, 0.35); font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;">
        <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px; margin-bottom: 12px; border-bottom: 1px solid rgba(148, 163, 184, 0.2); padding-bottom: 8px;">
            <div style="display: flex; align-items: center; gap: 10px; flex-wrap: wrap;">
                <span style="font-size: 0.98rem; font-weight: 700; color: #10b981; letter-spacing: 0.3px;">
                    📊 Score details of Signal Bar Close
                </span>
                {inst_badge_html}
                <span style="background: rgba(56, 189, 248, 0.15); color: #38bdf8; border: 1px solid rgba(56, 189, 248, 0.35); padding: 3px 10px; border-radius: 4px; font-size: 0.82rem; font-weight: 600;">
                    Strategy Name: {strategy_name}
                </span>
            </div>
            <div style="font-size: 0.82rem; color: #94a3b8;">
                ⏱️ {time_sub} &nbsp;|&nbsp; 🔄 <i>Refreshes dynamically with {broker_name} Live 2s loop</i>
            </div>
        </div>
        <div style="display: grid; grid-template-columns: repeat(auto-fill, minmax(210px, 1fr)); gap: 8px; margin-bottom: 12px;">
            {items_html}
        </div>
        <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px; border-top: 1px solid rgba(148, 163, 184, 0.15); padding-top: 8px; font-size: 0.92rem;">
            <div>
                <span style="color: #cbd5e1; font-weight: 600;">Total Score:</span>
                <span style="color: #38bdf8; font-weight: 800; font-size: 1.15rem; margin-left: 6px;">{latest_score}</span>
                <span style="display: none;">Total Score; {latest_score}</span>
                <span style="font-size: 0.8rem; color: #94a3b8; margin-left: 8px;">(Threshold: Long &ge; {long_th} | Short &le; {short_th})</span>
                {opt_trigger_badge}
            </div>
            <div style="font-size: 0.8rem; color: #94a3b8;">
                Strategy: <b>{strategy_name}</b> &nbsp;|&nbsp; Enabled Indicators: <b>{len(active_items)}</b>
            </div>
        </div>
    </div>
    """
    return html


def render_paper_trade_hud_and_watchtower(
    is_live_running: bool,
    active_open_trade: Optional[dict],
    live_ltp: float,
    candles_df: Optional[pd.DataFrame],
    timeframe_m: int,
    strategy_sq_time: time,
    rem_seconds: int,
    next_check_str: str,
    latest_score: int,
    sig_disp: str,
    sig_color: str,
    long_th: int,
    short_th: int,
    lot_size: int,
    selected_strat: str,
    active_instrument: str,
    snooze_min: int = 0,
    last_exit_dt: Optional[datetime] = None,
    indicator_scores: Optional[Dict[str, int]] = None,
    ind_cfg: Optional[Dict[str, Any]] = None,
    bar_closed_at_str: Optional[str] = None,
    indicator_details: Optional[Dict[str, str]] = None,
    broker_name: str = "Live Broker",
    other_open_trade_symbol: Optional[str] = None,
):
    """
    Renders Hybrid Live Trade Status:
    1. Persistent Top HUD Ribbon (Stopwatch, Bar Countdown, Proximity Track Bar, P&L)
    2. Collapsible 'Trade Watchtower' 4-Card Deck (In-depth lifecycle, target/SL delta, P&L, signal radar)
    """
    now_dt = datetime.now()
    tf_val = max(1, timeframe_m)

    # Square-off Countdown
    sq_dt = datetime.combine(now_dt.date(), strategy_sq_time)
    if sq_dt > now_dt:
        sq_rem_sec = int((sq_dt - now_dt).total_seconds())
        sq_h, rem_sq = divmod(sq_rem_sec, 3600)
        sq_m, sq_s = divmod(rem_sq, 60)
        sq_rem_str = f"{sq_h:02d}h {sq_m:02d}m {sq_s:02d}s"
    else:
        sq_rem_str = "00h 00m 00s (Reached)"

    # Cooldown remaining
    cooldown_str = None
    if snooze_min > 0 and last_exit_dt:
        s_end = last_exit_dt + timedelta(minutes=snooze_min)
        if now_dt < s_end:
            rem_s = int((s_end - now_dt).total_seconds())
            sm, ss = divmod(rem_s, 60)
            cooldown_str = f"{sm:02d}m {ss:02d}s"

    if active_open_trade is not None:
        tid = active_open_trade.get("trade_id") or active_open_trade.get("id") or 5001
        e_side = str(active_open_trade.get("side", "LONG")).upper()
        e_p = float(active_open_trade.get("entry_price", live_ltp))
        trade_qty = int(active_open_trade.get("quantity", lot_size))
        tgt = float(active_open_trade.get("target") or 0.0)
        sl = float(active_open_trade.get("stop_loss") or 0.0)
        trade_sym = str(active_open_trade.get("symbol") or active_instrument)

        e_time_str = active_open_trade.get("entry_time") or ""
        elapsed_str = "00m 00s"
        if e_time_str:
            try:
                e_dt = pd.to_datetime(e_time_str)
                elapsed_sec = max(0, int((now_dt - e_dt).total_seconds()))
                eh, er = divmod(elapsed_sec, 3600)
                em, es = divmod(er, 60)
                elapsed_str = f"{eh:02d}:{em:02d}:{es:02d}" if eh > 0 else f"{em:02d}m {es:02d}s"
            except Exception:
                pass

        candle_count = 1
        if candles_df is not None and not candles_df.empty and e_time_str:
            try:
                c_after = candles_df[pd.to_datetime(candles_df["timestamp"]) >= pd.to_datetime(e_time_str)]
                candle_count = max(1, len(c_after))
            except Exception:
                pass

        m = compute_cushion_ribbon_metrics(
            e_side=e_side,
            e_p=e_p,
            live_ltp=live_ltp,
            sl=sl,
            tgt=tgt,
            trade_qty=trade_qty,
            charges=40.0,
        )
        gross_pnl = m["gross_pnl"]
        pnl_pct = m["pnl_pct"]
        charges = m["charges"]
        net_pnl = m["net_pnl"]
        pnl_color = "#00e676" if net_pnl >= 0 else "#ff5252"
        pnl_bg = "rgba(0, 230, 118, 0.15)" if net_pnl >= 0 else "rgba(255, 82, 82, 0.15)"
        pnl_sign = "+" if net_pnl >= 0 else ""

        dist_tgt_pts = m["dist_tgt_pts"]
        dist_tgt_pct = m["dist_tgt_pct"]
        dist_sl_pts = m["dist_sl_pts"]
        dist_sl_pct = m["dist_sl_pct"]
        prog_pct = m["prog_pct"]
        entry_pct = m["entry_pct"]
        rr_ratio = m["rr_ratio"]
        phase_badge = m["phase_badge"]
        phase_color = m["phase_color"]
        bar_grad = m["bar_grad"]
        dot_color = m["dot_color"]
        sl_locked_profit = m["sl_locked_profit"]
        locked_pct = m["locked_pct"]

        cushion_label = (
            f"🔒 Profit Locked: <b style='color: #10b981;'>+{locked_pct:.1f}%</b> &bull; Cushion: <b style='color: #cbd5e1;'>{dist_sl_pct:.1f}%</b>"
            if sl_locked_profit
            else f"Risk Cushion: <b style='color: #cbd5e1;'>{dist_sl_pct:.1f}%</b> ({dist_sl_pts:.2f} pts)"
        )
        dot_left_pct = max(1.0, min(99.0, prog_pct))
        fill_width_pct = max(2.0, min(100.0, prog_pct)) if prog_pct > 0 else 0.0

        # 1. Top HUD Ribbon
        render_html_block(f"""
        <div style="background: linear-gradient(135deg, rgba(15, 23, 42, 0.96), rgba(30, 41, 59, 0.96)); border: 1px solid rgba(59, 130, 246, 0.45); border-radius: 10px; padding: 14px 18px; margin: 12px 0 16px 0; box-shadow: 0 4px 20px rgba(0, 0, 0, 0.4); font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;">
            <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px; margin-bottom: 12px;">
                <div style="display: flex; align-items: center; gap: 10px;">
                    <span style="background: rgba(0, 230, 118, 0.2); color: #00e676; border: 1px solid #00e676; padding: 4px 10px; border-radius: 6px; font-weight: 700; font-size: 0.85rem; letter-spacing: 0.5px;">
                        🟢 TRADE #{tid} ACTIVE
                    </span>
                    <span style="color: #f8fafc; font-weight: 600; font-size: 0.95rem;">
                        {trade_sym} ({e_side} x{trade_qty})
                    </span>
                    <span style="background: rgba(59, 130, 246, 0.15); color: #60a5fa; border: 1px solid rgba(59, 130, 246, 0.3); padding: 2px 8px; border-radius: 4px; font-size: 0.8rem; font-weight: 600;">
                        Candle #{candle_count} ({tf_val}m)
                    </span>
                </div>
                <div style="display: flex; align-items: center; gap: 14px; font-size: 0.88rem; color: #cbd5e1;">
                    <span>⏱️ <b>In Trade:</b> <span style="color: #38bdf8; font-weight: 700; font-family: monospace; font-size: 0.95rem;">{elapsed_str}</span></span>
                    <span>⏳ <b>Bar Close:</b> <span style="color: #fbbf24; font-weight: 700; font-family: monospace;">{rem_seconds}s</span></span>
                    <span>🛑 <b>Sq-Off:</b> <span style="color: #f87171; font-weight: 700; font-family: monospace;">{sq_rem_str}</span></span>
                    <span style="background: {pnl_bg}; color: {pnl_color}; border: 1px solid {pnl_color}; padding: 3px 10px; border-radius: 6px; font-weight: 700; font-size: 0.92rem;">
                        {pnl_sign}₹{net_pnl:,.2f} ({pnl_pct:+.2f}%)
                    </span>
                </div>
            </div>
            <div style="background: rgba(15, 23, 42, 0.85); border: 1px solid rgba(148, 163, 184, 0.2); border-radius: 8px; padding: 10px 14px;">
                <div style="display: flex; justify-content: space-between; font-size: 0.82rem; margin-bottom: 8px;">
                    <span style="color: #ef4444; font-weight: 600;">🛑 SL: ₹{sl:.2f} <span style="color: #94a3b8; font-weight: normal;">({dist_sl_pts:.2f} pts away)</span></span>
                    <span style="color: #38bdf8; font-weight: 600;">🔵 Entry: ₹{e_p:.2f} &nbsp;|&nbsp; Current LTP: <b style="color: #ffffff;">₹{live_ltp:.2f}</b></span>
                    <span style="color: #10b981; font-weight: 600;">🎯 Target: ₹{tgt:.2f} <span style="color: #94a3b8; font-weight: normal;">({dist_tgt_pts:.2f} pts away)</span></span>
                </div>
                <div style="position: relative; height: 14px; width: 100%; background: #1e293b; border: 1px solid rgba(148, 163, 184, 0.25); border-radius: 999px; overflow: visible;">
                    <div style="position: absolute; left: 0; top: 0; height: 100%; width: {entry_pct:.1f}%; background: rgba(239, 68, 68, 0.22); border-radius: 999px 0 0 999px;">&nbsp;</div>
                    <div style="position: absolute; left: 0; top: 0; height: 100%; width: {fill_width_pct:.1f}%; background: {bar_grad}; border-radius: 999px; box-shadow: 0 0 10px {dot_color}; transition: width 0.3s ease;">&nbsp;</div>
                    <div title="Entry ₹{e_p:.2f}" style="position: absolute; left: {entry_pct:.1f}%; top: -3px; height: 20px; width: 2px; background: #38bdf8; box-shadow: 0 0 6px #38bdf8; z-index: 2;">&nbsp;</div>
                    <div title="LTP ₹{live_ltp:.2f} ({prog_pct:.1f}%)" style="position: absolute; left: calc({dot_left_pct:.1f}% - 7px); top: -1px; height: 14px; width: 14px; background: {dot_color}; border: 2px solid #ffffff; border-radius: 50%; box-shadow: 0 0 10px {dot_color}; z-index: 3;">&nbsp;</div>
                </div>
                <div style="display: flex; justify-content: space-between; font-size: 0.76rem; color: #94a3b8; margin-top: 7px;">
                    <span>{cushion_label}</span>
                    <span style="color: {phase_color}; font-weight: 700;">{phase_badge} &nbsp;&bull;&nbsp; <span style="color: #94a3b8; font-weight: 500;">Track: {prog_pct:.1f}%</span></span>
                    <span>Distance to Target: <b style="color: #cbd5e1;">{dist_tgt_pct:.1f}%</b> remaining</span>
                </div>
            </div>
        </div>
        """)

        # Score details of Signal Bar Close section below Trade Active Ribbon
        score_details_card = build_score_details_html(
            strategy_name=selected_strat,
            indicator_scores=indicator_scores,
            ind_cfg=ind_cfg,
            latest_score=latest_score,
            bar_closed_at_str=bar_closed_at_str,
            long_th=long_th,
            short_th=short_th,
            indicator_details=indicator_details,
            broker_name=broker_name,
            instrument_symbol=trade_sym,
        )
        render_html_block(score_details_card)

        # 2. Collapsible Watchtower Command Deck
        with st.expander(f"🔭 Trade Watchtower — {trade_sym} — 4-Card Command Deck ({broker_name} • ACTIVE POSITION)", expanded=True):
            w_col1, w_col2, w_col3, w_col4 = st.columns(4)
            with w_col1:
                render_html_block(f"""
                <div style="background: rgba(30, 41, 59, 0.75); border: 1px solid rgba(148, 163, 184, 0.2); border-radius: 8px; padding: 12px; height: 100%;">
                    <div style="font-size: 0.8rem; color: #94a3b8; text-transform: uppercase; letter-spacing: 0.5px; font-weight: 600;">⏱️ Lifecycle Clock</div>
                    <div style="font-size: 1.35rem; font-weight: 700; color: #38bdf8; font-family: monospace; margin: 4px 0;">{elapsed_str}</div>
                    <div style="font-size: 0.8rem; color: #cbd5e1; line-height: 1.5;">
                        <div><b>Entry Time:</b> {e_time_str}</div>
                        <div><b>Bar Progression:</b> Candle #{candle_count} ({tf_val}m)</div>
                        <div><b>Sq-Off In:</b> <span style="color: #f87171; font-weight: 600;">{sq_rem_str}</span></div>
                    </div>
                </div>
                """)
            with w_col2:
                render_html_block(f"""
                <div style="background: rgba(30, 41, 59, 0.75); border: 1px solid rgba(148, 163, 184, 0.2); border-radius: 8px; padding: 12px; height: 100%;">
                    <div style="font-size: 0.8rem; color: #94a3b8; text-transform: uppercase; letter-spacing: 0.5px; font-weight: 600;">🎯 Target / SL Proximity & Cushion</div>
                    <div style="font-size: 1.15rem; font-weight: 700; color: #10b981; margin: 4px 0;">₹{tgt:.2f} <span style="font-size: 0.82rem; color: #94a3b8; font-weight: normal;">(+{dist_tgt_pts:.2f} pts)</span></div>
                    <div style="font-size: 0.8rem; color: #cbd5e1; line-height: 1.5;">
                        <div><b>Stop-Loss:</b> <span style="color: #ef4444; font-weight: 600;">₹{sl:.2f}</span> (-{dist_sl_pts:.2f} pts)</div>
                        <div><b>Risk Cushion:</b> {dist_sl_pct:.1f}% | <b>Target Dist:</b> {dist_tgt_pct:.1f}%</div>
                        <div><b>Risk/Reward Ratio:</b> 1 : {rr_ratio:.2f}</div>
                    </div>
                </div>
                """)
            with w_col3:
                render_html_block(f"""
                <div style="background: rgba(30, 41, 59, 0.75); border: 1px solid rgba(148, 163, 184, 0.2); border-radius: 8px; padding: 12px; height: 100%;">
                    <div style="font-size: 0.8rem; color: #94a3b8; text-transform: uppercase; letter-spacing: 0.5px; font-weight: 600;">📈 P&L & Trajectory</div>
                    <div style="font-size: 1.35rem; font-weight: 700; color: {pnl_color}; margin: 4px 0;">{pnl_sign}₹{net_pnl:,.2f}</div>
                    <div style="font-size: 0.8rem; color: #cbd5e1; line-height: 1.5;">
                        <div><b>Gross P&L:</b> ₹{gross_pnl:,.2f} ({pnl_pct:+.2f}%)</div>
                        <div><b>Charges & Brokerage:</b> ₹{charges:.2f}</div>
                        <div><b>Phase:</b> <span style="color: {phase_color}; font-weight: 600;">{phase_badge}</span></div>
                    </div>
                </div>
                """)
            with w_col4:
                render_html_block(f"""
                <div style="background: rgba(30, 41, 59, 0.75); border: 1px solid rgba(148, 163, 184, 0.2); border-radius: 8px; padding: 12px; height: 100%;">
                    <div style="font-size: 0.8rem; color: #94a3b8; text-transform: uppercase; letter-spacing: 0.5px; font-weight: 600;">🧭 Engine Signal Radar</div>
                    <div style="font-size: 1.15rem; font-weight: 700; color: {sig_color}; margin: 4px 0;">{sig_disp} (Score: {latest_score})</div>
                    <div style="font-size: 0.8rem; color: #cbd5e1; line-height: 1.5;">
                        <div><b>Next Bar Close:</b> <span style="color: #fbbf24; font-weight: 600;">{next_check_str}</span> ({rem_seconds}s)</div>
                        <div><b>Thresholds:</b> Long &ge; {long_th} | Short &le; {short_th}</div>
                        <div><b>Strategy:</b> <span style="color: #38bdf8;">{selected_strat[:22]}</span></div>
                    </div>
                </div>
                """)

    else:
        # Scanning / Standby mode
        cooldown_badge = f"""<span style="background: rgba(234, 179, 8, 0.2); color: #eab308; border: 1px solid #eab308; padding: 2px 8px; border-radius: 4px; font-weight: 600;">⏸️ Cooldown: {cooldown_str}</span>""" if cooldown_str else ""
        other_trade_badge = (
            f"""<span style="background: rgba(16, 185, 129, 0.16); color: #34d399; border: 1px solid rgba(16, 185, 129, 0.4); padding: 2px 8px; border-radius: 4px; font-weight: 600;">⚡ Active Position on {other_open_trade_symbol}</span>"""
            if other_open_trade_symbol else ""
        )
        render_html_block(f"""
        <div style="background: linear-gradient(135deg, rgba(15, 23, 42, 0.96), rgba(30, 41, 59, 0.96)); border: 1px solid rgba(59, 130, 246, 0.45); border-radius: 10px; padding: 14px 18px; margin: 12px 0 16px 0; box-shadow: 0 4px 20px rgba(0, 0, 0, 0.4); font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;">
            <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px;">
                <div style="display: flex; align-items: center; gap: 10px; flex-wrap: wrap;">
                    <span style="background: rgba(59, 130, 246, 0.2); color: #60a5fa; border: 1px solid #3b82f6; padding: 4px 10px; border-radius: 6px; font-weight: 700; font-size: 0.85rem; letter-spacing: 0.5px;">
                        📡 SCANNING FOR SIGNALS
                    </span>
                    <span style="color: #f8fafc; font-weight: 600; font-size: 0.95rem;">
                        {active_instrument} (Timeframe: {tf_val}m)
                    </span>
                    {other_trade_badge}
                </div>
                <div style="display: flex; align-items: center; gap: 14px; font-size: 0.88rem; color: #cbd5e1;">
                    <span>⏱️ <b>Next Signal Check:</b> <span style="color: #fbbf24; font-weight: 700; font-family: monospace;">{next_check_str}</span> (<b>{rem_seconds}s</b>)</span>
                    <span>🛑 <b>Session Sq-Off:</b> <span style="color: #f87171; font-weight: 700; font-family: monospace;">{sq_rem_str}</span></span>
                    {cooldown_badge}
                </div>
            </div>
            <div style="margin-top: 10px; font-size: 0.82rem; color: #94a3b8; display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px; border-top: 1px solid rgba(148, 163, 184, 0.15); padding-top: 8px;">
                <span>Consensus Score: <b style="color: {sig_color};">{latest_score}</b> (BUY Long Trigger: <b>Score &gt; +{MIN_OPTION_LONG_SCORE}</b> | Strategy Long &ge; <b>{long_th}</b>)</span>
                <span>Continuous 2s {broker_name} Live LTP & Strategy Monitor Active</span>
            </div>
        </div>
        """)

        # Section: Score details of Signal Bar Close below SCANNING FOR SIGNALS
        score_details_card = build_score_details_html(
            strategy_name=selected_strat,
            indicator_scores=indicator_scores,
            ind_cfg=ind_cfg,
            latest_score=latest_score,
            bar_closed_at_str=bar_closed_at_str,
            long_th=long_th,
            short_th=short_th,
            indicator_details=indicator_details,
            broker_name=broker_name,
            instrument_symbol=active_instrument,
        )
        render_html_block(score_details_card)

        with st.expander(f"🔭 Trade Watchtower — {active_instrument} — 4-Card Command Deck ({broker_name} • STANDBY / SCANNING)", expanded=True):
            w_col1, w_col2, w_col3, w_col4 = st.columns(4)
            with w_col1:
                render_html_block(f"""
                <div style="background: rgba(30, 41, 59, 0.75); border: 1px solid rgba(148, 163, 184, 0.2); border-radius: 8px; padding: 12px; height: 100%;">
                    <div style="font-size: 0.8rem; color: #94a3b8; text-transform: uppercase; letter-spacing: 0.5px; font-weight: 600;">⏱️ Lifecycle Clock</div>
                    <div style="font-size: 1.15rem; font-weight: 700; color: #38bdf8; margin: 4px 0;">STANDBY / SCANNING</div>
                    <div style="font-size: 0.8rem; color: #cbd5e1; line-height: 1.5;">
                        <div><b>Sq-off Time:</b> {strategy_sq_time.strftime('%H:%M')} IST</div>
                        <div><b>Session Closes In:</b> <span style="color: #f87171; font-weight: 600;">{sq_rem_str}</span></div>
                        <div><b>Cooldown:</b> {cooldown_str or 'None (Ready)'}</div>
                    </div>
                </div>
                """)
            with w_col2:
                render_html_block(f"""
                <div style="background: rgba(30, 41, 59, 0.75); border: 1px solid rgba(148, 163, 184, 0.2); border-radius: 8px; padding: 12px; height: 100%;">
                    <div style="font-size: 0.8rem; color: #94a3b8; text-transform: uppercase; letter-spacing: 0.5px; font-weight: 600;">🎯 Target / SL Proximity & Cushion</div>
                    <div style="font-size: 1.15rem; font-weight: 700; color: #10b981; margin: 4px 0;">{selected_strat[:20]}</div>
                    <div style="font-size: 0.8rem; color: #cbd5e1; line-height: 1.5;">
                        <div><b>Timeframe:</b> {tf_val} Minutes</div>
                        <div><b>Lot Size:</b> {lot_size} Qty</div>
                        <div><b>Risk Cushion:</b> Standby (Active upon entry)</div>
                    </div>
                </div>
                """)
            with w_col3:
                render_html_block(f"""
                <div style="background: rgba(30, 41, 59, 0.75); border: 1px solid rgba(148, 163, 184, 0.2); border-radius: 8px; padding: 12px; height: 100%;">
                    <div style="font-size: 0.8rem; color: #94a3b8; text-transform: uppercase; letter-spacing: 0.5px; font-weight: 600;">📈 P&L & Trajectory</div>
                    <div style="font-size: 1.35rem; font-weight: 700; color: #ffffff; margin: 4px 0;">₹{live_ltp:.2f}</div>
                    <div style="font-size: 0.8rem; color: #cbd5e1; line-height: 1.5;">
                        <div><b>Active Contract:</b> {active_instrument}</div>
                        <div><b>Status:</b> Ready for new signal</div>
                        <div><b>Broker API:</b> {broker_name} Live Priority</div>
                    </div>
                </div>
                """)
            with w_col4:
                render_html_block(f"""
                <div style="background: rgba(30, 41, 59, 0.75); border: 1px solid rgba(148, 163, 184, 0.2); border-radius: 8px; padding: 12px; height: 100%;">
                    <div style="font-size: 0.8rem; color: #94a3b8; text-transform: uppercase; letter-spacing: 0.5px; font-weight: 600;">🧭 Engine Signal Radar</div>
                    <div style="font-size: 1.15rem; font-weight: 700; color: {sig_color}; margin: 4px 0;">{sig_disp} (Score: {latest_score})</div>
                    <div style="font-size: 0.8rem; color: #cbd5e1; line-height: 1.5;">
                        <div><b>Long Trigger:</b> Score &ge; {long_th}</div>
                        <div><b>Short Trigger:</b> Score &le; {short_th}</div>
                        <div><b>Engine Status:</b> 🟢 Active Continuous Scan</div>
                    </div>
                </div>
                """)


def render_paper_trade_module():
    # Record visit for auditing
    record_session_visit()

    paper_db = get_paper_db()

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
            background: linear-gradient(135deg, rgba(0, 230, 118, 0.12), rgba(38, 166, 154, 0.20));
            border: 2px solid #00e676;
            border-radius: 10px;
            padding: 14px 18px;
            margin-bottom: 16px;
            animation: pulse-border 2s infinite;
        }
        .active-trade-box-short {
            background: linear-gradient(135deg, rgba(255, 82, 82, 0.12), rgba(239, 83, 80, 0.20));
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
    st.sidebar.title("📈 Paper Trading Studio")
    st.sidebar.caption("Candle-by-Candle Strategy Simulator & Trade Journal")

    st.sidebar.markdown("### 🎯 Strategy Filter")
    allowed_paper_strats = ["Rolling+50", "Sensex-Momentum"]
    saved_strats = list_strategy_names()
    db_strats = paper_db.get_all_strategy_names()
    available_strats = set(saved_strats + db_strats)
    all_strats = [s for s in allowed_paper_strats if s in available_strats] or list(allowed_paper_strats)

    # Use Rolling+50 as default strategy for paper trade execution
    default_paper_strat = all_strats[0]
    if "paper_selected_strategy" not in st.session_state or st.session_state.paper_selected_strategy not in all_strats:
        st.session_state.paper_selected_strategy = default_paper_strat
    if "paper_sidebar_strat_select" in st.session_state and st.session_state.paper_sidebar_strat_select not in all_strats:
        st.session_state.paper_sidebar_strat_select = st.session_state.paper_selected_strategy

    def on_strategy_change():
        st.session_state.paper_strategy_user_manually_selected = True
        st.session_state.paper_active_strategy_tracker = None

    selected_strat = st.sidebar.selectbox(
        "Strategy Name",
        all_strats,
        index=all_strats.index(st.session_state.paper_selected_strategy),
        key="paper_sidebar_strat_select",
        on_change=on_strategy_change,
    )
    st.session_state.paper_selected_strategy = selected_strat

    if st.sidebar.button("👁️ View Run", type="primary", use_container_width=True, key="paper_btn_view_run"):
        st.session_state.paper_selected_strategy = selected_strat
        st.session_state.paper_active_strategy_tracker = None
        st.rerun()

    st.sidebar.markdown("---")
    st.sidebar.markdown("### 🏦 Broker Gateway")
    broker_options = ["🔵 Kotak Neo Live Priority", "🔴 Angel One SmartAPI", "🟢 Upstox Pro v2"]
    # Default to Kotak Neo for paper trading terminal
    def_b_idx = 0
    selected_broker = st.sidebar.selectbox(
        "Simulation & Data Broker",
        broker_options,
        index=st.session_state.get("paper_broker_idx", def_b_idx),
        key="paper_broker_select",
        help="Select live broker gateway for feed data, quotes, and execution simulation.",
    )
    st.session_state["paper_broker_idx"] = broker_options.index(selected_broker)
    broker_key = "ANGELONE" if "Angel" in selected_broker else ("UPSTOX" if "Upstox" in selected_broker else "KOTAK")

    if broker_key == "ANGELONE":
        prod_options = [
            "BO (ROBO Single Bracket Order - Entry, SL & Target in 1 Order)",
            "CF (Carry Forward - Regular Order)",
            "INTRADAY (MIS)",
        ]
        prod_sel = st.sidebar.selectbox(
            "🏷️ Angel One Order Mode / Product",
            prod_options,
            index=0,
            key="paper_angel_prod_select",
            help="Select 'BO (ROBO Single Bracket Order)' to submit Entry, SL, and Target as 1 single order to Angel One SmartAPI, or 'CF (Carry Forward)' for standard Regular F&O orders.",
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
            "🏷️ Product Type",
            prod_options,
            index=0,
            key="paper_prod_select",
            help="Order product type ('NRML' for F&O contracts to avoid intraday square-off, 'MIS' for Intraday).",
        )
        product_choice = prod_sel



    st.sidebar.markdown("---")
    st.sidebar.markdown("### 🎛️ Lot Size Selection")
    paper_lot_mode = st.sidebar.radio(
        "Lot Sizing Mode",
        ["Auto (System Default)", "Manual"],
        index=0,
        horizontal=True,
        key="paper_lot_size_mode",
        help="Choose 'Auto (System Default)' to use the capital-slab default lot size, or 'Manual' to enter custom lots for today.",
    )
    paper_manual_lots_text = ""
    if paper_lot_mode == "Manual":
        paper_manual_lots_text = st.sidebar.text_input(
            "How many lots to trade today?",
            value=st.session_state.get("paper_manual_lots_text", ""),
            placeholder="e.g. 1, 2, 3 (blank = Auto default)",
            key="paper_manual_lots_text",
            help="Enter number of lots to trade today. Leave blank to fall back to the default system Auto lot size.",
        )
        _parsed_paper_lots = parse_manual_lots_input(paper_manual_lots_text)
        if _parsed_paper_lots is not None:
            st.sidebar.caption(f"✅ **Manual Override Active:** Trading **{_parsed_paper_lots} lot(s)** per entry.")
        elif str(paper_manual_lots_text or "").strip():
            st.sidebar.warning("⚠️ Invalid lot input. Using default Auto system lot size.")
        else:
            st.sidebar.caption("ℹ️ Blank input — using default **Auto** system lot size.")
    else:
        st.sidebar.caption("🤖 **Auto Mode:** Uses system capital-slab lot sizing (20% margin & NIFTY ₹650×slab risk cap).")

    st.sidebar.markdown("---")
    with st.sidebar.expander("⚠️ Danger Zone", expanded=False):
        confirm_clear = st.checkbox("Confirm deletion of this history", key="confirm_clear_strat_paper")
        if st.button("🗑️ Clear History for this Strategy", disabled=not confirm_clear, use_container_width=True):
            paper_db.clear_history_for_strategy(selected_strat)
            st.success(f"Cleared history for {selected_strat}!")
            st.rerun()

    # ---------------- 2. Main Page: Cloned Backtest Results View ----------------
    # Load strategy configuration
    strat_def = get_strategy(selected_strat) or {}
    ind_cfg = strat_def.get("indicators", {})
    risk_cfg = strat_def.get("risk", {})
    cost_cfg = strat_def.get("cost", {})
    inst_cfg = strat_def.get("instrument", {})

    capital = float(risk_cfg.get("capital", 100_000.0))
    strategy_sq_time = parse_time_param(risk_cfg.get("square_off_time"), time(15, 15))
    strategy_entry_start = parse_time_param(risk_cfg.get("entry_start"), time(9, 20))
    strategy_entry_end = parse_time_param(risk_cfg.get("entry_end"), time(15, 0))

    # Fetch accumulated paper trades for this strategy within previous 1 month
    accumulated_trades_list = paper_db.get_accumulated_trades_for_strategy(selected_strat, max_days=30)
    trades = pd.DataFrame(accumulated_trades_list) if accumulated_trades_list else pd.DataFrame()

    active_open_trade = None
    if not trades.empty and "status" in trades.columns:
        open_rows = trades[trades["status"] == "ACTIVE"]
        if not open_rows.empty:
            active_open_trade = open_rows.iloc[0].to_dict()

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
    sensex_live_spot = None
    if underlying_name.upper() == "SENSEX":
        try:
            s_gw = gateway if broker_key == "ANGELONE" else get_gateway("ANGELONE")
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
            from app.strategy.oipulse_resolver import resolve_sensex_atm_contract
            cur_spot = float(oi_status.get("ltp") or 0.0)
            active_instrument, _, _ = resolve_sensex_atm_contract(cur_spot or 80000.0, option_type="CE", candle_date=today)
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
            active_instrument, _, _ = resolve_sensex_atm_contract(cur_spot or 80000.0, option_type="CE", candle_date=today)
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
    st.caption(f"Strategy: `{selected_strat}` | Period: {one_month_ago_str} to {today_str}{tsl_info} | Square-off Time: **{strategy_sq_time.strftime('%H:%M')} IST**")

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
    current_capital = starting_capital + net_pnl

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
    daily_net_pnl = float(daily_trades["net_pnl"].sum()) if not daily_trades.empty and "net_pnl" in daily_trades.columns else 0.0
    daily_trades_count = len(daily_trades)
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
    cap_mult, trade_margin_budget_kpi = compute_trade_margin_budget(current_capital)
    cap_c2.metric(
        "Current Capital",
        f"₹{current_capital:,.2f}",
        delta=f"{net_pnl:+,.2f} ({return_pct:+.2f}%) • {cap_mult}x (₹{trade_margin_budget_kpi:,.0f}/trade)",
        help=(
            f"Current Capital = Starting Capital (₹{starting_capital:,.0f}) + Cumulative Net P&L. "
            f"Active Slab Multiplier: {cap_mult}x | Trade Margin Budget (20% slab): ₹{trade_margin_budget_kpi:,.0f} | "
            f"Daily Loss Limit: ₹{float(risk_cfg.get('max_daily_loss', 2000.0)) * cap_mult:,.0f}"
        ),
    )
    cap_c3.metric(
        daily_label,
        f"₹{daily_net_pnl:+,.2f}",
        delta=f"{daily_return_pct:+.2f}% on capital ({daily_trades_count} trades)" if daily_trades_count > 0 else "0 trades today",
        help=f"Realized daily net profit and loss for {active_day_str} ({daily_return_pct:+.2f}% on Current Capital ₹{effective_cap_for_daily:,.2f})",
    )
    cap_c4.metric(
        "Cumulative Net P&L",
        f"₹{net_pnl:+,.2f}",
        delta=f"{num_trades} total trades",
        help="Total net profit and loss accumulated across all strategy executions till date",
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
    cs2.metric("LONG Threshold", f"≥ {long_th} pts", help="Score threshold that triggered LONG entries.")
    cs3.metric("SHORT Threshold", f"≤ {short_th} pts", help="Score threshold that triggered SHORT entries.")
    cs4.metric("Avg Trade Score", f"{avg_score:+.2f} pts" if not real_trades.empty else "N/A", help="Average Calculated_Score at entry across executed trades.")

    from app.risk.position_sizing import get_default_stoploss_pct
    _paper_default_sl = int(get_default_stoploss_pct(
        symbol=active_instrument,
        underlying=underlying_name,
        strategy_name=selected_strat,
        default_non_sensex=5.0,
    ))
    tgt_val = ind_cfg.get("fixed_target_pct", risk_cfg.get("fixed_target_pct", 30))
    sl_val = ind_cfg.get("fixed_stoploss_pct", risk_cfg.get("fixed_stoploss_pct", _paper_default_sl))
    side_val = ind_cfg.get("trade_side", "BOTH")
    snooze_val = ind_cfg.get("snooze_minutes", 0)
    tsl_flag = ind_cfg.get("trailing_sl_enabled", False)
    runner_flag = ind_cfg.get("trail_beyond_target", False)
    tsl_disp = f" | Trailing SL = **Model B Active{' (Runner)' if runner_flag else ''}**" if tsl_flag else ""
    short_lot_disp = f" | Short Lot Size = **{ind_cfg.get('short_lot_size', 1)} Lot**" if side_val != "LONG" else ""
    snooze_disp = f" | Snooze = **{snooze_val} min**" if snooze_val > 0 else ""
    sl_level_disp = (
        f"NIFTY Initial SL = **10 pts (₹650/lot)**"
        if is_nifty_instrument(active_instrument, underlying_name)
        else f"Fixed Stoploss = **{sl_val}%**"
    )
    st.caption(f"🎯 **Trade Levels:** Fixed Target = **{tgt_val}%** | {sl_level_disp}{tsl_disp} | Side = **{side_val}**{short_lot_disp}{snooze_disp}")

    # ==============================================================================
    # SECTION: Current Date Paper Trade
    # (Above "Equity Curve" and "Daily Net P&L", below "Strategy Calculated_Score Profile")
    # ==============================================================================
    st.markdown("---")
    st.subheader("🔴 Current Date Paper Trade")

    # Check date settings against current date
    date_is_current = (strat_from == today_str and strat_to == today_str)
    is_mkt_open, mkt_msg = check_market_trading_hours()
    mkt_badge = "🟢 `OPEN` (09:15 - 15:30 IST)" if is_mkt_open else f"🔴 `CLOSED` ({mkt_msg})"

    # Render OI Pulse Live Strength Feed & Status
    from scripts.schedule_oipulse_strength import is_paper_trade_auto_triggered, ActiveSchedulerConfig

    oi_status = get_live_oipulse_status(
        underlying=underlying_name,
        ce_strength=ce_strength,
        pe_strength=pe_strength,
        live_spot_ltp=sensex_live_spot,
    )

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
                inst_badge = (
                    f"🟢 `{_hdr_ce}` ({_hdr_dw.get('ce_strike')} CE) &nbsp;&amp;&nbsp; "
                    f"🔴 `{_hdr_pe}` ({_hdr_dw.get('pe_strike')} PE){exp_badge}"
                )
            elif oi_status.get("has_active_instrument") and oi_status.get("active_instrument"):
                inst_badge = f"`{oi_status['active_instrument']}` ({oi_status.get('option_type')} Strike {oi_status.get('strike')}){exp_badge}"
            else:
                inst_badge = f"*Dual CE/PE Watchlist Pending LTP* (OI Strength: `{oi_status.get('strength_str', '0%')}`){exp_badge}"
            st.markdown(f"**Underlying:** `{underlying_name}` &nbsp;|&nbsp; **Dual CE/PE Watchlist:** {inst_badge} &nbsp;|&nbsp; **Mode:** `OIPulse Dual CE/PE Watch`", unsafe_allow_html=True)
        else:
            st.markdown(f"**Active Instrument:** `{active_instrument}` &nbsp;|&nbsp; **Segment:** `{inst_cfg.get('market_segment', 'NSE F&O')}`")
        st.caption(f"Strategy Dates: **{strat_from}** to **{strat_to}** | Today's Date: **{today_str}**")
    with pt_col2:
        date_badge = "🟢 Strategy Dates Validated (Current Date)" if date_is_current else "🔴 Date Mismatch (Update to Current Date)"
        st.markdown(f"**Validation Status:** {date_badge}")
        mkt_badge = "🟢 `OPEN` (09:15 - 15:30 IST)" if is_mkt_open else f"🔴 `CLOSED` ({mkt_msg})"
        st.markdown(f"**Market Status:** {mkt_badge}")
        st.caption(f"🛡️ **Auto Square-off Time:** `{strategy_sq_time.strftime('%H:%M')} IST` (RiskConfig)")
    # Auto-align dates to current date for paper trading session
    if not date_is_current:
        inst_cfg["start_date"] = today_str
        inst_cfg["end_date"] = today_str
        save_strategy(selected_strat, ind_cfg, risk_cfg, cost_cfg, instrument=inst_cfg)
        strat_from = today_str
        strat_to = today_str
        date_is_current = True

    st.markdown("##### 📡 OI Pulse Live Strength Feed (1-Min Backend Triggers)")
    oi_c1, oi_c2, oi_c3, oi_c4, oi_c5, oi_c6 = st.columns(6)
    oi_c1.metric("Trigger No", f"#{oi_status.get('trigger_no', 1)}")
    t_time_val = str(oi_status.get("trigger_time", "")).split(" ")[-1] if oi_status.get("trigger_time") else "09:16:00"
    oi_c2.metric("Trigger Time", t_time_val)
    oi_c3.metric("OI Pulse Date", str(oi_status.get("date") or today_str))
    oi_c4.metric("OI Pulse Time", str(oi_status.get("time") or "09:16"))
    oi_c5.metric("OI Pulse LTP", f"₹{float(oi_status.get('ltp', 0.0)):,.2f}")
    strength_disp = str(oi_status.get("strength_str", "0%"))
    oi_c6.metric("OI Strength", strength_disp, help="Real-time OI Strength from OI Pulse scheduler")

    now_curr_time = datetime.now().time()
    auto_trigger_eligible = is_paper_trade_auto_triggered()
    user_paused = st.session_state.get("paper_user_paused", False)
    is_live_running = st.session_state.get("paper_executing_live", False)

    # Handle URL query parameter autorun
    if st.session_state.pop("autorun_from_qp", False) and not is_live_running:
        default_strat_target = "Rolling+50" if "Rolling+50" in all_strats else "PAPERTRADE_TEST_OI_V2"
        if default_strat_target in all_strats and not st.session_state.get("paper_strategy_user_manually_selected", False):
            st.session_state.paper_selected_strategy = default_strat_target
        st.session_state.paper_executing_live = True
        st.session_state.paper_user_paused = False
        st.session_state.paper_live_start_time = datetime.now().strftime("%H:%M:%S")
        is_live_running = True

    # Auto-trigger "Execute Paper Trade" at 09:16 AM during market window without manual button
    if auto_trigger_eligible and not user_paused and not is_live_running:
        if now_curr_time < strategy_sq_time:
            # Default to Rolling+50 or PAPERTRADE_TEST_OI_V2 for auto-trigger paper scheduler unless manually overridden
            default_strat_target = "Rolling+50" if "Rolling+50" in all_strats else "PAPERTRADE_TEST_OI_V2"
            if default_strat_target in all_strats and not st.session_state.get("paper_strategy_user_manually_selected", False):
                st.session_state.paper_selected_strategy = default_strat_target
            st.session_state.paper_executing_live = True
            st.session_state.paper_live_start_time = datetime.now().strftime("%H:%M:%S")
            st.session_state.paper_auto_triggered = True
            is_live_running = True
            st.rerun()

    # ---------------- High-Frequency Cross-Terminal Heartbeat & Tab Title ----------------
    record_terminal_heartbeat(
        terminal_type="paper",
        broker=selected_broker,
        strategy=selected_strat,
        is_running=is_live_running,
        pnl=float(st.session_state.get("paper_current_pnl", 0.0)),
        details=f"{selected_broker} Paper Simulation: {'ACTIVE' if is_live_running else 'STANDBY'}",
    )
    b_short = selected_broker.split(" ")[1] if " " in selected_broker else selected_broker
    if is_live_running:
        update_browser_tab_title(f"🔵 [PAPER • {b_short} • {selected_strat}]")
    else:
        update_browser_tab_title(f"⚪ [STANDBY: {b_short}] Paper Terminal")

    exec_col1, exec_col2 = st.columns([2, 5])

    with exec_col1:
        if is_live_running:
            if st.button("⏹️ Stop Paper Trade Session", type="secondary", use_container_width=True, key="btn_stop_paper_live"):
                st.session_state.paper_executing_live = False
                st.session_state.paper_user_paused = True
                st.session_state.paper_active_strategy_tracker = None
                record_terminal_heartbeat(
                    terminal_type="paper",
                    broker=selected_broker,
                    strategy=selected_strat,
                    is_running=False,
                    pnl=float(st.session_state.get("paper_current_pnl", 0.0)),
                    details="Paper simulation stopped",
                )
                st.rerun()
        elif user_paused:
            if st.button("▶️ Resume Watching OI Strength", type="primary", use_container_width=True, key="btn_resume_paper_live"):
                default_strat_target = "Rolling+50" if "Rolling+50" in all_strats else "PAPERTRADE_TEST_OI_V2"
                if default_strat_target in all_strats and not st.session_state.get("paper_strategy_user_manually_selected", False):
                    st.session_state.paper_selected_strategy = default_strat_target
                st.session_state.paper_user_paused = False
                st.session_state.paper_executing_live = True
                st.session_state.paper_live_start_time = datetime.now().strftime("%H:%M:%S")
                st.session_state.paper_active_strategy_tracker = None
                st.rerun()
        else:
            st.markdown(
                """
                <div style="background: rgba(33, 150, 243, 0.08); border: 1px dashed rgba(33, 150, 243, 0.35); border-radius: 8px; padding: 12px; text-align: center;">
                    <div style="font-size: 0.85rem; font-weight: 700; color: #64b5f6;">⚡ AUTO-TRIGGER MODE</div>
                    <div style="font-size: 0.75rem; color: #94a3b8; margin-top: 2px;">Market Window: Mon-Fri 09:15-15:15<br>Auto Starts at 09:16 AM</div>
                    <div style="font-size: 0.72rem; color: #00e676; margin-top: 4px; font-weight: 600;">Manual Button Removed</div>
                </div>
                """,
                unsafe_allow_html=True
            )

    with exec_col2:
        if is_live_running:
            if fo_mode == "OIPulse Mode":
                inst_watching = f"**{underlying_name} Option Chain** (Constructed Active Instrument: `{oi_status.get('active_instrument') or 'Standby (Neutral Band)'}`)"
            else:
                inst_watching = f"**{active_instrument}**"
            st.success(
                f"🟢 **Auto-Trigger Active (09:16 AM Market Window):** Execution engine auto-triggered and is continuously **watching for OI Strength** "
                f"for {inst_watching}.\n\n"
                f"📡 **OI Pulse Status:** Triggering every 1 min (:14s) &bull; Market Window: **Monday - Friday, 09:15 AM - 03:15 PM** &bull; "
                f"Trigger Active: **09:16:00 IST** &bull; Auto-Refresh: **2 seconds** &bull; Session Started: **{st.session_state.get('paper_live_start_time', '')}**"
            )
        elif user_paused:
            st.warning(
                "⏸️ **Paper Trade Session Paused by User:** Watching OI Strength is temporarily paused. "
                "Click **'▶️ Resume Watching OI Strength'** on the left to re-engage continuous scanning."
            )

        else:
            if datetime.now().weekday() < 5 and now_curr_time < time(9, 16):
                st.info(
                    "⏳ **OI Pulse Scheduler Armed:** Market Window: **Monday - Friday, 09:15 AM - 03:15 PM**.\n\n"
                    "Auto-trigger is scheduled for **09:16 AM** (waiting for 1st minute OI candle close). "
                    "The engine will automatically start and watch for OI Strength. Manual execute button has been removed."
                )
            else:
                st.info(
                    f"🛡️ **OI Pulse Scheduler Standby (Market Window: Mon - Fri, 09:15 AM - 03:15 PM):** {mkt_msg}\n\n"
                    "Paper trade auto-trigger is on standby. At **09:16 AM** on the next trading session, "
                    "execution will automatically engage and watch for OI Strength without requiring any manual button click."
                )

    # ---------------- Active Execution Engine & Live Kotak Chart ----------------
    # Ensure live Streamlit session picks up updated KotakGateway, volume indicator, and custom strategy without restart
    import importlib
    import app.indicators.volume as _vol_mod
    import app.indicators.hma as _hma_mod
    import app.strategy.custom_strategy as _cs_mod
    import app.strategy.oipulse_resolver as _oir_mod
    import app.gateways.kotak_gateway as _kg_mod
    import app.gateways.gateway_factory as _gf_mod
    if getattr(_cs_mod, "_VOL_FIX_VERSION", None) != "20261213_v14":
        importlib.reload(_vol_mod)
        importlib.reload(_hma_mod)
        importlib.reload(_cs_mod)
        _cs_mod._VOL_FIX_VERSION = "20261213_v14"
        importlib.reload(_oir_mod)
        importlib.reload(_kg_mod)
        _gf_mod.KotakGateway = _kg_mod.KotakGateway
        _gf_mod._GATEWAY_INSTANCES.pop("KOTAK", None)
    elif not hasattr(_kg_mod.KotakGateway, "_resolve_symbol_token"):
        importlib.reload(_kg_mod)
        _gf_mod.KotakGateway = _kg_mod.KotakGateway
        _gf_mod._GATEWAY_INSTANCES.pop("KOTAK", None)
    elif "KOTAK" in _gf_mod._GATEWAY_INSTANCES and not hasattr(_gf_mod._GATEWAY_INSTANCES["KOTAK"], "_resolve_symbol_token"):
        _gf_mod._GATEWAY_INSTANCES.pop("KOTAK", None)
    gateway = get_gateway(broker_key)
    gateway.default_product = product_choice
    timeframe_m = int(inst_cfg.get("timeframe", 1))
    active_inst_key = (
        str(inst_cfg.get("instrument_key") or inst_cfg.get("isin") or active_instrument)
        if (fo_mode != "OIPulse Mode" and active_open_trade is None)
        else str(active_instrument or "")
    )

    # Fetch underlying intraday candles from selected gateway (always prefer Angel One BSE/BFO feed for SENSEX)
    data_gateway = gateway
    if underlying_name.upper() == "SENSEX" and broker_key != "ANGELONE":
        try:
            angel_gw = get_gateway("ANGELONE")
            if not angel_gw.is_connected():
                angel_gw.ensure_authenticated()
            if angel_gw.is_connected():
                data_gateway = angel_gw
        except Exception as _s_err:
            logger.debug("Angel One BSE SENSEX gateway fallback note: %s", _s_err)

    underlying_candles = data_gateway.fetch_historical_candles(
        symbol=underlying_name,
        instrument_key=inst_cfg.get("instrument_key", ""),
        timeframe_minutes=timeframe_m,
        start_date=today,
        end_date=today,
    )

    if underlying_candles is None or underlying_candles.empty:
        fb_candidates = [
            f"data/{underlying_name.lower()}_spot_{timeframe_m}m.csv",
            f"data/{underlying_name.lower()}_spot_1m.csv",
            f"data/{underlying_name.lower()}_{timeframe_m}m.csv",
            f"data/{underlying_name.lower()}_5m.csv",
        ]
        # Only fall back to NIFTY CSV caches when the underlying is actually NIFTY!
        if underlying_name.upper() == "NIFTY":
            fb_candidates.extend(["data/nifty_spot_1m.csv", "data/nifty_5m.csv", "data/nifty_1m.csv"])
        for fb in fb_candidates:
            if os.path.exists(fb):
                underlying_candles = load_csv(fb)
                break

    if underlying_candles is not None and not underlying_candles.empty:
        underlying_candles["timestamp"] = pd.to_datetime(underlying_candles["timestamp"])
        if underlying_candles["timestamp"].dt.tz is not None:
            underlying_candles["timestamp"] = underlying_candles["timestamp"].dt.tz_localize(None)
        underlying_candles = underlying_candles[
            (underlying_candles["timestamp"].dt.time >= time(9, 15, 0)) &
            (underlying_candles["timestamp"].dt.time <= time(15, 30, 0))
        ].reset_index(drop=True)
        # Guard against wrong-instrument candle scale polluting SENSEX metrics (e.g. NIFTY ~25k vs SENSEX ~80k+)
        if underlying_name.upper() == "SENSEX" and not underlying_candles.empty and "close" in underlying_candles.columns:
            med_close = float(pd.to_numeric(underlying_candles["close"], errors="coerce").median() or 0.0)
            if med_close < 40000.0:
                underlying_candles = pd.DataFrame()

    underlying_ltp = float(oi_status.get("ltp") or 0.0)
    if underlying_name.upper() == "SENSEX":
        q_und = data_gateway.get_ltp("SENSEX")
        if q_und and float(q_und) > 40000.0:
            underlying_ltp = float(q_und)
        elif underlying_ltp <= 40000.0 and underlying_candles is not None and not underlying_candles.empty:
            underlying_ltp = float(underlying_candles.iloc[-1]["close"])
        # Keep SENSEX OIPulse rolling strike strictly at ATM based on live SENSEX spot & OI strength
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
            q_und = data_gateway.get_ltp(underlying_name)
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

    # Cooldown / Snooze Check for Timer HUD
    hud_snooze_min = int(risk_cfg.get("snooze_minutes", 0) or ind_cfg.get("snooze_minutes", 0) or 0)
    hud_last_exit = st.session_state.get("paper_last_exit_time")
    if not hud_last_exit and not real_trades.empty and "exit_time" in real_trades.columns:
        valid_exits = real_trades["exit_time"].dropna()
        if not valid_exits.empty:
            try:
                hud_last_exit = pd.to_datetime(valid_exits.iloc[-1])
            except Exception:
                pass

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

        ce_snap = evaluate_option_instrument_snapshot(
            symbol=ce_sym,
            option_type="CE",
            underlying_name=underlying_name,
            underlying_candles=underlying_candles,
            underlying_ltp=underlying_ltp,
            data_gateway=data_gateway,
            timeframe_m=timeframe_m,
            today=today,
            custom_cfg=custom_cfg,
            ind_cfg=ind_cfg,
            long_th=long_th,
            short_th=short_th,
            side_val=side_val,
            oir_mod=_oir_mod,
            cs_mod=_cs_mod,
            fallback_gateway=gateway,
            active_open_trade=active_open_trade,
            strike=ce_strike_val,
        )
        pe_snap = evaluate_option_instrument_snapshot(
            symbol=pe_sym,
            option_type="PE",
            underlying_name=underlying_name,
            underlying_candles=underlying_candles,
            underlying_ltp=underlying_ltp,
            data_gateway=data_gateway,
            timeframe_m=timeframe_m,
            today=today,
            custom_cfg=custom_cfg,
            ind_cfg=ind_cfg,
            long_th=long_th,
            short_th=short_th,
            side_val=side_val,
            oir_mod=_oir_mod,
            cs_mod=_cs_mod,
            fallback_gateway=gateway,
            active_open_trade=active_open_trade,
            strike=pe_strike_val,
        )

        # Primary fallback references for downstream shared logic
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
            '<span style="background:rgba(16,185,129,0.22);color:#34d399;border:1px solid #10b981;padding:2px 8px;border-radius:4px;font-weight:700;font-size:0.76rem;">⚡ ACTIVE TRADE</span>'
            if ce_snap["is_open_trade_leg"]
            else (
                '<span style="background:rgba(16,185,129,0.22);color:#34d399;border:1px solid #10b981;padding:2px 8px;border-radius:4px;font-weight:700;font-size:0.76rem;">🟢 BUY LONG MATCH (&gt; +5)</span>'
                if ce_snap["long_trigger_ready"]
                else '<span style="background:rgba(59,130,246,0.16);color:#60a5fa;border:1px solid rgba(59,130,246,0.4);padding:2px 8px;border-radius:4px;font-weight:600;font-size:0.76rem;">📡 SCANNING</span>'
            )
        )
        pe_ready_badge = (
            '<span style="background:rgba(239,68,68,0.22);color:#f87171;border:1px solid #ef4444;padding:2px 8px;border-radius:4px;font-weight:700;font-size:0.76rem;">⚡ ACTIVE TRADE</span>'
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
                    🧭 Dual CE &amp; PE Watchlist ({underlying_name} Spot: ₹{underlying_ltp:,.2f} &bull; {dw_day} Adj: {dw_adj_label} &bull; Expiry: {dw_exp_disp})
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

        if is_live_running:
            st.markdown(f"""
            <div style="background: rgba(33, 150, 243, 0.12); border: 1px solid #2196f3; border-radius: 8px; padding: 10px 16px; margin-top: 6px; margin-bottom: 6px; font-size: 0.95rem;">
                <b style="color: #64b5f6;">⏱️ CANDLE CLOSE TRIGGER ACTIVE (DUAL CE &amp; PE):</b> Next signal check at <b>{next_check_str}</b> (<b>{rem_seconds}s remaining</b>) on <b>{tf_val}m candle close</b>.
            </div>
            <div style="background: rgba(0, 230, 118, 0.08); border: 1px solid rgba(0, 230, 118, 0.35); border-radius: 8px; padding: 10px 16px; margin-bottom: 12px; font-size: 0.92rem;">
                <b style="color: #00e676;">📊 Dual Signal Bar Close Check</b> &nbsp;➔&nbsp;
                <b>CE ({ce_snap['symbol'] or 'N/A'})</b>: <b style="color: {ce_snap['sig_color']};">{ce_snap['sig_disp']}</b> (Score: <b>{ce_snap['latest_score']}</b>) &nbsp;|&nbsp;
                <b>PE ({pe_snap['symbol'] or 'N/A'})</b>: <b style="color: {pe_snap['sig_color']};">{pe_snap['sig_disp']}</b> (Score: <b>{pe_snap['latest_score']}</b>) &nbsp;|&nbsp;
                <i>BUY Long initiates automatically when either CE or PE matches LONG with Score &gt; +{MIN_OPTION_LONG_SCORE}.</i>
            </div>
            """, unsafe_allow_html=True)

        dual_view_choice = st.radio(
            "👁️ Watchlist Display Mode",
            ["Both CE & PE", "CE Only", "PE Only"],
            index=0,
            horizontal=True,
            key="paper_dual_ce_pe_view_mode",
            help="Displays Scanning for Signals, Score details of Signal Bar Close, Trade Watchtower, and Live Chart with Volume for both CE and PE contracts.",
        )

    else:
        # Step 4 (Single-Instrument Mode): fetch live candles & display Active Instrument chart
        if active_instrument:
            opt_candles_df = _oir_mod.get_or_fetch_active_option_candles(
                contract_symbol=active_instrument,
                underlying_candles=underlying_candles,
                gateway=data_gateway,
                timeframe_minutes=timeframe_m,
                start_date=today,
                end_date=today,
                underlying=underlying_name,
                instrument_key=active_inst_key,
            )
            has_real_opt_candles = opt_candles_df is not None and not opt_candles_df.empty
            candles_df = opt_candles_df if has_real_opt_candles else underlying_candles

            opt_quote = data_gateway.get_ltp(active_instrument, active_inst_key)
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
        quote_ohlc = data_gateway.get_quote_ohlc(quote_target_sym, quote_target_key) if (quote_target_sym and hasattr(data_gateway, "get_quote_ohlc")) else {}
        q_high = float(quote_ohlc.get("high") or 0.0)
        q_low = float(quote_ohlc.get("low") or 0.0)

        # Compute Day High and Day Low
        if candles_df is not None and not candles_df.empty:
            c_high = float(candles_df["high"].max())
            c_low = float(candles_df["low"].min())
            day_high_val = max(c_high, q_high, live_ltp) if q_high > 0 else max(c_high, live_ltp)
            day_low_val = min(c_low, q_low, live_ltp) if q_low > 0 else min(c_low, live_ltp)
            candle_count_val = len(candles_df)
        elif q_high > 0 and q_low > 0:
            day_high_val = max(q_high, live_ltp)
            day_low_val = min(q_low, live_ltp)
            candle_count_val = 0
        else:
            day_high_val = live_ltp
            day_low_val = live_ltp
            candle_count_val = 0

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
        else:
            m_col1.metric("Underlying LTP", f"₹{live_ltp:,.2f}", f"OI Strength: {oi_status.get('strength_str', '0%')}")

        m_col2.metric("Day High", f"₹{day_high_val:,.2f}")
        m_col3.metric("35-bar High", bar35_price_str, bar35_delta, delta_color="off")
        m_col4.metric("Day Low", f"₹{day_low_val:,.2f}")
        m_col5.metric("Candles Today", f"{candle_count_val} bars ({timeframe_m}m, capped @ 15:30)")

        latest_score = 0
        latest_signal = "HOLD"
        latest_components = {}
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

        if is_live_running:
            st.markdown(f"""
            <div style="background: rgba(33, 150, 243, 0.12); border: 1px solid #2196f3; border-radius: 8px; padding: 10px 16px; margin-top: 10px; margin-bottom: 6px; font-size: 0.95rem;">
                <b style="color: #64b5f6;">⏱️ CANDLE CLOSE TRIGGER ACTIVE:</b> Next signal check at <b>{next_check_str}</b> (<b>{rem_seconds}s remaining</b>) on <b>{tf_val}m candle close</b>.
            </div>
            <div style="background: rgba(0, 230, 118, 0.08); border: 1px solid rgba(0, 230, 118, 0.35); border-radius: 8px; padding: 10px 16px; margin-bottom: 12px; font-size: 0.95rem;">
                <b style="color: #00e676;">📊 Signal bar close check</b> &nbsp;➔&nbsp; Last Signal Bar: <b>{last_bar_str}</b> (Closed at <b>{bar_closed_at_str}</b>) &nbsp;|&nbsp; Signal: <b style="color: {sig_color};">{sig_disp}</b> &nbsp;|&nbsp; Score: <b>{latest_score}</b> &nbsp;|&nbsp; <i>Continuous 2s LTP, chart & exit monitoring active.</i>
            </div>
            """, unsafe_allow_html=True)

    # Open trade current price & candles for HUD & exit evaluation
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
            opt_q = data_gateway.get_ltp(open_sym)
            if not (opt_q and float(opt_q) > 0) and data_gateway is not gateway:
                opt_q = gateway.get_ltp(open_sym)
            if opt_q and float(opt_q) > 0:
                hud_trade_ltp = float(opt_q)
            elif open_sym == active_instrument and live_ltp > 0:
                hud_trade_ltp = float(live_ltp)
            elif fo_mode == "OIPulse Mode":
                parsed_sym = parse_oipulse_contract_symbol(open_sym, underlying=underlying_name)
                if parsed_sym and underlying_ltp > 0:
                    exp_dt, _ = resolve_nearest_expiry_date(datetime.now().date(), underlying=parsed_sym["underlying"])
                    calc_p = calculate_option_price(
                        underlying_price=underlying_ltp,
                        strike_price=float(parsed_sym["strike"]),
                        option_type=parsed_sym["option_type"],
                        candle_dt=datetime.now(),
                        expiry_dt=exp_dt,
                    )
                    hud_trade_ltp = round(max(calc_p, 1.0), 2)
                else:
                    hud_trade_ltp = open_ep
            else:
                hud_trade_ltp = open_ep

    # Render Single-Instrument HUD/Watchtower immediately when NOT in Dual CE/PE mode
    if not is_dual_ce_pe_mode:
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
            active_instrument=active_instrument,
            snooze_min=hud_snooze_min,
            last_exit_dt=hud_last_exit,
            indicator_scores=latest_components,
            ind_cfg=ind_cfg,
            bar_closed_at_str=bar_closed_at_str,
            indicator_details=build_indicator_detail_texts(scored_candles, ind_cfg),
            broker_name="Kotak Paper Engine",
        )

    # If live running, check market hours and strategy square-off time; if past square-off or market closed, auto square off and stop
    if is_live_running:
        now_time = datetime.now().time()
        if now_time >= strategy_sq_time or not is_mkt_open:
            st.session_state.paper_executing_live = False
            if active_open_trade is not None:
                now_ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                e_p = float(active_open_trade.get("entry_price", hud_trade_ltp))
                e_side = active_open_trade.get("side", "LONG")
                gross = (hud_trade_ltp - e_p) * int(active_open_trade.get("quantity", 65)) if e_side == "LONG" else (e_p - hud_trade_ltp) * int(active_open_trade.get("quantity", 65))
                exit_reason = "SQUARE_OFF" if now_time >= strategy_sq_time else "MARKET_CLOSE_SQUARE_OFF"
                paper_db.close_active_trade(
                    trade_id_or_row_id=active_open_trade.get("id"),
                    exit_time=now_ts,
                    exit_price=hud_trade_ltp,
                    exit_reason=exit_reason,
                    gross_pnl=round(gross, 2),
                    charges=20.0,
                    peak_gain_pct=0.0,
                )
            if now_time >= strategy_sq_time:
                st.warning(f"🔔 Strategy Square-off Time ({strategy_sq_time.strftime('%H:%M')} IST) reached from Risk Parameters. Execution session ended and position squared off.")
            else:
                st.warning("🔔 Market closed at 15:30:00 IST. Execution session ended and open positions squared off.")
            st.rerun()

        lot_size = int(inst_cfg.get("lot_size", 65))
        now_time_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        # Cooldown / Snooze Period Check (Fix 1)
        snooze_min = int(risk_cfg.get("snooze_minutes", 0) or ind_cfg.get("snooze_minutes", 0) or 0)
        last_exit_dt = st.session_state.get("paper_last_exit_time")
        if not last_exit_dt and not real_trades.empty and "exit_time" in real_trades.columns:
            closed_df = real_trades
            if "status" in closed_df.columns:
                closed_df = closed_df[closed_df["status"].astype(str).str.upper() != "ACTIVE"]
            valid_exits = closed_df["exit_time"].dropna()
            if not valid_exits.empty:
                try:
                    parsed_exits = pd.to_datetime(valid_exits, errors="coerce").dropna()
                    if not parsed_exits.empty:
                        last_exit_dt = parsed_exits.max()
                except Exception:
                    pass

        snooze_active = False
        if snooze_min > 0 and last_exit_dt is not None:
            elapsed_sec = (datetime.now() - last_exit_dt).total_seconds()
            if 0 <= elapsed_sec < snooze_min * 60:
                snooze_active = True
                rem_m = int((snooze_min * 60 - elapsed_sec) // 60)
                rem_s = int((snooze_min * 60 - elapsed_sec) % 60)
                st.info(f"⏳ **Cooldown Active:** Waiting **{rem_m}m {rem_s}s** after previous trade exit ({snooze_min}m snooze). New entries are blocked.")

        # Risk Parameter Limits Check (Max Daily Loss, Max Risk/Trade & Max Consecutive Losses)
        # Note: Max Daily Loss must not be offset by cumulative daily profits.
        # Dynamic capital slab multiplier (20% margin per ₹1L base slab) & scaled daily loss/risk limits
        base_max_daily_loss = float(risk_cfg.get("max_daily_loss", 2000.0))
        max_consec_losses = int(risk_cfg.get("max_consecutive_losses", 3))
        max_trades_day = max(1, int(risk_cfg.get("max_trades_per_day", 10) or 10))
        max_daily_targets = max(1, int(risk_cfg.get("max_daily_targets", 8) or 8))
        paper_risk_prof = compute_slab_risk_profile(
            current_capital=current_capital,
            base_daily_loss=base_max_daily_loss,
            max_consecutive_losses=max_consec_losses,
            max_trades_per_day=max_trades_day,
            max_daily_targets=max_daily_targets,
        )
        capital_mult = paper_risk_prof["slab_multiplier"]
        trade_margin_budget = paper_risk_prof["trade_margin_budget"]
        eff_max_daily_loss = paper_risk_prof["max_daily_loss"]
        eff_max_risk_per_trade = paper_risk_prof["max_risk_per_trade"]

        today_trades = pd.DataFrame()
        if not real_trades.empty:
            if "session_date" in real_trades.columns:
                today_trades = real_trades[real_trades["session_date"].astype(str) == today_str]
            elif "exit_time" in real_trades.columns:
                today_trades = real_trades[real_trades["exit_time"].astype(str).str.startswith(today_str)]
            if not today_trades.empty and "status" in today_trades.columns:
                today_trades = today_trades[today_trades["status"].astype(str).str.upper() != "ACTIVE"]

        today_losses = today_trades[today_trades["net_pnl"] < 0] if not today_trades.empty and "net_pnl" in today_trades.columns else pd.DataFrame()
        today_daily_loss = abs(float(today_losses["net_pnl"].sum())) if not today_losses.empty else 0.0

        cur_consec_losses = 0
        if not today_trades.empty and "net_pnl" in today_trades.columns:
            for p in reversed(today_trades.sort_values("id")["net_pnl"].tolist()):
                if p < 0:
                    cur_consec_losses += 1
                else:
                    break

        trades_today_cnt = len(today_trades) if not today_trades.empty else 0
        targets_today_cnt = (
            int((today_trades["exit_reason"].astype(str).str.strip().str.upper() == "TARGET").sum())
            if (not today_trades.empty and "exit_reason" in today_trades.columns)
            else 0
        )

        daily_loss_hit = (today_daily_loss >= eff_max_daily_loss)
        consec_losses_hit = (cur_consec_losses >= max_consec_losses)
        max_trades_hit = (trades_today_cnt >= max_trades_day)
        max_targets_hit = (targets_today_cnt >= max_daily_targets)

        if active_open_trade is None:
            cand_bar_str = (
                pd.to_datetime(completed_candles_df.iloc[-1]["timestamp"]).strftime("%Y-%m-%d %H:%M:%S")
                if (completed_candles_df is not None and not completed_candles_df.empty)
                else None
            )
            is_signal_bar_close = should_evaluate_signal_bar_close(
                strategy_name=selected_strat,
                last_bar_str=cand_bar_str,
                session_state=st.session_state,
                state_prefix="paper",
            )
            now_time = datetime.now().time()
            if now_time < strategy_entry_start:
                st.info(f"⏳ Current time ({now_time.strftime('%H:%M:%S')}) is before Strategy Entry Start ({strategy_entry_start.strftime('%H:%M')} IST) from Risk Parameters. Waiting for entry window.")
            elif now_time >= strategy_sq_time or now_time > strategy_entry_end:
                st.info(f"⏳ Current time ({now_time.strftime('%H:%M:%S')}) is past Strategy Entry End ({strategy_entry_end.strftime('%H:%M')}) / Square-off ({strategy_sq_time.strftime('%H:%M')}) from Risk Parameters. New entries are blocked.")
            elif daily_loss_hit:
                st.error(f"🛑 **Risk Parameter Limit:** Max Daily Loss Limit (₹{eff_max_daily_loss:,.2f}, {capital_mult}x) hit for today (Total Daily Losses: ₹{today_daily_loss:,.2f}). Trading halted for the day.")
            elif consec_losses_hit:
                st.error(f"🛑 **Risk Parameter Limit:** Max Consecutive Losses ({max_consec_losses}) reached for today. New entries blocked.")
            elif max_trades_hit:
                st.error(f"🛑 **Risk Parameter Limit:** Max Trades Per Day ({trades_today_cnt}/{max_trades_day}) reached for today. New entries blocked.")
            elif max_targets_hit:
                st.error(f"🛑 **Risk Parameter Limit:** Max Daily Targets ({targets_today_cnt}/{max_daily_targets}) reached for today. New entries blocked.")
            elif not snooze_active:
                # Check for new entry signal strictly within market hours & strategy entry window
                if is_dual_ce_pe_mode:
                    strength_val = float(oi_status.get("strength_val", 0.0) or 0.0)
                    ce_is_bar_close = should_evaluate_signal_bar_close(
                        strategy_name=selected_strat,
                        last_bar_str=ce_snap.get("last_bar_str") if ce_snap else None,
                        session_state=st.session_state,
                        state_prefix="paper_ce",
                    )
                    pe_is_bar_close = should_evaluate_signal_bar_close(
                        strategy_name=selected_strat,
                        last_bar_str=pe_snap.get("last_bar_str") if pe_snap else None,
                        session_state=st.session_state,
                        state_prefix="paper_pe",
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
                        }
                        if pe_snap
                        else None
                    )

                    # Watch BOTH CE and PE signals simultaneously:
                    # If EITHER CE or PE matches LONG with Total Score > MIN_OPTION_LONG_SCORE (+5),
                    # initiate a BUY LONG trade with proper SL (with dynamic Trailing SL) and Target.
                    chosen_entry = select_dual_option_long_entry(
                        ce_eval=ce_eval_payload,
                        pe_eval=pe_eval_payload,
                        long_th=long_th,
                        side_val=side_val,
                        min_long_score=MIN_OPTION_LONG_SCORE,
                        oi_strength_val=strength_val,
                        ce_strength=ce_strength,
                        pe_strength=pe_strength,
                    )

                    if chosen_entry is not None:
                        opt_type = chosen_entry["option_type"]
                        trade_symbol = chosen_entry["symbol"]
                        chosen_score = int(chosen_entry["score"])
                        entry_p = float(chosen_entry["ltp"])
                        tick_size = float(risk_cfg.get("tick_size", 0.05))
                        max_tid = max([5000] + [int(r.get("trade_id", 0) or 0) for _, r in real_trades.iterrows()]) if not real_trades.empty else 5000
                        next_tid = max_tid + 1

                        # Position Sizing: Manual lots input (if Manual & non-blank) else Auto capital-slab sizing
                        max_exp_pct = float(risk_cfg.get("max_exposure_pct", 1.0))
                        max_quantity = int(risk_cfg.get("max_quantity", 5000))
                        room = max(0.0, current_capital * max_exp_pct)
                        trade_qty, capital_mult, trade_margin_budget, is_manual_lot, chosen_lots = resolve_manual_or_auto_quantity(
                            lot_mode=paper_lot_mode,
                            manual_lots_text=paper_manual_lots_text,
                            lot_size=lot_size,
                            current_capital=current_capital,
                            entry_price=entry_p,
                            max_quantity=max_quantity,
                            max_exposure_value=room,
                            is_derivative=(fo_mode == "OIPulse Mode" or lot_size > 1),
                            symbol=trade_symbol,
                            underlying=underlying_name,
                            nifty_sl_points=NIFTY_DEFAULT_SL_POINTS,
                            stoploss_pct=sl_val,
                        )
                        if trade_qty <= 0:
                            st.warning(
                                f"⚠️ Skipping LONG {opt_type} on {trade_symbol}: Insufficient margin for 1 lot "
                                f"(LTP ₹{entry_p:.2f} × {lot_size} = ₹{entry_p * lot_size:,.0f} > Capital ₹{current_capital:,.0f})."
                            )
                            st.stop()

                        # NIFTY uses 10-pt (₹650/lot) initial SL capped at ₹650×slab_mult in Auto mode; non-NIFTY uses fixed % SL
                        sl_p, tgt_p = calculate_nifty_or_pct_sl_target(
                            side="LONG",
                            entry_price=entry_p,
                            target_pct=tgt_val,
                            stoploss_pct=sl_val,
                            symbol=trade_symbol,
                            underlying=underlying_name,
                            quantity=trade_qty,
                            current_capital=current_capital,
                            tick_size=tick_size,
                            nifty_sl_points=NIFTY_DEFAULT_SL_POINTS,
                            manual_lot_override=is_manual_lot,
                        )

                        # Automated regular trade placement workflow via gateway with SL & Target (Trailing SL active on every tick)
                        trade_res = gateway.place_regular_order_with_sl_target(
                            symbol=trade_symbol,
                            side="BUY",
                            quantity=trade_qty,
                            stoploss_price=sl_p,
                            target_price=tgt_p,
                            reference_price=entry_p,
                            product=product_choice,
                        )
                        sl_order = trade_res.get("sl_order")
                        tgt_order = trade_res.get("target_order")
                        if sl_order and getattr(sl_order, "order_id", None):
                            st.session_state[f"paper_sl_oid_{next_tid}"] = sl_order.order_id
                        if tgt_order and getattr(tgt_order, "order_id", None):
                            st.session_state[f"paper_tgt_oid_{next_tid}"] = tgt_order.order_id

                        paper_db.save_active_trade(
                            strategy_name=selected_strat,
                            symbol=trade_symbol,
                            session_date=today_str,
                            trade_id=next_tid,
                            side="LONG",
                            quantity=trade_qty,
                            entry_time=now_time_str,
                            entry_price=entry_p,
                            stop_loss=sl_p,
                            target=tgt_p,
                            score=chosen_score,
                            regime="TRENDING",
                            index_ltp=underlying_ltp,
                        )
                        st.toast(
                            f"🟢 [{gateway.gateway_name}] Dual Watchlist Triggered BUY LONG {opt_type} Trade #{next_tid} on {trade_symbol} "
                            f"(Score: {chosen_score:+d} > +{MIN_OPTION_LONG_SCORE}, Qty: {trade_qty}) @ ₹{entry_p:.2f}! "
                            f"[SL: ₹{sl_p:.2f} (Trailing Active) | TGT: ₹{tgt_p:.2f}]",
                            icon="🟢",
                        )
                        st.rerun()
                    else:
                        st.info(
                            f"📡 **Dual CE/PE Signal Scanner Active:** Watching **CE** `{ce_snap['symbol'] if ce_snap else 'N/A'}` "
                            f"(Signal: **{ce_snap['sig_disp'] if ce_snap else 'HOLD'}**, Score: **{ce_snap['latest_score'] if ce_snap else 0}**) &amp; "
                            f"**PE** `{pe_snap['symbol'] if pe_snap else 'N/A'}` "
                            f"(Signal: **{pe_snap['sig_disp'] if pe_snap else 'HOLD'}**, Score: **{pe_snap['latest_score'] if pe_snap else 0}**). "
                            f"A BUY LONG trade with Trailing SL &amp; Target initiates automatically once either CE or PE closes a Signal Bar with **LONG** and **Score &gt; +{MIN_OPTION_LONG_SCORE}**."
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
                        tick_size = float(risk_cfg.get("tick_size", 0.05))
                        max_tid = max([5000] + [int(r.get("trade_id", 0) or 0) for _, r in real_trades.iterrows()]) if not real_trades.empty else 5000
                        next_tid = max_tid + 1

                        max_exp_pct = float(risk_cfg.get("max_exposure_pct", 1.0))
                        max_quantity = int(risk_cfg.get("max_quantity", 5000))
                        room = max(0.0, current_capital * max_exp_pct)
                        trade_qty, capital_mult, trade_margin_budget, is_manual_lot, _ = resolve_manual_or_auto_quantity(
                            lot_mode=paper_lot_mode,
                            manual_lots_text=paper_manual_lots_text,
                            lot_size=lot_size,
                            current_capital=current_capital,
                            entry_price=entry_p,
                            max_quantity=max_quantity,
                            max_exposure_value=room,
                            is_derivative=(lot_size > 1),
                            symbol=trade_symbol,
                            underlying=underlying_name,
                            nifty_sl_points=NIFTY_DEFAULT_SL_POINTS,
                            stoploss_pct=sl_val,
                        )
                        if trade_qty <= 0:
                            st.warning(
                                f"⚠️ Skipping LONG on {trade_symbol}: Insufficient margin for 1 lot "
                                f"(LTP ₹{entry_p:.2f} × {lot_size} = ₹{entry_p * lot_size:,.0f} > Capital ₹{current_capital:,.0f})."
                            )
                            st.stop()

                        sl_p, tgt_p = calculate_nifty_or_pct_sl_target(
                            side="LONG",
                            entry_price=entry_p,
                            target_pct=tgt_val,
                            stoploss_pct=sl_val,
                            symbol=trade_symbol,
                            underlying=underlying_name,
                            quantity=trade_qty,
                            current_capital=current_capital,
                            tick_size=tick_size,
                            nifty_sl_points=NIFTY_DEFAULT_SL_POINTS,
                            manual_lot_override=is_manual_lot,
                        )

                        trade_res = gateway.place_regular_order_with_sl_target(
                            symbol=trade_symbol,
                            side="BUY",
                            quantity=trade_qty,
                            stoploss_price=sl_p,
                            target_price=tgt_p,
                            reference_price=entry_p,
                            product=product_choice,
                        )
                        sl_order = trade_res.get("sl_order")
                        tgt_order = trade_res.get("target_order")
                        if sl_order and getattr(sl_order, "order_id", None):
                            st.session_state[f"paper_sl_oid_{next_tid}"] = sl_order.order_id
                        if tgt_order and getattr(tgt_order, "order_id", None):
                            st.session_state[f"paper_tgt_oid_{next_tid}"] = tgt_order.order_id

                        paper_db.save_active_trade(
                            strategy_name=selected_strat,
                            symbol=trade_symbol,
                            session_date=today_str,
                            trade_id=next_tid,
                            side="LONG",
                            quantity=trade_qty,
                            entry_time=now_time_str,
                            entry_price=entry_p,
                            stop_loss=sl_p,
                            target=tgt_p,
                            score=latest_score,
                            regime="TRENDING",
                            index_ltp=underlying_ltp,
                        )
                        st.toast(f"🟢 [{gateway.gateway_name}] Executed LONG Trade #{next_tid} on {trade_symbol} (Qty: {trade_qty}) @ ₹{entry_p:.2f}! [SL: ₹{sl_p:.2f} | TGT: ₹{tgt_p:.2f} Active]", icon="🟢")
                        st.rerun()

                    elif latest_signal == "SHORT" and latest_score <= short_th and side_val in ("BOTH", "SHORT"):
                        entry_p = live_ltp
                        tick_size = float(risk_cfg.get("tick_size", 0.05))
                        max_tid = max([5000] + [int(r.get("trade_id", 0) or 0) for _, r in real_trades.iterrows()]) if not real_trades.empty else 5000
                        next_tid = max_tid + 1

                        max_exp_pct = float(risk_cfg.get("max_exposure_pct", 1.0))
                        max_quantity = int(risk_cfg.get("max_quantity", 5000))
                        room = max(0.0, current_capital * max_exp_pct)
                        trade_qty, capital_mult, trade_margin_budget, is_manual_lot, _ = resolve_manual_or_auto_quantity(
                            lot_mode=paper_lot_mode,
                            manual_lots_text=paper_manual_lots_text,
                            lot_size=lot_size,
                            current_capital=current_capital,
                            entry_price=entry_p,
                            max_quantity=max_quantity,
                            max_exposure_value=room,
                            is_derivative=(lot_size > 1),
                            symbol=trade_symbol,
                            underlying=underlying_name,
                            nifty_sl_points=NIFTY_DEFAULT_SL_POINTS,
                            stoploss_pct=sl_val,
                        )
                        if trade_qty <= 0:
                            st.warning(
                                f"⚠️ Skipping SHORT on {trade_symbol}: Insufficient margin for 1 lot "
                                f"(LTP ₹{entry_p:.2f} × {lot_size} = ₹{entry_p * lot_size:,.0f} > Capital ₹{current_capital:,.0f})."
                            )
                            st.stop()

                        sl_p, tgt_p = calculate_nifty_or_pct_sl_target(
                            side="SHORT",
                            entry_price=entry_p,
                            target_pct=tgt_val,
                            stoploss_pct=sl_val,
                            symbol=trade_symbol,
                            underlying=underlying_name,
                            quantity=trade_qty,
                            current_capital=current_capital,
                            tick_size=tick_size,
                            nifty_sl_points=NIFTY_DEFAULT_SL_POINTS,
                            manual_lot_override=is_manual_lot,
                        )

                        trade_res = gateway.place_regular_order_with_sl_target(
                            symbol=trade_symbol,
                            side="SELL",
                            quantity=trade_qty,
                            stoploss_price=sl_p,
                            target_price=tgt_p,
                            reference_price=entry_p,
                            product=product_choice,
                        )
                        sl_order = trade_res.get("sl_order")
                        tgt_order = trade_res.get("target_order")
                        if sl_order and getattr(sl_order, "order_id", None):
                            st.session_state[f"paper_sl_oid_{next_tid}"] = sl_order.order_id
                        if tgt_order and getattr(tgt_order, "order_id", None):
                            st.session_state[f"paper_tgt_oid_{next_tid}"] = tgt_order.order_id

                        paper_db.save_active_trade(
                            strategy_name=selected_strat,
                            symbol=trade_symbol,
                            session_date=today_str,
                            trade_id=next_tid,
                            side="SHORT",
                            quantity=trade_qty,
                            entry_time=now_time_str,
                            entry_price=entry_p,
                            stop_loss=sl_p,
                            target=tgt_p,
                            score=latest_score,
                            regime="TRENDING",
                            index_ltp=underlying_ltp,
                        )
                        st.toast(f"🔴 [{gateway.gateway_name}] Executed SHORT Trade #{next_tid} on {trade_symbol} (Qty: {trade_qty}) @ ₹{entry_p:.2f}! [SL: ₹{sl_p:.2f} | TGT: ₹{tgt_p:.2f} Active]", icon="🔴")
                        st.rerun()

        elif active_open_trade is not None:
            # Active trade is running: check for Square-off time, Target, or Stop Loss trigger
            e_side = active_open_trade.get("side", "LONG")
            e_p = float(active_open_trade.get("entry_price", hud_trade_ltp))
            trade_qty = int(active_open_trade.get("quantity", lot_size))
            tgt = float(active_open_trade.get("target") or 0.0)
            sl = float(active_open_trade.get("stop_loss") or 0.0)
            row_db_id = active_open_trade.get("id")
            mon_candles_df = open_trade_candles_df if (open_trade_candles_df is not None and not open_trade_candles_df.empty) else candles_df
            mon_symbol = open_trade_sym or active_instrument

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
                        cur_peak_p = max(float(c_sub["high"].max()), hud_trade_ltp, e_p)
                    else:
                        cur_peak_p = min(float(c_sub["low"].min()), hud_trade_ltp, e_p)
                else:
                    cur_peak_p = max(hud_trade_ltp, e_p) if e_side == "LONG" else min(hud_trade_ltp, e_p)
            else:
                cur_peak_p = max(hud_trade_ltp, e_p) if e_side == "LONG" else min(hud_trade_ltp, e_p)

            if e_side == "LONG":
                cur_peak_pct = round(max(0.0, (cur_peak_p - e_p) / e_p * 100.0), 2) if e_p > 0 else 0.0
            else:
                cur_peak_pct = round(max(0.0, (e_p - cur_peak_p) / e_p * 100.0), 2) if e_p > 0 else 0.0

            stored_pk = float(active_open_trade.get("peak_gain_pct", 0.0) or 0.0)
            if cur_peak_pct > stored_pk:
                active_open_trade["peak_gain_pct"] = cur_peak_pct
                if hasattr(paper_db, "update_trade_peak_gain"):
                    paper_db.update_trade_peak_gain(row_db_id, cur_peak_pct)

            # Milestone protection & dynamic target trailing:
            # 1. Modify target from 30% to 45% once trade reaches 25% profit; trail SL to 15%
            # 2. Modify target to 60% when trade reaches 40% profit; trail SL to 30% from 15%
            # 3. Keep moving target 15% higher while trades move further to profit side; trail SL to next 15% level
            # 4. At 15% profit, trail stop loss to lock in 5% profit
            # 5. At 10% profit, trail stop loss to 0% (breakeven from -5%)
            tick_size = float(risk_cfg.get("tick_size", 0.05))
            c_gain_pct = 0.0
            if mon_candles_df is not None and not mon_candles_df.empty:
                last_c = float(mon_candles_df.iloc[-1]["close"])
                c_gain_pct = round(max(0.0, (last_c - e_p) / e_p * 100.0) if e_side == "LONG" else max(0.0, (e_p - last_c) / e_p * 100.0), 2) if e_p > 0 else 0.0

            gain_val = max(cur_peak_pct, c_gain_pct)
            if gain_val >= 25.0:
                n = int((gain_val - 25.0) // 15.0)
                new_tgt_pct = 45.0 + n * 15.0
                new_sl_pct = 15.0 + n * 15.0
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
                    if hasattr(paper_db, "update_trade_peak_gain"):
                        paper_db.update_trade_peak_gain(row_db_id, cur_peak_pct, stop_loss=sl, target=tgt)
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
                    if hasattr(paper_db, "update_trade_peak_gain"):
                        paper_db.update_trade_peak_gain(row_db_id, cur_peak_pct, stop_loss=sl, target=tgt)
            elif gain_val >= 15.0:
                if e_side == "LONG":
                    trail_5pct_sl = round(round((e_p * 1.05) / tick_size) * tick_size, 2)
                    if trail_5pct_sl > sl:
                        sl = trail_5pct_sl
                        active_open_trade["stop_loss"] = sl
                        active_open_trade["trailing_active"] = True
                        if hasattr(paper_db, "update_trade_peak_gain"):
                            paper_db.update_trade_peak_gain(row_db_id, cur_peak_pct, stop_loss=sl)
                else:
                    trail_5pct_sl = round(round((e_p * 0.95) / tick_size) * tick_size, 2)
                    if trail_5pct_sl < sl:
                        sl = trail_5pct_sl
                        active_open_trade["stop_loss"] = sl
                        active_open_trade["trailing_active"] = True
                        if hasattr(paper_db, "update_trade_peak_gain"):
                            paper_db.update_trade_peak_gain(row_db_id, cur_peak_pct, stop_loss=sl)
            elif gain_val >= 10.0:
                trail_0pct_sl = round(round((e_p * 1.0) / tick_size) * tick_size, 2)
                if e_side == "LONG":
                    if trail_0pct_sl > sl:
                        sl = trail_0pct_sl
                        active_open_trade["stop_loss"] = sl
                        active_open_trade["trailing_active"] = True
                        if hasattr(paper_db, "update_trade_peak_gain"):
                            paper_db.update_trade_peak_gain(row_db_id, cur_peak_pct, stop_loss=sl)
                else:
                    if trail_0pct_sl < sl:
                        sl = trail_0pct_sl
                        active_open_trade["stop_loss"] = sl
                        active_open_trade["trailing_active"] = True
                        if hasattr(paper_db, "update_trade_peak_gain"):
                            paper_db.update_trade_peak_gain(row_db_id, cur_peak_pct, stop_loss=sl)

            # Broker simulation dynamic order modification (real-time trailing SL and target update)
            old_stored_sl = float(active_open_trade.get("_last_broker_sl", 0.0) or 0.0)
            old_stored_tgt = float(active_open_trade.get("_last_broker_tgt", 0.0) or 0.0)
            sl_oid = st.session_state.get(f"paper_sl_oid_{active_open_trade.get('trade_id')}") or st.session_state.get(f"paper_sl_oid_{row_db_id}")
            tgt_oid = st.session_state.get(f"paper_tgt_oid_{active_open_trade.get('trade_id')}") or st.session_state.get(f"paper_tgt_oid_{row_db_id}")

            if sl > 0 and sl != old_stored_sl and sl_oid and hasattr(gateway, "modify_order"):
                sl_lmt = round(sl * 0.98 if e_side == "LONG" else sl * 1.02, 2)
                try:
                    gateway.modify_order(
                        order_id=sl_oid,
                        price=sl_lmt,
                        trigger_price=sl,
                        symbol=mon_symbol,
                        quantity=trade_qty,
                        product=product_choice,
                    )
                    active_open_trade["_last_broker_sl"] = sl
                except Exception as me:
                    logger.warning("Paper broker SL modification notice: %s", me)

            if tgt > 0 and tgt != old_stored_tgt and tgt_oid and hasattr(gateway, "modify_order"):
                try:
                    gateway.modify_order(
                        order_id=tgt_oid,
                        price=tgt,
                        symbol=mon_symbol,
                        quantity=trade_qty,
                        product=product_choice,
                    )
                    active_open_trade["_last_broker_tgt"] = tgt
                except Exception as me:
                    logger.warning("Paper broker Target modification notice: %s", me)

            now_time = datetime.now().time()
            exit_triggered = None
            if now_time >= strategy_sq_time or (mon_candles_df is not None and not mon_candles_df.empty and pd.to_datetime(mon_candles_df.iloc[-1]["timestamp"]).time() >= strategy_sq_time):
                exit_triggered = "SQUARE_OFF"
            elif e_side == "LONG":
                if tgt > 0 and hud_trade_ltp >= tgt:
                    exit_triggered = "TARGET"
                elif sl > 0 and hud_trade_ltp <= sl:
                    exit_triggered = "STOP_LOSS"
            else:
                if tgt > 0 and hud_trade_ltp <= tgt:
                    exit_triggered = "TARGET"
                elif sl > 0 and hud_trade_ltp >= sl:
                    exit_triggered = "STOP_LOSS"

            if exit_triggered:
                # Cancel pending broker-side Target or Stop Loss orders
                for ord_k in (f"paper_tgt_oid_{row_db_id}", f"paper_sl_oid_{row_db_id}", f"paper_tgt_oid_{active_open_trade.get('trade_id')}", f"paper_sl_oid_{active_open_trade.get('trade_id')}"):
                    pending_oid = st.session_state.get(ord_k)
                    if pending_oid:
                        try:
                            gateway.cancel_order(pending_oid)
                        except Exception:
                            pass

                # Realistic Stop Loss & Target execution bounds (Fix 3)
                if exit_triggered == "STOP_LOSS":
                    fill_price = round(max(sl - tick_size, hud_trade_ltp), 2) if e_side == "LONG" else round(min(sl + tick_size, hud_trade_ltp), 2)
                elif exit_triggered == "TARGET":
                    fill_price = round(tgt, 2)
                else:
                    fill_price = hud_trade_ltp

                # Full Round-Trip Brokerage Accounting (Fix 4: Buy leg ₹20 + Sell leg ₹20 = ₹40)
                round_trip_charges = float(cost_cfg.get("flat_cost_per_order", 20.0)) * 2

                gross = (fill_price - e_p) * trade_qty if e_side == "LONG" else (e_p - fill_price) * trade_qty
                if e_side == "LONG":
                    exit_pk = max(0.0, (fill_price - e_p) / e_p * 100.0) if e_p > 0 else 0.0
                else:
                    exit_pk = max(0.0, (e_p - fill_price) / e_p * 100.0) if e_p > 0 else 0.0
                highest_pk = max(float(active_open_trade.get("peak_gain_pct", 0.0) or 0.0), cur_peak_pct, exit_pk)
                final_peak_pct = round(highest_pk, 2)

                is_trail_exit = (exit_triggered == "STOP_LOSS") and (
                    bool(active_open_trade.get("trailing_active"))
                    or (e_side == "LONG" and sl >= e_p)
                    or (e_side == "SHORT" and sl <= e_p)
                )
                save_exit_reason = "TRAILING_STOP" if is_trail_exit else exit_triggered

                paper_db.close_active_trade(
                    trade_id_or_row_id=row_db_id,
                    exit_time=now_time_str,
                    exit_price=fill_price,
                    exit_reason=save_exit_reason,
                    gross_pnl=round(gross, 2),
                    charges=round_trip_charges,
                    peak_gain_pct=final_peak_pct,
                )
                st.session_state.paper_last_exit_time = datetime.now()

                if exit_triggered == "SQUARE_OFF":
                    st.session_state.paper_executing_live = False
                    st.toast(f"🔔 Strategy Square-off ({strategy_sq_time.strftime('%H:%M')}) triggered from Risk Parameters! Position closed.", icon="⏹️")
                else:
                    st.toast(f"⏹️ Trade exited via {save_exit_reason} at ₹{fill_price:.2f}! Net P&L: ₹{gross - round_trip_charges:,.2f}", icon="⏹️")
                st.rerun()

    # Display Dual CE & PE Full Panels (Scanning, Score Details, Trade Watchtower, Live Chart + Volume)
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
                    <span style="font-size: 1.05rem; font-weight: 800; color: {leg_color};">{leg_icon} {leg_label} Watchlist Panel &mdash; {leg_sym}</span>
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

            render_paper_trade_hud_and_watchtower(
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
                snooze_min=hud_snooze_min,
                last_exit_dt=hud_last_exit,
                indicator_scores=leg_snap["latest_components"],
                ind_cfg=ind_cfg,
                bar_closed_at_str=leg_snap["bar_closed_at_str"],
                indicator_details=leg_snap["indicator_details"],
                broker_name="Kotak Paper Engine",
                other_open_trade_symbol=other_open_sym,
            )

            render_option_candlestick_chart(
                candles_df=leg_snap["candles_df"],
                completed_candles_df=leg_snap["completed_candles_df"],
                instrument_name=leg_sym,
                timeframe_m=timeframe_m,
                ind_cfg=ind_cfg,
                active_open_trade=leg_open_trade,
                chart_key=f"paper_dual_chart_{leg_code.lower()}_{leg_sym}",
                title_prefix=f"📈 Live {leg_code} Chart",
            )
    else:
        # Display Interactive Plotly Candlestick Chart (Single-Instrument Mode - strictly up to 15:30)
        render_option_candlestick_chart(
            candles_df=candles_df,
            completed_candles_df=completed_candles_df,
            instrument_name=active_instrument if active_instrument else f"{underlying_name} (Standby)",
            timeframe_m=timeframe_m,
            ind_cfg=ind_cfg,
            active_open_trade=active_open_trade,
            chart_key=f"paper_single_chart_{active_instrument or underlying_name}",
            title_prefix="📈 Live Current Date Chart" if active_instrument else "📈 Standby Chart",
        )

    # ---------------- Active Open Trade Highlight Card ----------------
    if active_open_trade:
        side_act = active_open_trade.get("side", "LONG")
        box_class = "active-trade-box" if side_act == "LONG" else "active-trade-box-short"
        entry_p = float(active_open_trade.get("entry_price", 0.0))
        open_card_sym = str(active_open_trade.get("symbol") or active_instrument or "")
        cur_ltp = float(hud_trade_ltp if hud_trade_ltp and hud_trade_ltp > 0 else (data_gateway.get_ltp(open_card_sym) or data_gateway.get_live_market_depth(open_card_sym).get("ltp") or entry_p))
        qty = int(active_open_trade.get("quantity", 65))
        unrealized_pnl = (cur_ltp - entry_p) * qty if side_act == "LONG" else (entry_p - cur_ltp) * qty
        gain_pct = (unrealized_pnl / (entry_p * qty) * 100.0) if entry_p > 0 else 0.0

        st.markdown(f"""
        <div class="{box_class}">
            <div style="font-size: 1.15rem; font-weight: 800; color: {'#00e676' if side_act=='LONG' else '#ff5252'};">
                ⚡ ACTIVE OPEN {side_act} TRADE #{active_open_trade.get('trade_id')} &nbsp;|&nbsp; Symbol: {active_open_trade.get('symbol')}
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
            if st.button("⏹️ Force Square Off Active Trade Now", key="force_sq_off_btn", use_container_width=True):
                now_ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                man_pk = max(float(active_open_trade.get("peak_gain_pct", 0.0) or 0.0), max(0.0, gain_pct))
                paper_db.close_active_trade(
                    trade_id_or_row_id=active_open_trade.get("id"),
                    exit_time=now_ts,
                    exit_price=cur_ltp,
                    exit_reason="MANUAL_SQUARE_OFF",
                    gross_pnl=round(unrealized_pnl, 2),
                    charges=20.0,
                    peak_gain_pct=round(man_pk, 2),
                )
                st.toast(f"⏹️ Squared off Trade #{active_open_trade.get('trade_id')}!", icon="⏹️")
                st.rerun()

        with btn_c2:
            if not is_mkt_open or datetime.now().time() >= strategy_sq_time:
                sq_btn_label = f"⏹️ Auto Square-off Position (Past {strategy_sq_time.strftime('%H:%M')} Square-off Time)" if datetime.now().time() >= strategy_sq_time else "⏹️ Close Position (Market Closed at 15:30)"
                if st.button(sq_btn_label, key="mkt_closed_sq_off_btn", type="primary", use_container_width=True):
                    exit_reason = "SQUARE_OFF" if datetime.now().time() >= strategy_sq_time else "MARKET_CLOSE_SQUARE_OFF"
                    auto_pk = max(float(active_open_trade.get("peak_gain_pct", 0.0) or 0.0), max(0.0, gain_pct))
                    paper_db.close_active_trade(
                        trade_id_or_row_id=active_open_trade.get("id"),
                        exit_time=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        exit_price=cur_ltp,
                        exit_reason=exit_reason,
                        gross_pnl=round(unrealized_pnl, 2),
                        charges=20.0,
                        peak_gain_pct=round(auto_pk, 2),
                    )
                    st.success(f"Position #{active_open_trade.get('trade_id')} squared off successfully!")
                    st.rerun()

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
                            row_is_sensex_p = sym.upper().startswith("SENSEX") or underlying_name.upper() == "SENSEX"
                            q_tbl_p = "oi_strength_sensex" if row_is_sensex_p else "oi_strength"
                            q_ltp_p = "CAST(LTP AS REAL) >= 50000.0" if row_is_sensex_p else "CAST(LTP AS REAL) >= 10000.0 AND CAST(LTP AS REAL) <= 45000.0"
                            oi_cur.execute("SELECT name FROM sqlite_master WHERE type='table' AND name=?", (q_tbl_p,))
                            if oi_cur.fetchone():
                                oi_cur.execute(f"SELECT LTP FROM {q_tbl_p} WHERE Date = ? AND Time = ? AND {q_ltp_p} LIMIT 1", (d_str, t_str))
                                r_ltp = oi_cur.fetchone()
                                if not r_ltp:
                                    oi_cur.execute(f"SELECT LTP FROM {q_tbl_p} WHERE Date = ? AND Time <= ? AND {q_ltp_p} ORDER BY Time DESC LIMIT 1", (d_str, t_str))
                                    r_ltp = oi_cur.fetchone()
                                if not r_ltp:
                                    oi_cur.execute(f"SELECT LTP FROM {q_tbl_p} WHERE Date = ? AND Time >= ? AND {q_ltp_p} ORDER BY Time ASC LIMIT 1", (d_str, t_str))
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
                st.dataframe(by_exit, use_container_width=True)
            else:
                empty_exit = pd.DataFrame(columns=["Trades", "Net_PnL", "Avg_Trade"])
                empty_exit.index.name = "exit_reason"
                st.dataframe(empty_exit, use_container_width=True)

        with b2:
            st.subheader("Option Type PE: By Exit Reason")
            pe_trades = real_trades[real_trades["Option Type"].astype(str).str.upper() == "PE"] if "Option Type" in real_trades.columns else pd.DataFrame()
            if not pe_trades.empty and "exit_reason" in pe_trades.columns and pe_trades["exit_reason"].dropna().nunique() > 0:
                by_exit_pe = pe_trades.groupby("exit_reason")["net_pnl"].agg(
                    Trades="count", Net_PnL="sum", Avg_Trade="mean"
                ).round(2)
                st.dataframe(by_exit_pe, use_container_width=True)
            else:
                empty_pe = pd.DataFrame(columns=["Trades", "Net_PnL", "Avg_Trade"])
                empty_pe.index.name = "exit_reason"
                st.dataframe(empty_pe, use_container_width=True)

        with b3:
            st.subheader("Option Type CE: By Exit Reason")
            ce_trades = real_trades[real_trades["Option Type"].astype(str).str.upper() == "CE"] if "Option Type" in real_trades.columns else pd.DataFrame()
            if not ce_trades.empty and "exit_reason" in ce_trades.columns and ce_trades["exit_reason"].dropna().nunique() > 0:
                by_exit_ce = ce_trades.groupby("exit_reason")["net_pnl"].agg(
                    Trades="count", Net_PnL="sum", Avg_Trade="mean"
                ).round(2)
                st.dataframe(by_exit_ce, use_container_width=True)
            else:
                empty_ce = pd.DataFrame(columns=["Trades", "Net_PnL", "Avg_Trade"])
                empty_ce.index.name = "exit_reason"
                st.dataframe(empty_ce, use_container_width=True)

    # ==============================================================================
    # Trade Audit Trail (All Executions)
    # ==============================================================================
    st.markdown("---")
    st.subheader("Trade Audit Trail (All Executions)")

    if not trades.empty:
        # Filter to today's trades only for Audit Trail tabs (do not show previous day's historical records)
        today_iso = str(date.today())
        today_dmy = date.today().strftime("%d-%m-%Y")

        def _is_today_trade(r):
            s_date = str(r.get("session_date", "")).strip()
            e_time = str(r.get("entry_time", "")).strip()
            d_val = str(r.get("date", "")).strip()
            if s_date in (today_iso, today_dmy):
                return True
            if e_time.startswith(today_iso) or e_time.startswith(today_dmy):
                return True
            if d_val in (today_iso, today_dmy):
                return True
            if e_time:
                try:
                    if pd.to_datetime(e_time).date() == date.today():
                        return True
                except Exception:
                    pass
            return False

        df_trail = trades[trades.apply(_is_today_trade, axis=1)].copy() if not trades.empty else pd.DataFrame()

        # Format Calculated_Score and Margin used
        if "score" in df_trail.columns and "Calculated_Score" not in df_trail.columns:
            df_trail["Calculated_Score"] = df_trail["score"]
        if "quantity" in df_trail.columns and "entry_price" in df_trail.columns:
            df_trail["Margin used"] = (df_trail["quantity"] * df_trail["entry_price"]).round(2)

        # Peak gain calculation
        def resolve_trade_peak_gain_pct(r):
            pk = float(r.get("peak_gain_pct", 0.0) or 0.0)
            if pk > 0.0:
                return pk
            e_p = float(r.get("entry_price", 0.0) or 0.0)
            x_p = float(r.get("exit_price", 0.0) or 0.0)
            side = str(r.get("side", "LONG")).upper()
            if e_p <= 0.0:
                return 0.0

            # 1. Check candles_df if available for this trade's duration
            try:
                e_ts = pd.to_datetime(r.get("entry_time"))
                x_ts = pd.to_datetime(r.get("exit_time")) if (r.get("exit_time") and str(r.get("exit_time")).strip()) else pd.to_datetime(datetime.now())
                if hasattr(e_ts, "tzinfo") and e_ts.tzinfo is not None:
                    e_ts = e_ts.replace(tzinfo=None)
                if hasattr(x_ts, "tzinfo") and x_ts.tzinfo is not None:
                    x_ts = x_ts.replace(tzinfo=None)

                if candles_df is not None and not candles_df.empty:
                    c_ts = pd.to_datetime(candles_df["timestamp"])
                    if c_ts.dt.tz is not None:
                        c_ts = c_ts.dt.tz_localize(None)
                    c_mask = (c_ts >= (e_ts - timedelta(minutes=1))) & (c_ts <= (x_ts + timedelta(minutes=1)))
                    c_sub = candles_df.loc[c_mask]
                    if not c_sub.empty:
                        if side == "LONG":
                            max_h = max(float(c_sub["high"].max()), x_p, e_p)
                            return round(max(0.0, (max_h - e_p) / e_p * 100.0), 2)
                        else:
                            min_l = min(float(c_sub["low"].min()), x_p if x_p > 0 else e_p, e_p)
                            return round(max(0.0, (e_p - min_l) / e_p * 100.0), 2)
            except Exception:
                pass

            # 2. Check exit price if profitable
            if side == "LONG":
                return round(max(0.0, (x_p - e_p) / e_p * 100.0), 2) if x_p > 0 else 0.0
            else:
                return round(max(0.0, (e_p - x_p) / e_p * 100.0), 2) if x_p > 0 else 0.0

        resolved_peaks = df_trail.apply(resolve_trade_peak_gain_pct, axis=1)
        df_trail["peak_gain_pct"] = resolved_peaks
        df_trail["peak_gain"] = df_trail["peak_gain_pct"].apply(
            lambda pk: f"{int(float(pk) // 5) * 5}% (+{float(pk):.1f}%)" if float(pk) >= 5.0 else f"0% (+{float(pk):.1f}%)"
        )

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
            s_date = str(r.get("session_date", ""))
            side = str(r.get("side", ""))
            if str(r.get("status")) == "NO_TRADE" or side == "No Trade":
                return f"No Trade ({s_date})"
            return f"Trade id-{tid}"

        df_trail["Display_ID"] = df_trail.apply(format_trade_id_display, axis=1)

        # Calculate progressive Current Capital (Starting Capital + Cumulative Net P&L till date)
        if not df_trail.empty and "net_pnl" in df_trail.columns:
            sort_cols = [c for c in ["session_date", "entry_time", "id"] if c in df_trail.columns]
            if sort_cols:
                df_chrono = df_trail.sort_values(sort_cols, ascending=True)
            else:
                df_chrono = df_trail.sort_index(ascending=True)
            running_cum_pnl = df_chrono["net_pnl"].fillna(0.0).cumsum()
            df_trail.loc[df_chrono.index, "Current Capital"] = (capital + running_cum_pnl).round(2)
        else:
            df_trail["Current Capital"] = capital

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
        if df_trail.empty:
            st.info(f"ℹ️ No paper trades recorded today ({today_str}) for strategy '{selected_strat}'. Showing today's executions only.")
        else:
            styled_trail = df_trail[display_cols].style.apply(highlight_active_rows, axis=1).format(format_dict, na_rep="-")

            st.dataframe(
                styled_trail,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Display_ID": st.column_config.TextColumn("Trade Identifier", help="Daily paper trade run identifier mapped to Strategy Name"),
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

        if df_trail.empty:
            st.info(f"ℹ️ No paper candle progression records today ({today_str}) for strategy '{selected_strat}'. Showing today's executions only.")
        else:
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
                    file_name=f"trade_audit_trail_2_{selected_strat}.csv",
                    mime="text/csv",
                    key="dl_trade_audit_trail_2_paper",
                    use_container_width=True,
                )

            styled_trail_2 = trades_2.style.apply(highlight_active_rows, axis=1)
            st.dataframe(
                styled_trail_2,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Display_ID": st.column_config.TextColumn("Trade Identifier", help="Daily paper trade run identifier mapped to Strategy Name"),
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

        df_oi_summary_paper = get_oi_pulse_daily_summary(
            db_path="data/backtest.db",
            date_from=strat_from if strat_from else None,
            date_to=strat_to if strat_to else None,
            underlying=underlying_name,
        )

        if not df_oi_summary_paper.empty:
            col_oi1, col_oi2 = st.columns([3, 1])
            with col_oi1:
                st.caption(f"Showing **{len(df_oi_summary_paper)} trading day(s)** captured within strategy evaluation range.")
            with col_oi2:
                st.download_button(
                    label="📥 Export OI Pulse Summary CSV",
                    data=df_oi_summary_paper.to_csv(index=False).encode("utf-8"),
                    file_name=f"oi_pulse_daily_summary_paper_{selected_strat}.csv",
                    mime="text/csv",
                    key="dl_oi_pulse_summary_paper",
                    use_container_width=True,
                )
            st.dataframe(
                df_oi_summary_paper,
                use_container_width=True,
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
        # 2. Paper Studio Connection & Operational Status Timeline Report
        # ==============================================================================
        st.markdown("---")
        st.subheader("📡 Paper Studio Connection & Operational Status Timeline")
        st.caption("Historical & real-time log of when Paper Studio was in Standby, Connected, or Disconnected for this strategy.")

        df_conn_timeline_paper = get_studio_connection_timeline(
            strategy_name=selected_strat,
            date_from=strat_from if strat_from else None,
            date_to=strat_to if strat_to else None,
            studio_type="Paper Studio",
        )

        if not df_conn_timeline_paper.empty:
            col_c1, col_c2 = st.columns([3, 1])
            with col_c1:
                st.caption(f"Timeline intervals for strategy **`{selected_strat}`** ({len(df_conn_timeline_paper)} entries).")
            with col_c2:
                st.download_button(
                    label="📥 Export Connection Status CSV",
                    data=df_conn_timeline_paper.to_csv(index=False).encode("utf-8"),
                    file_name=f"paper_studio_connection_timeline_{selected_strat}.csv",
                    mime="text/csv",
                    key="dl_paper_studio_connection_timeline",
                    use_container_width=True,
                )
            st.dataframe(
                df_conn_timeline_paper,
                use_container_width=True,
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
        st.info(f"No paper trades recorded yet for strategy `{selected_strat}` within the previous one month.")

    # ---------------- 2-Second Live Auto Refresh Loop ----------------
    if is_live_running:
        record_terminal_heartbeat(
            terminal_type="paper",
            broker=selected_broker,
            strategy=selected_strat,
            is_running=True,
            pnl=float(st.session_state.get("paper_current_pnl", 0.0)),
            details="Active paper simulation loop",
        )
        _time.sleep(2.0)
        st.rerun()


if __name__ == "__main__":
    st.set_page_config(
        page_title="Paper Trading Studio",
        page_icon="📈",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    render_paper_trade_module()

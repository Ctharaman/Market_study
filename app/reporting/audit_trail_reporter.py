"""
Shared reporting utilities for Trade Audit Trails, OI Pulse Daily Row Tracking,
and Live/Paper Studio Connection Status Timeline Reports.
"""

import os
import json
import sqlite3
from datetime import datetime, date, timedelta
from pathlib import Path
from typing import Optional, Dict, Any, Tuple, List
import pandas as pd

from app.data.instrument_loader import NSE_HOLIDAYS_2026, DEFAULT_INDEX_EXPIRIES

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


def parse_trade_date(val: Any) -> Optional[date]:
    """Extracts a python date object from various string or datetime formats."""
    if val is None or pd.isna(val):
        return None
    if isinstance(val, (datetime, date)):
        return val if isinstance(val, date) else val.date()
    val_str = str(val).strip()
    for fmt in (
        "%Y-%m-%d %H:%M:%S",
        "%d-%m-%Y %H:%M:%S",
        "%Y-%m-%d",
        "%d-%m-%Y",
        "%Y-%m-%d %H:%M:%S.%f",
    ):
        try:
            return datetime.strptime(val_str[:19], fmt).date()
        except Exception:
            pass
    try:
        ts = pd.to_datetime(val_str)
        if pd.notna(ts):
            return ts.date()
    except Exception:
        pass
    return None


def compute_trade_day_and_nifty_expiry(entry_time_val: Any, session_date_val: Any = None) -> Tuple[str, str]:
    """
    Computes:
    1. 'day': Name of the weekday (Monday, Tuesday, Wednesday, Thursday, Friday, etc.)
    2. 'Nifty_Expiry': 'yes' or 'no'
       Conditions:
       - Regular Tuesday expiry: 'yes' (unless Tuesday is an NSE trading holiday)
       - If Tuesday is falling under trading calendar NSE holiday, then Monday will be the expiry day ('yes')
       - Matches DEFAULT_INDEX_EXPIRIES for NIFTY
    """
    dt = parse_trade_date(session_date_val) or parse_trade_date(entry_time_val)
    if dt is None:
        return "-", "no"

    day_name = dt.strftime("%A")
    iso_date = dt.strftime("%Y-%m-%d")
    holidays = {str(h) for h in NSE_HOLIDAYS_2026}

    # 1. Regular Tuesday check: if Tuesday and NOT a holiday -> yes
    if dt.weekday() == 1:
        is_expiry = "no" if iso_date in holidays else "yes"
    # 2. Preponed Monday check: if Monday and tomorrow (Tuesday) is an exchange trading holiday -> yes
    elif dt.weekday() == 0:
        tue = dt + timedelta(days=1)
        is_expiry = "yes" if tue.strftime("%Y-%m-%d") in holidays else "no"
    else:
        is_expiry = "no"

    # 3. Check against explicit listed NIFTY expiries
    if iso_date in DEFAULT_INDEX_EXPIRIES.get("NIFTY", []):
        is_expiry = "yes"

    return day_name, is_expiry


def get_oi_pulse_daily_summary(
    db_path: str = "data/backtest.db",
    date_from: Optional[str] = None,
    date_to: Optional[str] = None,
    underlying: str = "NIFTY",
) -> pd.DataFrame:
    """
    Queries SQLite index-specific OI Pulse table (`oi_strength` for NIFTY,
    `oi_strength_sensex` for SENSEX) and returns a tabular report of OI pulse data
    with the number of rows captured on a daily basis with date and expiry status.
    """
    db_p = Path(db_path)
    if not db_p.is_absolute():
        db_p = PROJECT_ROOT / db_path

    if not db_p.exists():
        return pd.DataFrame(columns=["Date", "Day", "Nifty_Expiry", "rows_captured", "start_time", "end_time"])

    und = str(underlying or "NIFTY").strip().upper()
    is_sensex = (und == "SENSEX")
    table_name = "oi_strength_sensex" if is_sensex else "oi_strength"
    ltp_clause = "CAST(LTP AS REAL) >= 50000.0" if is_sensex else "CAST(LTP AS REAL) >= 10000.0 AND CAST(LTP AS REAL) <= 45000.0"

    try:
        conn = sqlite3.connect(str(db_p))
        cur_chk = conn.cursor()
        cur_chk.execute("SELECT name FROM sqlite_master WHERE type='table' AND name=?", (table_name,))
        if not cur_chk.fetchone():
            conn.close()
            return pd.DataFrame(columns=["Date", "Day", "Nifty_Expiry", "rows_captured", "start_time", "end_time"])

        query = f"""
            SELECT Date, count(1) AS rows_captured, min(Time) AS start_time, max(Time) AS end_time, min(id) as first_id
            FROM {table_name}
            WHERE Time != 'EOD' AND {ltp_clause}
            GROUP BY Date
            ORDER BY first_id DESC
        """
        df = pd.read_sql(query, conn)
        conn.close()

        if df.empty:
            return df

        # Add Day and Nifty_Expiry
        days = []
        expiries = []
        for d_val in df["Date"]:
            day_s, exp_s = compute_trade_day_and_nifty_expiry(None, session_date_val=d_val)
            days.append(day_s)
            expiries.append(exp_s)

        df["Day"] = days
        df["Nifty_Expiry"] = expiries

        # Apply date filters if provided
        if date_from or date_to:
            filtered_indices = []
            for idx, d_val in enumerate(df["Date"]):
                dt = parse_trade_date(d_val)
                if dt:
                    d_iso = dt.strftime("%Y-%m-%d")
                    if date_from and str(date_from)[:10] > d_iso:
                        continue
                    if date_to and str(date_to)[:10] < d_iso:
                        continue
                filtered_indices.append(idx)
            df = df.iloc[filtered_indices].reset_index(drop=True)

        cols = ["Date", "Day", "Nifty_Expiry", "rows_captured", "start_time", "end_time"]
        return df[cols]
    except Exception:
        return pd.DataFrame(columns=["Date", "Day", "Nifty_Expiry", "rows_captured", "start_time", "end_time"])


def get_studio_connection_timeline(
    strategy_name: Optional[str] = None,
    date_from: Optional[str] = None,
    date_to: Optional[str] = None,
    studio_type: str = "All",
) -> pd.DataFrame:
    """
    Constructs a tabular report from when to when whether the Live / Paper studio
    is Standby, Connected, or Disconnected as per strategy and date selection.
    """
    events: List[Dict[str, Any]] = []

    # 1. Live Studio historical trade sessions
    if studio_type in ("Live Studio", "All"):
        try:
            live_db_path = PROJECT_ROOT / "data" / "live_trading.db"
            if live_db_path.exists():
                conn = sqlite3.connect(str(live_db_path))
                q = "SELECT gateway, strategy_name, session_date, entry_time, exit_time, status, exit_reason FROM live_trades"
                p: List[Any] = []
                if strategy_name and strategy_name != "All":
                    q += " WHERE strategy_name = ?"
                    p.append(strategy_name)
                df_lt = pd.read_sql(q, conn, params=p)
                conn.close()

                if not df_lt.empty:
                    for (strat, s_date), grp in df_lt.groupby(["strategy_name", "session_date"]):
                        if date_from and str(s_date) < str(date_from)[:10]:
                            continue
                        if date_to and str(s_date) > str(date_to)[:10]:
                            continue
                        gw = grp["gateway"].iloc[0] if "gateway" in grp.columns and pd.notna(grp["gateway"].iloc[0]) else "Broker API"
                        t_min = grp["entry_time"].min()
                        t_max = grp["exit_time"].max()
                        day_open = f"{s_date} 09:15:00"
                        day_close = f"{s_date} 15:30:00"

                        # Morning Standby
                        if str(t_min) > day_open:
                            dur_sb = round((pd.to_datetime(t_min) - pd.to_datetime(day_open)).total_seconds() / 60, 1)
                            events.append({
                                "Date": s_date,
                                "Studio": "Live Studio",
                                "Strategy": strat,
                                "From": "09:15:00",
                                "To": str(t_min)[11:19] if len(str(t_min)) >= 19 else str(t_min),
                                "Status": "⚪ STANDBY (Scanning & Waiting for Signal)",
                                "Duration": f"{dur_sb}m",
                                "Details": f"Broker: {gw} | Standby waiting for OI Momentum (>+20% CE / <-20% PE)",
                            })

                        # Active Connected execution
                        dur_conn = round((pd.to_datetime(t_max) - pd.to_datetime(t_min)).total_seconds() / 60, 1)
                        events.append({
                            "Date": s_date,
                            "Studio": "Live Studio",
                            "Strategy": strat,
                            "From": str(t_min)[11:19] if len(str(t_min)) >= 19 else str(t_min),
                            "To": str(t_max)[11:19] if len(str(t_max)) >= 19 else str(t_max),
                            "Status": "🟢 CONNECTED (Live Order Routing Active)",
                            "Duration": f"{dur_conn}m",
                            "Details": f"Broker: {gw} | Executed {len(grp)} live order(s) via broker gateway",
                        })

                        # Post-trade Cooldown / Disconnected
                        if str(t_max) < day_close:
                            dur_post = round((pd.to_datetime(day_close) - pd.to_datetime(t_max)).total_seconds() / 60, 1)
                            events.append({
                                "Date": s_date,
                                "Studio": "Live Studio",
                                "Strategy": strat,
                                "From": str(t_max)[11:19] if len(str(t_max)) >= 19 else str(t_max),
                                "To": "15:30:00",
                                "Status": "🔴 DISCONNECTED / STANDBY",
                                "Duration": f"{dur_post}m",
                                "Details": "Post-Trade Cooldown / Market Close Square-Off",
                            })
        except Exception:
            pass

    # 2. Paper Studio historical trade sessions
    if studio_type in ("Paper Studio", "All"):
        try:
            paper_db_path = PROJECT_ROOT / "data" / "paper_trading.db"
            if paper_db_path.exists():
                conn_p = sqlite3.connect(str(paper_db_path))
                q_p = "SELECT strategy_name, session_date, entry_time, exit_time, status, exit_reason FROM paper_trades"
                p_p: List[Any] = []
                if strategy_name and strategy_name != "All":
                    q_p += " WHERE strategy_name = ?"
                    p_p.append(strategy_name)
                df_pt = pd.read_sql(q_p, conn_p, params=p_p)
                conn_p.close()

                if not df_pt.empty:
                    for (strat, s_date), grp in df_pt.groupby(["strategy_name", "session_date"]):
                        if date_from and str(s_date) < str(date_from)[:10]:
                            continue
                        if date_to and str(s_date) > str(date_to)[:10]:
                            continue
                        t_min = grp["entry_time"].min()
                        t_max = grp["exit_time"].max()
                        day_open = f"{s_date} 09:15:00"
                        day_close = f"{s_date} 15:30:00"

                        # Morning Standby
                        if str(t_min) > day_open:
                            dur_sb = round((pd.to_datetime(t_min) - pd.to_datetime(day_open)).total_seconds() / 60, 1)
                            events.append({
                                "Date": s_date,
                                "Studio": "Paper Studio",
                                "Strategy": strat,
                                "From": "09:15:00",
                                "To": str(t_min)[11:19] if len(str(t_min)) >= 19 else str(t_min),
                                "Status": "⚪ STANDBY (Scanning & Waiting for Signal)",
                                "Duration": f"{dur_sb}m",
                                "Details": "Paper scheduler on standby waiting for consensus momentum trigger",
                            })

                        # Connected Paper Execution
                        dur_conn = round((pd.to_datetime(t_max) - pd.to_datetime(t_min)).total_seconds() / 60, 1)
                        events.append({
                            "Date": s_date,
                            "Studio": "Paper Studio",
                            "Strategy": strat,
                            "From": str(t_min)[11:19] if len(str(t_min)) >= 19 else str(t_min),
                            "To": str(t_max)[11:19] if len(str(t_max)) >= 19 else str(t_max),
                            "Status": "🟢 CONNECTED (Paper Trade Execution Active)",
                            "Duration": f"{dur_conn}m",
                            "Details": f"Executed {len(grp)} simulated paper trade(s)",
                        })

                        # Post-trade Disconnected
                        if str(t_max) < day_close:
                            dur_post = round((pd.to_datetime(day_close) - pd.to_datetime(t_max)).total_seconds() / 60, 1)
                            events.append({
                                "Date": s_date,
                                "Studio": "Paper Studio",
                                "Strategy": strat,
                                "From": str(t_max)[11:19] if len(str(t_max)) >= 19 else str(t_max),
                                "To": "15:30:00",
                                "Status": "🔴 DISCONNECTED / STANDBY",
                                "Duration": f"{dur_post}m",
                                "Details": "Session Closed / End of Day Evaluation",
                            })
        except Exception:
            pass

    # 3. Live Terminal Real-time State
    try:
        term_file = PROJECT_ROOT / "data" / "live_terminal_state.json"
        if term_file.exists():
            with open(term_file, "r", encoding="utf-8") as f:
                ts_data = json.load(f)
            c_state = ts_data.get("connection_state", "STANDBY")
            sb_start = ts_data.get("standby_start_time")
            conn_start = ts_data.get("connected_start_time")
            last_strat = ts_data.get("last_strategy", strategy_name or "Rolling+50")
            last_gw = ts_data.get("last_gateway", "Broker Gateway")

            if not strategy_name or strategy_name == "All" or strategy_name == last_strat:
                now = datetime.now()
                today_str = now.strftime("%Y-%m-%d")
                if not date_to or str(date_to)[:10] >= today_str:
                    if c_state == "CONNECTED" and conn_start:
                        c_dt = pd.to_datetime(conn_start)
                        events.append({
                            "Date": today_str,
                            "Studio": "Live Studio (Current)",
                            "Strategy": last_strat,
                            "From": c_dt.strftime("%H:%M:%S"),
                            "To": now.strftime("%H:%M:%S"),
                            "Status": "🟢 CONNECTED (Live Order Routing Active)",
                            "Duration": f"{round((now - c_dt).total_seconds() / 60, 1)}m",
                            "Details": f"Current live session active with {last_gw}",
                        })
                    elif sb_start:
                        s_dt = pd.to_datetime(sb_start)
                        events.append({
                            "Date": today_str,
                            "Studio": "Live Studio (Current)",
                            "Strategy": last_strat,
                            "From": s_dt.strftime("%H:%M:%S"),
                            "To": now.strftime("%H:%M:%S"),
                            "Status": "⚪ STANDBY (Market Watching)",
                            "Duration": f"{round((now - s_dt).total_seconds() / 60, 1)}m",
                            "Details": f"Terminal currently on standby awaiting trigger ({last_gw})",
                        })
    except Exception:
        pass

    cols = ["Date", "Studio", "Strategy", "From", "To", "Status", "Duration", "Details"]
    if not events:
        return pd.DataFrame(columns=cols)

    df_res = pd.DataFrame(events)
    df_res = df_res.sort_values(["Date", "From"], ascending=[False, True]).reset_index(drop=True)
    return df_res[cols]

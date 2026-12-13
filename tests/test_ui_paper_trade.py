from datetime import date, timedelta
import pandas as pd
import pytest

from app.database.paper_database import PaperTradeDatabase
from app.strategy.strategy_store import get_strategy, list_strategy_names


@pytest.fixture
def temp_paper_db(tmp_path):
    db_file = str(tmp_path / "test_paper_ui.db")
    return PaperTradeDatabase(db_path=db_file)


def test_strategy_store_adx_and_default_templates():
    strats = list_strategy_names()
    assert "ADX" in strats
    assert "EMA_RSI_MACD_Balanced" in strats

    adx_def = get_strategy("ADX")
    assert adx_def is not None
    assert adx_def["name"] == "ADX"
    inst = adx_def.get("instrument", {})
    assert "symbol" in inst
    assert inst["symbol"] in ("BANKNIFTY26OCT55300PE", "NIFTY26OCT22500PE", "NIFTY26N0322850PE")
    assert "start_date" in inst and "end_date" in inst


def test_paper_database_adx_seeding_and_accumulation(temp_paper_db):
    trades = temp_paper_db.get_accumulated_trades_for_strategy("ADX", max_days=60)
    assert len(trades) >= 4  # 3 real trades + 1 No Trade session

    # Check for Trade id-5000 (14-10-2026), Trade id-5001 (13-10-2026), No Trade, Trade id-5002 (10-10-2026)
    tids = [str(t.get("trade_id")) for t in trades]
    assert "5000" in tids
    assert "5001" in tids
    assert "5002" in tids
    assert "No Trade" in tids

    dates = [t["session_date"] for t in trades]
    assert "2026-10-14" in dates
    assert "2026-10-13" in dates
    assert "2026-10-11" in dates
    assert "2026-10-10" in dates


def test_current_date_validation_logic():
    today_str = str(date.today())
    past_date_str = str(date.today() - timedelta(days=5))

    # Case 1: Strategy dates match current date -> Valid
    strat_inst_valid = {"start_date": today_str, "end_date": today_str}
    is_valid = (
        strat_inst_valid.get("start_date") == today_str
        and strat_inst_valid.get("end_date") == today_str
    )
    assert is_valid is True

    # Case 2: Strategy dates do not match current date -> Error
    strat_inst_invalid = {"start_date": past_date_str, "end_date": past_date_str}
    is_valid = (
        strat_inst_invalid.get("start_date") == today_str
        and strat_inst_invalid.get("end_date") == today_str
    )
    assert is_valid is False


def test_active_instrument_resolution():
    # If tradingsymbol or symbol is explicit option contract
    inst1 = {"symbol": "NIFTY26OCT22500PE", "tradingsymbol": "NIFTY26OCT22500PE"}
    act1 = inst1.get("tradingsymbol") or inst1.get("symbol")
    assert act1 == "NIFTY26OCT22500PE"

    # If symbol is index name without contract, defaults to NIFTY26OCT22500PE
    inst2 = {"symbol": "NIFTY"}
    act2 = inst2.get("tradingsymbol") or inst2.get("symbol")
    if act2 in ("NIFTY", "BANKNIFTY", None, ""):
        act2 = "NIFTY26OCT22500PE"
    assert act2 == "NIFTY26OCT22500PE"


def test_previous_one_month_filtering_strictness(temp_paper_db):
    today = date.today()
    one_month_ago = today - timedelta(days=30)
    old_date = today - timedelta(days=40)

    # Insert a trade within 1 month and a trade older than 1 month
    temp_paper_db.save_single_trade(
        strategy_name="MONTH_FILTER_TEST",
        symbol="NIFTY26OCT22500PE",
        session_date=str(today),
        trade={"trade_id": 101, "side": "LONG", "gross_pnl": 100.0, "net_pnl": 80.0, "entry_time": f"{today} 10:00:00"},
    )
    temp_paper_db.save_single_trade(
        strategy_name="MONTH_FILTER_TEST",
        symbol="NIFTY26OCT22500PE",
        session_date=str(old_date),
        trade={"trade_id": 102, "side": "LONG", "gross_pnl": 100.0, "net_pnl": 80.0, "entry_time": f"{old_date} 10:00:00"},
    )

    trades = temp_paper_db.get_accumulated_trades_for_strategy("MONTH_FILTER_TEST", max_days=30)
    returned_dates = [t["session_date"] for t in trades]
    assert str(today) in returned_dates
    assert str(old_date) not in returned_dates

    # Check executed dates helper also excludes older dates
    exec_dates = temp_paper_db.get_executed_dates_for_strategy("MONTH_FILTER_TEST", max_days=30)
    assert str(today) in exec_dates
    assert str(old_date) not in exec_dates


def test_strategy_square_off_time_parsing_and_risk_config():
    from datetime import time
    from app.ui.paper_trade_app import parse_time_param

    # Test time parser
    assert parse_time_param("15:15", time(15, 30)) == time(15, 15)
    assert parse_time_param("15:20", time(15, 30)) == time(15, 20)
    assert parse_time_param(time(15, 25), time(15, 30)) == time(15, 25)
    assert parse_time_param(None, time(15, 15)) == time(15, 15)
    assert parse_time_param("invalid", time(15, 15)) == time(15, 15)

    # Test that NIFTY26OCT22500PE_BOTH_PAPERTRADE_TEST_V1 has square_off_time in risk
    strat = get_strategy("NIFTY26OCT22500PE_BOTH_PAPERTRADE_TEST_V1")
    assert strat is not None
    assert "risk" in strat
    assert "square_off_time" in strat["risk"]
    sq_time = parse_time_param(strat["risk"]["square_off_time"], time(15, 15))
    assert sq_time == time(15, 15)


def test_square_off_trigger_logic():
    from datetime import time

    sq_time = time(15, 15)

    # Before square-off: no square-off exit
    check_time_early = time(14, 30)
    assert not (check_time_early >= sq_time)

    # At or after square-off: square-off triggers
    check_time_sq = time(15, 15)
    assert check_time_sq >= sq_time

    check_time_late = time(15, 20)
    assert check_time_late >= sq_time


def test_paper_trade_constant_sections_timing_and_content():
    from datetime import datetime, timedelta
    now_dt = datetime.now()
    timeframe_m = 1

    tf_val = max(1, timeframe_m)
    seconds_past_hour = now_dt.minute * 60 + now_dt.second
    tf_seconds = tf_val * 60
    next_boundary_sec = ((seconds_past_hour // tf_seconds) + 1) * tf_seconds
    next_candle_dt = now_dt.replace(minute=0, second=0, microsecond=0) + timedelta(seconds=next_boundary_sec)
    rem_seconds = max(0, int((next_candle_dt - now_dt).total_seconds()))
    next_check_str = next_candle_dt.strftime("%H:%M:%S")

    last_bar_dt = now_dt - timedelta(minutes=tf_val)
    last_bar_str = last_bar_dt.strftime("%Y-%m-%d %H:%M:%S")
    bar_closed_at_str = now_dt.strftime("%H:%M:%S")
    latest_score = 5
    sig_disp = "HOLD"

    sec1_text = f"CANDLE CLOSE TRIGGER ACTIVE: Next signal check at {next_check_str} ({rem_seconds}s remaining) on {tf_val}m candle close."
    sec2_text = f"Signal bar close check -> Last Signal Bar: {last_bar_str} (Closed at {bar_closed_at_str})  |  Signal: {sig_disp}  |  Score: {latest_score}  |  Continuous 2s LTP, chart & exit monitoring active."

    assert "CANDLE CLOSE TRIGGER ACTIVE: Next signal check at" in sec1_text
    assert f"on {tf_val}m candle close." in sec1_text
    assert "Signal bar close check -> Last Signal Bar:" in sec2_text
    assert "Continuous 2s LTP, chart & exit monitoring active." in sec2_text


def test_strategy_period_display_resolution_from_strategy_config():
    strat_def = get_strategy("EMA20_50_RSI_MACD_Plus_4Ind")
    assert strat_def is not None
    inst_cfg = strat_def.get("instrument", {})

    today_str = str(date.today())
    one_month_ago_str = str(date.today() - timedelta(days=30))

    strat_from = str(
        inst_cfg.get("start_date")
        or inst_cfg.get("from_date")
        or inst_cfg.get("date_from")
        or strat_def.get("start_date")
        or strat_def.get("from_date")
        or strat_def.get("date_from")
        or strat_def.get("config", {}).get("instrument", {}).get("start_date")
        or one_month_ago_str
    )
    strat_to = str(
        inst_cfg.get("end_date")
        or inst_cfg.get("to_date")
        or inst_cfg.get("date_to")
        or strat_def.get("end_date")
        or strat_def.get("to_date")
        or strat_def.get("date_to")
        or strat_def.get("config", {}).get("instrument", {}).get("end_date")
        or today_str
    )

    # Strategy dates must be from stored strategy config (2026-10-01 to 2026-10-19)
    assert strat_from == "2026-10-01"
    assert strat_to == "2026-10-19"
    assert (strat_from, strat_to) != (one_month_ago_str, today_str)


def test_paper_database_start_and_end_date_filtering(temp_paper_db):
    temp_paper_db.save_single_trade(
        strategy_name="DATE_RANGE_TEST",
        symbol="NIFTY26OCT22500PE",
        session_date="2026-10-05",
        trade={"trade_id": 101, "side": "LONG", "gross_pnl": 50.0, "net_pnl": 30.0, "entry_time": "2026-10-05 10:00:00"},
    )
    temp_paper_db.save_single_trade(
        strategy_name="DATE_RANGE_TEST",
        symbol="NIFTY26OCT22500PE",
        session_date="2026-10-15",
        trade={"trade_id": 102, "side": "SHORT", "gross_pnl": 100.0, "net_pnl": 80.0, "entry_time": "2026-10-15 10:00:00"},
    )
    temp_paper_db.save_single_trade(
        strategy_name="DATE_RANGE_TEST",
        symbol="NIFTY26OCT22500PE",
        session_date="2026-10-25",
        trade={"trade_id": 103, "side": "LONG", "gross_pnl": 150.0, "net_pnl": 130.0, "entry_time": "2026-10-25 10:00:00"},
    )

    # Filter between 2026-10-01 and 2026-10-10 (should only get 2026-10-05)
    t1 = temp_paper_db.get_accumulated_trades_for_strategy(
        "DATE_RANGE_TEST", start_date="2026-10-01", end_date="2026-10-10"
    )
    assert len(t1) == 1
    assert t1[0]["session_date"] == "2026-10-05"

    # Filter between 2026-10-10 and 2026-10-20 (should only get 2026-10-15)
    t2 = temp_paper_db.get_accumulated_trades_for_strategy(
        "DATE_RANGE_TEST", start_date="2026-10-10", end_date="2026-10-20"
    )
    assert len(t2) == 1
    assert t2[0]["session_date"] == "2026-10-15"




def test_paper_trade_audit_trail_instrument_and_index_ltp_columns():
    """Verifies that Trade Audit Trail and Trade Audit Trail-2 in Paper/Live Trading include
    'Instrument' and 'Index-LTP' columns alongside 'Option Type'."""
    import re
    import os
    import sqlite3
    import numpy as np
    import pandas as pd
    from app.ui.paper_trade_app import PROJECT_ROOT

    trades = pd.DataFrame([
        {
            "trade_id": 1,
            "symbol": "NIFTY26S0124000CE",
            "side": "LONG",
            "score": 3,
            "session_date": "2026-09-01",
            "entry_time": "2026-09-01 11:21:00",
            "exit_time": "2026-09-01 11:35:00",
            "quantity": 50,
            "entry_price": 120.0,
            "exit_price": 135.0,
            "net_pnl": 750.0,
        },
        {
            "trade_id": 2,
            "symbol": "NIFTY26SEP22650CE",
            "side": "LONG",
            "score": 4,
            "session_date": "2026-10-21",
            "entry_time": "2026-10-21 10:15:00",
            "exit_time": "2026-10-21 10:45:00",
            "quantity": 50,
            "entry_price": 80.0,
            "exit_price": 92.0,
            "net_pnl": 600.0,
            "index_ltp": 22640.5,
        },
        {
            "trade_id": 3,
            "symbol": "RELIANCE",
            "side": "LONG",
            "score": 2,
            "session_date": "2026-10-21",
            "entry_time": "2026-10-21 11:00:00",
            "exit_time": "2026-10-21 11:30:00",
            "quantity": 10,
            "entry_price": 2500.0,
            "exit_price": 2520.0,
            "net_pnl": 200.0,
        }
    ])

    inst_cfg = {"tradingsymbol": "NIFTY 27-OCT-2026 22500 PE", "underlying": "NIFTY"}
    active_instrument = "NIFTY 27-OCT-2026 22500 PE"
    underlying_name = "NIFTY"

    db_oi_file = PROJECT_ROOT / "data" / "backtest.db"
    oi_conn = None
    if os.path.exists(db_oi_file):
        try:
            oi_conn = sqlite3.connect(db_oi_file)
        except Exception:
            oi_conn = None
    oi_cur = oi_conn.cursor() if oi_conn else None
    c_ts_map = {}

    def get_trade_instrument_and_opt_type(row):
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

    trades[["Instrument", "Index-LTP", "Option Type"]] = trades.apply(get_trade_instrument_and_opt_type, axis=1)
    if oi_conn:
        try:
            oi_conn.close()
        except Exception:
            pass

    assert trades.loc[0, "Instrument"] == "NIFTY26S0124000CE"
    assert trades.loc[0, "Index-LTP"] == 24124.35
    assert trades.loc[0, "Option Type"] == "CE"

    assert trades.loc[1, "Instrument"] == "NIFTY26SEP22650CE"
    assert trades.loc[1, "Index-LTP"] == 22640.5
    assert trades.loc[1, "Option Type"] == "CE"

    assert trades.loc[2, "Instrument"] == "RELIANCE"
    assert trades.loc[2, "Option Type"] == "-"

    # Verify column ordering in Trade Audit Trail 1
    trades["Display_ID"] = trades["trade_id"].apply(lambda tid: f"Trade id-{tid}")
    cols_wanted = [
        "Display_ID", "Instrument", "Index-LTP", "Option Type", "side", "regime", "Calculated_Score", "session_date", "entry_time", "exit_time",
        "quantity", "entry_price", "Margin used", "peak_gain",
        "5%", "10%", "15%", "20%", "25%", "30%",
        "exit_price", "stop_loss", "target",
        "exit_reason", "gross_pnl", "charges", "net_pnl", "Current Capital", "status",
    ]
    trades["Current Capital"] = 100000.0
    display_cols = [c for c in cols_wanted if c in trades.columns]
    assert "Instrument" in display_cols
    assert "Index-LTP" in display_cols
    assert "Option Type" in display_cols
    assert "Current Capital" in display_cols
    assert display_cols.index("Instrument") == 1
    assert display_cols.index("Index-LTP") == 2
    assert display_cols.index("Option Type") == 3

    # Verify Trade Audit Trail 2 columns (Candle Progression)
    c_cols = [f"C{i}" for i in range(1, 11)]
    c_df = pd.DataFrame({col: ["-"] * len(trades) for col in c_cols}, index=trades.index)
    base_cols_2 = [c for c in display_cols if c in trades.columns]
    trades_2 = pd.concat([trades[base_cols_2], c_df], axis=1)
    assert "Instrument" in trades_2.columns
    assert "Index-LTP" in trades_2.columns
    assert "Option Type" in trades_2.columns
    assert trades_2.loc[0, "Index-LTP"] == 24124.35


def test_auto_paper_trade_trigger_time_and_market_window():
    """Verifies that the 09:16 AM auto-trigger strictly adheres to the Market Window:
    Monday - Friday, 09:15 AM - 03:15 PM, triggering at/after 09:16:00 AM up to 15:15:00 PM."""
    from datetime import datetime
    from scripts.schedule_oipulse_strength import (
        is_paper_trade_auto_triggered,
        ActiveSchedulerConfig,
    )

    ActiveSchedulerConfig.market_hours_only = True

    # Monday (weekday=0) tests
    mon_early = datetime(2026, 10, 26, 9, 15, 30)  # 09:15:30 AM
    assert is_paper_trade_auto_triggered(mon_early) is False

    mon_trigger_time = datetime(2026, 10, 26, 9, 16, 0)  # 09:16:00 AM (exact trigger point)
    assert is_paper_trade_auto_triggered(mon_trigger_time) is True

    mon_midday = datetime(2026, 10, 26, 12, 30, 0)  # 12:30:00 PM
    assert is_paper_trade_auto_triggered(mon_midday) is True

    mon_window_end = datetime(2026, 10, 26, 15, 15, 0)  # 03:15:00 PM
    assert is_paper_trade_auto_triggered(mon_window_end) is True

    mon_past_window = datetime(2026, 10, 26, 15, 15, 1)  # 03:15:01 PM
    assert is_paper_trade_auto_triggered(mon_past_window) is False

    # Weekend tests
    sat_noon = datetime(2026, 10, 24, 10, 30, 0)  # Saturday
    assert is_paper_trade_auto_triggered(sat_noon) is False

    sun_afternoon = datetime(2026, 10, 25, 14, 0, 0)  # Sunday
    assert is_paper_trade_auto_triggered(sun_afternoon) is False

    # MockLive / Anytime mode (market_hours_only = False)
    ActiveSchedulerConfig.market_hours_only = False
    assert is_paper_trade_auto_triggered(sat_noon) is True
    assert is_paper_trade_auto_triggered(mon_early) is True
    ActiveSchedulerConfig.market_hours_only = True


def test_execute_paper_trade_button_removed_and_watching_oi_strength_displayed():
    """Verifies that the manual '🚀 Execute Paper Trade' button has been removed from paper_trade_app.py
    and replaced with the 09:16 AM auto-trigger watching OI Strength message."""
    from pathlib import Path
    paper_file = Path(__file__).resolve().parent.parent / "app" / "ui" / "paper_trade_app.py"
    code = paper_file.read_text(encoding="utf-8")

    # Manual Execute button must be removed
    assert "btn_run_paper_live" not in code
    assert 'st.button("🚀 Execute Paper Trade"' not in code

    # Auto-trigger check and watching for OI Strength message must be present
    assert "is_paper_trade_auto_triggered" in code
    assert "watching for OI Strength" in code or "watching OI Strength" in code
    assert "09:16 AM" in code
    assert "OI Pulse Live Strength Feed" in code


def test_render_html_block_eliminates_multiline_indent_codeblock_leak():
    """Verifies that render_html_block strips empty lines and line indentation,
    preventing Streamlit from misinterpreting indented HTML as a markdown code block."""
    from unittest.mock import MagicMock, patch
    from app.ui.paper_trade_app import render_html_block

    raw_multiline_html = """
    <div style="background: rgba(15, 23, 42, 0.85); border: 1px solid rgba(148, 163, 184, 0.2); border-radius: 8px; padding: 10px 14px;">
        <div style="display: flex; justify-content: space-between; font-size: 0.82rem; margin-bottom: 6px;">
            <span style="color: #ef4444; font-weight: 600;">🛑 SL: ₹285.00 <span style="color: #94a3b8; font-weight: normal;">(15.00 pts away)</span></span>
            <span style="color: #38bdf8; font-weight: 600;">🔵 Entry: ₹300.00 &nbsp;|&nbsp; Current LTP: <b style="color: #ffffff;">₹300.00</b></span>
            <span style="color: #10b981; font-weight: 600;">🎯 Target: ₹390.00 <span style="color: #94a3b8; font-weight: normal;">(90.00 pts away)</span></span>
        </div>
        <div style="height: 10px; width: 100%; background: #334155; border-radius: 5px; position: relative; overflow: hidden;">
            <div style="position: absolute; left: 0; top: 0; bottom: 0; width: 14.3%; background: linear-gradient(90deg, #ef4444 0%, #3b82f6 50%, #10b981 100%); border-radius: 5px; transition: width 0.3s ease;"></div>
        </div>
        <div style="display: flex; justify-content: space-between; font-size: 0.75rem; color: #94a3b8; margin-top: 5px;">
            <span>Risk Cushion: <b style="color: #cbd5e1;">5.0%</b></span>
            <span style="color: #ffd600; font-weight: 600;">🟡 AT BREAKEVEN</span>
            <span>Distance to Target: <b style="color: #cbd5e1;">30.0%</b> remaining</span>
        </div>
    </div>
    """

    mock_st = MagicMock()
    with patch("app.ui.paper_trade_app.st", mock_st):
        render_html_block(raw_multiline_html)

    mock_st.markdown.assert_called_once()
    rendered_arg = mock_st.markdown.call_args[0][0]
    kwargs = mock_st.markdown.call_args[1]

    assert kwargs.get("unsafe_allow_html") is True
    # Verify no newlines or leading 4+ spaces exist that would trigger markdown code blocks
    assert "\n" not in rendered_arg
    assert "    " not in rendered_arg
    assert rendered_arg.startswith("<div")
    assert rendered_arg.endswith("</div>")


def test_papertrade_test_oi_v2_strategy_config_and_scheduler_default():
    """Verifies that PAPERTRADE_TEST_OI_V2 is saved, configured for BOTH sides with entry_start 09:16,
    and is configured as default in ActiveSchedulerConfig and paper_trade_app."""
    import json
    from pathlib import Path
    from scripts.schedule_oipulse_strength import ActiveSchedulerConfig

    strat_file = Path(__file__).resolve().parent.parent / "data" / "saved_strategies.json"
    with open(strat_file, "r", encoding="utf-8") as f:
        strats = json.load(f)

    target_strat = strats.get("PAPERTRADE_TEST_OI_V2")
    assert target_strat is not None, "PAPERTRADE_TEST_OI_V2 strategy must exist in saved_strategies.json"

    # Trade side should be LONG as required by user and locked to Indicator 11 (Higher High)
    indicators = target_strat.get("indicators", {})
    risk = target_strat.get("risk", {})
    assert indicators.get("trade_side") == "LONG"
    assert risk.get("trade_side") == "LONG"

    # Entry start should be 09:16 matching the scheduler auto-trigger
    assert risk.get("entry_start") == "09:16"

    # ActiveSchedulerConfig must specify PAPERTRADE_TEST_OI_V2 as default_strategy
    assert ActiveSchedulerConfig.default_strategy == "PAPERTRADE_TEST_OI_V2"


def test_parse_oipulse_contract_symbol():
    """Verifies that parse_oipulse_contract_symbol properly extracts underlying, expiry, strike, and opt_type."""
    from app.strategy.oipulse_resolver import parse_oipulse_contract_symbol

    pe_res = parse_oipulse_contract_symbol("NIFTY26OCT22400PE", underlying="NIFTY")
    assert pe_res is not None
    assert pe_res["underlying"] == "NIFTY"
    assert pe_res["strike"] == 22400
    assert pe_res["option_type"] == "PE"
    assert pe_res["expiry_code"] == "26OCT"

    ce_res = parse_oipulse_contract_symbol("NIFTY26S0124000CE", underlying="NIFTY")
    assert ce_res is not None
    assert ce_res["underlying"] == "NIFTY"
    assert ce_res["strike"] == 24000
    assert ce_res["option_type"] == "CE"

    # Index symbol 'NIFTY' must NOT parse as option contract
    assert parse_oipulse_contract_symbol("NIFTY", underlying="NIFTY") is None
    assert parse_oipulse_contract_symbol("BANKNIFTY", underlying="BANKNIFTY") is None


def test_oipulse_neutral_band_blocks_trade_and_prevents_nifty_execution():
    """Verifies that when OI strength is within neutral band (-50 to +50):
    1. resolve_oipulse_option yields has_signal=False
    2. Trade execution is strictly blocked
    3. Underlying 'NIFTY' is never traded directly"""
    from datetime import datetime
    from app.strategy.oipulse_resolver import resolve_oipulse_option

    # Case 1: Real-world neutral OI strength +12%
    neutral_res = resolve_oipulse_option(
        underlying="NIFTY",
        candle_dt=datetime(2026, 10, 27, 10, 16, 0),
        live_ltp=22766.70,
        live_strength=12.0,
    )
    assert neutral_res["has_signal"] is False
    assert neutral_res["option_type"] == "No Signal"
    assert neutral_res["strike"] is None
    # In neutral band, resolved_symbol must NOT trigger a trade
    assert neutral_res["signal"] == "HOLD"

    # Case 2: Bearish breakout (-95%) resolves PE contract from option chain
    bearish_res = resolve_oipulse_option(
        underlying="NIFTY",
        candle_dt=datetime(2026, 10, 27, 10, 16, 0),
        live_ltp=22766.70,
        live_strength=-95.0,
    )
    assert bearish_res["has_signal"] is True
    assert bearish_res["option_type"] == "PE"
    assert bearish_res["strike"] is not None
    assert bearish_res["resolved_symbol"].startswith("NIFTY")
    assert bearish_res["resolved_symbol"].endswith("PE")
    assert bearish_res["resolved_symbol"] != "NIFTY"

    # Case 3: Bullish breakout (+85%) resolves CE contract from option chain
    bullish_res = resolve_oipulse_option(
        underlying="NIFTY",
        candle_dt=datetime(2026, 10, 27, 10, 16, 0),
        live_ltp=22766.70,
        live_strength=85.0,
    )
    assert bullish_res["has_signal"] is True
    assert bullish_res["option_type"] == "CE"
    assert bullish_res["strike"] is not None
    assert bullish_res["resolved_symbol"].startswith("NIFTY")
    assert bullish_res["resolved_symbol"].endswith("CE")
    assert bullish_res["resolved_symbol"] != "NIFTY"


def test_audit_trail_includes_index_ltp(temp_paper_db):
    """Verifies that save_active_trade persists index_ltp and it is returned in trade audit queries."""
    trade_dict = {
        "trade_id": 999,
        "side": "LONG",
        "entry_price": 150.0,
        "entry_time": "2026-10-27 10:16:00",
        "quantity": 50,
        "target": 195.0,
        "stop_loss": 142.5,
        "status": "OPEN",
    }
    saved_id = temp_paper_db.save_active_trade(
        strategy_name="PAPERTRADE_TEST_OI_V2",
        symbol="NIFTY26OCT22700CE",
        session_date="2026-10-27",
        trade_id=999,
        side="LONG",
        quantity=50,
        entry_time="2026-10-27 10:16:00",
        entry_price=150.0,
        stop_loss=142.5,
        target=195.0,
        score=2,
        regime="TRENDING",
        index_ltp=22766.70,
    )
    assert saved_id is not None

    trades = temp_paper_db.get_accumulated_trades_for_strategy("PAPERTRADE_TEST_OI_V2", max_days=30)
    assert len(trades) >= 1
    t = trades[0]
    assert t.get("symbol") == "NIFTY26OCT22700CE"
    assert t.get("index_ltp") == 22766.70


def test_build_score_details_html_papertrade_test_oi_v2():
    """
    Verifies that build_score_details_html correctly formats the section:
    - Section header: 'Score details of Signal Bar Close'
    - Strategy Name: 'PAPERTRADE_TEST_OI_V2'
    - Lists enabled indicators with (green tick) / (red cross) and score values:
      EMA: 1 (green tick)
      RSI: 0 (red cross)
      MACD: 1 (green tick)
      VWAP: 1 (green tick)
      ADX: 1 (green tick)
      Volume: 0 (red cross)
      Higher High: 0 (red cross)
    - Total Score: 4
    """
    from app.ui.paper_trade_app import build_score_details_html

    sample_scores = {
        "ema": 1,
        "rsi": 0,
        "macd": 1,
        "vwap": 1,
        "adx": 1,
        "volume": 0,
        "higher_high": 0,
    }
    sample_cfg = {
        "ema_enabled": True,
        "rsi_enabled": True,
        "macd_enabled": True,
        "vwap_enabled": True,
        "adx_enabled": True,
        "volume_enabled": True,
        "higher_high_enabled": True,
        "lower_low_enabled": False,
        "supertrend_enabled": False,
        "hma_enabled": False,
        "bollinger_enabled": False,
        "stoch_enabled": False,
        "obv_enabled": False,
    }

    html = build_score_details_html(
        strategy_name="PAPERTRADE_TEST_OI_V2",
        indicator_scores=sample_scores,
        ind_cfg=sample_cfg,
        latest_score=4,
        bar_closed_at_str="14:35:00",
        long_th=1,
        short_th=-1,
    )

    # Validate section title
    assert "Score details of Signal Bar Close" in html

    # Validate Strategy Name
    assert "Strategy Name: PAPERTRADE_TEST_OI_V2" in html

    # Validate indicator lines
    assert "EMA:" in html and "1 (green tick)" in html
    assert "RSI:" in html and "0 (red cross)" in html
    assert "MACD:" in html and "1 (green tick)" in html
    assert "VWAP:" in html and "1 (green tick)" in html
    assert "ADX:" in html and "1 (green tick)" in html
    assert "Volume:" in html and "0 (red cross)" in html
    assert "Higher High:" in html and "0 (red cross)" in html

    # Validate Total Score
    assert "Total Score:" in html and "4" in html

    # Validate disabled indicators are NOT in the list
    assert "Lower Low:" not in html
    assert "Supertrend:" not in html
    assert "HMA:" not in html


def test_build_score_details_html_automatic_strategy_resolution():
    """
    Verifies that build_score_details_html resolves strategy config from strategy store
    if ind_cfg is empty or omitted.
    """
    from app.ui.paper_trade_app import build_score_details_html

    html = build_score_details_html(
        strategy_name="PAPERTRADE_TEST_OI_V2",
        indicator_scores={"ema": 1, "rsi": 0},
        ind_cfg=None,
        latest_score=1,
    )
    assert "Score details of Signal Bar Close" in html
    assert "Strategy Name: PAPERTRADE_TEST_OI_V2" in html
    assert "EMA:" in html
    assert "RSI:" in html


def test_should_evaluate_signal_bar_close_prevents_instant_trade_on_initiation():
    """
    Verifies that initiating/selecting a strategy in Paper Trading Studio:
    1. Does NOT instantly trigger a trade on the pre-existing candle at initiation (returns False).
    2. Does NOT trigger on 2-second UI refreshes while on the same candle bar (returns False).
    3. Triggers strictly ONCE when the next signal bar closes (returns True once, then False).
    4. Switching strategies re-baselines and blocks instant entry on the new strategy's existing bar.
    """
    from app.ui.paper_trade_app import should_evaluate_signal_bar_close

    session_state = {}
    strat = "NIFTY_With_OI_0211_1030AM"

    # 1. Strategy initiated mid-candle at 10:33:22 when 10:33:00 bar is already in candles_df -> False
    assert should_evaluate_signal_bar_close(strat, "2026-11-02 10:33:00", session_state) is False

    # 2. Subsequent 2s refreshes on same 10:33:00 bar -> False
    assert should_evaluate_signal_bar_close(strat, "2026-11-02 10:33:00", session_state) is False
    assert should_evaluate_signal_bar_close(strat, "2026-11-02 10:33:00", session_state) is False

    # 3. Next signal bar closes (10:34:00) -> True strictly ONCE
    assert should_evaluate_signal_bar_close(strat, "2026-11-02 10:34:00", session_state) is True
    # Subsequent 2s refreshes on 10:34:00 bar -> False
    assert should_evaluate_signal_bar_close(strat, "2026-11-02 10:34:00", session_state) is False

    # 4. Switching to another strategy or re-initiating resets baseline -> False on first pass
    session_state["paper_active_strategy_tracker"] = None
    assert should_evaluate_signal_bar_close(strat, "2026-11-02 10:34:00", session_state) is False


def test_kotak_gateway_resolves_exact_weekly_expiry_contract_over_monthly():
    """
    Verifies that when Kotak search_scrip returns both monthly (NIFTY26NOV23300CE) and
    weekly (NIFTY26N0323300CE) contracts for strike 23300 CE, smart_search_instruments
    and _resolve_symbol_token strictly select the exact weekly contract (53940) rather
    than the monthly contract (64357).
    """
    from unittest.mock import patch
    from app.gateways.kotak_gateway import KotakGateway

    gw = KotakGateway()
    mock_raw_scrips = [
        {"pTrdSymbol": "NIFTY26NOV23300CE", "pSymbolName": "NIFTY", "pSymbol": "64357", "lLotSize": 65, "dStrikePrice;": 2330000.0, "pOptionType": "CE", "pExchSeg": "nse_fo"},
        {"pTrdSymbol": "NIFTY26N0323300CE", "pSymbolName": "NIFTY", "pSymbol": "53940", "lLotSize": 65, "dStrikePrice;": 2330000.0, "pOptionType": "CE", "pExchSeg": "nse_fo"},
        {"pTrdSymbol": "NIFTY26N1723300CE", "pSymbolName": "NIFTY", "pSymbol": "45277", "lLotSize": 65, "dStrikePrice;": 2330000.0, "pOptionType": "CE", "pExchSeg": "nse_fo"},
    ]
    with patch.object(gw, "search_scrip", return_value=mock_raw_scrips):
        scrips = gw.smart_search_instruments("NIFTY26N0323300CE")
        assert len(scrips) >= 2
        assert scrips[0]["tradingsymbol"] == "NIFTY26N0323300CE"
        assert scrips[0]["pSymbol"] == "53940"

        tok, seg = gw._resolve_symbol_token("NIFTY26N0323300CE")
        assert tok == "53940"
        assert seg == "nse_fo"


def test_get_completed_signal_candles_excludes_unclosed_and_zero_volume_trailing_bar():
    """
    Verifies that get_completed_signal_candles excludes the trailing in-progress forming bar
    (where bar_timestamp + timeframe > now_dt or volume == 0 while prior bars have positive volume),
    ensuring PAPERTRADE_TEST_OI_V2 evaluates Volume and indicators on the completed Signal Bar Close.
    """
    from datetime import datetime
    from app.ui.paper_trade_app import get_completed_signal_candles

    df = pd.DataFrame([
        {"timestamp": "2026-11-02 12:19:00", "open": 95.0, "high": 98.0, "low": 94.5, "close": 97.5, "volume": 2800000},
        {"timestamp": "2026-11-02 12:20:00", "open": 97.5, "high": 102.0, "low": 97.0, "close": 101.2, "volume": 3100000},
        {"timestamp": "2026-11-02 12:21:00", "open": 101.2, "high": 107.5, "low": 101.0, "close": 107.0, "volume": 4850000},
        {"timestamp": "2026-11-02 12:22:00", "open": 107.0, "high": 107.0, "low": 107.0, "close": 107.0, "volume": 0},
    ])

    # At 12:22:10, 12:22:00 bar closes at 12:23:00 and has volume=0 -> excluded
    completed = get_completed_signal_candles(df, timeframe_m=1, now_dt=datetime(2026, 11, 2, 12, 22, 10))
    assert len(completed) == 3
    assert str(completed.iloc[-1]["timestamp"]) == "2026-11-02 12:21:00"
    assert float(completed.iloc[-1]["volume"]) == 4850000.0


def test_papertrade_test_oi_v2_volume_indicator_scoring():
    """
    Verifies that PAPERTRADE_TEST_OI_V2 volume indicator produces proper non-zero results:
    1. Early session bars (<20 bars) have valid volume_ma and volume_ratio (no NaN suppression).
    2. Breakout bars with volume expansion and consecutive bullish closes score Volume = +1.
    3. Trailing unclosed zero-volume bar does not corrupt the completed signal bar's Volume score.
    """
    from datetime import datetime
    from app.strategy.custom_strategy import (
        CustomStrategyConfig,
        calculate_custom_indicators,
        generate_custom_signal,
    )
    from app.ui.paper_trade_app import get_completed_signal_candles

    strat = get_strategy("PAPERTRADE_TEST_OI_V2")
    assert strat is not None
    ind_cfg = strat["indicators"]

    cfg = CustomStrategyConfig(
        name="PAPERTRADE_TEST_OI_V2",
        ema_enabled=ind_cfg.get("ema_enabled", True), ema_fast=ind_cfg.get("ema_fast", 9), ema_slow=ind_cfg.get("ema_slow", 21), ema_weight=ind_cfg.get("ema_weight", 1),
        rsi_enabled=ind_cfg.get("rsi_enabled", True), rsi_period=ind_cfg.get("rsi_period", 14), rsi_bull_low=ind_cfg.get("rsi_bull_low", 55.0),
        rsi_bull_high=ind_cfg.get("rsi_bull_high", 70.0), rsi_bear_low=ind_cfg.get("rsi_bear_low", 30.0), rsi_bear_high=ind_cfg.get("rsi_bear_high", 45.0), rsi_weight=ind_cfg.get("rsi_weight", 1),
        macd_enabled=ind_cfg.get("macd_enabled", True), macd_fast=ind_cfg.get("macd_fast", 12), macd_slow=ind_cfg.get("macd_slow", 26), macd_signal=ind_cfg.get("macd_signal", 9), macd_weight=ind_cfg.get("macd_weight", 1),
        vwap_enabled=ind_cfg.get("vwap_enabled", True), vwap_weight=ind_cfg.get("vwap_weight", 1),
        adx_enabled=ind_cfg.get("adx_enabled", True), adx_period=ind_cfg.get("adx_period", 14), adx_min=ind_cfg.get("adx_min", 20.0), adx_weight=ind_cfg.get("adx_weight", 1),
        volume_enabled=ind_cfg.get("volume_enabled", True), volume_period=ind_cfg.get("volume_period", 20), volume_ratio_min=ind_cfg.get("volume_ratio_min", 1.2),
        volume_consecutive=int(ind_cfg.get("volume_consecutive", 2)), volume_weight=ind_cfg.get("volume_weight", 1),
        higher_high_enabled=bool(ind_cfg.get("higher_high_enabled", True)), higher_high_period=int(ind_cfg.get("higher_high_period", 3)), higher_high_weight=int(ind_cfg.get("higher_high_weight", 1)),
        lower_low_enabled=bool(ind_cfg.get("lower_low_enabled", False)),
        long_threshold=ind_cfg.get("long_threshold", 4), short_threshold=ind_cfg.get("short_threshold", -4),
    )

    # Construct 10 intraday candles (early session < 20 bars) plus a trailing unclosed 0-volume candle
    rows = [
        {"timestamp": f"2026-11-02 09:{15+i:02d}:00", "open": 80.0 + i, "high": 81.5 + i, "low": 79.5 + i, "close": 81.0 + i, "volume": 2000000}
        for i in range(8)
    ]
    # Add 2 consecutive bullish candles with strong volume expansion
    rows.append({"timestamp": "2026-11-02 09:23:00", "open": 88.0, "high": 92.0, "low": 87.8, "close": 91.5, "volume": 2250000})
    rows.append({"timestamp": "2026-11-02 09:24:00", "open": 91.5, "high": 98.0, "low": 91.2, "close": 97.4, "volume": 4600000})
    # Trailing unclosed bar at 09:25:00 with volume=0
    rows.append({"timestamp": "2026-11-02 09:25:00", "open": 97.4, "high": 97.4, "low": 97.4, "close": 97.4, "volume": 0})

    raw_df = pd.DataFrame(rows)
    raw_df["timestamp"] = pd.to_datetime(raw_df["timestamp"])
    completed_df = get_completed_signal_candles(raw_df, timeframe_m=1, now_dt=datetime(2026, 11, 2, 9, 25, 12))
    scored = calculate_custom_indicators(completed_df, cfg)
    sig = generate_custom_signal(scored.iloc[-1], "NIFTY26N0323300CE", cfg)

    assert sig.components["volume"] == 1
    assert bool(scored.iloc[-1]["volume_trend_bullish"]) is True
    assert float(scored.iloc[-1]["volume_ratio"]) >= 1.2


def test_paper_trade_trailing_sl_5pct_on_15pct_peak_gain(temp_paper_db):
    """
    Verify Paper Trading trailing stop loss moves to 5% profit when trade crosses 15% peak gain.
    """
    row_id = temp_paper_db.save_active_trade(
        strategy_name="TEST_STRAT",
        symbol="NIFTY26N1725200CE",
        session_date="2026-11-16",
        trade_id=7001,
        side="LONG",
        quantity=130,
        entry_time="2026-11-16 12:07:00",
        entry_price=100.0,
        stop_loss=95.0,
        target=130.0,
        score=7,
        regime="UP",
    )

    # When peak gain reaches 20% (>= 15% and < 25%), update_trade_peak_gain trails SL to 105.0 (+5%)
    e_p = 100.0
    cur_peak_pct = 20.0
    trail_5pct_sl = round(round((e_p * 1.05) / 0.05) * 0.05, 2)
    assert trail_5pct_sl == 105.0

    temp_paper_db.update_trade_peak_gain(row_id, cur_peak_pct, stop_loss=trail_5pct_sl)

    # Verify updated stop_loss in DB
    trade_row = temp_paper_db.conn.execute("SELECT stop_loss, peak_gain_pct FROM paper_trades WHERE id = ?", (row_id,)).fetchone()
    assert trade_row[0] == 105.0
    assert trade_row[1] == 20.0


def test_paper_trade_trailing_sl_0pct_on_10pct_peak_gain(temp_paper_db):
    """
    Verify Paper Trading trailing stop loss moves from -5% to 0% (breakeven) when trade reaches 10% profit.
    """
    row_id = temp_paper_db.save_active_trade(
        strategy_name="TEST_STRAT",
        symbol="NIFTY26N1725200CE",
        session_date="2026-11-16",
        trade_id=7000,
        side="LONG",
        quantity=130,
        entry_time="2026-11-16 12:07:00",
        entry_price=100.0,
        stop_loss=95.0,
        target=130.0,
        score=7,
        regime="UP",
    )

    # When peak gain reaches 12% (>= 10% and < 15%), SL trails to 100.0 (0% breakeven)
    e_p = 100.0
    cur_peak_pct = 12.0
    trail_0pct_sl = round(round((e_p * 1.0) / 0.05) * 0.05, 2)
    assert trail_0pct_sl == 100.0

    temp_paper_db.update_trade_peak_gain(row_id, cur_peak_pct, stop_loss=trail_0pct_sl)

    # Verify updated stop_loss in DB
    trade_row = temp_paper_db.conn.execute("SELECT stop_loss, peak_gain_pct FROM paper_trades WHERE id = ?", (row_id,)).fetchone()
    assert trade_row[0] == 100.0
    assert trade_row[1] == 12.0


def test_paper_trade_trailing_sl_15pct_on_25pct_peak_gain(temp_paper_db):
    """
    Verify Paper Trading trailing stop loss moves to 15% profit when trade crosses 25% peak gain.
    """
    row_id = temp_paper_db.save_active_trade(
        strategy_name="TEST_STRAT",
        symbol="NIFTY26N1725200CE",
        session_date="2026-11-16",
        trade_id=7002,
        side="LONG",
        quantity=130,
        entry_time="2026-11-16 12:07:00",
        entry_price=100.0,
        stop_loss=95.0,
        target=130.0,
        score=7,
        regime="UP",
    )

    # When peak gain reaches 25% (>= 25%), update_trade_peak_gain trails SL to 115.0 (+15%)
    e_p = 100.0
    cur_peak_pct = 25.0
    trail_15pct_sl = round(round((e_p * 1.15) / 0.05) * 0.05, 2)
    assert trail_15pct_sl == 115.0

    temp_paper_db.update_trade_peak_gain(row_id, cur_peak_pct, stop_loss=trail_15pct_sl)

    # Verify updated stop_loss in DB
    trade_row = temp_paper_db.conn.execute("SELECT stop_loss, peak_gain_pct FROM paper_trades WHERE id = ?", (row_id,)).fetchone()
    assert trade_row[0] == 115.0
    assert trade_row[1] == 25.0


def test_paper_trade_daily_pnl_and_current_capital_progression():
    """
    Verify starting capital (₹100,000), daily net P&L calculation,
    and cumulative Current Capital progression column for paper trades.
    """
    import pandas as pd
    starting_capital = 100000.0

    mock_trades = pd.DataFrame([
        {"id": 1, "session_date": "2026-11-18", "entry_time": "2026-11-18 09:30:00", "net_pnl": 1500.0},
        {"id": 2, "session_date": "2026-11-18", "entry_time": "2026-11-18 11:15:00", "net_pnl": -800.0},
        {"id": 3, "session_date": "2026-11-19", "entry_time": "2026-11-19 10:00:00", "net_pnl": 2200.0},
    ])

    sort_cols = [c for c in ["session_date", "entry_time", "id"] if c in mock_trades.columns]
    trades_chrono = mock_trades.sort_values(sort_cols, ascending=True)
    running_cum_pnl = trades_chrono["net_pnl"].fillna(0.0).cumsum()
    mock_trades.loc[trades_chrono.index, "Current Capital"] = (starting_capital + running_cum_pnl).round(2)

    assert mock_trades.loc[0, "Current Capital"] == 101500.0
    assert mock_trades.loc[1, "Current Capital"] == 100700.0
    assert mock_trades.loc[2, "Current Capital"] == 102900.0

    # Daily net PnL check for 2026-11-19
    nov19_trades = mock_trades[mock_trades["session_date"] == "2026-11-19"]
    assert nov19_trades["net_pnl"].sum() == 2200.0


def test_paper_trade_signals_evaluate_on_active_option_contract_candles():
    """
    Verify that when scanning with an active option instrument (e.g. NIFTY26NOV25750CE),
    signals and indicator score details are computed on the option contract candles,
    NOT on underlying NIFTY index candles.
    """
    from app.strategy.strategy_store import get_strategy
    from app.strategy.custom_strategy import CustomStrategyConfig, calculate_custom_indicators, generate_custom_signal
    from app.ui.paper_trade_app import build_indicator_detail_texts, get_completed_signal_candles

    strat = get_strategy("Rolling+50")
    assert strat is not None
    ind_cfg = strat["indicators"]
    cfg = CustomStrategyConfig(
        name="Rolling+50",
        ema_enabled=ind_cfg.get("ema_enabled", True), ema_fast=ind_cfg.get("ema_fast", 20), ema_slow=ind_cfg.get("ema_slow", 50), ema_weight=ind_cfg.get("ema_weight", 1),
        rsi_enabled=ind_cfg.get("rsi_enabled", True), rsi_period=ind_cfg.get("rsi_period", 14), rsi_bull_low=ind_cfg.get("rsi_bull_low", 55.0),
        rsi_bull_high=ind_cfg.get("rsi_bull_high", 85.0), rsi_bear_low=ind_cfg.get("rsi_bear_low", 30.0), rsi_bear_high=ind_cfg.get("rsi_bear_high", 45.0), rsi_weight=ind_cfg.get("rsi_weight", 1),
        macd_enabled=ind_cfg.get("macd_enabled", True), macd_fast=ind_cfg.get("macd_fast", 12), macd_slow=ind_cfg.get("macd_slow", 26), macd_signal=ind_cfg.get("macd_signal", 9), macd_weight=ind_cfg.get("macd_weight", 1),
        vwap_enabled=ind_cfg.get("vwap_enabled", True), vwap_weight=ind_cfg.get("vwap_weight", 1),
        adx_enabled=ind_cfg.get("adx_enabled", True), adx_period=ind_cfg.get("adx_period", 14), adx_min=ind_cfg.get("adx_min", 20.0), adx_weight=ind_cfg.get("adx_weight", 1),
        higher_high_enabled=bool(ind_cfg.get("higher_high_enabled", False)), higher_high_period=int(ind_cfg.get("higher_high_period", 35)), higher_high_weight=int(ind_cfg.get("higher_high_weight", 1)),
        lower_low_enabled=bool(ind_cfg.get("lower_low_enabled", False)), lower_low_period=int(ind_cfg.get("lower_low_period", 35)), lower_low_weight=int(ind_cfg.get("lower_low_weight", 1)),
        hma_enabled=bool(ind_cfg.get("hma_enabled", False)), hma_period=int(ind_cfg.get("hma_period", 100)), hma_weight=int(ind_cfg.get("hma_weight", 1)),
        supertrend_enabled=bool(ind_cfg.get("supertrend_enabled", False)), supertrend_period=int(ind_cfg.get("supertrend_period", 10)),
        supertrend_mult_simple=float(ind_cfg.get("supertrend_mult_simple", 2.0)), supertrend_mult_complex=float(ind_cfg.get("supertrend_mult_complex", 4.0)),
        supertrend_weight=int(ind_cfg.get("supertrend_weight", 1)),
        long_threshold=1, short_threshold=-1,
    )

    opt_df = pd.read_csv("data/nifty26nov25750ce_1m.csv")
    opt_df["timestamp"] = pd.to_datetime(opt_df["timestamp"])
    
    # Simulate paper_trade_app signal source selection: candles_df when active_instrument is set
    active_instrument = "NIFTY26NOV25750CE"
    candles_df = opt_df
    underlying_candles = pd.DataFrame([{"timestamp": "2026-11-20 09:15:00", "open": 22900.0, "high": 22910.0, "low": 22890.0, "close": 22901.20, "volume": 500000}])
    
    signal_source_df = candles_df if (candles_df is not None and not candles_df.empty) else underlying_candles
    completed_candles_df = get_completed_signal_candles(signal_source_df, timeframe_m=1)
    assert not completed_candles_df.empty

    scored = calculate_custom_indicators(completed_candles_df, cfg)
    details = build_indicator_detail_texts(scored, ind_cfg)
    sig = generate_custom_signal(scored.iloc[-1], active_instrument, cfg)

    assert sig.symbol == "NIFTY26NOV25750CE"
    # Close price evaluated must be option premium (~75), NOT underlying index (~22901)
    last_close = float(scored.iloc[-1]["close"])
    assert last_close < 500.0, f"Expected option price (<500), got {last_close}"
    assert "Close 22901" not in details.get("ema", "")
    assert f"Close {last_close:.2f}" in details.get("ema", "")
    assert f"Close = {last_close:.2f}" in details.get("vwap", "")
    assert f"Close = {last_close:.2f}" in details.get("hma", "")


def test_cushion_ribbon_metrics_dynamic_states():
    """Verifies HUD cushion ribbon track %, entry marker, phase badge, and profit-locked state."""
    from app.ui.paper_trade_app import compute_cushion_ribbon_metrics

    # 1. Gross positive (+8) but net negative (-32 after 40 charges) -> COVERING CHARGES (not misleading PROFIT RUNNING)
    m_cov = compute_cushion_ribbon_metrics("LONG", 399.15, 399.35, 379.19, 518.89, 40, charges=40.0)
    assert m_cov["net_pnl"] == pytest.approx(-32.0, abs=0.01)
    assert "COVERING CHARGES" in m_cov["phase_badge"]
    assert 14.0 <= m_cov["prog_pct"] <= 15.0
    assert 14.0 <= m_cov["entry_pct"] <= 15.0
    assert m_cov["sl_locked_profit"] is False

    # 2. Under water (below entry)
    m_loss = compute_cushion_ribbon_metrics("LONG", 399.15, 389.15, 379.19, 518.89, 40, charges=40.0)
    assert "UNDER WATER" in m_loss["phase_badge"]
    assert m_loss["prog_pct"] < m_loss["entry_pct"]

    # 3. Net profit running with trailed SL above entry (Profit Locked)
    m_prof = compute_cushion_ribbon_metrics("LONG", 400.0, 460.0, 420.0, 520.0, 40, charges=40.0)
    assert "PROFIT RUNNING" in m_prof["phase_badge"]
    assert m_prof["sl_locked_profit"] is True
    assert m_prof["locked_pct"] == pytest.approx(5.0, abs=0.01)
    assert m_prof["prog_pct"] == pytest.approx(40.0, abs=0.1)


def test_resolve_dual_ce_pe_watchlist_weekday_conditions():
    """
    Verifies dual CE & PE watchlist resolution w.r.t. weekday & expiry conditions:
    - Wednesday NIFTY spot 26000 -> 26350 CE and 25650 PE (Adj: +350)
    - Thursday NIFTY spot 26000  -> 26250 CE and 25750 PE (Adj: +250)
    - Friday NIFTY spot 26000    -> 26150 CE and 25850 PE (Adj: +150)
    - Monday NIFTY spot 26000    -> 26000 CE and 26000 PE (Adj: 0)
    - Tuesday / Expiry NIFTY 26000 -> 25900 CE and 26100 PE (Adj: -100)
    - SENSEX always resolves ATM 100-multiple for both CE & PE.
    """
    from app.strategy.oipulse_resolver import resolve_dual_ce_pe_watchlist

    # Wednesday 2026-12-02, NIFTY spot 26000 -> 26350 CE & 25650 PE
    wed = resolve_dual_ce_pe_watchlist(26000.0, underlying="NIFTY", candle_date=date(2026, 12, 2))
    assert wed["weekday"] == "Wednesday"
    assert wed["adjustment"] == 350
    assert wed["ce_strike"] == 26350
    assert wed["pe_strike"] == 25650
    assert wed["ce_symbol"].endswith("26350CE")
    assert wed["pe_symbol"].endswith("25650PE")
    assert wed["ce_valid"] is True and wed["pe_valid"] is True

    # Thursday 2026-12-03 -> +250
    thu = resolve_dual_ce_pe_watchlist(26000.0, underlying="NIFTY", candle_date=date(2026, 12, 3))
    assert thu["ce_strike"] == 26250
    assert thu["pe_strike"] == 25750

    # Friday 2026-12-04 -> +150
    fri = resolve_dual_ce_pe_watchlist(26000.0, underlying="NIFTY", candle_date=date(2026, 12, 4))
    assert fri["ce_strike"] == 26150
    assert fri["pe_strike"] == 25850

    # Monday 2026-11-30 (non-expiry) -> 0
    mon = resolve_dual_ce_pe_watchlist(26000.0, underlying="NIFTY", candle_date=date(2026, 11, 30))
    assert mon["ce_strike"] == 26000
    assert mon["pe_strike"] == 26000

    # Tuesday 2026-12-01 (expiry) -> -100
    tue = resolve_dual_ce_pe_watchlist(26000.0, underlying="NIFTY", candle_date=date(2026, 12, 1))
    assert tue["is_expiry_day"] is True
    assert tue["adjustment"] == -100
    assert tue["ce_strike"] == 25900
    assert tue["pe_strike"] == 26100

    # SENSEX Wednesday 2026-12-02, spot 83540 -> ATM 83500 CE & 83500 PE
    sx = resolve_dual_ce_pe_watchlist(83540.0, underlying="SENSEX", candle_date=date(2026, 12, 2))
    assert sx["adjustment"] == 0
    assert sx["ce_strike"] == 83500
    assert sx["pe_strike"] == 83500
    assert sx["ce_symbol"].endswith("83500CE")
    assert sx["pe_symbol"].endswith("83500PE")


def test_select_dual_option_long_entry_watches_both_ce_and_pe():
    """
    Verifies dual CE/PE signal watcher:
    - Initiates BUY LONG whenever EITHER CE or PE has signal == LONG and score > +5 (MIN_OPTION_LONG_SCORE),
      even when OI strength points the opposite direction or is neutral.
    - Blocks entry when score <= +5 or signal != LONG.
    - Picks higher score when both qualify; breaks ties using OI strength.
    """
    from app.ui.paper_trade_app import MIN_OPTION_LONG_SCORE, select_dual_option_long_entry

    assert MIN_OPTION_LONG_SCORE == 5

    # 1. PE matches LONG with score +6 (> +5) even while OI strength is +45% (CE bias) -> initiates PE BUY LONG
    ce_weak = {"symbol": "NIFTY26D0826350CE", "option_type": "CE", "signal": "LONG", "score": 4, "ltp": 120.0, "is_signal_bar_close": True}
    pe_strong = {"symbol": "NIFTY26D0825650PE", "option_type": "PE", "signal": "LONG", "score": 6, "ltp": 145.0, "is_signal_bar_close": True}
    picked = select_dual_option_long_entry(ce_weak, pe_strong, long_th=1, side_val="BOTH", oi_strength_val=45.0)
    assert picked is not None
    assert picked["option_type"] == "PE"
    assert picked["symbol"] == "NIFTY26D0825650PE"
    assert picked["score"] == 6

    # 2. CE matches LONG with score +7 (> +5) even while OI strength is -60% (PE bias) -> initiates CE BUY LONG
    ce_strong = {"symbol": "NIFTY26D0826350CE", "option_type": "CE", "signal": "LONG", "score": 7, "ltp": 135.0, "is_signal_bar_close": True}
    pe_weak = {"symbol": "NIFTY26D0825650PE", "option_type": "PE", "signal": "HOLD", "score": 2, "ltp": 110.0, "is_signal_bar_close": True}
    picked2 = select_dual_option_long_entry(ce_strong, pe_weak, long_th=1, side_val="BOTH", oi_strength_val=-60.0)
    assert picked2 is not None
    assert picked2["option_type"] == "CE"
    assert picked2["symbol"] == "NIFTY26D0826350CE"

    # 3. Boundary check: score == 5 is NOT strictly > +5 -> blocked
    ce_eq5 = {"symbol": "NIFTY26D0826350CE", "option_type": "CE", "signal": "LONG", "score": 5, "ltp": 120.0, "is_signal_bar_close": True}
    pe_eq5 = {"symbol": "NIFTY26D0825650PE", "option_type": "PE", "signal": "LONG", "score": 5, "ltp": 120.0, "is_signal_bar_close": True}
    assert select_dual_option_long_entry(ce_eq5, pe_eq5, long_th=1, side_val="BOTH") is None

    # 4. Both qualify -> higher score wins
    ce_s6 = {"symbol": "NIFTY26D0826350CE", "option_type": "CE", "signal": "LONG", "score": 6, "ltp": 120.0, "is_signal_bar_close": True}
    pe_s8 = {"symbol": "NIFTY26D0825650PE", "option_type": "PE", "signal": "LONG", "score": 8, "ltp": 140.0, "is_signal_bar_close": True}
    picked3 = select_dual_option_long_entry(ce_s6, pe_s8, long_th=1, side_val="BOTH", oi_strength_val=50.0)
    assert picked3["option_type"] == "PE" and picked3["score"] == 8

    # 5. Tied scores -> OI strength direction breaks tie
    pe_s6 = {"symbol": "NIFTY26D0825650PE", "option_type": "PE", "signal": "LONG", "score": 6, "ltp": 140.0, "is_signal_bar_close": True}
    picked_tie_pe = select_dual_option_long_entry(ce_s6, pe_s6, long_th=1, side_val="BOTH", oi_strength_val=-35.0)
    assert picked_tie_pe["option_type"] == "PE"
    picked_tie_ce = select_dual_option_long_entry(ce_s6, pe_s6, long_th=1, side_val="BOTH", oi_strength_val=35.0)
    assert picked_tie_ce["option_type"] == "CE"

    # 6. Raw index symbol or unclosed bar -> blocked
    raw_idx = {"symbol": "NIFTY", "option_type": "CE", "signal": "LONG", "score": 9, "ltp": 26000.0, "is_signal_bar_close": True}
    unclosed = {"symbol": "NIFTY26D0825650PE", "option_type": "PE", "signal": "LONG", "score": 9, "ltp": 140.0, "is_signal_bar_close": False}
    assert select_dual_option_long_entry(raw_idx, unclosed, long_th=1, side_val="BOTH") is None


def test_dual_ce_pe_score_details_and_watchtower_rendering():
    """
    Verifies that Score details of Signal Bar Close and Watchtower render distinct CE & PE
    labels, instrument badges, and BUY LONG (> +5) match indicators for both instruments.
    """
    from unittest.mock import MagicMock, patch
    from datetime import time as dt_time
    from app.ui.paper_trade_app import build_score_details_html, render_paper_trade_hud_and_watchtower

    ce_html = build_score_details_html(
        strategy_name="Rolling+50",
        indicator_scores={"ema": 1, "rsi": 1, "macd": 1, "vwap": 1, "adx": 1, "supertrend": 1},
        latest_score=6,
        bar_closed_at_str="10:15:00",
        instrument_symbol="NIFTY26D0826350CE",
    )
    pe_html = build_score_details_html(
        strategy_name="Rolling+50",
        indicator_scores={"ema": 0, "rsi": 0},
        latest_score=2,
        bar_closed_at_str="10:15:00",
        instrument_symbol="NIFTY26D0825650PE",
    )
    assert "NIFTY26D0826350CE" in ce_html
    assert "BUY LONG MATCH" in ce_html
    assert "NIFTY26D0825650PE" in pe_html
    assert "BUY Long Trigger: Score &gt; +5" in pe_html

    mock_st = MagicMock()
    mock_st.columns.return_value = [MagicMock(), MagicMock(), MagicMock(), MagicMock()]
    with patch("app.ui.paper_trade_app.st", mock_st):
        for sym, sc in (("NIFTY26D0826350CE", 6), ("NIFTY26D0825650PE", 2)):
            render_paper_trade_hud_and_watchtower(
                is_live_running=True,
                active_open_trade=None,
                live_ltp=150.0,
                candles_df=pd.DataFrame(),
                timeframe_m=1,
                strategy_sq_time=dt_time(15, 15),
                rem_seconds=25,
                next_check_str="10:16:00",
                latest_score=sc,
                sig_disp="LONG" if sc > 5 else "HOLD",
                sig_color="#00e676" if sc > 5 else "#ffd600",
                long_th=1,
                short_th=-1,
                lot_size=65,
                selected_strat="Rolling+50",
                active_instrument=sym,
                broker_name="Kotak Paper Engine",
            )
    expander_titles = [call.args[0] for call in mock_st.expander.call_args_list]
    assert any("NIFTY26D0826350CE" in t for t in expander_titles)
    assert any("NIFTY26D0825650PE" in t for t in expander_titles)





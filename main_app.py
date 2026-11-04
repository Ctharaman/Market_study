"""
Root entrypoint for the Unified AI Auto-Trading Platform.
Execute with:
    streamlit run main_app.py
"""
import sys
from pathlib import Path

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Synchronize Streamlit Cloud secrets to os.environ for SDK and broker compatibility
try:
    import os
    import streamlit as st
    if hasattr(st, "secrets"):
        for k, v in st.secrets.items():
            if isinstance(v, (str, int, float, bool)):
                os.environ[str(k)] = str(v)
                os.environ[str(k).upper()] = str(v)
            elif isinstance(v, dict):
                for sub_k, sub_v in v.items():
                    os.environ[f"{str(k).upper()}_{str(sub_k).upper()}"] = str(sub_v)
                    os.environ[str(sub_k)] = str(sub_v)
                    os.environ[str(sub_k).upper()] = str(sub_v)
except Exception:
    pass

# Ensure updated gateway, indicator, strategy, and UI modules are hot-reloaded in active Streamlit server sessions
try:
    import importlib
    import app.indicators.volume as _vol_mod
    import app.indicators.hma as _hma_mod
    import app.strategy.custom_strategy as _cs_mod
    import app.strategy.oipulse_resolver as _oir_mod
    import app.gateways.kotak_gateway as _kg_mod
    import app.gateways.gateway_factory as _gf_mod
    import app.ui.paper_trade_app as _pt_mod
    import app.ui.live_trade_app as _lt_mod
    import app.ui.backtest_app as _bt_mod
    import app.ui.main_app as _main_ui_mod
    _HOT_RELOAD_VERSION = "20261102_v10"
    if getattr(_pt_mod, "_HOT_RELOAD_VERSION", None) != _HOT_RELOAD_VERSION:
        from dotenv import load_dotenv
        load_dotenv(override=True)
        importlib.reload(_vol_mod)
        importlib.reload(_hma_mod)
        importlib.reload(_cs_mod)
        _cs_mod._VOL_FIX_VERSION = _HOT_RELOAD_VERSION
        importlib.reload(_oir_mod)
        importlib.reload(_kg_mod)
        _gf_mod.KotakGateway = _kg_mod.KotakGateway
        _gf_mod._GATEWAY_INSTANCES.pop("KOTAK", None)
        importlib.reload(_pt_mod)
        importlib.reload(_lt_mod)
        importlib.reload(_bt_mod)
        _main_ui_mod.render_paper_trade_module = _pt_mod.render_paper_trade_module
        _main_ui_mod.render_live_trade_module = _lt_mod.render_live_trade_module
        _main_ui_mod.render_backtest_module = _bt_mod.render_backtest_module
        _pt_mod._HOT_RELOAD_VERSION = _HOT_RELOAD_VERSION
    elif "KOTAK" in _gf_mod._GATEWAY_INSTANCES and not hasattr(_gf_mod._GATEWAY_INSTANCES["KOTAK"], "_resolve_symbol_token"):
        _gf_mod._GATEWAY_INSTANCES.pop("KOTAK", None)
except Exception:
    pass

# Run the unified application on every execution and rerun
from app.ui.main_app import render_unified_suite
from scripts.schedule_oipulse_strength import (
    start_oipulse_scheduler_background,
    ensure_chrome_running,
)

# Auto-launch Chrome with remote debugging on port 9222 for OI Pulse signin on server startup
try:
    ensure_chrome_running(url="https://oipulse.com/signin/", port=9222)
except Exception as e:
    print(f"[!] Warning: Could not auto-trigger Chrome on startup: {e}")

# Start OI Pulse Strength Scheduler daemon on server startup (triggers dynamically using ActiveSchedulerConfig)
try:
    start_oipulse_scheduler_background()
except Exception as e:
    print(f"[!] Warning: Could not initialize OI Pulse scheduler: {e}")

if __name__ == "__main__":
    render_unified_suite()

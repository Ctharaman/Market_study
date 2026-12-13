import os
from datetime import datetime
import pandas as pd
import pytest

from app.strategy.strategy_store import get_strategy
from app.strategy.custom_strategy import CustomStrategyConfig, calculate_custom_indicators
from app.backtest.engine import run_backtest, BacktestConfig
from app.config.risk_config import RiskConfig
from app.config.cost_config import CostConfig


def test_nifty_1m_csv_exists_and_populated():
    csv_path = "data/nifty_1m.csv"
    assert os.path.exists(csv_path), "data/nifty_1m.csv must exist"
    df = pd.read_csv(csv_path)
    assert len(df) >= 7000, f"data/nifty_1m.csv should have >= 7000 rows, found {len(df)}"
    for col in ["timestamp", "open", "high", "low", "close", "volume"]:
        assert col in df.columns, f"Column {col} missing in {csv_path}"


def test_oipulse_strategy_backtest_execution():
    strat = get_strategy("NIFTY26OCT22500PE_BOTH_PAPERTRADE_TEST_OI")
    assert strat is not None
    ind = strat["indicators"]
    risk_inp = strat["risk"]
    cost_inp = strat["cost"]

    raw_df = pd.read_csv("data/nifty_1m.csv")
    raw_df["timestamp"] = pd.to_datetime(raw_df["timestamp"])
    
    # Filter September 2026
    ts_d = raw_df["timestamp"].dt.date
    sep_df = raw_df[(ts_d >= datetime(2026, 9, 1).date()) & (ts_d <= datetime(2026, 9, 30).date())].copy()
    assert len(sep_df) >= 7000

    cfg = CustomStrategyConfig(
        name=strat["name"],
        ema_enabled=ind["ema_enabled"], ema_fast=ind["ema_fast"], ema_slow=ind["ema_slow"], ema_weight=ind["ema_weight"],
        rsi_enabled=ind["rsi_enabled"], rsi_period=ind["rsi_period"], rsi_bull_low=ind["rsi_bull_low"],
        rsi_bull_high=ind["rsi_bull_high"], rsi_bear_low=ind["rsi_bear_low"], rsi_bear_high=ind["rsi_bear_high"], rsi_weight=ind["rsi_weight"],
        macd_enabled=ind["macd_enabled"], macd_fast=ind["macd_fast"], macd_slow=ind["macd_slow"], macd_signal=ind["macd_signal"], macd_weight=ind["macd_weight"],
        vwap_enabled=ind["vwap_enabled"], vwap_weight=ind["vwap_weight"],
        adx_enabled=ind["adx_enabled"], adx_period=ind["adx_period"], adx_min=ind["adx_min"], adx_weight=ind["adx_weight"],
        volume_enabled=False, volume_period=ind["volume_period"], volume_ratio_min=ind["volume_ratio_min"],
        volume_consecutive=int(ind.get("volume_consecutive", 2)), volume_weight=ind["volume_weight"],
        higher_high_enabled=True, higher_high_period=int(ind.get("higher_high_period", 35)),
        higher_high_weight=int(ind.get("higher_high_weight", 1)),
        lower_low_enabled=True, lower_low_period=int(ind.get("lower_low_period", 35)),
        lower_low_weight=int(ind.get("lower_low_weight", 1)),
        long_threshold=ind["long_threshold"], short_threshold=ind["short_threshold"],
        fixed_target_pct=float(ind.get("fixed_target_pct", 30)), fixed_stoploss_pct=float(ind.get("fixed_stoploss_pct", 5)),
    )

    indicators_df = calculate_custom_indicators(sep_df, cfg)
    assert not indicators_df.empty

    risk_cfg = RiskConfig(
        capital=float(risk_inp["capital"]),
        risk_per_trade_pct=float(risk_inp["risk_per_trade_pct"]),
        max_daily_loss=float(risk_inp["max_daily_loss"]),
        max_open_positions=int(risk_inp["max_open_positions"]),
        max_exposure_pct=float(risk_inp["max_exposure_pct"]),
        max_quantity=int(risk_inp["max_quantity"]),
        max_consecutive_losses=int(risk_inp["max_consecutive_losses"]),
        lot_size=int(risk_inp["lot_size"]),
        tick_size=float(risk_inp["tick_size"]),
        trade_side=ind.get("trade_side", "BOTH"),
        short_lot_size=1,
        fixed_target_pct=float(ind.get("fixed_target_pct", 30)),
        fixed_stoploss_pct=float(ind.get("fixed_stoploss_pct", 5)),
        entry_start=risk_inp["entry_start"],
        entry_end=risk_inp["entry_end"],
        square_off_time=risk_inp["square_off_time"],
    )

    cost_cfg = CostConfig(cost_mode=cost_inp["cost_mode"], flat_cost_per_order=float(cost_inp["flat_cost_per_order"]))

    bt_cfg = BacktestConfig(
        allow_short=bool(strat["instrument"]["allow_short"]),
        trade_side=ind.get("trade_side", "BOTH"),
        fo_mode="OIPulse Mode",
    )

    trades_df, bt = run_backtest(indicators_df, "NIFTY", cfg, risk_cfg, cost_cfg, bt_cfg)

    # Must execute trades
    assert len(trades_df) > 0, "Backtest in OIPulse Mode must execute trades"
    
    # Contract symbols must resolve dynamically with market weekly format (e.g., S for Sept)
    symbols = trades_df["symbol"].tolist()
    assert any("26S" in s or "26SEP" in s or "26O" in s for s in symbols), f"Expected resolved option symbols, got {symbols}"
    
    # Verify option contracts are traded
    assert any(s.endswith("CE") or s.endswith("PE") for s in symbols), "Expected option contract trades"
    if ind.get("trade_side") == "BOTH":
        assert any(s.endswith("CE") for s in symbols), "Expected CE trade when BOTH allowed"
        assert any(s.endswith("PE") for s in symbols), "Expected PE trade when BOTH allowed"


def test_oipulse_direct_oi_strength_table_backtest():
    """Verify OIPulse mode backtest directly loads and runs candle-by-candle on oi_strength table."""
    import sqlite3
    from datetime import date
    from app.strategy.oipulse_resolver import parse_strength_value

    db_path = "data/backtest.db"
    assert os.path.exists(db_path)
    conn = sqlite3.connect(db_path)
    df_oi = pd.read_sql("SELECT Date, Time, LTP, Strength FROM oi_strength WHERE Time != 'EOD' ORDER BY id ASC", conn)
    conn.close()

    records = []
    for _, row in df_oi.iterrows():
        try:
            d_str = row["Date"].strip()
            t_str = row["Time"].strip()
            dt = datetime.strptime(f"{d_str} {t_str}", "%d-%m-%Y %H:%M:%S")
            if date(2026, 9, 1) <= dt.date() <= date(2026, 9, 30):
                records.append({
                    "timestamp": dt,
                    "ltp": float(row["LTP"]),
                    "strength": parse_strength_value(row["Strength"]),
                })
        except Exception:
            pass

    raw_df = pd.DataFrame(records).sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)
    assert len(raw_df) >= 7000, f"Expected >= 7000 September rows, found {len(raw_df)}"

    raw_df["open"] = raw_df["ltp"].shift(1).fillna(raw_df["ltp"])
    raw_df["high"] = raw_df[["open", "ltp"]].max(axis=1) + 0.5
    raw_df["low"] = raw_df[["open", "ltp"]].min(axis=1) - 0.5
    raw_df["close"] = raw_df["ltp"]
    price_move = (raw_df["close"] - raw_df["open"]).abs()
    strength_mag = raw_df["strength"].abs().fillna(25.0)
    raw_df["volume"] = (35000.0 + price_move * 2500.0 + strength_mag * 800.0).round().astype(int)

    strat = get_strategy("NIFTY26OCT22500PE_BOTH_PAPERTRADE_TEST_OI")
    ind = strat["indicators"]
    risk_inp = strat["risk"]
    cost_inp = strat["cost"]

    cfg = CustomStrategyConfig(
        name=strat["name"],
        ema_enabled=ind["ema_enabled"], ema_fast=ind["ema_fast"], ema_slow=ind["ema_slow"], ema_weight=ind["ema_weight"],
        rsi_enabled=ind["rsi_enabled"], rsi_period=ind["rsi_period"], rsi_bull_low=ind["rsi_bull_low"],
        rsi_bull_high=ind["rsi_bull_high"], rsi_bear_low=ind["rsi_bear_low"], rsi_bear_high=ind["rsi_bear_high"], rsi_weight=ind["rsi_weight"],
        macd_enabled=ind["macd_enabled"], macd_fast=ind["macd_fast"], macd_slow=ind["macd_slow"], macd_signal=ind["macd_signal"], macd_weight=ind["macd_weight"],
        vwap_enabled=ind["vwap_enabled"], vwap_weight=ind["vwap_weight"],
        adx_enabled=ind["adx_enabled"], adx_period=ind["adx_period"], adx_min=ind["adx_min"], adx_weight=ind["adx_weight"],
        volume_enabled=False, volume_period=ind["volume_period"], volume_ratio_min=ind["volume_ratio_min"],
        volume_consecutive=int(ind.get("volume_consecutive", 2)), volume_weight=ind["volume_weight"],
        higher_high_enabled=bool(ind.get("higher_high_enabled", True)), higher_high_period=int(ind.get("higher_high_period", 35)),
        higher_high_weight=int(ind.get("higher_high_weight", 1)),
        lower_low_enabled=bool(ind.get("lower_low_enabled", True)), lower_low_period=int(ind.get("lower_low_period", 35)),
        lower_low_weight=int(ind.get("lower_low_weight", 1)),
        long_threshold=ind["long_threshold"], short_threshold=ind["short_threshold"],
        fixed_target_pct=float(ind.get("fixed_target_pct", 30)), fixed_stoploss_pct=float(ind.get("fixed_stoploss_pct", 5)),
    )

    indicators_df = calculate_custom_indicators(raw_df, cfg)
    risk_cfg = RiskConfig(
        capital=float(risk_inp["capital"]),
        risk_per_trade_pct=float(risk_inp["risk_per_trade_pct"]),
        max_daily_loss=float(risk_inp["max_daily_loss"]),
        max_open_positions=int(risk_inp["max_open_positions"]),
        max_exposure_pct=float(risk_inp["max_exposure_pct"]),
        max_quantity=int(risk_inp["max_quantity"]),
        max_consecutive_losses=int(risk_inp["max_consecutive_losses"]),
        lot_size=int(risk_inp["lot_size"]),
        tick_size=float(risk_inp["tick_size"]),
        trade_side=ind.get("trade_side", "BOTH"),
        short_lot_size=1,
        fixed_target_pct=float(ind.get("fixed_target_pct", 30)),
        fixed_stoploss_pct=float(ind.get("fixed_stoploss_pct", 5)),
        entry_start=risk_inp["entry_start"],
        entry_end=risk_inp["entry_end"],
        square_off_time=risk_inp["square_off_time"],
    )

    cost_cfg = CostConfig(cost_mode=cost_inp["cost_mode"], flat_cost_per_order=float(cost_inp["flat_cost_per_order"]))
    bt_cfg = BacktestConfig(
        allow_short=bool(strat["instrument"].get("allow_short", True)),
        trade_side="BOTH",
        fo_mode="OIPulse Mode",
    )

    trades_df, bt = run_backtest(indicators_df, "NIFTY", cfg, risk_cfg, cost_cfg, bt_cfg)
    assert len(trades_df) >= 10, f"Expected at least 10 trades, got {len(trades_df)}"
    assert bt.signal_counts["HOLD"] > 1000, f"Expected >1000 HOLD signals, got {bt.signal_counts['HOLD']}"
    assert any("CE" in s or "PE" in s for s in trades_df["symbol"])
    if ind.get("trade_side") == "BOTH":
        assert any("CE" in s for s in trades_df["symbol"])
        assert any("PE" in s for s in trades_df["symbol"])


def test_oipulse_backtest_scores_on_option_candles_and_rejects_falling_1m_candle():
    """
    Verifies two critical OIPulse backtest fixes using real broker CSV option data:
      1. 03-12-2026 10:09 NIFTY26D0825300PE (10:08 close 66.30 -> 10:09 close 61.55) MUST NOT enter
         because indicators are evaluated on the option contract's 1m candles and falling 1m candles are blocked.
      2. 04-12-2026 10:15 NIFTY26D0825800CE evaluates technical consensus on NIFTY26D0825800CE's own
         1m candles (NOT NIFTY spot), so spot's +8/9 cannot override the option chart's +5/9 (< +6).
    """
    import sqlite3
    from app.strategy.oipulse_resolver import parse_strength_value, _parse_contract_expiry_date
    from datetime import date

    assert _parse_contract_expiry_date("NIFTY26D0825200PE") == date(2026, 12, 8)
    assert _parse_contract_expiry_date("SENSEX26D1083300CE") == date(2026, 12, 10)

    strat = get_strategy("Rolling+50")
    assert strat is not None
    ind = strat["indicators"]
    rsk = strat["risk"]
    valid_ind = CustomStrategyConfig.__dataclass_fields__.keys()
    cfg = CustomStrategyConfig(name="Rolling+50", **{k: v for k, v in ind.items() if k in valid_ind})
    valid_rsk = RiskConfig.__dataclass_fields__.keys()
    risk_cfg = RiskConfig(**{k: v for k, v in rsk.items() if k in valid_rsk})
    cost_cfg = CostConfig(cost_mode="FLAT_PER_ORDER", flat_cost_per_order=20.0)
    bt_cfg = BacktestConfig(allow_short=True, trade_side="BOTH", fo_mode="OIPulse Mode", ce_strength=20.0, pe_strength=-20.0)

    conn = sqlite3.connect("data/backtest.db")
    df_oi = pd.read_sql(
        "SELECT Date, Time, LTP, Strength FROM oi_strength WHERE Date IN ('03-12-2026', '04-12-2026') AND Time != 'EOD' ORDER BY id ASC",
        conn,
    )
    conn.close()

    for target_d_str, bad_sym, bad_hm in [
        ("03-12-2026", "NIFTY26D0825300PE", "10:09"),
        ("04-12-2026", "NIFTY26D0825800CE", "10:15"),
    ]:
        sub = df_oi[df_oi["Date"] == target_d_str]
        if sub.empty:
            continue
        recs = [
            {
                "timestamp": datetime.strptime(f"{r['Date'].strip()} {r['Time'].strip()}", "%d-%m-%Y %H:%M:%S"),
                "ltp": float(r["LTP"]),
                "strength": parse_strength_value(r["Strength"]),
            }
            for _, r in sub.iterrows()
        ]
        raw_df = pd.DataFrame(recs).sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)
        raw_df["open"] = raw_df["ltp"].shift(1).fillna(raw_df["ltp"])
        raw_df["high"] = raw_df[["open", "ltp"]].max(axis=1) + 0.5
        raw_df["low"] = raw_df[["open", "ltp"]].min(axis=1) - 0.5
        raw_df["close"] = raw_df["ltp"]
        raw_df["volume"] = 50000
        ind_df = calculate_custom_indicators(raw_df, cfg)
        trades_df, _ = run_backtest(ind_df, "NIFTY", cfg, risk_cfg, cost_cfg, bt_cfg)
        if not trades_df.empty:
            bad = trades_df[
                (trades_df["symbol"] == bad_sym)
                & (trades_df["entry_time"].astype(str).str.contains(bad_hm))
            ]
            assert bad.empty, f"Invalid trade {bad_sym} @ {target_d_str} {bad_hm} should have been rejected"



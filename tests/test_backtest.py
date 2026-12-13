import dataclasses

import pandas as pd
import pytest

from app.backtest.costs import apply_slippage, leg_cost
from app.backtest.engine import BacktestConfig, run_backtest
from app.backtest.metrics import compute_metrics
from app.config.cost_config import CostConfig
from app.config.risk_config import RiskConfig
from app.config.strategy_config import StrategyConfig

ZERO = CostConfig.zero()


def candle(ts, o, h, l, c, kind="neutral", atr=10.0):
    """kind: 'bull' -> score +8, 'bear' -> score -8, 'neutral' -> score 0 (HOLD)."""
    row = dict(timestamp=pd.Timestamp(ts), open=o, high=h, low=l, close=c,
               volume=1000, atr14=atr)
    if kind == "bull":
        row.update(ema20=c + 5, ema50=c - 5, rsi14=60.0, macd=1.0, macd_signal=0.0,
                   macd_hist=1.0, vwap=c - 10, adx=25.0, plus_di=30.0, minus_di=15.0,
                   volume_ratio=1.5)
    elif kind == "bear":
        row.update(ema20=c - 5, ema50=c + 5, rsi14=40.0, macd=-1.0, macd_signal=0.0,
                   macd_hist=-1.0, vwap=c + 10, adx=25.0, plus_di=15.0, minus_di=30.0,
                   volume_ratio=1.5)
    else:
        row.update(ema20=c, ema50=c, rsi14=50.0, macd=0.0, macd_signal=0.0,
                   macd_hist=0.0, vwap=c, adx=10.0, plus_di=10.0, minus_di=10.0,
                   volume_ratio=1.0)
    return row


def run(rows, cost=ZERO, allow_short=True, bt_cfg=None):
    cfg = bt_cfg or BacktestConfig(allow_short=allow_short)
    trades, _ = run_backtest(pd.DataFrame(rows), "TEST", StrategyConfig(), RiskConfig(),
                             cost, cfg)
    return trades


def test_leg_cost_buy_and_sell():
    cfg = CostConfig()
    # turnover 100,000. BUY: 20 + 2.97 + 0.10 + GST 4.1526 + stamp 3.00 = 30.2226
    assert leg_cost("BUY", 2500.0, 40, cfg) == pytest.approx(30.22, abs=0.01)
    # SELL: 20 + STT 25 + 2.97 + 0.10 + GST 4.1526 = 52.2226
    assert leg_cost("SELL", 2500.0, 40, cfg) == pytest.approx(52.22, abs=0.01)
    assert apply_slippage(2500.0, "BUY", 0.001) == pytest.approx(2502.5)
    assert apply_slippage(2500.0, "SELL", 0.001) == pytest.approx(2497.5)


def test_long_hits_target_exact_pnl():
    t = run([candle("2026-08-03 10:00", 2500, 2502, 2498, 2500, "bull"),
             candle("2026-08-03 10:05", 2500, 2532, 2499, 2528),
             candle("2026-08-03 10:10", 2528, 2530, 2526, 2528)])
    assert len(t) == 1
    r = t.iloc[0]
    assert (r["side"], r["quantity"], r["exit_reason"]) == ("LONG", 8, "TARGET")
    assert (r["entry_price"], r["exit_price"]) == (2500.0, 2530.0)
    assert r["gross_pnl"] == 240.0 and r["net_pnl"] == 240.0     # (2530-2500) x 8 (20% of ₹1L)


def test_stop_wins_when_both_hit_same_candle():
    t = run([candle("2026-08-03 10:00", 2500, 2502, 2498, 2500, "bull"),
             candle("2026-08-03 10:05", 2500, 2535, 2480, 2500),
             candle("2026-08-03 10:10", 2500, 2501, 2499, 2500)])
    r = t.iloc[0]
    assert r["exit_reason"] == "STOP"
    assert r["net_pnl"] == -120.0                                 # (2485-2500) x 8


def test_gap_through_stop_fills_at_open_and_loses_more_than_planned():
    t = run([candle("2026-08-03 10:00", 2500, 2502, 2498, 2500, "bull"),
             candle("2026-08-03 10:05", 2500, 2505, 2495, 2500),
             candle("2026-08-03 10:10", 2470, 2475, 2465, 2470)])
    r = t.iloc[0]
    assert r["exit_reason"] == "STOP_GAP"
    assert r["exit_price"] == 2470.0
    assert r["net_pnl"] == -240.0                                 # planned risk was only 120


def test_entry_slippage_hurts_long():
    cost = dataclasses.replace(ZERO, slippage_pct=0.001)
    t = run([candle("2026-08-03 10:00", 2500, 2502, 2498, 2500, "bull"),
             candle("2026-08-03 10:05", 2500, 2532, 2499, 2528),
             candle("2026-08-03 10:10", 2528, 2530, 2526, 2528)], cost=cost)
    r = t.iloc[0]
    assert r["entry_price"] == pytest.approx(2502.5)
    assert r["gross_pnl"] == pytest.approx(220.0)                 # (2530-2502.5) x 8; target has no slippage
    assert r["slippage_cost"] == pytest.approx(20.0)              # 2.5 x 8


def test_fill_is_next_candle_open_not_signal_candle_close():
    cfg = BacktestConfig(allow_short=True, execution_mode="NEXT_BAR_OPEN")
    t = run([candle("2026-08-03 10:00", 2500, 2502, 2498, 2500, "bull"),
             candle("2026-08-03 10:05", 2501, 2502, 2499, 2500),
             candle("2026-08-03 10:10", 2500, 2505, 2495, 2500)], bt_cfg=cfg)
    r = t.iloc[0]
    assert r["signal_time"] == pd.Timestamp("2026-08-03 10:00")
    assert r["entry_time"] == pd.Timestamp("2026-08-03 10:05")    # next candle, not the same one
    assert r["entry_price"] == 2501.0                             # that candle's OPEN
    assert r["exit_reason"] == "END_OF_DATA"


def test_fill_is_signal_candle_close():
    # Default execution_mode is SIGNAL_BAR_CLOSE
    t = run([candle("2026-08-03 10:00", 2500, 2502, 2498, 2500, "bull"),
             candle("2026-08-03 10:05", 2501, 2502, 2499, 2500),
             candle("2026-08-03 10:10", 2500, 2505, 2495, 2500)])
    r = t.iloc[0]
    assert r["signal_time"] == pd.Timestamp("2026-08-03 10:00")
    assert r["entry_time"] == pd.Timestamp("2026-08-03 10:00")    # same candle close
    assert r["entry_price"] == 2500.0                             # that candle's CLOSE
    assert r["exit_reason"] == "END_OF_DATA"


def test_square_off_exits_at_open():
    rows = [candle("2026-08-03 14:55", 2500, 2502, 2498, 2500, "bull")]
    for ts in ["15:00", "15:05", "15:10"]:
        rows.append(candle(f"2026-08-03 {ts}", 2500, 2505, 2495, 2500))
    rows.append(candle("2026-08-03 15:15", 2502, 2505, 2498, 2502))
    r = run(rows).iloc[0]
    assert r["exit_reason"] == "SQUARE_OFF"
    assert r["exit_price"] == 2502.0
    assert r["net_pnl"] == 16.0                                   # (2502-2500) x 8


def test_short_hits_target():
    t = run([candle("2026-08-03 10:00", 2500, 2502, 2498, 2500, "bear"),
             candle("2026-08-03 10:05", 2500, 2501, 2470, 2480),
             candle("2026-08-03 10:10", 2480, 2481, 2479, 2480)])
    r = t.iloc[0]
    assert (r["side"], r["exit_reason"], r["exit_price"]) == ("SHORT", "TARGET", 2470.0)
    assert r["net_pnl"] == 240.0                                  # (2500-2470) x 8


def test_short_disabled_by_config():
    t = run([candle("2026-08-03 10:00", 2500, 2502, 2498, 2500, "bear"),
             candle("2026-08-03 10:05", 2500, 2501, 2470, 2480)], allow_short=False)
    assert len(t) == 0


def test_costs_reduce_net_pnl():
    cfg = dataclasses.replace(CostConfig(), slippage_pct=0.0)
    t = run([candle("2026-08-03 10:00", 2500, 2502, 2498, 2500, "bull"),
             candle("2026-08-03 10:05", 2500, 2532, 2499, 2528),
             candle("2026-08-03 10:10", 2528, 2530, 2526, 2528)], cost=cfg)
    r = t.iloc[0]
    expected = leg_cost("BUY", 2500.0, 8, cfg) + leg_cost("SELL", 2530.0, 8, cfg)
    assert r["costs"] > 0
    assert r["costs"] == pytest.approx(expected, abs=0.011)
    assert r["net_pnl"] == pytest.approx(240.0 - expected, abs=0.011)


def make_trades(pnls):
    days = pd.date_range("2026-08-03", periods=len(pnls), freq="D")
    df = pd.DataFrame({"net_pnl": pnls, "gross_pnl": pnls, "costs": 0.0,
                       "slippage_cost": 0.0, "exit_time": days})
    return df, [d.date() for d in days]


def test_metrics_known_values():
    trades, days = make_trades([100.0, -50.0, 200.0, -50.0, -50.0])
    m = compute_metrics(trades, 1000.0, days)
    assert m["num_trades"] == 5
    assert m["net_pnl"] == 150.0
    assert m["return_pct"] == 15.0
    assert m["win_rate_pct"] == 40.0 and m["loss_rate_pct"] == 60.0
    assert m["profit_factor"] == 2.0                              # 300 / 150
    assert (m["avg_win"], m["avg_loss"], m["risk_reward"]) == (150.0, -50.0, 3.0)
    assert m["max_drawdown"] == 100.0                             # peak 1250 -> 1150
    assert m["max_consecutive_losses"] == 2


def test_metrics_with_no_trades():
    m = compute_metrics(pd.DataFrame(columns=["net_pnl"]), 1000.0, [])
    assert m["num_trades"] == 0 and m["net_pnl"] == 0.0


def test_database_persists_peak_gain_pct():
    from app.database.backtest_database import BacktestDatabase
    db = BacktestDatabase(path=":memory:")
    trades_df = pd.DataFrame([{
        "symbol": "NIFTY26N0924050CE",
        "side": "LONG",
        "strategy_version": "test",
        "regime": "TRENDING_UP",
        "score": 5,
        "signal_time": "2026-11-04 12:26:00",
        "entry_time": "2026-11-04 12:26:00",
        "exit_time": "2026-11-04 12:32:00",
        "quantity": 50,
        "entry_price": 79.85,
        "exit_price": 75.75,
        "stop_loss": 75.0,
        "target": 95.0,
        "exit_reason": "STOP",
        "gross_pnl": -205.0,
        "costs": 35.0,
        "slippage_cost": 5.0,
        "net_pnl": -245.0,
        "opt_type": "CE",
        "index_ltp": 23793.05,
        "peak_gain_pct": 10.08,
    }])
    run_id = db.save_run(
        symbol="NIFTY26N0924050CE",
        isin="TEST",
        date_from="2026-11-04",
        date_to="2026-11-04",
        timeframe="1m",
        strategy_version="test",
        config={},
        trades_df=trades_df,
    )
    loaded_trades = db.get_trades(run_id)
    assert len(loaded_trades) == 1
    assert "peak_gain_pct" in loaded_trades.columns
    assert loaded_trades.iloc[0]["peak_gain_pct"] == 10.08
    assert loaded_trades.iloc[0]["index_ltp"] == 23793.05


def test_backtest_daily_loss_not_offset_by_earlier_profit():
    """
    Verifies that in Backtester:
    Earlier profits do not offset daily loss limit.
    Once sum of losses from losing trades >= max_daily_loss, subsequent trades on that day are blocked.
    """
    from app.backtest.engine import Backtester
    risk_cfg = RiskConfig(capital=100_000.0, max_daily_loss=2000.0)
    bt = Backtester("TEST", StrategyConfig(), risk_cfg, ZERO, BacktestConfig())

    # Day 1:
    class DummyPos:
        side = "LONG"
        entry_price = 100.0
        quantity = 40
        regime = "TRENDING"
        score = 5
        signal_time = pd.Timestamp("2026-08-03 09:30")
        entry_time = pd.Timestamp("2026-08-03 09:30")
        stop_loss = 90.0
        target = 200.0
        entry_slippage_cost = 0.0

    bt.current_day = pd.Timestamp("2026-08-03").date()
    bt.position = DummyPos()
    bt._exit(200.0, pd.Timestamp("2026-08-03 09:45"), "TARGET", slippage=False)
    assert bt.daily_pnl == 4000.0
    assert bt.daily_loss == 0.0

    # Simulate trade 2 exit: net loss -1000
    bt.position = DummyPos()
    bt.position.entry_price = 100.0
    bt.position.quantity = 100
    bt._exit(90.0, pd.Timestamp("2026-08-03 10:15"), "STOP", slippage=False)
    assert bt.daily_pnl == 3000.0
    assert bt.daily_loss == 1000.0

    # Simulate trade 3 exit: net loss -1000
    bt.position = DummyPos()
    bt.position.entry_price = 100.0
    bt.position.quantity = 100
    bt._exit(90.0, pd.Timestamp("2026-08-03 11:15"), "STOP", slippage=False)
    assert bt.daily_pnl == 2000.0
    assert bt.daily_loss == 2000.0

    # Signal 4 arrives on same day:
    bull_candle = candle("2026-08-03 12:00", 100, 102, 98, 100, "bull")
    bt._process_candle(pd.Series(bull_candle))
    # It must NOT enter a trade because daily loss limit (2000) was hit
    assert bt.position is None
    assert bt.rejections["trading disabled for the day"] >= 1


def test_backtest_dynamic_capital_scaling():
    """
    Backtester tracks current_capital across trades and scales order quantity
    via the 20% capital-slab schedule:
    - <= ₹1,50,000:            1X (₹20,000 budget -> 200 qty @ ₹100)
    - ₹1,50,001 to ₹1,99,999:  2X (₹40,000 budget -> 400 qty @ ₹100)
    - ₹2,00,000 to ₹2,99,999:  3X (₹60,000 budget -> 600 qty @ ₹100)
    """
    from app.backtest.engine import Backtester
    rcfg = RiskConfig(capital=100_000.0, lot_size=50)
    scfg = StrategyConfig()
    bt = Backtester("TEST", scfg, rcfg, ZERO, BacktestConfig())
    assert bt.current_capital == 100_000.0

    bt.current_day = pd.Timestamp("2026-08-03").date()

    # 1. Initial trade with ₹1,00,000 capital -> 1X (20% = ₹20,000 -> 200 qty @ ₹100)
    c1 = candle("2026-08-03 09:30", 100, 105, 95, 100, "bull")
    bt._look_for_entry(pd.Series(c1))
    assert bt.position is not None
    assert bt.position.quantity == 200

    # Exit with +₹75,000 profit (price 100 -> 475, 200 * 375 = +75,000) -> capital = ₹1,75,000 (2X slab)
    bt._exit(475.0, pd.Timestamp("2026-08-03 10:00"), "TARGET", slippage=False)
    assert bt.current_capital == 175_000.0

    # Day 2 starts in 2X slab (₹1,50,001..₹1,99,999) -> 400 qty (₹40,000 budget)
    bt._start_new_day(pd.Timestamp("2026-08-04 09:15"), pd.Series(c1))
    c2_entry = candle("2026-08-04 09:30", 100, 105, 95, 100, "bull")
    bt._look_for_entry(pd.Series(c2_entry))
    assert bt.position is not None
    assert bt.position.quantity == 400

    # Exit with +₹50,000 profit (price 100 -> 225, 400 * 125 = +50,000) -> capital = ₹2,25,000 (3X slab)
    bt._exit(225.0, pd.Timestamp("2026-08-04 10:00"), "TARGET", slippage=False)
    assert bt.current_capital == 225_000.0

    # Day 3 starts in 3X slab (₹2,00,000..₹2,99,999) -> 600 qty (₹60,000 budget)
    bt._start_new_day(pd.Timestamp("2026-08-05 09:15"), pd.Series(c1))
    c3_entry = candle("2026-08-05 09:30", 100, 105, 95, 100, "bull")
    bt._look_for_entry(pd.Series(c3_entry))
    assert bt.position is not None
    assert bt.position.quantity == 600


def test_dynamic_target_and_sl_trailing_milestones():
    """
    User requirement:
    - Modify target from 30% to 45% once trade reaches 25% profit; trail SL to 15%.
    - Modify target to 60% when trade reaches 40% profit; trail SL to 30%.
    - Keep on moving target 15% higher while trades moving further to profit side; trail SL to next 15% level.
    """
    from app.backtest.engine import Backtester
    rcfg = RiskConfig(capital=100_000.0, lot_size=10, fixed_target_pct=30.0, fixed_stoploss_pct=5.0)
    scfg = StrategyConfig()
    bt = Backtester("TEST", scfg, rcfg, ZERO, BacktestConfig())
    bt.current_day = pd.Timestamp("2026-08-03").date()

    # Entry at 100. Target = 130 (30%), SL = 95 (-5%)
    c1 = candle("2026-08-03 09:30", 100, 100, 100, 100, "bull")
    bt._look_for_entry(pd.Series(c1))
    assert bt.position is not None
    p = bt.position
    assert p.entry_price == 100.0
    assert p.target == 130.0
    assert p.stop_loss == 95.0

    # 1. Price reaches 116 (+16%): SL trails to 105 (+5%), target remains 130
    c_16 = candle("2026-08-03 09:31", 100, 116, 100, 115, "neutral")
    bt._check_stop_target(pd.Series(c_16))
    assert bt.position is not None
    assert p.stop_loss == 105.0
    assert p.target == 130.0

    # 2. Price reaches 126 (+26%): Target modified to 145 (+45%), SL trails to 115 (+15%)
    c_26 = candle("2026-08-03 09:32", 115, 126, 114, 125, "neutral")
    bt._check_stop_target(pd.Series(c_26))
    assert bt.position is not None
    assert p.target == 145.0
    assert p.stop_loss == 115.0

    # 3. Price goes through 132 (+32%): does NOT exit at 130 because target is now 145!
    c_32 = candle("2026-08-03 09:33", 125, 132, 124, 131, "neutral")
    bt._check_stop_target(pd.Series(c_32))
    assert bt.position is not None
    assert p.target == 145.0

    # 4. Price reaches 141 (+41%): Target modified to 160 (+60%), SL trails to 130 (+30%)
    c_41 = candle("2026-08-03 09:34", 131, 141, 130, 140, "neutral")
    bt._check_stop_target(pd.Series(c_41))
    assert bt.position is not None
    assert p.target == 160.0
    assert p.stop_loss == 130.0

    # 5. Price reverses down to 128: hits trailing stop at 130!
    c_rev = candle("2026-08-03 09:35", 140, 140, 128, 129, "neutral")
    bt._check_stop_target(pd.Series(c_rev))
    assert bt.position is None
    assert len(bt.trades) == 1
    t = bt.trades[0]
    assert t.exit_reason == "TRAILING_STOP"
    assert t.exit_price == 130.0
    assert t.quantity == 200
    assert t.net_pnl == (130.0 - 100.0) * 200  # 6000.0


def test_trailing_sl_modify_from_minus_5_to_0_on_10pct_profit_long():
    """
    Verify user requirement:
    MODIFY SL from -5% TO 0% whenever the trade reaches 10% profit (LONG).
    """
    from app.backtest.engine import Backtester
    rcfg = RiskConfig(capital=100_000.0, lot_size=10, fixed_target_pct=30.0, fixed_stoploss_pct=5.0)
    scfg = StrategyConfig()
    bt = Backtester("TEST_LONG_10PCT", scfg, rcfg, ZERO, BacktestConfig())
    bt.current_day = pd.Timestamp("2026-08-03").date()

    # Entry at 100. Target = 130 (+30%), Initial SL = 95 (-5%)
    c1 = candle("2026-08-03 09:30", 100, 100, 100, 100, "bull")
    bt._look_for_entry(pd.Series(c1))
    assert bt.position is not None
    p = bt.position
    assert p.entry_price == 100.0
    assert p.target == 130.0
    assert p.stop_loss == 95.0

    # 1. Price reaches 110 (+10% profit): SL modifies from 95 (-5%) to 100 (0% breakeven)
    c_10 = candle("2026-08-03 09:31", 100, 110, 100, 109, "neutral")
    bt._check_stop_target(pd.Series(c_10))
    assert bt.position is not None
    assert p.stop_loss == 100.0
    assert p.target == 130.0
    assert p.trailing_active is True

    # 2. Price reverses down to 99.5: exits at 100.0 with TRAILING_STOP
    c_exit = candle("2026-08-03 09:32", 108, 108, 99.5, 100, "neutral")
    bt._check_stop_target(pd.Series(c_exit))
    assert bt.position is None
    assert len(bt.trades) == 1
    t = bt.trades[0]
    assert t.exit_reason == "TRAILING_STOP"
    assert t.exit_price == 100.0


def test_trailing_sl_modify_from_minus_5_to_0_on_10pct_profit_short():
    """
    Verify user requirement:
    MODIFY SL from -5% TO 0% whenever the trade reaches 10% profit (SHORT).
    """
    from app.backtest.engine import Backtester
    rcfg = RiskConfig(capital=100_000.0, lot_size=10, fixed_target_pct=30.0, fixed_stoploss_pct=5.0)
    scfg = StrategyConfig()
    bt = Backtester("TEST_SHORT_10PCT", scfg, rcfg, ZERO, BacktestConfig(allow_short=True))
    bt.current_day = pd.Timestamp("2026-08-03").date()

    # Entry at 100. Target = 70 (-30%), Initial SL = 105 (+5% loss, -5%)
    c1 = candle("2026-08-03 09:30", 100, 100, 100, 100, "bear")
    bt._look_for_entry(pd.Series(c1))
    assert bt.position is not None
    p = bt.position
    assert p.entry_price == 100.0
    assert p.target == 70.0
    assert p.stop_loss == 105.0

    # 1. Price drops to 90 (+10% profit): SL modifies from 105 (-5%) to 100 (0% breakeven)
    c_10 = candle("2026-08-03 09:31", 100, 100, 90, 91, "neutral")
    bt._check_stop_target(pd.Series(c_10))
    assert bt.position is not None
    assert p.stop_loss == 100.0
    assert p.target == 70.0
    assert p.trailing_active is True

    # 2. Price reverses up to 100.5: exits at 100.0 with TRAILING_STOP
    c_exit = candle("2026-08-03 09:32", 92, 100.5, 91, 100, "neutral")
    bt._check_stop_target(pd.Series(c_exit))
    assert bt.position is None
    assert len(bt.trades) == 1
    t = bt.trades[0]
    assert t.exit_reason == "TRAILING_STOP"
    assert t.exit_price == 100.0







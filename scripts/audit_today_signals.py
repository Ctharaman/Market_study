import sys
import os
sys.path.insert(0, r'C:\Market')
from dotenv import load_dotenv
load_dotenv(r'C:\Market\.env')
import json
import pandas as pd
from datetime import datetime, date
from app.gateways.angel_gateway import AngelOneGateway
import app.strategy.custom_strategy as cs
from app.strategy.custom_strategy import CustomStrategyConfig
from app.strategy.oipulse_resolver import get_live_oipulse_status

# 1. Load Strategy
with open(r'C:\Market\data\saved_strategies.json') as f:
    strats = json.load(f)
s_cfg = strats.get('Rolling+50', {})
ind_cfg = s_cfg.get('indicators', {})
risk_cfg = s_cfg.get('risk', {})
inst_cfg = s_cfg.get('instrument', {})

print("="*60)
print("TODAY'S TRADE AUDIT: 2026-11-26")
print(f"Strategy: {s_cfg.get('name')} | Timeframe: {inst_cfg.get('timeframe')}m")
print(f"Entry Window: {risk_cfg.get('entry_start')} to {risk_cfg.get('entry_end')}")
print(f"Thresholds: Long >= {ind_cfg.get('long_threshold')}, Short <= {ind_cfg.get('short_threshold')}")
print(f"OI Strength Thresholds: CE >= +{inst_cfg.get('ce_strength')}%, PE <= {inst_cfg.get('pe_strength')}%")
print("="*60)

# 2. Check Gateway & Candles
gw = AngelOneGateway()
gw.login()
df_candles = gw.fetch_historical_candles('NIFTY', '99926000', 1, date.today(), date.today())
print(f"\n1. MARKET CANDLES FETCHED: {len(df_candles) if df_candles is not None else 0} 1-min bars")
if df_candles is not None and not df_candles.empty:
    print(f"   Time Range: {df_candles.iloc[0]['timestamp']} -> {df_candles.iloc[-1]['timestamp']}")
    print(f"   Day Range: Low={df_candles['low'].min():.2f}, High={df_candles['high'].max():.2f}, Last={df_candles['close'].iloc[-1]:.2f}")

# 3. Check OI Pulse History Today
import sqlite3
con = sqlite3.connect(r'C:\Market\data\backtest.db')
df_oi = pd.read_sql("SELECT Time, LTP, Strength FROM oi_strength WHERE Date = '26-11-2026' ORDER BY id ASC", con)
print(f"\n2. OI PULSE STRENGTH RECORDS TODAY: {len(df_oi)} triggers recorded")
if not df_oi.empty:
    df_oi['str_num'] = df_oi['Strength'].str.replace('%','').astype(float)
    bearish_cnt = len(df_oi[df_oi['str_num'] <= -20])
    neutral_cnt = len(df_oi[(df_oi['str_num'] > -20) & (df_oi['str_num'] < 20)])
    bullish_cnt = len(df_oi[df_oi['str_num'] >= 20])
    print(f"   - Neutral Band (-20% to +20%): {neutral_cnt} mins ({neutral_cnt/len(df_oi)*100:.1f}%) [STANDBY - NO TRADES ALLOWED]")
    print(f"   - Bearish Regime (<= -20%):     {bearish_cnt} mins ({bearish_cnt/len(df_oi)*100:.1f}%) [PE WATCH]")
    print(f"   - Bullish Regime (>= +20%):     {bullish_cnt} mins ({bullish_cnt/len(df_oi)*100:.1f}%) [CE WATCH]")
    print(f"   - Current Strength: {df_oi.iloc[-1]['Strength']} @ {df_oi.iloc[-1]['Time']} (LTP: {df_oi.iloc[-1]['LTP']})")

# 4. Evaluate Consensus Signals on Today's Candles
custom_cfg = CustomStrategyConfig(
    name='Rolling+50',
    ema_enabled=ind_cfg.get('ema_enabled', True), ema_fast=ind_cfg.get('ema_fast', 20), ema_slow=ind_cfg.get('ema_slow', 50), ema_weight=ind_cfg.get('ema_weight', 1),
    rsi_enabled=ind_cfg.get('rsi_enabled', True), rsi_period=ind_cfg.get('rsi_period', 14), rsi_bull_low=ind_cfg.get('rsi_bull_low', 55.0),
    rsi_bull_high=ind_cfg.get('rsi_bull_high', 85.0), rsi_bear_low=ind_cfg.get('rsi_bear_low', 30.0), rsi_bear_high=ind_cfg.get('rsi_bear_high', 45.0), rsi_weight=ind_cfg.get('rsi_weight', 1),
    macd_enabled=ind_cfg.get('macd_enabled', True), macd_fast=ind_cfg.get('macd_fast', 12), macd_slow=ind_cfg.get('macd_slow', 26), macd_signal=ind_cfg.get('macd_signal', 9), macd_weight=ind_cfg.get('macd_weight', 1),
    vwap_enabled=ind_cfg.get('vwap_enabled', True), vwap_weight=ind_cfg.get('vwap_weight', 1),
    adx_enabled=ind_cfg.get('adx_enabled', True), adx_period=ind_cfg.get('adx_period', 14), adx_min=ind_cfg.get('adx_min', 20.0), adx_weight=ind_cfg.get('adx_weight', 1),
    volume_enabled=ind_cfg.get('volume_enabled', False),
    higher_high_enabled=ind_cfg.get('higher_high_enabled', True), higher_high_period=ind_cfg.get('higher_high_period', 35), higher_high_weight=ind_cfg.get('higher_high_weight', 1),
    lower_low_enabled=ind_cfg.get('lower_low_enabled', True), lower_low_period=ind_cfg.get('lower_low_period', 35), lower_low_weight=ind_cfg.get('lower_low_weight', 1),
    hma_enabled=ind_cfg.get('hma_enabled', True), hma_period=ind_cfg.get('hma_period', 100), hma_weight=ind_cfg.get('hma_weight', 1),
    supertrend_enabled=ind_cfg.get('supertrend_enabled', True), supertrend_period=ind_cfg.get('supertrend_period', 10),
    supertrend_mult_simple=ind_cfg.get('supertrend_mult_simple', 2.0), supertrend_mult_complex=ind_cfg.get('supertrend_mult_complex', 4.0),
    supertrend_weight=ind_cfg.get('supertrend_weight', 1),
    long_threshold=ind_cfg.get('long_threshold', 1), short_threshold=ind_cfg.get('short_threshold', -1),
)

if df_candles is not None and not df_candles.empty:
    df_scored = cs.calculate_custom_indicators(df_candles, custom_cfg)
    scores = []
    signals = []
    for _, r in df_scored.iterrows():
        c = cs.score_custom_row(r, custom_cfg)
        tot = sum(c.values())
        sig = cs.generate_custom_signal(r, 'NIFTY', custom_cfg)
        scores.append(tot)
        signals.append(sig.signal)
    df_scored['score'] = scores
    df_scored['signal'] = signals
    
    print("\n3. TECHNICAL INDICATORS & CONSENSUS AUDIT (NIFTY Spot 1m):")
    print("   Signal breakdown:")
    for sig_name, cnt in df_scored['signal'].value_counts().items():
        print(f"     - {sig_name}: {cnt} bars")
    print(f"   Consensus Scores Range: [{min(scores)} to {max(scores)}]")
    
    # Check bars after 09:20
    df_after_entry = df_scored[df_scored['timestamp'].dt.time >= datetime.strptime('09:20', '%H:%M').time()]
    long_bars = df_after_entry[df_after_entry['signal'] == 'LONG']
    short_bars = df_after_entry[df_after_entry['signal'] == 'SHORT']
    hold_bars = df_after_entry[df_after_entry['signal'] == 'HOLD']
    print(f"   From 09:20 onwards ({len(df_after_entry)} bars):")
    print(f"     - LONG triggers:  {len(long_bars)}")
    print(f"     - SHORT triggers: {len(short_bars)}")
    print(f"     - HOLD bars:      {len(hold_bars)}")

# 5. Database execution audit
con_live = sqlite3.connect(r'C:\Market\data\live_trading.db')
cur_live = con_live.cursor()
live_cnt_today = cur_live.execute("SELECT count(*) FROM live_trades WHERE entry_time LIKE '2026-11-26%'").fetchone()[0]
live_sessions_today = cur_live.execute("SELECT count(*) FROM live_sessions WHERE created_at LIKE '2026-11-26%'").fetchone()[0]

con_paper = sqlite3.connect(r'C:\Market\data\paper_trading.db')
cur_paper = con_paper.cursor()
paper_cnt_today = cur_paper.execute("SELECT count(*) FROM paper_trades WHERE entry_time LIKE '2026-11-26%'").fetchone()[0]

print("\n4. DATABASE & EXECUTION STATE AUDIT:")
print(f"   - Live Trades today:   {live_cnt_today}")
print(f"   - Live Sessions today: {live_sessions_today}")
print(f"   - Paper Trades today:  {paper_cnt_today}")

# Complete Project Guide — Market Algorithmic Trading Terminal

> **Project Root:** `C:\Market`  
> **Primary Live Strategy:** `Rolling+50` (NIFTY Options, OIPulse Mode, 1-minute timeframe)  
> **Supported Brokers:** Angel One SmartAPI (Master + Child Copy Trading), Kotak Securities Neo API, Upstox Pro v2

---

## 1. High-Level System Architecture

The application is a multi-studio algorithmic trading platform built in **Python + Streamlit + SQLite**, organized into clean layers:

| Layer | Key Files | Responsibility |
|---|---|---|
| **UI Studios** | `main_app.py`, `app/ui/main_app.py`, `app/ui/backtest_app.py`, `app/ui/paper_trade_app.py`, `app/ui/live_trade_app.py` | Strategy Backtesting Studio, AI Paper Trading Studio, Live Trading Terminal, Authentication & Audit UI |
| **Strategy & Signal Engine** | `app/strategy/custom_strategy.py`, `app/strategy/oipulse_resolver.py`, `app/strategy/strategy_store.py`, `app/execution/streaming_strategy_engine.py` | 14 technical indicators, weighted consensus scoring, mandatory gates, OI Pulse option contract & strike resolver |
| **Indicators** | `app/indicators/*.py` (EMA, RSI, MACD, VWAP, ATR, ADX, Volume, Bollinger, Stochastic, OBV, Swing HH/LL, HMA, Supertrend, Regime) | Pure candle-level technical indicator calculations |
| **Risk & Execution** | `app/risk/risk_engine.py`, `app/risk/stop_loss.py`, `app/risk/position_sizing.py`, `app/execution/live_trade_engine.py`, `app/backtest/engine.py` | Capital scaling, daily loss cap, consecutive loss cap, snooze cooldown, milestone trailing SL/Target |
| **Broker Gateways** | `app/gateways/angel_gateway.py`, `app/gateways/kotak_gateway.py`, `app/gateways/upstox_gateway.py`, `app/gateways/base_gateway.py` | 2FA TOTP login, Market/SL/Target/GTT OCO/ROBO orders, dynamic order modification, Angel One Child Copy Trading |
| **Notifications** | `app/notification/whatsapp_notifier.py` | Asynchronous WhatsApp alerts (Local Desktop App, CallMeBot, Twilio, Webhook) for every trade event |
| **Persistence & Monitoring** | `app/database/live_database.py`, `paper_database.py`, `backtest_database.py`, `app/monitoring/audit_logger.py`, `terminal_heartbeat.py` | Trade/order/session SQLite DBs, OI Pulse SQLite (`data/backtest.db`), audit logs (`logs/audit.jsonl`), heartbeats |

---

## 2. End-to-End Execution Pipeline (How a Live Trade Works)

```
Market Open Check (09:15–15:30 IST) & Date Match Check (start_date == end_date == today)
        │
        ▼
Risk Gates: Snooze (5m) │ Max Open Positions (3) │ Max Consec Losses (3) │ Max Daily Loss (₹2,000 × mult) │ Entry Window (09:20–15:00)
        │
        ▼
OI Pulse 10-Step Mode: Read Live OI Strength → Must break > +20% (CE) or < -20% (PE)
        │
        ▼
Option Strike & Expiry Resolution: Bound + Weekday/Expiry Adjustment → Validate NSE Option Contract
        │
        ▼
Signal-Bar Close Gate: Wait for newly completed 1m candle close (never mid-candle for entries)
        │
        ▼
14-Indicator Consensus Scoring + Mandatory Gates (Volume / Higher High / Lower Low)
        │
        ▼
Option Long Score Gate: Strictly requires Signal == "LONG" AND Total Score > +6 (i.e. ≥ +7)
        │
        ▼
Order Placement: Master Order (Entry + SL + Target via ROBO / GTT OCO / NRML) + Parallel Copy to Sankar (Child 1)
        │
        ▼
Instant WhatsApp Entry Alert + Active 2-Second Tick Monitoring Loop
        │
        ▼
Dynamic Milestone Trailing SL & Target (+10%, +15%, +25%, +40%, +55%...) → Broker Modify + Instant WhatsApp SL/Target Alert
        │
        ▼
3-Minute Periodic WhatsApp Update while trade remains open
        │
        ▼
Exit (Target / Stop Loss / Trailing Stop / 15:15 Square-Off / Broker Sync / Manual) → Cancel OCO/SL/Target → Exit Master & Child → WhatsApp Exit Alert → Start 5-Min Snooze
```

---

## 3. Every Condition Applied in the Project (Detailed Explanation)

### Condition 1: Date, Market Hours & Session Window Guards
Applied in `app/ui/live_trade_app.py`:
1. **Current Date Validation:** Strategy `start_date` and `end_date` must both equal today's date (`YYYY-MM-DD`) before `Execute Live Trade` can start.
2. **NSE/BSE Market Hours (`check_market_trading_hours`):** Monday–Friday, strictly **09:15:00 to 15:30:00 IST**. Weekends, pre-market, and post-market are blocked.
3. **Strategy Entry Window (`risk_cfg`):**
   - `entry_start`: **09:20 IST** (avoids opening 5-minute volatility).
   - `entry_end`: **15:00 IST** (no new entries after 15:00).
4. **Mandatory Auto Square-Off (`square_off_time`):** **15:15 IST** (or market close 15:30). Automatically triggers `emergency_square_off_all()`, closes open trades, sends WhatsApp exit & disconnected alerts, and returns the terminal to Standby.

---

### Condition 2: OI Pulse Mode (10-Step Dynamic Option Contract Selection)
Applied in `app/strategy/oipulse_resolver.py` and `app/ui/live_trade_app.py`:
1. **Step 1 — Neutral Band Block:** Reads real-time OI Strength (`oi_strength`).
   - Default thresholds in `Rolling+50`: `ce_strength = +20%`, `pe_strength = -20%`.
   - If `-20% <= strength <= +20%` → **Standby (Neutral Band)**. Trade entry is strictly blocked, and the raw underlying index (`NIFTY`, `BANKNIFTY`, etc.) is **never** traded directly.
   - If `strength > +20%` → Option Type = **`CE` (Call)**.
   - If `strength < -20%` → Option Type = **`PE` (Put)**.
2. **Step 2 — Strike Calculation Formula:**
   - Strike step: `50` for NIFTY/FINNIFTY, `100` for BANKNIFTY/SENSEX, `25` for MIDCPNIFTY.
   - Lower bound:
     ```python
     previous_bound = ((int(LTP) - 1) // step) * step + 1
     ```
   - Weekday / Expiry Adjustment (`WEEKDAY_ADJUSTMENTS`):
     | Day | Adjustment |
     |---|---|
     | Wednesday | `+350` |
     | Thursday | `+250` |
     | Friday | `+150` |
     | Monday | `0` |
     | Tuesday / Expiry Day (incl. holiday-preponed Monday expiry) | `-100` |
   - Final Strike:
     - **CE:** `strike = previous_bound + adjustment - 1`
     - **PE:** `strike = previous_bound - adjustment - 1`
3. **Step 3 — Expiry Resolution & Holiday Preponement (`is_nifty_expiry_day`, `resolve_nearest_expiry_date`):**
   - Weekly NIFTY/FINNIFTY expiry is **Tuesday** (SENSEX is **Thursday**).
   - If Tuesday is in `NSE_HOLIDAYS_2026`, expiry automatically prepones to **Monday**, and Monday uses the `-100` Expiry adjustment.
4. **Step 4 — Contract Symbol Validation & Strike Lock:**
   - Validates constructed contract symbol (e.g., `NIFTY26D0126000PE` → Angel format `NIFTY01DEC2626000PE`).
   - **Strike Rotation Lock:** Once an active trade is open, strike rotation is frozen on the active traded contract until the trade exits.

---

### Condition 3: Signal-Bar Close Entry Rule
Applied in `app/ui/paper_trade_app.py` (`should_evaluate_signal_bar_close`) and `app/ui/live_trade_app.py`:
- New trade entries are evaluated **strictly once per newly closed candle** (1-minute candle close in `Rolling+50`).
- Incomplete / currently forming candles are ignored for signal entry to prevent intra-bar repainting or premature triggers.
- Meanwhile, **exits, peak gain tracking, and milestone trailing SL/Target updates** run continuously every **2 seconds** on live LTP ticks.

---

### Condition 4: All 14 Technical Indicators, Scoring Rules & Mandatory Gates
Defined in `app/strategy/custom_strategy.py` (`score_custom_row` & `generate_custom_signal`). Each enabled indicator adds `+weight` (bullish), `-weight` (bearish), or `0` (neutral).

| # | Indicator | Bullish Condition (`+weight`) | Bearish Condition (`-weight`) | Active in `Rolling+50`? |
|---|---|---|---|---|
| 1 | **EMA Crossover** | `EMA(fast) > EMA(slow)` | `EMA(fast) < EMA(slow)` | **Yes** (`20 / 50`, wt `1`) |
| 2 | **RSI Band** | `rsi_bull_low <= RSI <= rsi_bull_high` | `rsi_bear_low <= RSI <= rsi_bear_high` | **Yes** (`14`, Bull `55–85`, Bear `30–45`, wt `1`) |
| 3 | **MACD Histogram** | `macd_hist > 0` | `macd_hist < 0` | **Yes** (`12, 26, 9`, wt `1`) |
| 4 | **VWAP** | `close > VWAP` | `close < VWAP` | **Yes** (wt `1`) |
| 5 | **ATR** | Used for volatility sizing (weight `0`) | — | No |
| 6 | **ADX + DI** | `ADX >= adx_min` AND `+DI > -DI` | `ADX >= adx_min` AND `-DI > +DI` | **Yes** (`14`, min `20`, wt `1`) |
| 7 | **Volume Confirmation** | Consecutive `k` bullish closes with `vol_ratio >= min` (or rising volume & mean `>= min` above floor) | Consecutive `k` bearish closes with volume confirmation | No (off in `Rolling+50`) |
| 8 | **Bollinger Bands** | `bb_mid < close <= bb_upper` | `bb_lower <= close < bb_mid` | No |
| 9 | **Stochastic** | `low <= %K <= high` AND `%K > %D` | `low <= %K <= high` AND `%K < %D` | No |
| 10 | **OBV** | `OBV > OBV_MA` | `OBV < OBV_MA` | No |
| 11 | **Higher High (Swing)** | Current candle `high > previous N-bar swing high` (`+wt`, else `0`) | — | **Yes** (`35` bars, wt `1`) |
| 12 | **Lower Low (Swing)** | — | Current candle `low < previous N-bar swing low` (`-wt`, else `0`) | **Yes** (`35` bars, wt `1`) |
| 13 | **HMA (Hull MA)** | `close > HMA(period)` | `close < HMA(period)` | **Yes** (`100`, wt `1`) |
| 14 | **Dual Supertrend (AND)** | `close > ST(10, 2)` **AND** `close > ST(10, 4)` | `close < ST(10, 2)` **AND** `close < ST(10, 4)` | **Yes** (`(10,2)` & `(10,4)`, wt `1`) |

#### Mandatory Hard Gates (Override Score → `HOLD` if not met)
1. **Volume Gate (when `volume_enabled=True`):** LONG requires `volume_trend_bullish == True`; SHORT requires `volume_trend_bearish == True`. Resets per trading day so overnight candles never bleed.
2. **Higher High Gate (when `higher_high_enabled=True`):** LONG requires `higher_high == True` (current high broke above prior 35-bar high). If `lower_low_enabled=False`, also blocks SHORT.
3. **Lower Low Gate (when `lower_low_enabled=True`):** SHORT requires `lower_low == True` (current low broke below prior 35-bar low). If `higher_high_enabled=False`, also blocks LONG.

#### Option Long Score Gate (`is_option_long_signal_valid` in `live_trade_app.py`)
- In OIPulse Mode (and CE/PE option buying), **every CE or PE Long (BUY) entry strictly requires:**
  - `latest_signal == "LONG"` (never `SHORT` or `HOLD`), **AND**
  - `Total Score > +6` (i.e., **≥ +7**) and `>= long_threshold`.
  - In `Rolling+50` (8 active bullish indicators max `+8` pts: EMA, RSI, MACD, VWAP, ADX, Higher High, HMA, Supertrend), at least **7 out of 8 bullish indicators** must align simultaneously!

---

### Condition 5: Risk Management, Capital Scaling & Cooldown Conditions
Applied in `app/ui/live_trade_app.py`, `app/risk/risk_engine.py`, and `app/execution/live_trade_engine.py`:
1. **Dynamic Capital Multiplier:**
   - `capital_mult = max(1, int(current_capital // starting_capital))` (default baseline ₹1,00,000).
   - `effective_quantity = lot_size × capital_mult` (NIFTY lot size = `65`).
2. **Max Daily Loss Circuit Breaker:**
   - `eff_max_daily_loss = max_daily_loss × capital_mult` (default ₹2,000 × multiplier).
   - Tracks **total cumulative losing trades today** (not offset by earlier profits) OR net daily loss hitting `-eff_max_daily_loss`. Blocks all new entries for the day once hit.
3. **Max Open Positions:** Default `3` (checked against live broker open positions).
4. **Max Consecutive Losses:** Default `3` losing trades in a day blocks further entries.
5. **Post-Exit Snooze Cooldown (`compute_live_snooze_state`):**
   - Default **`5 minutes`** after any closed trade exit (checks both session state and live SQLite DB using `max()` across today's exit timestamps). Blocks new entries until countdown reaches `00m 00s`.

---

### Condition 6: Order Placement, RMS Compliance & Angel One Copy Trading
Applied in `app/gateways/angel_gateway.py` and `app/gateways/kotak_gateway.py`:
1. **Initial Levels (`Rolling+50`):**
   - **Target:** `+30%` above entry (`entry_price * 1.30`)
   - **Stop Loss:** `-5%` below entry (`entry_price * 0.95`)
   - All prices rounded to NSE **`0.05`** tick size.
2. **Exchange F&O RMS Compliance:**
   - For Options (`NFO` / `BFO`), Stop-Loss orders use **`STOPLOSS_LIMIT`** (`SL` in Kotak) with a **2% limit buffer** (`SL * 0.98` for SELL exits, `SL * 1.02` for BUY exits) because exchanges disallow `SL-M` on options.
3. **Broker Execution Modes:**
   - **Angel One `BO` (ROBO Single Bracket Order):** Sends Entry + SL points + Target points in one ROBO order (`variety="ROBO"`, `producttype="BO"`). Dynamic modifications resolve and modify the active ROBO SL/Target child legs.
   - **Angel One `CF` (Carry Forward) / `INTRADAY`:** Places Market entry order, then immediately creates a single **GTT OCO** (`gttType="OCO"`) rule carrying both SL & Target (with automatic fallback to separate SL-Limit + Target Limit orders if GTT OCO fails).
   - **Kotak Neo (`NRML` / `MIS`):** Places Market entry order + automated `SL` Stop-Loss order + `L` Target Limit order; forces IPv4 (`AF_INET`) for Kotak static IP whitelisting compatibility.
4. **Angel One Parallel Copy Trading (Child Account 1 — `SANKAR DEVILAKSHMI`, `S51865338`):**
   - Enabled via `ANGEL_COPY_ENABLED=TRUE` and `ANGEL_CHILD1_*` credentials in `.env`.
   - Mirrors entries in **both `BO` (ROBO) and `CF`/`MIS` (Market + GTT OCO) modes**, scales quantity by `ANGEL_CHILD1_QTY_MULTIPLIER`, mirrors GTT OCO and ROBO SL/Target modifications, and mirrors exits/emergency square-offs.
   - Strictly validates Angel One API responses (never silently treats `AG7002` or rejected responses as filled) and surfaces any child rejection in logs and the sidebar UI.
   - **Static IP Header (`X-ClientPublicIP`):** Configured via `ANGEL_CLIENT_PUBLIC_IP` (and optional `ANGEL_CHILD1_PUBLIC_IP`) in `.env`; must match the whitelisted static IP registered on Angel One SmartAPI portal for both Master and Child API apps.

---

### Condition 7: Milestone Protection & Dynamic SL / Target Trailing
Applied identically across `live_trade_app.py`, `live_trade_engine.py`, `paper_trade_app.py`, and `backtest/engine.py`:

| Peak / Close Profit Reached | New Stop Loss (vs Entry) | New Target (vs Entry) | Behavior |
|---|---|---|---|
| **Entry (0%)** | `-5%` | `+30%` | Initial bracket / OCO protection |
| **≥ +10% Profit** | **`0%` (Breakeven)** | `+30%` (unchanged) | Eliminates downside risk |
| **≥ +15% Profit** | **`+5%` Profit Locked** | `+30%` (unchanged) | Locks in guaranteed gain |
| **≥ +25% Profit** | **`+15%` Profit Locked** | **`+45%`** | Expands target & trails SL |
| **≥ +40% Profit** | **`+30%` Profit Locked** | **`+60%`** | Continues +15% ladder |
| **Every +15% above 25%** (`25 + 15n`) | **`15 + 15n %`** | **`45 + 15n %`** | Unbounded profit runner |

- **Broker Sync:** Immediately modifies the active Angel One GTT OCO rule (Master + Child), Angel One ROBO leg (Master + Child), or Kotak Neo pending SL/Target orders (checking `SL < LTP < Target` for LONG trades before modifying OCO to avoid broker rejection).
- **WhatsApp Alert:** Immediately sends a formatted SL / Target Update WhatsApp alert showing `Old SL ➔ New SL`, `Old Target ➔ New Target`, Entry Price, Current LTP, Peak Gain %, Trigger Milestone, and Broker Sync status (deduplicated so each level notifies once).

---

### Condition 8: Exit & Broker Reconciliation Conditions
1. **Real-Time Exit Triggers (2-second loop):**
   - `SQUARE_OFF`: Clock reaches `15:15 IST` (or candle timestamp ≥ `15:15`).
   - `TARGET`: Live LTP ≥ Target (LONG) or ≤ Target (SHORT).
   - `STOP_LOSS` / `TRAILING_STOP`: Live LTP ≤ SL (LONG) or ≥ SL (SHORT); labeled `TRAILING_STOP` if trailing was activated or SL ≥ Entry (LONG).
   - Cancels pending Master & Child OCO/SL/Target orders with proper contract `symbol`, places opposing Market exit order on Master & Child, closes DB trade, sends WhatsApp exit alert, and starts the 5-minute snooze timer.
2. **Broker Position Reconciliation:**
   - After a **60-second grace period** from trade entry (allowing broker fill propagation), compares DB open trade against `gw.get_positions()`.
   - If the position is absent for **3 consecutive refresh cycles**, marks the trade closed (deriving `STOP_LOSS`, `TARGET`, or `MANUAL_SQUARE_OFF` from LTP vs SL/Target) and dispatches a WhatsApp exit alert.

---

### Condition 9: WhatsApp Alerting Conditions (Angel One, Kotak Neo & Upstox)
Configured via `.env` (`WHATSAPP_ENABLED`, `WHATSAPP_PHONE`, `WHATSAPP_PROVIDER=local_desktop|callmebot|twilio|webhook`) and sidebar controls. All alerts run on background daemon threads so they never delay order execution:
1. **Live Trade Connected** (with prior Standby window & duration)
2. **Live Trade Disconnected / Standby** (manual stop, broker disconnect, 15:15 square-off, or 15:30 market close)
3. **Trade Entry Triggered** (Broker, Strategy, Contract, Qty, Entry, SL, Target, Score, Index LTP, Product, Order ID)
4. **SL Update & Target Update** (instant alert whenever SL and/or Target moves at +10%, +15%, +25%, +40%, etc.)
5. **3-Minute Periodic Progress Update** (LTP, Unrealized P&L, Peak Gain, Active SL/Target, Duration Open)
6. **Trade Exit Completed** (Target, SL, Trailing Stop, Square-Off, Broker-Reconciled Exit, Manual Force Square-Off)
7. **Emergency Square-Off Alert**
8. **On-Demand Test Alert & Standby/Session Report**

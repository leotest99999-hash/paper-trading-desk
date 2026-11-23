# Master Blueprint: Autonomous Crypto Trading Bot & Visual Dashboard
**Powered by Gemini 4 Argon + Free Public WebSockets + Paper Trading & Backtest Engine**

---

## 1. Executive Summary & Objective
Build a production-grade, 100% autonomous cryptocurrency trading bot in Python with a real-time web dashboard and built-in historical backtester.
* **Primary Phase:** Zero-risk simulation (Paper Trading) using a virtual $1,000 USDT balance.
* **Instant Pre-Warming & Backtesting:** Pulls 500 historical candles via Binance's free REST API on startup so EMA-200, EMA-21, ADX-14, and VWAP are immediately warm at second zero, and includes a 1-click historical backtest engine.
* **Realistic Emulation:** Automatically accounts for simulated **0.075% exchange fees** (0.15% round-trip) and configurable slippage so performance matches live exchange conditions 1:1.
* **Hands-Free Autonomy:** Fully automated closed-candle signal detection, multi-factor alpha filtering, AI trade validation, volatility-adjusted execution, partial scale-outs, Chandelier trailing stops, and hard stop-loss triggers.
* **Secondary Phase (Future):** Seamless toggle to live exchange execution (Binance/Bybit API keys with **withdrawals disabled**) once multi-day paper tests prove consistent profitability.

---

## 2. System Architecture & Component Breakdown

```
Downloads/CryptoBot/
├── .env                 # Stores GEMINI_API_KEY (never commit to git)
├── requirements.txt     # Python dependencies
├── start.bat            # One-click Windows launcher (starts backend + dashboard)
├── config.py            # Bot settings (pairs, risk limits, EMA/ADX/ATR settings, ports)
├── bot.py               # Main daemon: REST pre-warming, WebSocket watchdog, tick & candle loop
├── indicators.py        # High-speed math: EMA-9/21/200, ADX-14 (+DI/-DI/slope), ATR-14, RSI-14, VWAP, RVOL-20, Backtester
├── portfolio.py         # Virtual wallet: risk-adjusted sizing, partial scale-out, trailing stops, fees, circuit breaker
├── ai_agent.py          # Gemini 4 Argon caller: regime check + trade validation with quantitative fallback
├── server.py            # FastAPI local server: pushes real-time SSE updates + backtest/control REST endpoints
├── test_bot.py          # Automated verification suite for indicators, portfolio math, and API
└── static/
    └── index.html       # Institutional dark-mode dashboard (TradingView chart, backtester, Argon 4 terminal, HUD)
```

---

## 3. Real-Time Market Data Stream & Pre-Warming (100% Free)
* **Startup Pre-Warming:** Fetches 500 historical candles from `https://api.binance.com/api/v3/klines` (with automatic fallback to `api.binance.us` / mirror endpoints or synthetic seed if geo-restricted) so all indicators (including EMA-200) are ready immediately.
* **Live Feed Source:** Public Binance WebSocket (No API key, zero cost, sub-second latency).
* **Endpoints:** `wss://stream.binance.com:9443/ws/<symbol>@kline_<interval>` (supports `ETHUSDT`, `BTCUSDT`, `SOLUSDT` on `5m` or `1m` timeframes).
* **Connection Resilience:**
  * Uses an asynchronous background watchdog loop.
  * If the socket drops or errors, it reconnects automatically with exponential backoff (1s, 2s, 4s, max 10s) to prevent freezes.

---

## 4. The Quantitative Trading Edge (Upgraded Alpha Rules)

### A. The Multi-Factor Signal Engine (Closed-Candle Confirmation)
To eliminate intra-candle whipsaws, entry signals are evaluated **strictly on closed candles (`kline.x == True`)**, while Stop-Loss, Take-Profit, and Trailing Stops execute on **every real-time sub-second tick**.

1. **Primary Trigger — 9 / 21 EMA Crossover:**
   * *Bullish Signal (LONG):* 9 EMA crosses **above** 21 EMA (or pulls back within `0.5 * ATR` of 9 EMA in an active cross).
   * *Bearish Signal (SHORT):* 9 EMA crosses **below** 21 EMA.
2. **Macro Trend & Institutional Value Filter (200 EMA + Rolling VWAP):**
   * *Longs:* Allowed when `Close > EMA_200` OR (`Close > VWAP` with rising `EMA_200` slope).
   * *Shorts:* Allowed when `Close < EMA_200` OR (`Close < VWAP` with falling `EMA_200` slope).
3. **Upgraded "Do Nothing" Chop Filter (ADX-14 + Directional Index + Slope):**
   * If `ADX < 22`: Market is flat and choppy. **The bot enters NO trades.**
   * If `ADX >= 22` and (`ADX >= 25` OR `ADX_slope > 0`): Trend strength is confirmed.
   * *Directional Alignment:* Longs require `+DI > -DI`; Shorts require `-DI > +DI`.
4. **Relative Volume (`RVOL-20`) & RSI-14 Guardrails:**
   * *Volume Confirmation:* Signal candle (or max of last 3 candles) requires `RVOL >= 1.15x` of the 20-period volume SMA.
   * *RSI Guardrails:* Longs require `45 <= RSI_14 <= 68` (blocks buying exhausted tops); Shorts require `32 <= RSI_14 <= 55` (blocks shorting oversold bottoms).

### B. True Asymmetric 1:3 Risk-to-Reward & Dynamic Exit Engine
* **Hard Stop-Loss (1R Safety Brake):** Set dynamically at entry price `-/+ 1.5 * ATR` (clamped to a minimum `0.35%` distance so `0.15%` round-trip fees never dominate the trade).
* **Primary Take-Profit Target (3R):** Set at entry price `+/- 4.5 * ATR` (**true 1:3 Risk-to-Reward ratio**).
* **Partial Scale-Out + Fee-Adjusted Breakeven Stop:**
  * At **`+2.0R`** (`+/- 3.0 * ATR` in profit), automatically close **50% of the position** to bank guaranteed profit.
  * Immediately move the Stop-Loss on the remaining 50% runner to **Fee-Adjusted Breakeven (`+0.20%` beyond entry)** to cover the `0.15%` round-trip fee plus net profit.
* **Chandelier / EMA-21 Trailing Stop:**
  * Once in runner mode (`>= 2.0R`), trail the stop behind `Highest_High - 2.0 * ATR` (or `EMA_21` for tighter lock-in) to capture massive `5R+` crypto trend extensions.
* **Math Reality:**
  * 10 Trades at 1% risk per trade = 6 Losses (-6.0%) + 4 Wins (+12.0%) = **Net +6.0% Account Growth**.

---

## 5. Gemini 4 Argon Integration Protocol

Python runs 24/7 sub-second math for free. Gemini 4 Argon (`google-genai`) is queried **only** when a candidate signal passes the quantitative filters or during periodic market regime reviews.

### Request Payload to Argon 4:
```json
{
  "symbol": "ETHUSDT",
  "timeframe": "5m",
  "current_price": 2650.50,
  "signal": "BULLISH_CROSSOVER",
  "indicators": {
    "ema_9": 2648.10,
    "ema_21": 2644.80,
    "ema_200": 2610.00,
    "vwap": 2639.50,
    "adx_14": 28.4,
    "adx_slope": 1.45,
    "plus_di": 31.2,
    "minus_di": 14.8,
    "rsi_14": 58.2,
    "atr_14": 6.80,
    "atr_pct": 0.26,
    "rvol_20": 1.64
  },
  "proposed_levels": {
    "stop_loss": 2640.30,
    "scale_out_2r": 2670.90,
    "take_profit_3r": 2681.10
  },
  "last_20_candles_summary": [
    {"open": 2640, "high": 2655, "low": 2638, "close": 2650, "volume": 1420}
  ]
}
```

### Strict System Prompt & Output Schema:
Argon 4 returns strict JSON:
```json
{
  "action": "APPROVE" | "REJECT",
  "confidence": 85,
  "reason": "Strong RVOL (1.64x) breakout above VWAP and 200 EMA with rising ADX (28.4) and clean 1:3 R:R structure.",
  "recommended_stop_loss": 2640.30,
  "recommended_take_profit": 2681.10
}
```
* **Execution Gate:** Python enters the trade if `action == "APPROVE"` and `confidence >= 75`.

---

## 6. Virtual Portfolio & Institutional Risk Rules
* **Starting Capital:** $1,000.00 USDT.
* **Volatility-Adjusted Position Sizing:** Risks **1.0% of total equity ($10)** per trade based on stop distance + round-trip fees (`0.15%`), capped at max **50% of portfolio ($500)** per position.
* **Concurrence:** Max **1 open trade at a time** (prevents correlated overexposure).
* **Daily Circuit Breaker:** If portfolio drops **-3.0%** in a single UTC day, trading pauses automatically until 00:00 UTC.
* **Realistic Fee Accounting:** Every entry, partial scale-out, and final exit deducts `0.075%` exchange fee from the balance.

---

## 7. Web Dashboard UI (`static/index.html`)
* **Design:** Institutional dark-mode glassmorphic interface (Tailwind CSS + TradingView Lightweight Charts).
* **Chart:** Live candlestick bars, EMA-9 (cyan), EMA-21 (amber), EMA-200 (purple), VWAP (dotted blue), live Entry/SL/TP price lines, and Buy/Sell execution markers.
* **Live Status HUD:**
  * Total Equity, Available Cash, Realized PnL, & 24h PnL ($ and %).
  * Active Position Card (Side badge, Entry, Current Price, SL, 2R Scale-out, 3R TP, R-Multiple meter, Unrealized PnL pulse).
  * Win Rate Gauge, Profit Factor, & Total Fees Paid counter.
  * Quantitative Telemetry Bar (Live EMA spread, ADX + DI, RSI-14, ATR%, RVOL-20, VWAP status).
* **Interactive Controls & Backtester:**
  * **Best Coin Finder (Live Multi-Coin Scanner):** Ranks `ETHUSDT`, `BTCUSDT`, `SOLUSDT`, and `BNBUSDT` by a 0–100 Opportunity Score + 500-candle backtest return, with 1-click switching and optional **Auto-Switch to Best Coin** mode.
  * **Risk Mode Selector:** Switch between `Safe ($5 risk/trade)`, `Balanced ($10 risk/trade)`, and `Active ($20 risk/trade)`.
  * **Active Trade Controls:** 1-click **Lock Breakeven**, **Take 50% Profit**, and **Close Trade** buttons alongside full autopilot.
  * 1-Click **Historical Backtest Engine** (simulates the strategy on 500 historical candles and displays win rate, equity curve, and trade breakdown).
  * **Test BUY / SHORT Trade** buttons to test the full Argon 4 + execution pipeline on demand.
* **Live Feeds:**
  * Real-time Trade History Table (Time, Side, Entry, Exit, Reason, Gross PnL, Fee, Net PnL, R-Multiple).
  * "Argon 4 Thoughts" terminal box displaying AI reasoning and confidence scores in real time.

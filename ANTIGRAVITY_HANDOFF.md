# Paper Trading Desk — Full Technical & Product Handoff for Antigravity Agent

> **Date:** 2026-11-29
> **Project Root:** `C:\Users\leomu\Downloads\CryptoBot\` (symlinked to `D:\leomu\Downloads\CryptoBot\`)
> **Git HEAD:** `72c6f5c` on `master` (pushed to `https://github.com/leotest99999-hash/paper-trading-desk`)
> **Live Cloud Dashboard (Free Static Space):** `https://leotest999-paper-trading-desk.static.hf.space`
> **Hugging Face Space Page:** `https://huggingface.co/spaces/leotest999/paper-trading-desk`
> **Private Cloud State Dataset:** `leotest999/paper-trading-state` (Hugging Face private dataset)
> **Status:** 100% live in zero-cost 24/7 cloud paper incubation (`$1,000.00` paper wallet, local PC server intentionally stopped to save electricity).

---

## 1. User Preferences & Communication Style (CRITICAL)

- **User:** Leo (based in Germany, timezone CET/CEST).
- **Speaking style:** Talk like a chill dev buddy. Short, direct, plain simple English (ELI5). Avoid walls of Wall Street or DevOps jargon without explaining it simply first.
- **Decision making:** Leo explicitly asked the agent to make most technical/quant decisions while keeping him informed honestly (never oversell backtests or promise future profits).
- **Zero-cost constraint:** Leo does **not** want to pay for cloud hosting or put down a credit card, and does **not** want to leave his PC running 24/7 wasting electricity.
- **Safety / Unrelated directories — NEVER TOUCH:**
  - Do NOT delete or clean `C:\Users\leomu\hunt` or `C:\Users\leomu\hunt-chrome-backup`.
  - Local `CryptoBot` server should stay stopped unless Leo explicitly asks to run it locally.

---

## 2. Non-Negotiable Trading & Quant Rules (Locked In By Leo)

Every future modification **must** obey all 4 rules:

1. **Zero Live LLM ("AI builds the bot, never picks live trades")**
   - NEVER add LLM / Gemini / OpenAI / Claude calls into `config.py`, `risk_engine.py`, `strategies.py`, `research_lab.py`, `portfolio.py`, `bot.py`, or `cloud_tick.py`.
   - All live entries, exits, and sizing are 100% deterministic math.
   - Legacy `ai_agent.py` was permanently deleted (preserved in git backup commit `1a5376e`).
   - Zero fake/random prices on data-feed disconnects.

2. **Risk Management & Boilerplate First**
   - Reusable risk engine (`risk_engine.py`) handles position sizing, ATR stops, trailing stops, fees, slippage, and kill-switches.
   - **Long-only** across all equities & crypto (prevents catastrophic overnight gap losses on single stocks like NVDA +30% CEO news).
   - **No leverage, no Martingale / doubling down on losses.** Position size scales *down* during drawdowns.
   - **Single-stock exposure cap:** Max `25%` of account equity per stock.
   - **Daily circuit breaker:** `-3.5%` daily loss pauses new entries for the day.
   - **Global portfolio kill-switch:** `-12.0%` drawdown from peak stops all new trading automatically.
   - **No MEV / flash-loan arbitrage smart contracts.**

3. **Anti-Overfitting & Realistic Backtesting**
   - Evaluate signals **strictly on closed candles (`closed == True`)** — zero lookahead bias, zero repainting.
   - Orders execute strictly on the **next candle's Open** (`bar i` signal -> `bar i+1` open fill).
   - Bake in realistic fees (`0.075%` crypto) + slippage (`0.03%–0.05%`).
   - **Overnight gap-stop realism:** If a stock opens below the stop-loss, fill at the *actual worse open price*, never at the ideal stop level.
   - **70% in-sample / 30% untouched out-of-sample (OOS) holdout** + **4-fold walk-forward** validation + **parameter-neighbor stability** checks.
   - Grade by **Max Drawdown, Profit Factor, and risk-adjusted performance vs Buy & Hold** — never win rate alone.

4. **Mandatory Forward Paper Testing ("Incubation") & Edge-Decay Retirement**
   - No real money until the live paper portfolio proves itself over **2–4 weeks** (at least 8+ closed live trades, positive net P&L, Profit Factor >= 1.2, no kill-switch breach).
   - **Automatic bot quarantine (edge decay):** Each bot has an individual drawdown limit tied to its OOS drawdown; breaching it automatically quarantines that bot.

---

## 3. Architecture & File Map (`C:\Users\leomu\Downloads\CryptoBot\`)

| File | Purpose |
| :--- | :--- |
| `config.py` | Universe (15 symbols: 5 Crypto + 10 US Equities/ETFs), fee/slippage constants, risk profiles (`SAFE`/`BALANCED`/`ACTIVE`), paths, env vars (`DISCORD_WEBHOOK_URL`, `HF_TOKEN`, `HF_STATE_REPO`, `ADMIN_PIN`). |
| `data_vault.py` | Downloads and caches multi-year OHLCV Parquet files in `data/*.parquet`. Crypto via Binance public REST (`data-api.binance.vision` / fallbacks); US equities/ETFs via `yfinance` (`auto_adjust=True`). Explicitly sets `closed` boolean per candle. |
| `risk_engine.py` | Core execution, ATR sizing, anti-Martingale scaling, next-bar-open backtester, overnight gap-stop fills, fees/slippage, Buy & Hold benchmark, and performance metrics. |
| `strategies.py` | 3 deterministic long-only strategies (`donchian_trend`, `tsmom_trend`, `panic_reversion`), core indicators, closed-bar signal generator, and `describe_latest_bar()` for live dashboard radar & readiness %. |
| `research_lab.py` | Runs the 90-candidate tournament (15 markets x 2 timeframes x 3 strategies) using 70/30 OOS + 4-fold walk-forward + neighbor stability. Auto-rejects losers and selects the top 8 uncorrelated bots for the live roster. |
| `portfolio.py` | Multi-bot paper wallet (`$1,000` start), position tracking, trailing/hard stops, daily breaker, global `-12%` kill-switch, per-bot quarantine, JSON state persistence (`portfolio_state.json`), and optional HF dataset sync. |
| `bot.py` | Live `QuantIncubationDaemon`: manages roster, candle buffers, strict closed-bar -> next-bar-open execution, Binance WS loop (for local mode), Yahoo poller, daily 19:00 CET (`18:00 UTC`) Discord recap with auto Pass/Fail grade. |
| `cloud_tick.py` | Stateless 24/7 cloud runner executed by GitHub Actions. Restores `portfolio_state.json` + `cloud_runtime.json` from private HF dataset -> fetches fresh candles -> evaluates stops/entries/exits -> sends synchronous Discord alerts -> saves state back to private HF dataset -> builds & uploads static dashboard (`index.html`, `state.json`, `candles/*.json`) to the free HF Static Space. |
| `.github/workflows/cloud_trader.yml` | GitHub Actions workflow running `python cloud_tick.py` on cron (`*/15 * * * *`) + manual `workflow_dispatch`. Uses encrypted repo secrets `HF_TOKEN` and `DISCORD_WEBHOOK_URL`. |
| `notifier.py` | Discord Webhook notifier (reads `DISCORD_WEBHOOK_URL` from env/`.env`; never committed to git). |
| `server.py` | Local FastAPI server (`http://127.0.0.1:8000`) with SSE stream, REST API, and optional `ADMIN_PIN` guard for mutating endpoints. |
| `static/index.html` | Dual-mode dashboard (works both locally against FastAPI `/api/state` AND statically on Hugging Face Space reading `./state.json` + `./candles/<bot_id>.json` + browser Binance WS for live crypto ticks). Uses clean dark workstation styling (`IBM Plex Sans` + `IBM Plex Mono`, 1px hairlines, zero gradients/glassmorphism/emojis/em-dashes). Hides local-only action buttons in cloud static mode and displays `Paper test grade`. |
| `test_bot.py` | 7 automated `pytest` tests verifying all 4 quant rules + FastAPI endpoints + dashboard HTML. |
| `Dockerfile` / `gcp-deploy.sh` | Earlier container/GCP attempts kept for reference (not used because GCP billing is disabled and HF Docker Spaces require paid Pro). |
| `AGENTS.md` | Local repo rules and verification commands. |

---

## 4. Current Research Tournament & Active 8-Bot Roster

- **Universe (15 markets):**
  - Crypto: `BTCUSDT`, `ETHUSDT`, `SOLUSDT`, `BNBUSDT`, `XRPUSDT`
  - US Stocks / ETFs: `NVDA`, `AMD`, `TSM`, `META`, `GOOGL`, `MSFT`, `QQQ`, `SPY`, `GLD`, `SLV`
- **Tournament Outcome:** **90 candidates tested -> 66 rejected -> 24 passed -> Top 8 uncorrelated selected.**
- **Combined 8-Bot OOS Holdout Result (historical, NOT a guarantee of future profit):**
  - **8-Bot Roster:** `+56.94%` (`$1,000 -> $1,569.37`), Max Drawdown `-6.11%`
  - **Equal-Weight Buy & Hold Basket:** `-6.68%`, Max Drawdown `-34.03%`

### Active 8-Bot Roster (Frozen Parameters)
1. `META_1h_tsmom_trend` — `META 1h`, `tsmom_trend`, `{'fast_len': 12, 'slow_len': 36, 'trail_atr': 2.5}` (OOS `+6.77%`, DD `-2.06%`, PF `3.53`, WF `2/4`)
2. `GOOGL_1d_tsmom_trend` — `GOOGL 1d`, `tsmom_trend`, `{'fast_len': 12, 'slow_len': 36, 'trail_atr': 3.2}` (OOS `+19.52%`, DD `-4.11%`, PF `11.80`, WF `3/4`)
3. `SPY_1d_panic_reversion` — `SPY 1d`, `panic_reversion`, `{'dip_atr': 1.4, 'rsi_panic': 25.0}` (OOS `+2.83%`, DD `-0.46%`, PF `10.00`, WF `4/4`)
4. `ETHUSDT_1d_donchian_trend` — `ETHUSDT 1d`, `donchian_trend`, `{'breakout_len': 55, 'trail_atr': 4.0}` (OOS `+6.31%`, DD `-3.08%`, PF `5.22`, WF `4/4`)
5. `QQQ_1d_donchian_trend` — `QQQ 1d`, `donchian_trend`, `{'breakout_len': 55, 'trail_atr': 4.0}` (OOS `+5.69%`, DD `-2.69%`, PF `4.06`, WF `4/4`)
6. `BNBUSDT_1d_donchian_trend` — `BNBUSDT 1d`, `donchian_trend`, `{'breakout_len': 35, 'trail_atr': 4.0}` (OOS `+8.33%`, DD `-5.89%`, PF `6.32`, WF `3/4`)
7. `SOLUSDT_1d_donchian_trend` — `SOLUSDT 1d`, `donchian_trend`, `{'breakout_len': 55, 'trail_atr': 3.2}` (OOS `+3.74%`, DD `-3.33%`, PF `3.40`, WF `3/4`)
8. `SLV_1h_donchian_trend` — `SLV 1h`, `donchian_trend`, `{'breakout_len': 55, 'trail_atr': 3.2}` (OOS `+3.75%`, DD `-3.00%`, PF `1.83`, WF `2/4`)

---

## 5. Cloud Infrastructure & Secrets Setup (Zero Secrets In Repo)

- **GitHub Repo:** `https://github.com/leotest99999-hash/paper-trading-desk` (branch: `master`)
- **GitHub Actions Encrypted Secrets (already configured):**
  - `HF_TOKEN` — Hugging Face write token for user `leotest999`
  - `DISCORD_WEBHOOK_URL` — Leo's private Discord channel webhook
- **Hugging Face Private Dataset:** `leotest999/paper-trading-state`
  - Stores `portfolio_state.json` and `cloud_runtime.json` (tracks `acted_signal_bars`, `pending_next_open`, `last_daily_recap_day`, `event_log`).
- **Hugging Face Free Static Space:** `leotest999/paper-trading-desk`
  - Live URL: `https://leotest999-paper-trading-desk.static.hf.space` (note the `.static.hf.space` host for static SDK Spaces).
  - Read-only static mirror: no backend server, so visitors cannot place trades or mutate state.
- **Note on GitHub Actions cron cadence:** GitHub's free-tier `schedule` cron can lag under load (typically runs every few hours rather than strictly every 15 minutes). That is completely fine for `1d` and `1h` strategies; `workflow_dispatch` also works for instant manual runs.
- **Security note:** Verify `git grep` stays free of any hardcoded tokens or webhook URLs before every push. Local `.env` is gitignored.

---

## 6. Verification & Local Commands

Run from `C:\Users\leomu\Downloads\CryptoBot\`:

- **Run full automated test suite (must pass `7 passed`):**
  ```bash
  venv\Scripts\python.exe -m pytest -v
  ```
- **Re-run the 90-candidate 70/30 OOS + Walk-Forward tournament:**
  ```bash
  venv\Scripts\python.exe -c "import research_lab; research_lab.run_full_tournament()"
  ```
- **Run local dashboard (only if Leo explicitly wants local testing):**
  ```bash
  venv\Scripts\python.exe bot.py
  ```
  (Opens at `http://127.0.0.1:8000`.)
- **Verify live cloud state from CLI:**
  ```bash
  curl -s https://leotest999-paper-trading-desk.static.hf.space/state.json | head -c 500
  ```

---

## 7. Dashboard UI Constraints (Do NOT Violate)

Leo explicitly rejected generic "vibecoded" AI dashboards. Preserve the current design in `static/index.html`:
- Solid charcoal panes (`#0d0f12` / `#13161b`) with crisp `1px` hairlines — **NO** gradients, **NO** glassmorphism/backdrop blur, **NO** glowing colored borders.
- Typography: `IBM Plex Sans` + `IBM Plex Mono` (`tabular-nums`) — **NO** `Inter`, `Space Grotesk`, or italic serif accents.
- **NO** emojis in headings, **NO** em dashes (`—`), **NO** Lucide icon spam, **NO** eyebrow pills above headlines, **NO** fade-in-on-scroll or cursor beams, **NO** generic buzzword copy.
- Keep all labels in plain, beginner-friendly English.

---

## 8. Roadmap / Next Steps for Antigravity Agent

1. **Right Now (Nov 29 – mid Dec 2026): Hands-Off Paper Incubation**
   - Let GitHub Actions run automatically and watch `Paper test grade` on the dashboard & daily 19:00 Discord recaps.
   - `META 1h` was already on green light (`$629.50` vs `$610.43`) heading into Monday Nov 30 US market open (15:30 CET), so check whether it filled its first live paper trade cleanly at next-bar open and logged stops/Discord alerts properly.
   - Inspect `cloud_runtime.json` and `portfolio_state.json` from `leotest999/paper-trading-state` whenever Leo asks for a progress check.

2. **After 2–4 Weeks (Once 8+ Closed Live Paper Trades Complete): Live Audit**
   - Compare live paper win rate, Profit Factor, slippage, and Max Drawdown against the 30% OOS backtest expectations.
   - **If `FAILED` (negative net P&L, PF < 1.0, or kill-switch/quarantines firing):** Do NOT connect real money. Diagnose which bots decayed, re-run research on updated data, or retire failing setups.
   - **If `PASSED` (positive live profit, PF >= 1.2, controlled drawdown well under `-12%`):**
     - **US Stocks/ETFs lane (`META`, `GOOGL`, `QQQ`, `SPY`, `SLV`):** Integrate **Alpaca (`alpaca-py`)** — supports Germany, `$0` commission fractional shares from `$1`. First run **Alpaca Paper API (`paper=True`)** for 1–2 weeks to verify broker order fills match the simulator, then optionally allow small real capital (`€100–€300` max Leo is comfortable losing) with an explicit hard dollar cap and `LIVE_TRADING=false` by default.
     - **Crypto lane (`ETH`, `SOL`, `BNB`):** Integrate **Kraken** or **Hyperliquid** only if Leo wants real crypto execution too (respecting EU/Germany spot/MiCA rules).

3. **Optional Future Improvements (Only If Needed)**
   - If GitHub Actions cron lags too much for `1h` bots (`META 1h`, `SLV 1h`), consider triggering `workflow_dispatch` via a free external cron pinger (e.g., `cron-job.org`) every 15 minutes — still `$0`, zero credit card, zero PC power.
   - Keep `C:\Users\leomu\Desktop\Paper_Bot_Guide.txt` updated if any URLs or workflows change.

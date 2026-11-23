# Deterministic Multi-Asset Quant Lab & Paper Incubation Engine (v3.0)

## Core Rules Locked In
1. **Zero LLM in the Live Loop:** AI built the system; 100% deterministic math runs all signals, sizing, stops, and exits.
2. **Risk Boilerplate First (`risk_engine.py`):** Cash-backed ATR volatility sizing, single-stock gap exposure cap (`25%`), zero Martingale/averaging down, `-3.5%` daily circuit breaker, and `-12.0%` global portfolio kill-switch.
3. **Anti-Overfitting Backtester (`research_lab.py`):**
   - Strictly evaluates closed candles (`bar i`) and executes at **Next-Bar Open (`bar i+1`)** with realistic fees (`0.075%` crypto) + slippage (`0.03%–0.05%`) + pessimistic overnight gap-through-stop fills.
   - Only 2 free parameters per strategy (`3x3 = 9` grid points) tuned strictly on the **first 70% In-Sample** period, verified for neighbor stability, and frozen for the **untouched 30% Out-of-Sample Holdout** + **4-Fold Anchored Walk-Forward** check against **Buy & Hold**.
4. **Multi-Bot Paper Incubation & Lifecycle (`portfolio.py`, `bot.py`):**
   - Deploys the top 5 uncorrelated graduated bots across **Crypto (`ETHUSDT`, `SOLUSDT`)** and **US AI/Tech Stocks (`NVDA`, `QQQ`)**.
   - Automatically quarantines/retires any bot whose live incubation drawdown breaches `1.5x` its Out-of-Sample Max Drawdown.

## Running & Testing
- **Launch Dashboard (`http://127.0.0.1:8000`):** Run `start.bat` or `venv\Scripts\python.exe bot.py`
- **Re-run 36-Candidate Research Tournament:** `venv\Scripts\python.exe -c "import research_lab; research_lab.run_full_tournament()"`
- **Run Automated Verification Suite:** `venv\Scripts\python.exe -m pytest -v`

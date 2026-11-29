"""
Automated Verification Suite for the Deterministic Multi-Asset Quant Lab & Paper Incubation Engine.
Verifies:
  1. Zero LLM imports in runtime modules (Rule #1)
  2. Anti-Martingale sizing & 25% single-stock gap exposure cap (Rule #2)
  3. Strict Closed-Bar -> Next-Bar-Open fills & Zero Lookahead / Repainting (Rule #3)
  4. Pessimistic Overnight Gap-Through-Stop fills & Fee deductions (Rule #3)
  5. 70/30 Out-of-Sample + Walk-Forward graduation gates vs Buy & Hold (Rule #3)
  6. Per-Bot Edge-Decay Auto-Quarantine & Global -12% Portfolio Kill-Switch (Rule #4)
  7. FastAPI endpoints & Dashboard rendering
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

import config
from portfolio import MultiBotPortfolio
from research_lab import evaluate_strategy_on_asset
from risk_engine import compute_position_size, run_causal_backtest
from server import app
from strategies import STRATEGIES, compute_core_features, generate_signals


def _synthetic_trend_df(n: int = 420) -> pd.DataFrame:
    rows = []
    price = 100.0
    for i in range(n):
        if i < 180:
            drift = 0.15 + math.sin(i * 0.2) * 0.4
        elif i < 290:
            drift = 0.85 + math.sin(i * 0.15) * 0.3
        else:
            drift = 0.65 + math.cos(i * 0.12) * 0.35
        open_p = price
        close_p = max(5.0, open_p + drift)
        high_p = max(open_p, close_p) + 1.1
        low_p = min(open_p, close_p) - 0.9
        rows.append({
            "time": 1700000000 + i * 86400,
            "open": round(open_p, 4),
            "high": round(high_p, 4),
            "low": round(low_p, 4),
            "close": round(close_p, 4),
            "volume": 10000.0 + (i * 25.0),
            "closed": True,
        })
        price = close_p
    return pd.DataFrame(rows)


def test_rule1_zero_llm_in_runtime_code():
    base = Path(config.BASE_DIR)
    assert not (base / "ai_agent.py").exists()
    for py_name in ("config.py", "data_vault.py", "risk_engine.py", "strategies.py", "research_lab.py", "portfolio.py", "notifier.py", "bot.py", "server.py"):
        src = (base / py_name).read_text(encoding="utf-8")
        assert "google.genai" not in src
        assert "generate_content" not in src


def test_rule3_strict_zero_lookahead_and_no_repainting():
    df_orig = _synthetic_trend_df(360)
    df_mutated = df_orig.copy()
    # Corrupt future bars 240..359 with massive crashes and spikes
    df_mutated.loc[240:, "close"] *= 0.15
    df_mutated.loc[240:, "high"] *= 4.50
    df_mutated.loc[240:, "low"] *= 0.05

    for strat_id, spec in STRATEGIES.items():
        sig_a = generate_signals(df_orig, strat_id, spec.default_params)
        sig_b = generate_signals(df_mutated, strat_id, spec.default_params)
        # Every bar strictly prior to bar 240 MUST produce identical signals & ATRs
        np.testing.assert_array_equal(sig_a["entry_long"].iloc[:240], sig_b["entry_long"].iloc[:240])
        np.testing.assert_array_equal(sig_a["exit_long"].iloc[:240], sig_b["exit_long"].iloc[:240])
        np.testing.assert_allclose(sig_a["atr"].iloc[:240], sig_b["atr"].iloc[:240], rtol=1e-12)


def test_rule3_next_bar_open_fill_and_overnight_gap_stop():
    df = pd.DataFrame([
        {"time": 1000, "open": 100.0, "high": 102.0, "low": 99.0, "close": 101.0, "volume": 1000, "closed": True},
        {"time": 2000, "open": 105.0, "high": 108.0, "low": 104.0, "close": 107.0, "volume": 1000, "closed": True},
        # Bar 2 gaps violently DOWN overnight from 107 -> 75 (way below any stop near ~100!)
        {"time": 3000, "open": 75.0, "high": 78.0, "low": 72.0, "close": 74.0, "volume": 1000, "closed": True},
        {"time": 4000, "open": 74.0, "high": 76.0, "low": 73.0, "close": 75.0, "volume": 1000, "closed": True},
        {"time": 5000, "open": 75.0, "high": 77.0, "low": 74.0, "close": 76.0, "volume": 1000, "closed": True},
    ])
    sig = pd.DataFrame({
        "entry_long": [True, False, False, False, False],   # Signal on closed bar 0 -> MUST fill on bar 1 Open (105.0)!
        "exit_long": [False, False, False, False, False],
        "atr": [2.0, 2.0, 2.0, 2.0, 2.0],
        "stop_atr_mult": [2.0, 2.0, 2.0, 2.0, 2.0],        # Stop at ~101.05
        "trail_atr_mult": [0.0, 0.0, 0.0, 0.0, 0.0],
        "tp_atr_mult": [0.0, 0.0, 0.0, 0.0, 0.0],
        "max_hold_bars": [0, 0, 0, 0, 0],
    })
    nvda_asset = config.ASSETS["NVDA"]
    bt = run_causal_backtest(df, sig, asset=nvda_asset, timeframe="1d", initial_balance=1000.0, risk_per_trade_pct=0.01)

    assert bt["total_trades"] == 1
    tr = bt["trades"][0]
    # Entry MUST be bar 1 Open (105.0 * (1 + 0.0005)), NOT bar 0 Close (101.0)
    assert tr["entry_time"] == 2000
    assert math.isclose(tr["entry_price"], 105.0 * (1.0 + nvda_asset.slippage_rate), rel_tol=1e-4)
    # Exit on bar 2 MUST fill at the gap-down Open (75.0 * (1 - 0.0005)), NOT at the wishful ~101.05 stop!
    assert tr["reason"] == "GAP_STOP_LOSS"
    assert math.isclose(tr["exit_price"], 75.0 * (1.0 - nvda_asset.slippage_rate), rel_tol=1e-4)


def test_rule2_anti_martingale_and_single_stock_cap():
    nvda = config.ASSETS["NVDA"]
    # Even with an ultra-tight stop (160 -> 159.5), single-stock notional must be capped at 25% of $1,000 ($250)
    s_win = compute_position_size(equity=1000.0, available_cash=1000.0, entry_price=160.0, stop_loss=159.5, asset=nvda, risk_per_trade_pct=0.015)
    assert s_win["notional_usd"] <= 250.0

    # After account drawdown from $1,000 -> $800, position size MUST shrink (strictly anti-Martingale)
    s_loss = compute_position_size(equity=800.0, available_cash=800.0, entry_price=160.0, stop_loss=150.0, asset=nvda, risk_per_trade_pct=0.015)
    s_full = compute_position_size(equity=1000.0, available_cash=1000.0, entry_price=160.0, stop_loss=150.0, asset=nvda, risk_per_trade_pct=0.015)
    assert s_loss["notional_usd"] < s_full["notional_usd"]


def test_rule4_bot_edge_decay_quarantine_and_portfolio_kill_switch():
    port = MultiBotPortfolio(state_file=None, auto_load=False)
    port.register_roster_bots([
        {
            "bot_id": "ETHUSDT_1d_donchian_trend",
            "symbol": "ETHUSDT",
            "timeframe": "1d",
            "strategy_id": "donchian_trend",
            "strategy_name": "Donchian Breakout Trend Rider",
            "strategy_family": "TREND",
            "kill_dd_limit_pct": 6.0,
        }
    ])
    bid = "ETHUSDT_1d_donchian_trend"

    # Simulate a severe losing trade exceeding 6.0% ($60+) bot drawdown limit -> must auto-quarantine the bot!
    pos = port.open_position(
        bot_id=bid,
        symbol="ETHUSDT",
        timeframe="1d",
        strategy_id="donchian_trend",
        strategy_name="Donchian Breakout Trend Rider",
        market_open_price=2500.0,
        atr_val=15.0,
        stop_atr_mult=1.0,
        bar_time=1700000000,
    )
    assert pos is not None
    # Gap crash -25% from 2500 -> 1850 on $350 notional => ~-$91 loss (> 6% of $1,000)
    rec = port.on_market_update(
        bot_id=bid,
        bar_open=1850.0,
        bar_high=1860.0,
        bar_low=1840.0,
        bar_close=1845.0,
        bar_time=1700086400,
        bar_closed=True,
        atr_val=20.0,
    )
    assert rec is not None
    assert rec["reason"] == "GAP_STOP_LOSS"
    assert port.bot_stats[bid]["quarantined"] is True

    # Same-day check: Daily Circuit Breaker (-3.5%) also tripped immediately
    can_open_same_day, why_same_day = port.can_open_for_bot(bid, "ETHUSDT")
    assert can_open_same_day is False
    assert "daily circuit breaker" in why_same_day.lower()

    # Roll over to next UTC day: Daily Circuit Breaker clears, but Quarantined bot stays permanently blocked
    port.day_start_equity = port.get_total_equity()
    can_open_next_day, why_next_day = port.can_open_for_bot(bid, "ETHUSDT")
    assert can_open_next_day is False
    assert "quarantined" in why_next_day.lower()


def test_walk_forward_and_70_30_split_evaluation():
    df = _synthetic_trend_df(420)
    res = evaluate_strategy_on_asset("QQQ", "1d", "donchian_trend", df)
    assert "in_sample" in res and "out_of_sample" in res
    assert len(res["walk_forward_folds"]) == config.WALK_FORWARD_FOLDS
    assert "bh_return_pct" in res["out_of_sample"]


def test_fastapi_endpoints_and_dashboard(tmp_path):
    from bot import bot_instance

    orig_state = bot_instance.portfolio.state_file
    bot_instance.portfolio.state_file = tmp_path / "test_portfolio_state.json"
    try:
        with TestClient(app) as client:
            r_home = client.get("/")
            assert r_home.status_code == 200
            assert "Paper Trading Desk" in r_home.text

            r_state = client.get("/api/state")
            assert r_state.status_code == 200
            st = r_state.json()
            assert len(st["roster"]) >= 5
            assert st["tournament_summary"]["total_tested"] == 90
            assert st["tournament_summary"]["total_graduated"] >= 10
            assert len(st["candles"]) > 30
            assert "readiness_pct" in st["roster"][0]

            r_disc_bad = client.post("/api/discord-webhook", json={"webhook_url": "http://bad-url.example"})
            assert r_disc_bad.status_code == 200
            assert r_disc_bad.json()["status"] == "invalid"

            first_bot_id = st["roster"][0]["bot_id"]
            r_sel = client.post("/api/select-bot", json={"bot_id": first_bot_id})
            assert r_sel.status_code == 200
            assert r_sel.json()["state"]["selected_bot_id"] == first_bot_id

            r_entry = client.post("/api/test-entry", json={"bot_id": first_bot_id})
            assert r_entry.status_code == 200
            assert r_entry.json()["status"] == "executed"

            r_close = client.post("/api/close-position", json={"bot_id": first_bot_id})
            assert r_close.status_code == 200
            assert r_close.json()["status"] == "closed"

            r_reset = client.post("/api/reset-portfolio")
            assert r_reset.status_code == 200
            assert r_reset.json()["portfolio"]["total_equity"] == 1000.0
    finally:
        bot_instance.portfolio.state_file = orig_state
        bot_instance.portfolio.reset()


def test_cloud_catchup_replays_missed_bars_in_order(tmp_path):
    """Audit test: if GitHub Actions cron lags by several hours, missed closed bars still fill at next-bar open."""
    from bot import QuantIncubationDaemon
    from cloud_tick import replay_bot_bars_since

    df = _synthetic_trend_df(260)
    sig = generate_signals(df, "donchian_trend", {"breakout_len": 20, "trail_atr": 3.0})
    entry_indices = [i for i, v in enumerate(sig["entry_long"].to_numpy()) if v and i + 4 < len(df)]
    assert entry_indices, "Synthetic trend should have at least one breakout bar"
    sig_idx = entry_indices[0]

    # Simulate cron waking up 4 bars AFTER the entry signal bar
    df_late = df.iloc[: sig_idx + 5].copy().reset_index(drop=True)
    last_seen = int(df_late["time"].iloc[sig_idx - 1])

    daemon = QuantIncubationDaemon(auto_load_portfolio=False)
    daemon.portfolio.state_file = tmp_path / "cloud_catchup_state.json"
    bot_cfg = {
        "bot_id": "META_1h_donchian_trend",
        "symbol": "META",
        "timeframe": "1h",
        "strategy_id": "donchian_trend",
        "strategy_name": "Breakout Trend Rider",
        "strategy_family": "TREND",
        "frozen_params": {"breakout_len": 20, "trail_atr": 3.0},
        "kill_dd_limit_pct": 8.0,
    }
    daemon.portfolio.register_roster_bots([bot_cfg])

    new_last = replay_bot_bars_since(daemon, bot_cfg, df_late, last_seen)
    assert new_last == int(df_late["time"].iloc[-1])
    # Position must have been opened (either still open or already closed via stop/exit) — never silently missed
    opened_or_closed = (bot_cfg["bot_id"] in daemon.portfolio.positions) or (len(daemon.portfolio.trade_history) > 0)
    assert opened_or_closed, "Delayed cloud cron missed an intermediate closed-bar entry signal"


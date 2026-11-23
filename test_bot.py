"""
Automated Verification Suite for Argon 4 Crypto Trading Bot.
Tests indicators, plain-English explanations, 1:3 R:R math, AI level sanitization,
fee deductions, partial scale-out, trailing stops, multi-coin scanner, and FastAPI endpoints.
"""
from __future__ import annotations

import math
from fastapi.testclient import TestClient

import config
from ai_agent import ArgonAIAgent
from indicators import calculate_trade_levels, compute_indicators, evaluate_row_signal, run_backtest
from portfolio import VirtualPortfolio
from server import app


def _make_sample_candles(n: int = 250) -> list[dict]:
    candles = []
    price = 2500.0
    for i in range(n):
        drift = math.sin(i * 0.1) * 8.0 + (1.5 if i > 180 else 0.2)
        open_p = price
        close_p = open_p + drift
        high_p = max(open_p, close_p) + 6.0
        low_p = min(open_p, close_p) - 6.0
        vol = 1000.0 + (800.0 if i > 200 else 100.0)
        candles.append({
            "time": 1700000000 + i * 300,
            "open": round(open_p, 2),
            "high": round(high_p, 2),
            "low": round(low_p, 2),
            "close": round(close_p, 2),
            "volume": round(vol, 2),
            "closed": True,
        })
        price = close_p
    return candles


def test_1_to_3_risk_reward_math():
    levels_long = calculate_trade_levels(entry_price=2500.0, atr_val=10.0, side="LONG")
    assert math.isclose(levels_long["risk_distance"], 15.0, rel_tol=1e-4)
    assert math.isclose(levels_long["stop_loss"], 2485.0, rel_tol=1e-4)
    assert math.isclose(levels_long["scale_out_2r"], 2530.0, rel_tol=1e-4)
    assert math.isclose(levels_long["take_profit_3r"], 2545.0, rel_tol=1e-4)
    assert math.isclose(levels_long["reward_to_risk"], 3.0, rel_tol=1e-4)

    levels_short = calculate_trade_levels(entry_price=2500.0, atr_val=10.0, side="SHORT")
    assert math.isclose(levels_short["stop_loss"], 2515.0, rel_tol=1e-4)
    assert math.isclose(levels_short["scale_out_2r"], 2470.0, rel_tol=1e-4)
    assert math.isclose(levels_short["take_profit_3r"], 2455.0, rel_tol=1e-4)


def test_indicators_plain_english_and_backtest():
    candles = _make_sample_candles(260)
    df = compute_indicators(candles)
    assert len(df) == 260
    for col in ("ema_9", "ema_21", "ema_200", "atr_14", "adx_14", "plus_di", "minus_di", "rsi_14", "vwap", "rvol_20", "last_cross_time"):
        assert col in df.columns
        assert not df[col].isna().any()

    sig = evaluate_row_signal(df, idx=-1)
    assert "signal" in sig
    assert "headline" in sig and len(sig["headline"]) > 5
    assert "plain_english" in sig and len(sig["plain_english"]) > 10
    assert "opportunity_score" in sig and 0 <= sig["opportunity_score"] <= 100
    assert len(sig["checklist_details"]) == 6

    bt = run_backtest(candles, initial_balance=1000.0)
    assert "total_trades" in bt
    assert "final_equity" in bt
    assert len(bt["equity_curve"]) > 0


def test_portfolio_lifecycle_fees_and_scale_out():
    port = VirtualPortfolio(state_file=None, auto_load=False)
    assert port.get_total_equity() == 1000.0

    # Test invalid AI stop_loss (e.g., above entry for a LONG trade) gets sanitized automatically
    pos = port.open_position(
        symbol="ETHUSDT",
        side="LONG",
        market_price=2500.0,
        atr_val=10.0,
        candle_time=1700000000,
        stop_loss=2600.0,  # Invalid for LONG -> must be replaced by valid stop below 2500
    )
    assert pos is not None
    assert pos["stop_loss"] < pos["entry_price"]
    assert pos["scale_out_2r"] > pos["entry_price"]
    assert pos["take_profit_3r"] > pos["scale_out_2r"]

    expected_entry_fee = pos["initial_notional"] * config.EXCHANGE_FEE_RATE
    assert math.isclose(port.total_fees_paid, expected_entry_fee, rel_tol=1e-3)

    # Symbol-scoped markers check
    eth_summary = port.get_summary(active_symbol="ETHUSDT")
    btc_summary = port.get_summary(active_symbol="BTCUSDT")
    assert len(eth_summary["chart_markers"]) == 1
    assert len(btc_summary["chart_markers"]) == 0

    # Tick at +2R scale-out price -> should close 50% and move stop_loss >= breakeven_stop
    scale_2r_price = pos["scale_out_2r"] + 0.5
    closed = port.on_price_tick(price=scale_2r_price, atr_val=10.0, ema_21=2510.0, candle_time=1700000300)
    assert closed is None
    assert port.position is not None
    assert port.position["scaled_out"] is True
    assert port.position["banked_pnl"] > 0
    assert port.position["stop_loss"] >= port.position["breakeven_stop"]
    assert math.isclose(port.position["qty"], pos["initial_qty"] * 0.5, rel_tol=1e-4)

    # Tick at +3R take-profit -> should close remaining 50% runner with net profit
    tp_3r_price = pos["take_profit_3r"] + 1.0
    closed_final = port.on_price_tick(price=tp_3r_price, atr_val=10.0, ema_21=2520.0, candle_time=1700000600)
    assert closed_final is not None
    assert closed_final["reason"] == "TAKE_PROFIT_3R"
    assert "Profit Goal" in closed_final["reason_plain"]
    assert closed_final["net_pnl"] > 0
    assert port.position is None
    assert port.get_total_equity() > 1000.0


def test_manual_breakeven_and_scale_controls():
    port = VirtualPortfolio(state_file=None, auto_load=False)
    pos = port.open_position(symbol="SOLUSDT", side="SHORT", market_price=180.0, atr_val=1.5, candle_time=1700000000)
    assert pos is not None
    initial_sl = pos["stop_loss"]

    updated = port.move_stop_to_breakeven()
    assert updated is not None
    assert updated["stop_loss"] <= updated["breakeven_stop"]
    assert updated["stop_loss"] < initial_sl

    scaled = port.manual_scale_out_half(market_price=177.0, candle_time=1700000300)
    assert scaled is not None
    assert scaled["scaled_out"] is True
    assert math.isclose(scaled["qty"], pos["initial_qty"] * 0.5, rel_tol=1e-4)


def test_ai_agent_strict_schema():
    agent = ArgonAIAgent()
    candles = _make_sample_candles(60)
    df = compute_indicators(candles)
    sig = evaluate_row_signal(df, idx=-1)
    decision = agent.validate_trade("ETHUSDT", "5m", sig, candles)
    assert decision["action"] in ("APPROVE", "REJECT")
    assert 0 <= decision["confidence"] <= 100
    assert isinstance(decision["reason"], str) and len(decision["reason"]) > 10
    assert decision["recommended_stop_loss"] > 0
    assert decision["recommended_take_profit"] > 0


def test_fastapi_endpoints(tmp_path):
    from bot import bot_instance
    orig_state_file = bot_instance.portfolio.state_file
    bot_instance.portfolio.state_file = tmp_path / "test_state.json"
    try:
        with TestClient(app) as client:
            r_home = client.get("/")
            assert r_home.status_code == 200
            assert "ARGON 4 CRYPTO BOT" in r_home.text

            r_state = client.get("/api/state")
            assert r_state.status_code == 200
            state_data = r_state.json()
            assert state_data["symbol"] in config.SUPPORTED_SYMBOLS
            assert state_data["keep_awake_active"] is True
            assert "uptime_formatted" in state_data
            assert len(state_data["candles"]) > 30
            assert "coin_scanner" in state_data
            assert len(state_data["coin_scanner"]["coins"]) >= 1

            r_ka = client.post("/api/toggle-keep-awake")
            assert r_ka.status_code == 200
            assert r_ka.json()["keep_awake_active"] is False
            r_ka_on = client.post("/api/toggle-keep-awake")
            assert r_ka_on.status_code == 200
            assert r_ka_on.json()["keep_awake_active"] is True

            r_risk = client.post("/api/risk-profile", json={"profile": "SAFE"})
            assert r_risk.status_code == 200
            assert r_risk.json()["risk_profile"] == "SAFE"
            r_risk_bal = client.post("/api/risk-profile", json={"profile": "BALANCED"})
            assert r_risk_bal.status_code == 200
            assert r_risk_bal.json()["risk_profile"] == "BALANCED"

            r_sim = client.post("/api/simulate-signal", json={"side": "LONG"})
            assert r_sim.status_code == 200
            sim_data = r_sim.json()
            assert sim_data["status"] in ("executed", "blocked", "rejected")

            r_be = client.post("/api/breakeven")
            assert r_be.status_code == 200

            r_scale = client.post("/api/scale-out")
            assert r_scale.status_code == 200

            r_close = client.post("/api/close-position")
            assert r_close.status_code == 200

            r_scan = client.post("/api/scan-coins")
            assert r_scan.status_code == 200
            assert "best_coin" in r_scan.json()["coin_scanner"]

            r_rot = client.post("/api/toggle-auto-rotate")
            assert r_rot.status_code == 200
            if not r_rot.json()["auto_rotate_coins"]:
                client.post("/api/toggle-auto-rotate")

            r_bt = client.post("/api/backtest")
            assert r_bt.status_code == 200
            assert "win_rate" in r_bt.json()

            r_reset = client.post("/api/reset-portfolio")
            assert r_reset.status_code == 200
            assert r_reset.json()["portfolio"]["total_equity"] == 1000.0
            assert r_reset.json()["portfolio"]["risk_profile"] == "BALANCED"
    finally:
        bot_instance.portfolio.state_file = orig_state_file
        bot_instance.portfolio.load_state()


def test_auto_breakeven_shield_and_2_5x_sizing():
    port = VirtualPortfolio(state_file=None, auto_load=False)
    pos = port.open_position(symbol="ETHUSDT", side="LONG", market_price=2432.84, atr_val=2.05, candle_time=1700000000)
    assert pos is not None
    # With 2.5x max notional on $1,000, initial_notional should scale above $500 while margin_locked <= $500
    assert pos["initial_notional"] > 1000.0
    assert pos["margin_locked"] <= 500.0
    assert pos["target_dollar_reward"] >= 20.0

    # Tick at +1.25R -> should automatically trigger +1.2R Breakeven Shield without scaling out yet
    risk_1r = abs(pos["entry_price"] - pos["initial_stop_loss"])
    price_1_25r = pos["entry_price"] + (1.25 * risk_1r)
    port.on_price_tick(price=price_1_25r, atr_val=2.05, ema_21=2430.0, candle_time=1700000300)
    assert port.position is not None
    assert port.position["breakeven_locked"] is True
    assert port.position["stop_loss"] >= port.position["breakeven_stop"]
    assert port.position["scaled_out"] is False

    # Pullback to breakeven stop -> should exit with reason == "BREAKEVEN_STOP" and positive net_pnl
    be_exit = port.on_price_tick(price=port.position["stop_loss"] - 0.1, atr_val=2.05, ema_21=2430.0, candle_time=1700000600)
    assert be_exit is not None
    assert be_exit["reason"] == "BREAKEVEN_STOP"
    assert "Breakeven Shield" in be_exit["reason_plain"]
    assert be_exit["net_pnl"] > 0.0


def test_coin_switch_race_guard():
    from bot import CryptoTradingBot
    b = CryptoTradingBot(symbol="SOLUSDT", timeframe="5m", auto_load_portfolio=False)
    b._generate_synthetic_warmup(limit=60) if hasattr(b, "_generate_synthetic_warmup") else None
    b.candles = b._generate_synthetic_candles("SOLUSDT", "5m", limit=60)
    b._recompute_analytics()
    sol_price = b.candles[-1]["close"]

    # Send a stale ETHUSDT tick ($2419) while bot is on SOLUSDT (~$175) -> must be ignored
    b.process_kline_event(
        {
            "t": b.candles[-1]["time"] * 1000,
            "s": "ETHUSDT",
            "i": "5m",
            "o": 2415.0,
            "h": 2425.0,
            "l": 2410.0,
            "c": 2419.0,
            "v": 500.0,
            "x": False,
        },
        event_symbol="ETHUSDT",
    )
    assert b.candles[-1]["close"] == sol_price


def test_no_duplicate_ai_calls_on_rejected_candle():
    from bot import CryptoTradingBot
    b = CryptoTradingBot(symbol="ETHUSDT", timeframe="5m", auto_load_portfolio=False)
    b.candles = b._generate_synthetic_candles("ETHUSDT", "5m", limit=60)
    b.latest_eval = {
        "signal": "BULLISH_CROSSOVER",
        "side": "LONG",
        "bias_side": "LONG",
        "trigger_type": "Trend Pullback",
        "passed_all_filters": True,
        "cross_time": 1700000300,
        "indicators": {"price": 2500.0, "atr_14": 10.0, "adx_14": 28.0, "rsi_14": 55.0},
        "levels": {"stop_loss": 2485.0, "scale_out_2r": 2530.0, "take_profit_3r": 2545.0},
    }

    call_count = 0

    def fake_validate(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        return {
            "action": "REJECT",
            "confidence": 80,
            "reason": "Test rejection on this candle.",
            "recommended_stop_loss": 2485.0,
            "recommended_take_profit": 2545.0,
        }

    b.ai_agent.validate_trade = fake_validate
    b._maybe_execute_signal(1700000600)
    b._maybe_execute_signal(1700000600)
    b._maybe_execute_signal(1700000600)
    assert call_count == 1



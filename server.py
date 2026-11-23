"""
FastAPI Real-Time Local Server & SSE (Server-Sent Events) Streamer.
Serves the plain-English dark-mode dashboard and streams live WebSocket + Argon 4 telemetry.
"""
from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from typing import Any, Dict

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import config
from bot import bot_instance


class MarketSwitchRequest(BaseModel):
    symbol: str = config.DEFAULT_SYMBOL
    timeframe: str = config.DEFAULT_TIMEFRAME


class SimulateSignalRequest(BaseModel):
    side: str = "AUTO"


class RiskProfileRequest(BaseModel):
    profile: str = "BALANCED"


@asynccontextmanager
async def lifespan(app: FastAPI):
    await bot_instance.start()
    yield
    await bot_instance.stop()


app = FastAPI(
    title="Argon 4 Autonomous Crypto Trading Bot",
    version="2.2.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

config.STATIC_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(config.STATIC_DIR)), name="static")


@app.get("/", response_class=HTMLResponse)
async def serve_dashboard():
    index_path = config.STATIC_DIR / "index.html"
    if index_path.exists():
        return FileResponse(str(index_path))
    return HTMLResponse("<h1>Dashboard loading...</h1>")


@app.get("/api/state")
async def get_full_state() -> Dict[str, Any]:
    if not bot_instance.candles:
        await asyncio.to_thread(bot_instance.warmup_historical_candles)
    return bot_instance.get_state_snapshot(include_candles=True)


@app.get("/api/stream")
async def sse_stream(request: Request):
    async def event_generator():
        while True:
            if await request.is_disconnected():
                break
            payload = bot_instance.get_state_snapshot(include_candles=False)
            yield f"data: {json.dumps(payload)}\n\n"
            await asyncio.sleep(0.25)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/api/switch")
async def switch_market(req: MarketSwitchRequest) -> Dict[str, Any]:
    state = await bot_instance.switch_market(req.symbol, req.timeframe)
    return state


@app.post("/api/toggle-autonomous")
async def toggle_autonomous() -> Dict[str, Any]:
    bot_instance.autonomous_enabled = not bot_instance.autonomous_enabled
    bot_instance.portfolio.update_bot_preferences(autonomous_enabled=bot_instance.autonomous_enabled)
    status_str = "TURNED ON (Bot will trade automatically)" if bot_instance.autonomous_enabled else "PAUSED (Bot is watching only)"
    bot_instance.ai_agent.add_thought(
        "SYSTEM",
        f"Auto-Trading was {status_str}.",
        confidence=100,
    )
    return {
        "autonomous_enabled": bot_instance.autonomous_enabled,
        "state": bot_instance.get_state_snapshot(include_candles=False),
    }


@app.post("/api/toggle-auto-rotate")
async def toggle_auto_rotate() -> Dict[str, Any]:
    bot_instance.auto_rotate_coins = not bot_instance.auto_rotate_coins
    bot_instance.portfolio.update_bot_preferences(auto_rotate_coins=bot_instance.auto_rotate_coins)
    status_str = "ENABLED" if bot_instance.auto_rotate_coins else "DISABLED"
    bot_instance.ai_agent.add_thought(
        "SCANNER",
        f"Auto-Switch to Best Coin mode {status_str} (saved to disk).",
        confidence=100,
    )
    return {
        "auto_rotate_coins": bot_instance.auto_rotate_coins,
        "state": bot_instance.get_state_snapshot(include_candles=False),
    }


@app.post("/api/toggle-keep-awake")
async def toggle_keep_awake() -> Dict[str, Any]:
    new_state = bot_instance.set_keep_awake(not bot_instance.keep_awake_active)
    status_str = "ON (PC & network will stay awake overnight)" if new_state else "OFF (Normal Windows sleep rules)"
    bot_instance.ai_agent.add_thought(
        "SYSTEM",
        f"AFK Keep-Awake set to {status_str}.",
        confidence=100,
    )
    return {
        "keep_awake_active": new_state,
        "state": bot_instance.get_state_snapshot(include_candles=False),
    }


@app.post("/api/scan-coins")
async def scan_coins_endpoint() -> Dict[str, Any]:
    scan = await asyncio.to_thread(bot_instance.scan_all_coins)
    best = scan.get("best_coin")
    if best:
        bot_instance.ai_agent.add_thought(
            "SCANNER",
            f"Scanned all coins: #1 Best Pick right now is {best['label']} (Score {best['opportunity_score']}/100 — {best['regime_plain']}).",
            confidence=best["opportunity_score"],
        )
    await bot_instance.check_and_catch_multi_coin_signal()
    return {
        "coin_scanner": scan,
        "state": bot_instance.get_state_snapshot(include_candles=True),
    }


@app.post("/api/risk-profile")
async def set_risk_profile(req: RiskProfileRequest) -> Dict[str, Any]:
    prof = bot_instance.portfolio.set_risk_profile(req.profile)
    await asyncio.to_thread(bot_instance._recompute_analytics, False)
    bot_instance.ai_agent.add_thought(
        "RISK_ENGINE",
        f"Changed Risk Mode to {prof['label']} (saved to disk).",
        confidence=100,
    )
    return {
        "risk_profile": bot_instance.portfolio.risk_profile,
        "state": bot_instance.get_state_snapshot(include_candles=False),
    }


@app.post("/api/simulate-signal")
async def simulate_signal(req: SimulateSignalRequest) -> Dict[str, Any]:
    result = await asyncio.to_thread(bot_instance.trigger_simulated_signal, req.side)
    return {
        **result,
        "state": bot_instance.get_state_snapshot(include_candles=False),
    }


@app.post("/api/breakeven")
async def lock_breakeven() -> Dict[str, Any]:
    pos = bot_instance.portfolio.move_stop_to_breakeven()
    if pos:
        bot_instance.ai_agent.add_thought(
            "RISK_ENGINE",
            f"Moved Stop-Loss to Risk-Free Breakeven (${pos['stop_loss']:.2f}) on {pos['symbol']}.",
            confidence=100,
        )
    return {"status": "ok" if pos else "no_position", "state": bot_instance.get_state_snapshot(include_candles=False)}


@app.post("/api/scale-out")
async def manual_scale_out() -> Dict[str, Any]:
    if bot_instance.portfolio.position is None:
        return {"status": "no_position", "state": bot_instance.get_state_snapshot(include_candles=False)}
    ind = bot_instance.latest_eval.get("indicators", {})
    price = float(ind.get("price") or bot_instance.portfolio.position["current_price"])
    candle_time = int(bot_instance.candles[-1]["time"]) if bot_instance.candles else None
    pos = bot_instance.portfolio.manual_scale_out_half(price, candle_time=candle_time)
    if pos:
        bot_instance.ai_agent.add_thought(
            "EXECUTION",
            f"Manually banked 50% of {pos['symbol']} trade at ${price:.2f} (Locked in ${pos.get('banked_pnl', 0):+.2f} and moved Stop-Loss to Breakeven).",
            confidence=100,
        )
    return {"status": "scaled" if pos else "already_scaled", "state": bot_instance.get_state_snapshot(include_candles=False)}


@app.post("/api/close-position")
async def close_active_position() -> Dict[str, Any]:
    if bot_instance.portfolio.position is None:
        return {"status": "no_position", "state": bot_instance.get_state_snapshot(include_candles=False)}
    ind = bot_instance.latest_eval.get("indicators", {})
    price = float(ind.get("price") or bot_instance.portfolio.position["current_price"])
    candle_time = int(bot_instance.candles[-1]["time"]) if bot_instance.candles else None
    record = bot_instance.portfolio.close_position(price, reason="MANUAL_CLOSE", candle_time=candle_time)
    if record:
        bot_instance.ai_agent.add_thought(
            "EXECUTION",
            f"Closed {record['side_plain']} trade on {record['symbol']} at ${record['exit_price']:.2f}: "
            f"Net Profit/Loss {'+' if record['net_pnl'] >= 0 else ''}${record['net_pnl']:.2f}.",
            confidence=100,
            action="MANUAL_EXIT",
        )
    return {"status": "closed", "trade": record, "state": bot_instance.get_state_snapshot(include_candles=False)}


@app.post("/api/reset-portfolio")
async def reset_portfolio() -> Dict[str, Any]:
    bot_instance.portfolio.reset()
    bot_instance.ai_agent.add_thought(
        "SYSTEM",
        f"Reset Paper Wallet back to ${config.INITIAL_BALANCE_USDT:.2f} starting balance.",
        confidence=100,
    )
    return bot_instance.get_state_snapshot(include_candles=False)


@app.post("/api/backtest")
async def run_backtest_endpoint() -> Dict[str, Any]:
    res = await asyncio.to_thread(bot_instance.run_historical_backtest)
    return res

"""
FastAPI Real-Time Local Server & SSE Streamer for the Multi-Bot Quant Incubation Lab.
Zero LLM dependencies in runtime paths.
"""
from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from typing import Any, Dict, Optional

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import config
from bot import bot_instance


class SelectBotRequest(BaseModel):
    bot_id: str


class ToggleBotRequest(BaseModel):
    bot_id: str


class RiskProfileRequest(BaseModel):
    profile: str = "BALANCED"


class ManualTradeRequest(BaseModel):
    bot_id: Optional[str] = None


class DiscordWebhookRequest(BaseModel):
    webhook_url: str = ""


@asynccontextmanager
async def lifespan(app: FastAPI):
    await bot_instance.start()
    yield
    await bot_instance.stop()


app = FastAPI(
    title="Deterministic Multi-Asset Quant Lab & Paper Incubation Engine",
    version="3.0.0",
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

PROTECTED_MUTATION_PATHS = {
    "/api/toggle-bot",
    "/api/toggle-autonomous",
    "/api/toggle-keep-awake",
    "/api/risk-profile",
    "/api/test-entry",
    "/api/close-position",
    "/api/rerun-tournament",
    "/api/reset-portfolio",
    "/api/discord-webhook",
    "/api/test-discord",
}


@app.middleware("http")
async def admin_pin_guard(request: Request, call_next):
    if config.ADMIN_PIN and request.method == "POST" and request.url.path in PROTECTED_MUTATION_PATHS:
        supplied = (request.headers.get("X-Admin-Pin") or "").strip()
        if supplied != config.ADMIN_PIN:
            return JSONResponse(
                status_code=401,
                content={"status": "unauthorized", "message": "Enter your Admin PIN to change settings."},
            )
    return await call_next(request)


@app.get("/api/health")
async def health_check() -> Dict[str, Any]:
    return {"ok": True, "bots": len(bot_instance.roster)}


@app.get("/", response_class=HTMLResponse)
async def serve_dashboard():
    index_path = config.STATIC_DIR / "index.html"
    if index_path.exists():
        return FileResponse(str(index_path))
    return HTMLResponse("<h1>Dashboard loading...</h1>")


@app.get("/api/state")
async def get_full_state() -> Dict[str, Any]:
    if not bot_instance.tournament_report:
        await asyncio.to_thread(bot_instance.initialize_lab, False)
    return bot_instance.get_state_snapshot(include_candles=True)


@app.get("/api/stream")
async def sse_stream(request: Request):
    async def event_generator():
        while True:
            if await request.is_disconnected():
                break
            payload = bot_instance.get_state_snapshot(include_candles=False)
            yield f"data: {json.dumps(payload)}\n\n"
            await asyncio.sleep(1.0)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/api/select-bot")
async def select_bot(req: SelectBotRequest) -> Dict[str, Any]:
    snap = await asyncio.to_thread(bot_instance.select_bot, req.bot_id)
    if snap is None:
        return {"status": "not_found", "state": bot_instance.get_state_snapshot(include_candles=True)}
    return {"status": "ok", "state": snap}


@app.post("/api/toggle-bot")
async def toggle_bot(req: ToggleBotRequest) -> Dict[str, Any]:
    st = bot_instance.portfolio.toggle_bot_enabled(req.bot_id)
    if st:
        state_word = "ENABLED" if st["enabled"] else "PAUSED"
        bot_instance.log_event("SYSTEM", f"Bot slot `{req.bot_id}` set to {state_word}.", bot_id=req.bot_id)
    return {"status": "ok" if st else "not_found", "state": bot_instance.get_state_snapshot(include_candles=False)}


@app.post("/api/toggle-autonomous")
async def toggle_autonomous() -> Dict[str, Any]:
    bot_instance.portfolio.autonomous_enabled = not bot_instance.portfolio.autonomous_enabled
    bot_instance.portfolio.save_state()
    word = "ACTIVE" if bot_instance.portfolio.autonomous_enabled else "PAUSED"
    bot_instance.log_event("SYSTEM", f"Paper Incubation Autopilot set to {word}.")
    return {
        "autonomous_enabled": bot_instance.portfolio.autonomous_enabled,
        "state": bot_instance.get_state_snapshot(include_candles=False),
    }


@app.post("/api/toggle-keep-awake")
async def toggle_keep_awake() -> Dict[str, Any]:
    new_state = bot_instance.set_keep_awake(not bot_instance.keep_awake_active)
    bot_instance.log_event("SYSTEM", f"Windows AFK Keep-Awake set to {'ON' if new_state else 'OFF'}.")
    return {
        "keep_awake_active": new_state,
        "state": bot_instance.get_state_snapshot(include_candles=False),
    }


@app.post("/api/risk-profile")
async def set_risk_profile(req: RiskProfileRequest) -> Dict[str, Any]:
    prof = bot_instance.portfolio.set_risk_profile(req.profile)
    bot_instance.log_event("RISK", f"Risk Profile updated to {prof['label']}.")
    return {
        "risk_profile": bot_instance.portfolio.risk_profile,
        "state": bot_instance.get_state_snapshot(include_candles=False),
    }


@app.post("/api/test-entry")
async def manual_test_entry(req: ManualTradeRequest) -> Dict[str, Any]:
    res = await asyncio.to_thread(bot_instance.manual_test_entry, req.bot_id)
    return {**res, "state": bot_instance.get_state_snapshot(include_candles=False)}


@app.post("/api/close-position")
async def close_bot_position(req: ManualTradeRequest) -> Dict[str, Any]:
    bid = req.bot_id or bot_instance.portfolio.selected_bot_id
    if not bid or bid not in bot_instance.portfolio.positions:
        return {"status": "no_position", "state": bot_instance.get_state_snapshot(include_candles=False)}
    pos = bot_instance.portfolio.positions[bid]
    sym = pos["symbol"]
    px = float(bot_instance.live_prices.get(sym, pos["current_price"]))
    rec = bot_instance.portfolio.close_position(bid, px, reason="MANUAL_CLOSE")
    if rec:
        bot_instance.log_event(
            "EXECUTION",
            f"Manually closed {sym} position on `{bid}` @ ${rec['exit_price']:,.2f} ({rec['net_pnl']:+.2f} USD net).",
            bot_id=bid,
        )
    return {"status": "closed", "trade": rec, "state": bot_instance.get_state_snapshot(include_candles=False)}


@app.post("/api/rerun-tournament")
async def rerun_tournament() -> Dict[str, Any]:
    await asyncio.to_thread(bot_instance.initialize_lab, True)
    return {"status": "ok", "state": bot_instance.get_state_snapshot(include_candles=True)}


@app.post("/api/reset-portfolio")
async def reset_portfolio() -> Dict[str, Any]:
    bot_instance.portfolio.reset()
    bot_instance.log_event("SYSTEM", f"Paper Wallet reset to ${config.INITIAL_BALANCE_USD:,.2f} starting cash.")
    return bot_instance.get_state_snapshot(include_candles=False)


@app.post("/api/discord-webhook")
async def save_discord_webhook(req: DiscordWebhookRequest) -> Dict[str, Any]:
    ok = bot_instance.notifier.save_webhook_url(req.webhook_url)
    if not ok:
        return {
            "status": "invalid",
            "message": "URL must start with https://discord.com/api/webhooks/ (or leave empty to clear).",
            "state": bot_instance.get_state_snapshot(include_candles=False),
        }
    msg = "Discord alerts connected." if bot_instance.notifier.is_configured else "Discord alerts cleared."
    bot_instance.log_event("SYSTEM", msg)
    return {"status": "ok", "message": msg, "state": bot_instance.get_state_snapshot(include_candles=False)}


@app.post("/api/test-discord")
async def test_discord_webhook() -> Dict[str, Any]:
    eq = bot_instance.portfolio.get_total_equity(bot_instance.live_prices)
    ok, msg = await asyncio.to_thread(
        bot_instance.notifier.send_sync,
        "Test Alert Connected",
        f"Paper Trading Desk is live. Current paper balance: ${eq:,.2f} across {len(bot_instance.roster)} active bots.",
    )
    return {"status": "sent" if ok else "error", "message": msg}

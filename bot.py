"""
Deterministic Multi-Asset Quant Lab & Paper Incubation Daemon (Zero Live LLM).
Coordinates:
  - Graduated Uncorrelated Roster loaded from 70/30 Out-of-Sample + Walk-Forward Research Lab
  - Live Binance combined WebSocket stream for 24/7 Crypto pairs (zero fake disconnect ticks!)
  - Periodic Yahoo Finance polling for US AI/Tech Stocks (NVDA, AMD, QQQ)
  - Strict Closed-Candle -> Next-Bar-Open paper execution & automatic Edge-Decay Kill-Switches
  - Windows AFK Keep-Awake support
"""
from __future__ import annotations

import asyncio
import ctypes
import json
import sys
import threading
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import pandas as pd
import uvicorn
import websockets

import config
import data_vault
import research_lab
from notifier import DiscordNotifier
from portfolio import MultiBotPortfolio
from strategies import compute_core_features, describe_latest_bar, generate_signals

ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001


class QuantIncubationDaemon:
    def __init__(self, auto_load_portfolio: bool = True) -> None:
        self._lock = threading.RLock()
        self.portfolio = MultiBotPortfolio(auto_load=auto_load_portfolio)
        self.notifier = DiscordNotifier()
        self.tournament_report: Dict[str, Any] = {}
        self.roster: List[Dict[str, Any]] = []

        self.candle_frames: Dict[str, pd.DataFrame] = {}
        self.live_prices: Dict[str, float] = {}
        self.bot_live_status: Dict[str, Dict[str, Any]] = {}
        self.pending_next_open: Dict[str, int] = {}       # bot_id -> signal_bar_time waiting for next bar open
        self.acted_signal_bars: Dict[str, int] = {}       # bot_id -> last closed bar_time already processed
        self.last_daily_recap_day: str = ""
        self.event_log: List[Dict[str, Any]] = []

        self.running = False
        self.keep_awake_active = True
        self.ws_connected = False
        self.feed_source = "Starting up..."
        self.reconnect_count = 0
        self.tick_count = 0
        self.started_at_ts = time.time()

        self._ws_task: Optional[asyncio.Task] = None
        self._poller_task: Optional[asyncio.Task] = None

    def log_event(self, category: str, message: str, bot_id: Optional[str] = None) -> Dict[str, Any]:
        cat_labels = {
            "SYSTEM": "System",
            "TOURNAMENT": "Research Gate",
            "EXECUTION": "Paper Fill",
            "RISK": "Risk & Stops",
            "KILL_SWITCH": "Kill-Switch",
        }
        entry = {
            "id": f"EV-{int(time.time() * 1000) % 1000000}",
            "timestamp": datetime.now(timezone.utc).strftime("%H:%M:%S UTC"),
            "category": category,
            "category_plain": cat_labels.get(category, category),
            "bot_id": bot_id,
            "message": message,
        }
        with self._lock:
            self.event_log.insert(0, entry)
            self.event_log = self.event_log[:80]
        return entry

    def set_keep_awake(self, enabled: bool) -> bool:
        self.keep_awake_active = bool(enabled)
        if sys.platform == "win32":
            try:
                flags = (ES_CONTINUOUS | ES_SYSTEM_REQUIRED) if self.keep_awake_active else ES_CONTINUOUS
                ctypes.windll.kernel32.SetThreadExecutionState(flags)
            except Exception:
                pass
        return self.keep_awake_active

    def _format_uptime(self) -> str:
        elapsed = max(0, int(time.time() - self.started_at_ts))
        return f"{elapsed // 3600:02d}h {(elapsed % 3600) // 60:02d}m {elapsed % 60:02d}s"

    def initialize_lab(self, force_retournament: bool = False) -> None:
        rep = (
            research_lab.run_full_tournament(save_to_disk=True)
            if force_retournament
            else research_lab.load_or_run_tournament()
        )
        with self._lock:
            self.tournament_report = rep
            self.roster = list(rep.get("active_roster", []))
            self.portfolio.register_roster_bots(self.roster)

        # Warm up candle buffers for all roster bots + active selected symbol
        needed_keys = {(b["symbol"], b["timeframe"]) for b in self.roster}
        for sym in config.SUPPORTED_SYMBOLS:
            needed_keys.add((sym, config.ASSETS[sym].default_timeframes[0]))

        for sym, tf in needed_keys:
            df = data_vault.load_or_fetch_candles(sym, tf, max_cache_age_sec=900)
            if not df.empty:
                with self._lock:
                    self.candle_frames[f"{sym}_{tf}"] = df
                    self.live_prices[sym] = float(df["close"].iloc[-1])

        self.refresh_all_bot_statuses(execute_live=False)
        comb = rep.get("combined_roster_oos", {})
        self.log_event(
            "TOURNAMENT",
            f"Loaded {len(self.roster)} active bots ({rep.get('total_graduated', 0)} of {rep.get('total_tested', 0)} passed the 5-year test). "
            f"Combined result: {comb.get('net_return_pct', 0):+.2f}% (max drop {comb.get('max_drawdown_pct', 0):.2f}%) vs {comb.get('bh_basket_return_pct', 0):+.2f}% holding.",
        )

    def refresh_all_bot_statuses(self, execute_live: bool = True) -> None:
        with self._lock:
            roster_copy = list(self.roster)

        for b in roster_copy:
            bid = b["bot_id"]
            sym = b["symbol"]
            tf = b["timeframe"]
            strat_id = b["strategy_id"]
            params = b["frozen_params"]
            key = f"{sym}_{tf}"

            with self._lock:
                df = self.candle_frames.get(key)
            if df is None or df.empty:
                continue

            desc = describe_latest_bar(df, strat_id, params)
            with self._lock:
                self.bot_live_status[bid] = desc
                self.live_prices[sym] = desc["live_price"]

            if not execute_live:
                # Seed `acted_signal_bars` on boot so historical closed bars don't retroactively market-enter mid-bar!
                self.acted_signal_bars.setdefault(bid, desc["eval_bar_time"])
                continue

            self._evaluate_bot_live_bar(b, df, desc)

    def _evaluate_bot_live_bar(self, bot_cfg: Dict[str, Any], df: pd.DataFrame, desc: Dict[str, Any]) -> None:
        bid = bot_cfg["bot_id"]
        sym = bot_cfg["symbol"]
        tf = bot_cfg["timeframe"]
        strat_id = bot_cfg["strategy_id"]
        strat_name = bot_cfg["strategy_name"]
        ind = desc.get("indicators", {})
        eval_bar_t = int(desc.get("eval_bar_time", 0))

        last_row = df.iloc[-1]
        last_bar_time = int(last_row["time"])
        last_bar_closed = bool(last_row["closed"])

        # 1. Update open position if this bot holds one
        closed_rec = self.portfolio.on_market_update(
            bot_id=bid,
            bar_open=float(last_row["open"]),
            bar_high=float(last_row["high"]),
            bar_low=float(last_row["low"]),
            bar_close=float(last_row["close"]),
            bar_time=last_bar_time,
            bar_closed=last_bar_closed,
            atr_val=float(ind.get("atr_14", 0.0)),
            exit_signal_on_closed_bar=bool(desc.get("exit_signal", False)),
            live_prices=self.live_prices,
        )
        if closed_rec is not None:
            sign = "+" if closed_rec["net_pnl"] >= 0 else ""
            msg_close = f"{sym} ({strat_name}) closed at ${closed_rec['exit_price']:,.2f} ({closed_rec['reason_plain']}): {sign}${closed_rec['net_pnl']:.2f} net."
            self.log_event("RISK", msg_close, bot_id=bid)
            self.notifier.notify_async("Paper Trade Closed", msg_close)
            st = self.portfolio.bot_stats.get(bid, {})
            if st.get("quarantined"):
                msg_q = f"{sym} ({strat_name}) turned off automatically: {st.get('quarantine_reason')}"
                self.log_event("KILL_SWITCH", msg_q, bot_id=bid)
                self.notifier.notify_async("Bot Kill-Switch Triggered", msg_q)

        # 2. Strict Closed-Bar -> Next-Bar-Open entry execution
        if desc.get("entry_signal") and self.acted_signal_bars.get(bid) != eval_bar_t:
            # Queue for the bar strictly AFTER `eval_bar_t`
            self.pending_next_open[bid] = eval_bar_t
            self.acted_signal_bars[bid] = eval_bar_t
            self.log_event(
                "EXECUTION",
                f"{sym} ({strat_name}) buy signal confirmed on closed candle. Waiting for next open.",
                bot_id=bid,
            )

        queued_sig_t = self.pending_next_open.get(bid)
        if queued_sig_t is not None and last_bar_time > queued_sig_t:
            del self.pending_next_open[bid]
            pos = self.portfolio.open_position(
                bot_id=bid,
                symbol=sym,
                timeframe=tf,
                strategy_id=strat_id,
                strategy_name=strat_name,
                market_open_price=float(last_row["open"]),
                atr_val=float(ind.get("atr_14", 0.0)),
                stop_atr_mult=float(ind.get("stop_atr_mult", 2.2)),
                trail_atr_mult=float(ind.get("trail_atr_mult", 3.2)),
                max_hold_bars=int(ind.get("max_hold_bars", 0)),
                bar_time=last_bar_time,
                live_prices=self.live_prices,
            )
            if pos is not None:
                msg_open = (
                    f"Bought {sym} ({strat_name}) at Next-Bar Open ${pos['entry_price']:,.2f} "
                    f"(Size ${pos['notional_usd']:,.2f}, Stop ${pos['stop_loss']:,.2f}, Risk ${pos['risk_usd']:.2f})."
                )
                self.log_event("EXECUTION", msg_open, bot_id=bid)
                self.notifier.notify_async("Paper Buy Filled", msg_open)

    def process_crypto_ws_kline(self, symbol: str, kline: Dict[str, Any]) -> None:
        """Processes real Binance WebSocket ticks for Crypto bots — zero synthetic/random ticks."""
        sym = symbol.upper()
        tf = str(kline.get("i", "")).lower()
        key = f"{sym}_{tf}"
        bar_time = int(kline["t"]) // 1000
        open_p = float(kline["o"])
        high_p = float(kline["h"])
        low_p = float(kline["l"])
        close_p = float(kline["c"])
        vol = float(kline["v"])
        is_closed = bool(kline.get("x", False))

        self.tick_count += 1
        with self._lock:
            self.live_prices[sym] = close_p
            df = self.candle_frames.get(key)
            if df is not None and not df.empty:
                last_t = int(df["time"].iloc[-1])
                if bar_time == last_t:
                    idx = len(df) - 1
                    df.loc[idx, ["open", "high", "low", "close", "volume", "closed"]] = [
                        open_p, high_p, low_p, close_p, vol, is_closed
                    ]
                elif bar_time > last_t:
                    df.loc[len(df) - 1, "closed"] = True
                    new_row = pd.DataFrame([{
                        "time": bar_time,
                        "open": open_p,
                        "high": high_p,
                        "low": low_p,
                        "close": close_p,
                        "volume": vol,
                        "closed": is_closed,
                    }])
                    df = pd.concat([df, new_row], ignore_index=True)
                    self.candle_frames[key] = df

        # Evaluate any roster bot on this crypto symbol
        for b in self.roster:
            if b["symbol"] != sym:
                continue
            b_key = f"{sym}_{b['timeframe']}"
            b_df = self.candle_frames.get(b_key)
            if b_df is None or b_df.empty:
                continue
            if b["timeframe"] == tf and is_closed:
                desc = describe_latest_bar(b_df, b["strategy_id"], b["frozen_params"])
                with self._lock:
                    self.bot_live_status[b["bot_id"]] = desc
                self._evaluate_bot_live_bar(b, b_df, desc)
            elif b["bot_id"] in self.portfolio.positions:
                ind = self.bot_live_status.get(b["bot_id"], {}).get("indicators", {})
                closed_rec = self.portfolio.on_market_update(
                    bot_id=b["bot_id"],
                    bar_open=open_p,
                    bar_high=high_p,
                    bar_low=low_p,
                    bar_close=close_p,
                    bar_time=bar_time,
                    bar_closed=False,
                    atr_val=float(ind.get("atr_14", 0.0)),
                    live_prices=self.live_prices,
                )
                if closed_rec is not None:
                    self.log_event(
                        "RISK",
                        f"[{sym} · {b['strategy_name']}] Stop triggered @ ${closed_rec['exit_price']:,.2f}: {closed_rec['net_pnl']:+.2f} USD.",
                        bot_id=b["bot_id"],
                    )

    def select_bot(self, bot_id: str) -> Optional[Dict[str, Any]]:
        all_cands = self.tournament_report.get("all_candidates", [])
        target = next((c for c in all_cands if c["bot_id"] == bot_id), None)
        if not target:
            return None
        sym = target["symbol"]
        tf = target["timeframe"]
        key = f"{sym}_{tf}"
        if key not in self.candle_frames:
            df = data_vault.load_or_fetch_candles(sym, tf)
            if not df.empty:
                with self._lock:
                    self.candle_frames[key] = df
        self.portfolio.selected_bot_id = bot_id
        self.portfolio.save_state()
        return self.get_state_snapshot(include_candles=True)

    def manual_test_entry(self, bot_id: Optional[str] = None) -> Dict[str, Any]:
        """Allows operator to test paper order sizing & stop placement on the selected bot."""
        bid = bot_id or self.portfolio.selected_bot_id or (self.roster[0]["bot_id"] if self.roster else None)
        if not bid:
            return {"status": "error", "message": "No bot selected."}
        cand = next((c for c in self.tournament_report.get("all_candidates", []) if c["bot_id"] == bid), None)
        if not cand:
            return {"status": "error", "message": "Bot not found."}

        sym = cand["symbol"]
        tf = cand["timeframe"]
        df = self.candle_frames.get(f"{sym}_{tf}")
        if df is None or df.empty:
            df = data_vault.load_or_fetch_candles(sym, tf)
            self.candle_frames[f"{sym}_{tf}"] = df

        desc = describe_latest_bar(df, cand["strategy_id"], cand["frozen_params"])
        ind = desc.get("indicators", {})
        price = float(df["close"].iloc[-1])
        pos = self.portfolio.open_position(
            bot_id=bid,
            symbol=sym,
            timeframe=tf,
            strategy_id=cand["strategy_id"],
            strategy_name=cand["strategy_name"],
            market_open_price=price,
            atr_val=float(ind.get("atr_14", price * 0.02)),
            stop_atr_mult=float(ind.get("stop_atr_mult", 2.2)),
            trail_atr_mult=float(ind.get("trail_atr_mult", 3.2)),
            max_hold_bars=int(ind.get("max_hold_bars", 0)),
            bar_time=int(df["time"].iloc[-1]),
            live_prices=self.live_prices,
            allow_manual_override=True,
        )
        if pos is None:
            return {"status": "blocked", "message": "Bot already has an open position or global kill-switch is active."}

        self.log_event(
            "EXECUTION",
            f"[MANUAL TEST] Opened {sym} paper position on {cand['strategy_name']} @ ${pos['entry_price']:,.2f} "
            f"(Size ${pos['notional_usd']:,.2f}, ATR Stop ${pos['stop_loss']:,.2f}).",
            bot_id=bid,
        )
        return {"status": "executed", "position": pos}

    async def start(self) -> None:
        if self.running:
            return
        self.running = True
        self.started_at_ts = time.time()
        self.set_keep_awake(True)
        await asyncio.to_thread(self.initialize_lab, False)
        self._ws_task = asyncio.create_task(self._crypto_ws_loop())
        self._poller_task = asyncio.create_task(self._market_poller_loop())

    async def stop(self) -> None:
        self.running = False
        self.set_keep_awake(False)
        for task in (self._ws_task, self._poller_task):
            if task and not task.done():
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass

    async def _market_poller_loop(self) -> None:
        """Refreshes Stock & Crypto Parquet candles cleanly every 60s without generating fake ticks."""
        while self.running:
            try:
                await asyncio.sleep(60.0)
                if not self.running:
                    break
                if self.keep_awake_active:
                    self.set_keep_awake(True)

                def _sync_active() -> None:
                    keys = {(b["symbol"], b["timeframe"]) for b in self.roster}
                    for sym, tf in keys:
                        df = data_vault.load_or_fetch_candles(sym, tf, max_cache_age_sec=55)
                        if not df.empty:
                            with self._lock:
                                self.candle_frames[f"{sym}_{tf}"] = df
                    self.refresh_all_bot_statuses(execute_live=True)
                    self._maybe_send_daily_discord_recap()

                await asyncio.to_thread(_sync_active)
            except asyncio.CancelledError:
                break
            except Exception:
                continue

    def _maybe_send_daily_discord_recap(self) -> None:
        """Sends a clean once-a-day wallet & radar recap to Discord at 18:00 UTC (19:00 German time)."""
        if not self.notifier.is_configured:
            return
        now_utc = datetime.now(timezone.utc)
        today_str = now_utc.strftime("%Y-%m-%d")
        if now_utc.hour < 18 or self.last_daily_recap_day == today_str:
            return
        self.last_daily_recap_day = today_str

        snap = self.get_state_snapshot(include_candles=False)
        port = snap["portfolio"]
        trades = int(port.get("total_trades", 0))
        pnl_pct = float(port.get("total_pnl_pct", 0.0))
        pf = float(port.get("profit_factor", 0.0))
        dd_abs = abs(float(port.get("drawdown_from_peak_pct", 0.0)))
        if port.get("global_kill_switch_tripped") or dd_abs >= 10.0:
            grade = "FAILED (safety brake hit — do not use real cash)"
        elif trades < 8:
            grade = f"STILL TESTING ({trades}/8 closed trades needed)"
        elif pnl_pct > 0 and pf >= 1.2:
            grade = "PASSED PAPER TEST (steady live profit)"
        elif pnl_pct < 0:
            grade = "FAILED (losing money live — do not use real cash)"
        else:
            grade = "MIXED (keep paper testing longer)"

        sorted_r = sorted(snap.get("roster", []), key=lambda x: x.get("readiness_pct", 0.0), reverse=True)
        top_two = ", ".join(f"{b['symbol']} {b['timeframe']} ({b.get('live_headline', '')})" for b in sorted_r[:2])
        summary_msg = (
            f"Paper Balance: **${port['total_equity']:,.2f}** ({pnl_pct:+.2f}%) | "
            f"Open Trades: **{port['open_positions_count']}** | Closed Trades: **{trades}**\n"
            f"Test Grade: **{grade}**\n"
            f"Closest to buying: {top_two}"
        )
        self.notifier.notify_async(f"Daily 19:00 Desk Recap ({today_str})", summary_msg)

    async def _crypto_ws_loop(self) -> None:
        """Streams real-time Binance klines for Crypto pairs. On disconnect, waits cleanly — NEVER invents fake prices."""
        backoff = config.WS_BACKOFF_INITIAL
        ep_idx = 0

        while self.running:
            streams = [f"{sym.lower()}@kline_1d" for sym in config.CRYPTO_SYMBOLS] + [
                f"{sym.lower()}@kline_4h" for sym in config.CRYPTO_SYMBOLS
            ]
            base_ws = config.BINANCE_WS_BASES[ep_idx % len(config.BINANCE_WS_BASES)].replace("/ws", "")
            ws_url = f"{base_ws}/stream?streams={'/'.join(streams)}"

            try:
                async with websockets.connect(
                    ws_url,
                    ping_interval=config.WS_PING_INTERVAL,
                    ping_timeout=config.WS_PING_TIMEOUT,
                    close_timeout=5,
                ) as ws:
                    self.ws_connected = True
                    self.feed_source = "Live Binance + Yahoo Stocks"
                    backoff = config.WS_BACKOFF_INITIAL

                    while self.running:
                        try:
                            raw = await asyncio.wait_for(ws.recv(), timeout=10.0)
                            pkt = json.loads(raw)
                            payload = pkt.get("data", pkt)
                            if "k" in payload and "s" in payload:
                                self.process_crypto_ws_kline(payload["s"], payload["k"])
                        except asyncio.TimeoutError:
                            continue
            except asyncio.CancelledError:
                break
            except Exception:
                self.ws_connected = False
                self.reconnect_count += 1
                ep_idx += 1
                self.feed_source = f"Reconnecting stream (retry in {backoff:.0f}s)"
                await asyncio.sleep(backoff)
                backoff = min(config.WS_BACKOFF_MAX, backoff * 2.0)

    def _build_chart_candles(self, bot_cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
        sym = bot_cfg["symbol"]
        tf = bot_cfg["timeframe"]
        df = self.candle_frames.get(f"{sym}_{tf}")
        if df is None or df.empty:
            return []
        feat = compute_core_features(df.tail(380).reset_index(drop=True))
        sig = generate_signals(feat, bot_cfg["strategy_id"], bot_cfg["frozen_params"], precomputed_features=feat)
        tail_f = feat.tail(220).reset_index(drop=True)
        tail_s = sig.tail(220).reset_index(drop=True)

        out: List[Dict[str, Any]] = []
        for idx in range(len(tail_f)):
            rf = tail_f.iloc[idx]
            rs = tail_s.iloc[idx]
            out.append({
                "time": int(rf["time"]),
                "open": round(float(rf["open"]), 2),
                "high": round(float(rf["high"]), 2),
                "low": round(float(rf["low"]), 2),
                "close": round(float(rf["close"]), 2),
                "volume": round(float(rf["volume"]), 2),
                "line_fast": round(float(rs["line_fast"]), 2),
                "line_slow": round(float(rs["line_slow"]), 2),
                "line_regime": round(float(rs["line_regime"]), 2),
            })
        return out

    def get_state_snapshot(self, include_candles: bool = False) -> Dict[str, Any]:
        with self._lock:
            all_cands = self.tournament_report.get("all_candidates", [])
            sel_id = self.portfolio.selected_bot_id or (self.roster[0]["bot_id"] if self.roster else None)
            sel_bot = next((c for c in all_cands if c["bot_id"] == sel_id), (self.roster[0] if self.roster else None))
            active_sym = sel_bot["symbol"] if sel_bot else "BTCUSDT"

            port_summary = self.portfolio.get_summary(live_prices=self.live_prices, active_symbol=active_sym)

            roster_cards: List[Dict[str, Any]] = []
            for b in self.roster:
                bid = b["bot_id"]
                st = port_summary["bot_stats"].get(bid, {})
                live_st = self.bot_live_status.get(bid, {})
                open_pos = self.portfolio.positions.get(bid)
                roster_cards.append({
                    **b,
                    "live_price": self.live_prices.get(b["symbol"], 0.0),
                    "live_headline": live_st.get("headline", "Ready"),
                    "live_plain": live_st.get("plain_english", ""),
                    "above_macro_trend": bool(live_st.get("above_macro_trend", False)),
                    "readiness_pct": float(live_st.get("readiness_pct", 50.0)),
                    "live_indicators": live_st.get("indicators", {}),
                    "incubation_stats": st,
                    "open_position": open_pos,
                })

            sel_live = self.bot_live_status.get(sel_id or "", {})
            if not sel_live and sel_bot:
                key = f"{sel_bot['symbol']}_{sel_bot['timeframe']}"
                df_sel = self.candle_frames.get(key)
                if df_sel is not None and not df_sel.empty:
                    sel_live = describe_latest_bar(df_sel, sel_bot["strategy_id"], sel_bot["frozen_params"])
                    self.bot_live_status[sel_bot["bot_id"]] = sel_live

            snapshot: Dict[str, Any] = {
                "timestamp": datetime.now(timezone.utc).strftime("%H:%M:%S UTC"),
                "autonomous_enabled": self.portfolio.autonomous_enabled,
                "keep_awake_active": self.keep_awake_active,
                "discord_configured": self.notifier.is_configured,
                "discord_masked": self.notifier.masked_url(),
                "ws_connected": self.ws_connected,
                "feed_source": self.feed_source,
                "uptime_formatted": self._format_uptime(),
                "tick_count": self.tick_count,
                "selected_bot_id": sel_id,
                "selected_bot": sel_bot,
                "selected_bot_live": sel_live,
                "portfolio": port_summary,
                "roster": roster_cards,
                "tournament_summary": {
                    "generated_at_utc": self.tournament_report.get("generated_at_utc", ""),
                    "train_split_pct": self.tournament_report.get("train_split_pct", 70),
                    "oos_split_pct": self.tournament_report.get("oos_split_pct", 30),
                    "walk_forward_folds": self.tournament_report.get("walk_forward_folds", 4),
                    "total_tested": self.tournament_report.get("total_tested", 0),
                    "total_graduated": self.tournament_report.get("total_graduated", 0),
                    "total_rejected": self.tournament_report.get("total_rejected", 0),
                    "combined_roster_oos": self.tournament_report.get("combined_roster_oos", {}),
                    "leaderboard": [
                        {
                            "bot_id": c["bot_id"],
                            "symbol": c["symbol"],
                            "asset_class": c["asset_class"],
                            "timeframe": c["timeframe"],
                            "strategy_name": c["strategy_name"],
                            "strategy_family": c["strategy_family"],
                            "graduated": c["graduated"],
                            "selected_for_incubation": c.get("selected_for_incubation", False),
                            "oos_return_pct": c["out_of_sample"]["net_return_pct"],
                            "bh_return_pct": c["out_of_sample"]["bh_return_pct"],
                            "oos_max_dd_pct": c["out_of_sample"]["max_drawdown_pct"],
                            "bh_max_dd_pct": c["out_of_sample"]["bh_max_dd_pct"],
                            "oos_pf": c["out_of_sample"]["profit_factor"],
                            "oos_calmar": c["out_of_sample"]["calmar_ratio"],
                            "bh_calmar": c["out_of_sample"]["bh_calmar_ratio"],
                            "oos_trades": c["out_of_sample"]["trades"],
                            "wf_pass_str": c["walk_forward_pass_str"],
                            "stability_pct": c["neighbor_stability_pct"],
                            "verdict_plain": c["verdict_plain"],
                        }
                        for c in all_cands
                    ],
                },
                "event_log": list(self.event_log[:40]),
            }

            if sel_bot:
                candles = self._build_chart_candles(sel_bot)
                snapshot["latest_candle"] = candles[-1] if candles else None
                if include_candles:
                    snapshot["candles"] = candles

            return snapshot


bot_instance = QuantIncubationDaemon()


if __name__ == "__main__":
    print(f"[Quant Incubation Lab] Starting Server & Dashboard on http://{config.HOST}:{config.PORT}")
    uvicorn.run("server:app", host=config.HOST, port=config.PORT, reload=False, log_level="info")

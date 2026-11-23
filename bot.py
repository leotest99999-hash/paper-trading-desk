"""
Main Autonomous Crypto Trading Daemon (Argon 4 Engine).
Manages Windows AFK Keep-Awake, historical REST pre-warming, Multi-Coin Opportunity Scanning,
instant multi-coin signal catching, resilient Binance WebSocket streaming with exponential backoff,
sub-second risk/exit evaluation, closed-candle multi-factor signal detection, and AI trade validation.
"""
from __future__ import annotations

import asyncio
import ctypes
import json
import math
import random
import sys
import threading
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import requests
import uvicorn
import websockets

import config
from ai_agent import ArgonAIAgent
from indicators import calculate_trade_levels, compute_indicators, evaluate_row_signal, run_backtest
from portfolio import VirtualPortfolio

# Windows Kernel32 Execution State Flags (prevents system & network sleep while allowing display off)
ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001


class CryptoTradingBot:
    def __init__(
        self,
        symbol: Optional[str] = None,
        timeframe: Optional[str] = None,
        auto_load_portfolio: bool = True,
    ) -> None:
        self._state_lock = threading.RLock()
        self.portfolio = VirtualPortfolio(auto_load=auto_load_portfolio)
        self.ai_agent = ArgonAIAgent()

        # Restore persisted settings from portfolio_state.json unless explicitly overridden
        self.symbol = (symbol or self.portfolio.saved_symbol or config.DEFAULT_SYMBOL).upper()
        self.timeframe = (timeframe or self.portfolio.saved_timeframe or config.DEFAULT_TIMEFRAME).lower()
        self.autonomous_enabled = bool(self.portfolio.saved_autonomous_enabled)
        self.auto_rotate_coins = bool(self.portfolio.saved_auto_rotate_coins)

        self.running = False
        self.keep_awake_active = True
        self.ws_connected = False
        self.feed_source = "INITIALIZING"
        self.reconnect_count = 0
        self.last_tick_ts = 0.0
        self.tick_count = 0
        self.scan_count = 0
        self.started_at_ts = time.time()

        self.candles: List[Dict[str, Any]] = []
        self.chart_series: List[Dict[str, Any]] = []
        self.latest_eval: Dict[str, Any] = {
            "signal": "NONE",
            "side": None,
            "bias_side": "LONG",
            "passed_all_filters": False,
            "rules_passed_count": 0,
            "rules_total_count": 6,
            "opportunity_score": 0,
            "cross_time": 0,
            "headline": "Initializing Market Data...",
            "plain_english": "Loading 500 historical price candles so trend lines are ready immediately.",
            "reason": "Initializing historical candle buffer...",
            "indicators": {},
            "checklist": {},
            "checklist_details": [],
            "levels": {},
        }
        self.last_backtest_result: Optional[Dict[str, Any]] = None
        self.last_evaluated_candle_time: int = 0
        self.last_traded_cross_time: int = -1
        self.traded_cross_times_by_symbol: Dict[str, int] = {}
        self.last_entry_bar_time_by_symbol: Dict[str, int] = {}
        self.last_ai_checked_bar_by_symbol: Dict[str, int] = {}
        self._breakeven_reentered_symbols: Dict[str, int] = {}
        self._executing_signal_lock = threading.Lock()
        self._executing_signal: bool = False

        self.coin_scanner_results: List[Dict[str, Any]] = []
        self.best_coin_pick: Optional[Dict[str, Any]] = None
        self.last_scanner_ts: float = 0.0

        self._ws_task: Optional[asyncio.Task] = None
        self._scanner_task: Optional[asyncio.Task] = None
        self._switch_event = asyncio.Event()

    def set_keep_awake(self, enabled: bool) -> bool:
        """
        Uses Windows Kernel32 SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
        so the PC and network card never go to sleep overnight while the bot is running,
        while still letting the monitor turn off.
        """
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
        hrs = elapsed // 3600
        mins = (elapsed % 3600) // 60
        secs = elapsed % 60
        return f"{hrs:02d}h {mins:02d}m {secs:02d}s"

    def _active_adx_min(self) -> float:
        prof = config.RISK_PROFILES.get(self.portfolio.risk_profile, config.RISK_PROFILES["BALANCED"])
        return float(prof.get("adx_min", config.ADX_CHOP_THRESHOLD))

    def _fetch_candles_for_symbol(self, symbol: str, timeframe: str, limit: int = 500) -> tuple[List[Dict[str, Any]], str]:
        """Fetches historical candles for any symbol from Binance REST APIs with synthetic fallback."""
        for base_url in config.BINANCE_REST_BASES:
            try:
                resp = requests.get(
                    base_url,
                    params={"symbol": symbol.upper(), "interval": timeframe.lower(), "limit": limit},
                    timeout=5,
                )
                if resp.status_code == 200:
                    raw = resp.json()
                    if isinstance(raw, list) and len(raw) >= 30:
                        parsed: List[Dict[str, Any]] = []
                        for idx, k in enumerate(raw):
                            parsed.append({
                                "time": int(k[0]) // 1000,
                                "open": float(k[1]),
                                "high": float(k[2]),
                                "low": float(k[3]),
                                "close": float(k[4]),
                                "volume": float(k[5]),
                                "closed": idx < (len(raw) - 1),
                            })
                        host = base_url.split("//")[1].split("/")[0]
                        return parsed[-config.MAX_CANDLE_BUFFER:], f"BINANCE REST ({host})"
            except Exception:
                continue

        return self._generate_synthetic_candles(symbol, timeframe, limit=limit), "SYNTHETIC_SEED (OFFLINE_FALLBACK)"

    def warmup_historical_candles(self, limit: int = config.HISTORICAL_WARMUP_CANDLES) -> bool:
        """
        Fetches 500 historical candles on startup so EMA-200, EMA-21, ADX-14, ATR-14, and VWAP
        are immediately ready at second zero.
        """
        candles, source = self._fetch_candles_for_symbol(self.symbol, self.timeframe, limit=limit)
        with self._state_lock:
            self.candles = candles
            self.feed_source = source
            self._recompute_analytics(force_regime_log=True)
            self.last_backtest_result = run_backtest(
                self.candles,
                initial_balance=config.INITIAL_BALANCE_USDT,
                allow_shorts=config.ALLOW_SHORTS,
                adx_min_override=self._active_adx_min(),
                risk_per_trade_pct=self.portfolio.risk_per_trade_pct,
            )
        if not self.coin_scanner_results:
            self.scan_all_coins()
        return "BINANCE" in source

    @staticmethod
    def _generate_synthetic_candles(symbol: str, timeframe: str, limit: int = 500) -> List[Dict[str, Any]]:
        base_prices = {"ETHUSDT": 2650.0, "BTCUSDT": 68500.0, "SOLUSDT": 175.0, "BNBUSDT": 590.0}
        seeds = {"ETHUSDT": 42, "BTCUSDT": 77, "SOLUSDT": 101, "BNBUSDT": 202}
        price = base_prices.get(symbol.upper(), 2500.0)
        step_sec = 60 if timeframe == "1m" else (300 if timeframe == "5m" else 900)
        now_sec = (int(time.time()) // step_sec) * step_sec
        start_sec = now_sec - (limit * step_sec)

        rng = random.Random(seeds.get(symbol.upper(), 42))
        candles: List[Dict[str, Any]] = []
        phase = 0.0
        for i in range(limit):
            t = start_sec + (i * step_sec)
            phase += 0.08
            drift = math.sin(phase) * 0.0022 + rng.gauss(0, 0.0018)
            open_p = price
            close_p = max(1.0, open_p * (1.0 + drift))
            high_p = max(open_p, close_p) * (1.0 + abs(rng.gauss(0, 0.0012)))
            low_p = min(open_p, close_p) * (1.0 - abs(rng.gauss(0, 0.0012)))
            vol = max(50.0, 1200.0 * (1.0 + abs(drift) * 350.0 + rng.random() * 0.6))
            candles.append({
                "time": t,
                "open": round(open_p, 2),
                "high": round(high_p, 2),
                "low": round(low_p, 2),
                "close": round(close_p, 2),
                "volume": round(vol, 2),
                "closed": i < (limit - 1),
            })
            price = close_p
        return candles

    def scan_all_coins(self) -> Dict[str, Any]:
        """
        Scans all supported coins (ETH, BTC, SOL, BNB) to rank which coin has the strongest,
        cleanest trend and highest probability setup right now.
        """
        results: List[Dict[str, Any]] = []
        adx_min = self._active_adx_min()
        self.scan_count += 1

        for sym in config.SUPPORTED_SYMBOLS:
            with self._state_lock:
                local_candles = list(self.candles) if (sym == self.symbol and len(self.candles) >= 60) else []
            if local_candles:
                candles = local_candles
            else:
                candles, _ = self._fetch_candles_for_symbol(sym, self.timeframe, limit=config.HISTORICAL_WARMUP_CANDLES)

            df = compute_indicators(candles)
            if df.empty:
                continue

            eval_idx = -2 if (len(df) >= 2 and not bool(candles[-1].get("closed", False))) else -1
            sig = evaluate_row_signal(df, idx=eval_idx, allow_shorts=config.ALLOW_SHORTS, adx_min_override=adx_min)
            bt = run_backtest(
                candles,
                initial_balance=config.INITIAL_BALANCE_USDT,
                allow_shorts=config.ALLOW_SHORTS,
                adx_min_override=adx_min,
                risk_per_trade_pct=self.portfolio.risk_per_trade_pct,
            )

            ind = sig.get("indicators", {})
            bt_bonus = max(-10, min(15, int(bt["net_return_pct"] * 4.0)))
            total_score = int(max(5, min(99, sig.get("opportunity_score", 50) + bt_bonus)))

            direction_label = "Uptrend (Buy Bias)" if sig.get("bias_side") == "LONG" else "Downtrend (Short Bias)"
            if float(ind.get("adx_14", 0.0)) < adx_min:
                direction_label = "Sideways Chop (Avoid)"

            last_closed_bar_time = int(df.iloc[eval_idx]["time"])
            results.append({
                "symbol": sym,
                "label": config.COIN_LABELS.get(sym, sym),
                "price": round(float(ind.get("price", candles[-1]["close"])), 2),
                "opportunity_score": total_score,
                "rules_passed": sig.get("rules_passed_count", 0),
                "rules_total": 6,
                "passed_all_filters": bool(sig.get("passed_all_filters", False)),
                "side": sig.get("side"),
                "trigger_type": sig.get("trigger_type"),
                "cross_time": int(sig.get("cross_time", 0)),
                "last_closed_bar_time": last_closed_bar_time,
                "regime_plain": ind.get("regime_plain", "Scanning"),
                "direction_label": direction_label,
                "adx_14": round(float(ind.get("adx_14", 0.0)), 1),
                "rsi_14": round(float(ind.get("rsi_14", 50.0)), 1),
                "rvol_20": round(float(ind.get("rvol_3bar_max", 1.0)), 2),
                "backtest_return_pct": bt["net_return_pct"],
                "backtest_win_rate": bt["win_rate"],
                "headline": sig.get("headline", ""),
            })

        results.sort(key=lambda x: (x["passed_all_filters"], x["opportunity_score"], x["backtest_return_pct"]), reverse=True)
        with self._state_lock:
            self.coin_scanner_results = results
            self.best_coin_pick = results[0] if results else None
            self.last_scanner_ts = time.time()
        return {
            "coins": results,
            "best_coin": results[0] if results else None,
        }

    def _recompute_analytics(self, force_regime_log: bool = False) -> None:
        with self._state_lock:
            if not self.candles:
                return
            df = compute_indicators(self.candles)
            if df.empty:
                return

            eval_idx = -2 if (len(df) >= 2 and not bool(self.candles[-1].get("closed", False))) else -1
            sig_eval = evaluate_row_signal(
                df,
                idx=eval_idx,
                allow_shorts=config.ALLOW_SHORTS,
                adx_min_override=self._active_adx_min(),
            )

            live_row = df.iloc[-1]
            sig_eval["indicators"]["price"] = round(float(live_row["close"]), 4)
            sig_eval["indicators"]["ema_9"] = round(float(live_row["ema_9"]), 4)
            sig_eval["indicators"]["ema_21"] = round(float(live_row["ema_21"]), 4)
            sig_eval["indicators"]["ema_200"] = round(float(live_row["ema_200"]), 4)
            sig_eval["indicators"]["vwap"] = round(float(live_row["vwap"]), 4)
            self.latest_eval = sig_eval

            tail_df = df.tail(220)
            series_out: List[Dict[str, Any]] = []
            for _, r in tail_df.iterrows():
                series_out.append({
                    "time": int(r["time"]),
                    "open": round(float(r["open"]), 2),
                    "high": round(float(r["high"]), 2),
                    "low": round(float(r["low"]), 2),
                    "close": round(float(r["close"]), 2),
                    "volume": round(float(r["volume"]), 2),
                    "ema_9": round(float(r["ema_9"]), 2),
                    "ema_21": round(float(r["ema_21"]), 2),
                    "ema_200": round(float(r["ema_200"]), 2),
                    "vwap": round(float(r["vwap"]), 2),
                })
            self.chart_series = series_out

        self.ai_agent.analyze_market_regime(
            self.symbol, self.timeframe, self.latest_eval, force=force_regime_log
        )

    def process_kline_event(self, kline: Dict[str, Any], event_symbol: Optional[str] = None) -> None:
        """
        Processes a single Binance WebSocket kline payload:
          1. Validates symbol & interval so a late tick from a previous coin never overwrites the new coin
          2. Updates live candle buffer and chart series immediately (even on new bar rollover)
          3. Evaluates sub-second Stop-Loss, +2R Partial Scale-Out, Trailing Stop, & +3R Take-Profit
          4. On closed candle (`kline['x'] == True`), runs indicator & AI validation pipeline
        """
        pkt_symbol = str(event_symbol or kline.get("s") or "").upper()
        if pkt_symbol and pkt_symbol != self.symbol:
            return
        pkt_interval = str(kline.get("i") or "").lower()
        if pkt_interval and pkt_interval != self.timeframe:
            return

        bar_time = int(kline["t"]) // 1000
        open_p = float(kline["o"])
        high_p = float(kline["h"])
        low_p = float(kline["l"])
        close_p = float(kline["c"])
        vol = float(kline["v"])
        is_closed = bool(kline.get("x", False))

        self.last_tick_ts = time.time()
        self.tick_count += 1

        candle_obj = {
            "time": bar_time,
            "open": open_p,
            "high": high_p,
            "low": low_p,
            "close": close_p,
            "volume": vol,
            "closed": is_closed,
        }

        opened_new_bar = False
        with self._state_lock:
            if not self.candles:
                self.candles.append(candle_obj)
                opened_new_bar = True
            elif self.candles[-1]["time"] == bar_time:
                self.candles[-1] = candle_obj
            elif bar_time > self.candles[-1]["time"]:
                self.candles[-1]["closed"] = True
                self.candles.append(candle_obj)
                opened_new_bar = True
                if len(self.candles) > config.MAX_CANDLE_BUFFER:
                    self.candles = self.candles[-config.MAX_CANDLE_BUFFER:]

            ind = self.latest_eval.get("indicators", {})
            atr_val = float(ind.get("atr_14", close_p * 0.004))
            ema_21 = float(ind.get("ema_21", close_p))

            if self.chart_series and self.chart_series[-1]["time"] == bar_time:
                self.chart_series[-1].update({
                    "open": round(open_p, 2),
                    "high": round(high_p, 2),
                    "low": round(low_p, 2),
                    "close": round(close_p, 2),
                    "volume": round(vol, 2),
                })
            elif opened_new_bar:
                self._recompute_analytics(force_regime_log=False)

            if ind:
                ind["price"] = round(close_p, 4)

        # 1. Sub-Second Risk & Exit Check (runs on EVERY tick)
        prev_scaled = bool(self.portfolio.position and self.portfolio.position.get("scaled_out"))
        closed_trade = self.portfolio.on_price_tick(
            price=close_p,
            atr_val=atr_val,
            ema_21=ema_21,
            candle_time=bar_time,
        )
        now_scaled = bool(self.portfolio.position and self.portfolio.position.get("scaled_out"))
        if (not prev_scaled) and now_scaled and self.portfolio.position is not None:
            pos = self.portfolio.position
            self.ai_agent.add_thought(
                "RISK_ENGINE",
                f"Reached +2R milestone on {pos['symbol']}! Banked 50% profit (+${pos.get('banked_pnl', 0):.2f}) "
                f"and moved Stop-Loss to risk-free Breakeven (${pos['stop_loss']:.2f}).",
                confidence=96,
                action="SCALE_OUT_2R",
            )

        if closed_trade is not None:
            pnl = closed_trade["net_pnl"]
            sign = "+" if pnl >= 0 else ""
            self.ai_agent.add_thought(
                "RISK_ENGINE",
                f"Closed {closed_trade['side_plain']} trade on {closed_trade['symbol']} at ${closed_trade['exit_price']:.2f} "
                f"({closed_trade['reason_plain']}): Net Profit/Loss {sign}${pnl:.2f} (after ${closed_trade['fees']:.2f} fee).",
                confidence=95,
                action="EXIT",
            )
            # Allow 1 second-chance pullback re-entry (after 3-bar cooldown) if stopped out at profitable Breakeven Shield
            if closed_trade.get("reason") == "BREAKEVEN_STOP":
                sym_closed = closed_trade["symbol"]
                prev_cross = self.traded_cross_times_by_symbol.get(sym_closed, -1)
                if prev_cross > 0 and self._breakeven_reentered_symbols.get(sym_closed) != prev_cross:
                    self._breakeven_reentered_symbols[sym_closed] = prev_cross
                    self.traded_cross_times_by_symbol[sym_closed] = -1
                    if sym_closed == self.symbol:
                        self.last_traded_cross_time = -1
                    step_sec = 60 if self.timeframe == "1m" else (300 if self.timeframe == "5m" else 900)
                    self.last_entry_bar_time_by_symbol[sym_closed] = bar_time - (3 * step_sec)

        # 2. Closed-Candle Signal Detection & Non-Blocking AI Execution Gate
        if is_closed and bar_time != self.last_evaluated_candle_time:
            self.last_evaluated_candle_time = bar_time
            self._recompute_analytics(force_regime_log=False)
            self._schedule_signal_check(bar_time)
        elif self.tick_count % 2 == 0:
            self._recompute_analytics(force_regime_log=False)

    def _schedule_signal_check(self, bar_time: int) -> None:
        """Runs AI signal validation in a background thread so WebSocket ticks and stop-losses never freeze."""
        try:
            loop = asyncio.get_running_loop()
            loop.create_task(asyncio.to_thread(self._maybe_execute_signal, bar_time))
        except RuntimeError:
            self._maybe_execute_signal(bar_time)

    def _maybe_execute_signal(self, candle_time: int) -> Optional[Dict[str, Any]]:
        if not self.autonomous_enabled or self._executing_signal:
            return None
        if not self._executing_signal_lock.acquire(blocking=False):
            return None

        self._executing_signal = True
        try:
            if self.portfolio.position is not None:
                return None

            sig = self.latest_eval
            cross_time = int(sig.get("cross_time", 0))
            if not sig.get("passed_all_filters") or sig.get("side") not in ("LONG", "SHORT"):
                return None

            if candle_time > 0 and self.last_ai_checked_bar_by_symbol.get(self.symbol) == candle_time:
                return None

            step_sec = 60 if self.timeframe == "1m" else (300 if self.timeframe == "5m" else 900)
            last_entry_t = self.last_entry_bar_time_by_symbol.get(self.symbol, 0)
            if candle_time > 0 and last_entry_t > 0 and (candle_time - last_entry_t) < (6 * step_sec):
                return None

            last_sym_cross = self.traded_cross_times_by_symbol.get(self.symbol, self.last_traded_cross_time)
            if cross_time > 0 and cross_time == last_sym_cross:
                return None

            can_open, reason_msg = self.portfolio.can_open_trade(sig["indicators"].get("price"))
            if not can_open:
                self.ai_agent.add_thought("RISK_ENGINE", f"New signal skipped: {reason_msg}", confidence=80)
                return None

            if candle_time > 0:
                self.last_ai_checked_bar_by_symbol[self.symbol] = candle_time

            with self._state_lock:
                candles_snapshot = list(self.candles)

            ai_decision = self.ai_agent.validate_trade(
                symbol=self.symbol,
                timeframe=self.timeframe,
                signal_eval=sig,
                candles=candles_snapshot,
            )

            if ai_decision["action"] == "APPROVE" and ai_decision["confidence"] >= config.AI_MIN_CONFIDENCE:
                ind = sig["indicators"]
                pos = self.portfolio.open_position(
                    symbol=self.symbol,
                    side=sig["side"],
                    market_price=float(ind["price"]),
                    atr_val=float(ind["atr_14"]),
                    candle_time=candle_time,
                    stop_loss=ai_decision.get("recommended_stop_loss"),
                    take_profit=ai_decision.get("recommended_take_profit"),
                    ai_confidence=ai_decision["confidence"],
                    ai_reason=ai_decision["reason"],
                )
                if pos is not None:
                    self.last_traded_cross_time = cross_time
                    self.traded_cross_times_by_symbol[self.symbol] = cross_time
                    self.last_entry_bar_time_by_symbol[self.symbol] = candle_time
                    self.ai_agent.add_thought(
                        "EXECUTION",
                        f"Opened {pos['side_plain']} on {pos['symbol']} at ${pos['entry_price']:.2f} "
                        f"(Position Size: ${pos['initial_notional']:.2f}, Risking ~${pos['initial_dollar_risk']:.2f} to make ~${pos['target_dollar_reward']:.2f}).",
                        confidence=ai_decision["confidence"],
                        action="OPEN_" + pos["side"],
                    )
                    return pos
            return None
        finally:
            self._executing_signal = False
            self._executing_signal_lock.release()

    def trigger_simulated_signal(self, requested_side: str = "AUTO") -> Dict[str, Any]:
        """
        Allows the user to test the full Argon 4 AI Validation + Paper Execution pipeline
        on demand from the web dashboard without waiting for a natural 5m crossover.
        """
        if not self.candles:
            self.warmup_historical_candles()

        ind = self.latest_eval.get("indicators", {})
        price = float(ind.get("price") or self.candles[-1]["close"])
        atr = float(ind.get("atr_14") or (price * 0.004))
        side = requested_side.upper()
        if side not in ("LONG", "SHORT"):
            side = self.latest_eval.get("bias_side", "LONG")

        can_open, msg = self.portfolio.can_open_trade(price)
        if not can_open:
            return {"status": "blocked", "message": msg}

        levels = calculate_trade_levels(price, atr, side)
        synthetic_eval = {
            "signal": "BULLISH_CROSSOVER" if side == "LONG" else "BEARISH_CROSSOVER",
            "side": side,
            "bias_side": side,
            "passed_all_filters": True,
            "reason": f"Test {side} signal triggered by user from dashboard.",
            "indicators": {
                **ind,
                "price": price,
                "adx_14": max(float(ind.get("adx_14", 28.0)), 28.5),
                "adx_slope": max(float(ind.get("adx_slope", 1.2)), 1.25),
                "plus_di": 32.0 if side == "LONG" else 14.0,
                "minus_di": 14.0 if side == "LONG" else 32.0,
                "rvol_20": max(float(ind.get("rvol_20", 1.5)), 1.55),
                "rvol_3bar_max": max(float(ind.get("rvol_3bar_max", 1.6)), 1.65),
                "rsi_14": 56.5 if side == "LONG" else 43.5,
            },
            "levels": levels,
        }

        ai_decision = self.ai_agent.validate_trade(
            symbol=self.symbol,
            timeframe=self.timeframe,
            signal_eval=synthetic_eval,
            candles=self.candles,
        )

        if ai_decision["action"] == "APPROVE":
            candle_time = int(self.candles[-1]["time"]) if self.candles else int(time.time())
            pos = self.portfolio.open_position(
                symbol=self.symbol,
                side=side,
                market_price=price,
                atr_val=atr,
                candle_time=candle_time,
                stop_loss=ai_decision.get("recommended_stop_loss"),
                take_profit=ai_decision.get("recommended_take_profit"),
                ai_confidence=ai_decision["confidence"],
                ai_reason=ai_decision["reason"],
            )
            if pos:
                self.ai_agent.add_thought(
                    "EXECUTION",
                    f"Opened {pos['side_plain']} on {pos['symbol']} at ${pos['entry_price']:.2f} "
                    f"(Position Size: ${pos['initial_notional']:.2f}, Safety Stop: ${pos['stop_loss']:.2f}, Profit Goal: ${pos['take_profit_3r']:.2f}).",
                    confidence=ai_decision["confidence"],
                    action="OPEN_" + pos["side"],
                )
                return {"status": "executed", "position": pos, "ai_decision": ai_decision}

        return {"status": "rejected", "ai_decision": ai_decision}

    def run_historical_backtest(self) -> Dict[str, Any]:
        if not self.candles:
            self.warmup_historical_candles()
        res = run_backtest(
            self.candles,
            initial_balance=config.INITIAL_BALANCE_USDT,
            allow_shorts=config.ALLOW_SHORTS,
            adx_min_override=self._active_adx_min(),
            risk_per_trade_pct=self.portfolio.risk_per_trade_pct,
        )
        self.last_backtest_result = res
        self.ai_agent.add_thought(
            "BACKTEST",
            f"Tested strategy on the last {len(self.candles)} candles of {self.symbol} ({self.timeframe}): "
            f"{res['total_trades']} trades, {res['win_rate']}% Win Rate, Net Profit {'+' if res['net_pnl'] >= 0 else ''}${res['net_pnl']:.2f} "
            f"({res['net_return_pct']:+.2f}%).",
            confidence=94,
        )
        return res

    async def switch_market(self, symbol: str, timeframe: str) -> Dict[str, Any]:
        symbol = symbol.upper()
        timeframe = timeframe.lower()
        if symbol not in config.SUPPORTED_SYMBOLS:
            symbol = config.DEFAULT_SYMBOL
        if timeframe not in config.SUPPORTED_TIMEFRAMES:
            timeframe = config.DEFAULT_TIMEFRAME

        if self.portfolio.position is not None and self.portfolio.position["symbol"] != symbol:
            cur_price = float(self.latest_eval.get("indicators", {}).get("price", self.portfolio.position["entry_price"]))
            self.portfolio.close_position(cur_price, reason="SYMBOL_SWITCH")

        self.symbol = symbol
        self.timeframe = timeframe
        self.last_traded_cross_time = self.traded_cross_times_by_symbol.get(symbol, -1)
        self.portfolio.update_bot_preferences(symbol=self.symbol, timeframe=self.timeframe)
        self._switch_event.set()
        await asyncio.to_thread(self.warmup_historical_candles)
        await asyncio.to_thread(self.scan_all_coins)
        self._switch_event.set()
        self.ai_agent.add_thought(
            "SYSTEM",
            f"Switched chart and bot to {config.COIN_LABELS.get(self.symbol, self.symbol)} ({self.timeframe} candles).",
            confidence=100,
        )
        return self.get_state_snapshot(include_candles=True)

    async def start(self) -> None:
        if self.running:
            return
        self.running = True
        self.started_at_ts = time.time()
        self.set_keep_awake(True)
        self.ai_agent.add_thought(
            "SYSTEM",
            "Windows AFK Keep-Awake activated: PC and network adapter will stay awake overnight (monitor can still sleep).",
            confidence=100,
        )
        await asyncio.to_thread(self.warmup_historical_candles)
        self._ws_task = asyncio.create_task(self._ws_watchdog_loop())
        self._scanner_task = asyncio.create_task(self._background_scanner_loop())

    async def stop(self) -> None:
        self.running = False
        self.set_keep_awake(False)
        self._switch_event.set()
        for task in (self._ws_task, self._scanner_task):
            if task and not task.done():
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass

    async def check_and_catch_multi_coin_signal(self) -> Optional[Dict[str, Any]]:
        """
        If Auto-Switch to Best Coin is ON and no position is open:
          1. Immediately catches any coin that just passed all 6/6 entry rules on its latest closed candle!
          2. Or switches to the #1 highest-scoring coin if its score beats the current coin by >= 10 points.
        """
        if not self.auto_rotate_coins or self.portfolio.position is not None:
            return None

        # 1. Check if any coin has a live 6/6 confirmed signal ready right now
        step_sec = 60 if self.timeframe == "1m" else (300 if self.timeframe == "5m" else 900)
        for coin_entry in self.coin_scanner_results:
            sym = coin_entry["symbol"]
            cross_time = int(coin_entry.get("cross_time", 0))
            trig_type = coin_entry.get("trigger_type")
            bar_time = int(coin_entry.get("last_closed_bar_time") or time.time())
            last_entry_t = self.last_entry_bar_time_by_symbol.get(sym, 0)
            in_cooldown = (bar_time > 0 and last_entry_t > 0 and (bar_time - last_entry_t) < (6 * step_sec))
            already_traded = (cross_time > 0 and cross_time == self.traded_cross_times_by_symbol.get(sym, -1))
            already_ai_checked = (bar_time > 0 and self.last_ai_checked_bar_by_symbol.get(sym) == bar_time)
            if (
                coin_entry.get("passed_all_filters")
                and coin_entry.get("side") in ("LONG", "SHORT")
                and not in_cooldown
                and not already_traded
                and not already_ai_checked
            ):
                if sym != self.symbol:
                    self.ai_agent.add_thought(
                        "SCANNER",
                        f"Multi-Coin Catcher detected 6/6 {coin_entry['side']} ({trig_type}) signal on {coin_entry['label']}! Switching immediately to validate & execute.",
                        confidence=95,
                    )
                    await self.switch_market(sym, self.timeframe)
                return await asyncio.to_thread(self._maybe_execute_signal, bar_time)

        # 2. Otherwise rotate to the #1 highest-scoring coin if significantly stronger
        if self.best_coin_pick:
            best_sym = self.best_coin_pick["symbol"]
            best_score = int(self.best_coin_pick["opportunity_score"])
            cur_score = int(self.latest_eval.get("opportunity_score", 0))
            if best_sym != self.symbol and best_score >= cur_score + 10:
                self.ai_agent.add_thought(
                    "SCANNER",
                    f"Auto-Pick Best Coin switched from {self.symbol} (Score {cur_score}) to {best_sym} (Score {best_score} — {self.best_coin_pick['regime_plain']}).",
                    confidence=best_score,
                )
                await self.switch_market(best_sym, self.timeframe)
        return None

    async def _background_scanner_loop(self) -> None:
        """Periodically refreshes Windows Keep-Awake and scans all 4 coins every 30s to catch overnight breakouts."""
        while self.running:
            try:
                await asyncio.sleep(30.0)
                if not self.running:
                    break
                if self.keep_awake_active:
                    self.set_keep_awake(True)
                await asyncio.to_thread(self.scan_all_coins)
                await self.check_and_catch_multi_coin_signal()
            except asyncio.CancelledError:
                break
            except Exception:
                continue

    async def _ws_watchdog_loop(self) -> None:
        """
        Resilient WebSocket connection loop with exponential backoff (1s, 2s, 4s, max 10s).
        Automatically rotates across Binance WebSocket endpoints and falls back to live ticks if blocked.
        """
        backoff = config.WS_BACKOFF_INITIAL
        endpoint_idx = 0

        while self.running:
            self._switch_event.clear()
            stream_name = f"{self.symbol.lower()}@kline_{self.timeframe}"
            base_ws = config.BINANCE_WS_BASES[endpoint_idx % len(config.BINANCE_WS_BASES)]
            ws_url = f"{base_ws}/{stream_name}"

            try:
                async with websockets.connect(
                    ws_url,
                    ping_interval=config.WS_PING_INTERVAL,
                    ping_timeout=config.WS_PING_TIMEOUT,
                    close_timeout=5,
                ) as ws:
                    self.ws_connected = True
                    self.feed_source = f"LIVE BINANCE STREAM ({base_ws.split('//')[1].split('/')[0]})"
                    backoff = config.WS_BACKOFF_INITIAL

                    while self.running and not self._switch_event.is_set():
                        try:
                            raw_msg = await asyncio.wait_for(ws.recv(), timeout=5.0)
                            data = json.loads(raw_msg)
                            if "k" in data and data.get("s", "").upper() == self.symbol:
                                self.process_kline_event(data["k"], event_symbol=data.get("s"))
                        except asyncio.TimeoutError:
                            continue

            except asyncio.CancelledError:
                break
            except Exception:
                self.ws_connected = False
                self.reconnect_count += 1
                endpoint_idx += 1
                self.feed_source = f"RECONNECTING (retry in {backoff:.0f}s)"
                self._emulate_fallback_tick()

                try:
                    await asyncio.wait_for(self._switch_event.wait(), timeout=backoff)
                except asyncio.TimeoutError:
                    pass
                backoff = min(config.WS_BACKOFF_MAX, backoff * 2.0)

    def _emulate_fallback_tick(self) -> None:
        """Keeps paper trading responsive during brief network reconnects."""
        with self._state_lock:
            if not self.candles:
                return
            last = dict(self.candles[-1])
            active_sym = self.symbol
            active_tf = self.timeframe

        price = float(last["close"]) * (1.0 + random.uniform(-0.0004, 0.0004))
        now_ms = int(time.time() * 1000)
        step_sec = 60 if active_tf == "1m" else (300 if active_tf == "5m" else 900)
        bar_start_ms = ((now_ms // 1000) // step_sec) * step_sec * 1000
        is_new_bar = (bar_start_ms // 1000) > int(last["time"])

        if is_new_bar:
            self.process_kline_event({
                "s": active_sym,
                "i": active_tf,
                "t": int(last["time"]) * 1000,
                "o": last["open"],
                "h": last["high"],
                "l": last["low"],
                "c": last["close"],
                "v": last["volume"],
                "x": True,
            }, event_symbol=active_sym)

        self.process_kline_event({
            "s": active_sym,
            "i": active_tf,
            "t": bar_start_ms,
            "o": price if is_new_bar else last["open"],
            "h": max(price, float(last["high"])) if not is_new_bar else price,
            "l": min(price, float(last["low"])) if not is_new_bar else price,
            "c": round(price, 2),
            "v": round(float(last["volume"]) + random.uniform(2.0, 15.0), 2) if not is_new_bar else 10.0,
            "x": False,
        }, event_symbol=active_sym)

    def get_state_snapshot(self, include_candles: bool = False) -> Dict[str, Any]:
        with self._state_lock:
            ind = self.latest_eval.get("indicators", {})
            mark_price = ind.get("price") if ind else (self.candles[-1]["close"] if self.candles else None)
            port_summary = self.portfolio.get_summary(mark_price=mark_price, active_symbol=self.symbol)

            for item in self.coin_scanner_results:
                if item["symbol"] == self.symbol and ind:
                    item["price"] = round(float(ind.get("price", item["price"])), 2)
                    item["adx_14"] = round(float(ind.get("adx_14", item["adx_14"])), 1)
                    item["rules_passed"] = self.latest_eval.get("rules_passed_count", item["rules_passed"])
                    item["regime_plain"] = ind.get("regime_plain", item["regime_plain"])

            snapshot = {
                "timestamp": datetime.now(timezone.utc).strftime("%H:%M:%S UTC"),
                "symbol": self.symbol,
                "symbol_label": config.COIN_LABELS.get(self.symbol, self.symbol),
                "timeframe": self.timeframe,
                "supported_symbols": config.SUPPORTED_SYMBOLS,
                "coin_labels": config.COIN_LABELS,
                "supported_timeframes": config.SUPPORTED_TIMEFRAMES,
                "autonomous_enabled": self.autonomous_enabled,
                "auto_rotate_coins": self.auto_rotate_coins,
                "keep_awake_active": self.keep_awake_active,
                "uptime_seconds": max(0, int(time.time() - self.started_at_ts)),
                "uptime_formatted": self._format_uptime(),
                "scan_count": self.scan_count,
                "ws_connected": self.ws_connected,
                "feed_source": self.feed_source,
                "reconnect_count": self.reconnect_count,
                "tick_count": self.tick_count,
                "signal_eval": self.latest_eval,
                "portfolio": port_summary,
                "ai_thoughts": list(self.ai_agent.thoughts[:30]),
                "backtest_summary": self.last_backtest_result,
                "coin_scanner": {
                    "coins": list(self.coin_scanner_results),
                    "best_coin": self.best_coin_pick,
                },
                "latest_candle": dict(self.chart_series[-1]) if self.chart_series else None,
            }
            if include_candles:
                snapshot["candles"] = list(self.chart_series)
            return snapshot


# Global singleton instance shared with FastAPI server
bot_instance = CryptoTradingBot()


if __name__ == "__main__":
    print(f"[Argon 4 Engine] Starting Autonomous Crypto Trading Bot & Dashboard on http://{config.HOST}:{config.PORT}")
    uvicorn.run("server:app", host=config.HOST, port=config.PORT, reload=False, log_level="info")

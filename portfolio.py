"""
Virtual Portfolio & Institutional Risk Management Engine.
Emulates realistic 0.075% exchange fees, slippage, volatility-adjusted position sizing,
partial scale-out at +2R, fee-adjusted breakeven stop (+0.20%), Chandelier trailing stops,
manual trade controls, -3.0% daily circuit breaker, and atomic state/settings persistence.
"""
from __future__ import annotations

import json
import os
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import config
from indicators import calculate_trade_levels


REASON_PLAIN_LABELS = {
    "TAKE_PROFIT_3R": "Hit Full Profit Goal (+3R)",
    "TRAILING_STOP": "Locked-In Profit (Trailing Stop)",
    "BREAKEVEN_STOP": "Breakeven Shield Locked (+Profit)",
    "STOP_LOSS": "Safety Stop-Loss Hit (-1R)",
    "MANUAL_CLOSE": "Closed Manually by You",
    "MANUAL_EXIT": "Closed Manually by You",
    "SYMBOL_SWITCH": "Closed on Coin Switch",
}


class VirtualPortfolio:
    def __init__(self, state_file: Optional[Path] = config.STATE_FILE, auto_load: bool = True):
        self._lock = threading.RLock()
        self.state_file = state_file
        self.initial_balance = float(config.INITIAL_BALANCE_USDT)
        self.cash_balance = float(config.INITIAL_BALANCE_USDT)
        self.day_start_equity = float(config.INITIAL_BALANCE_USDT)
        self.current_utc_day = self._utc_day_str()
        self.total_fees_paid = 0.0

        # Persisted Bot & Risk Settings (Default to BALANCED + Auto-Rotate ON for overnight AFK)
        self.risk_profile = "BALANCED"
        self.risk_per_trade_pct = float(config.RISK_PROFILES["BALANCED"]["risk_per_trade_pct"])
        self.max_position_pct = float(config.RISK_PROFILES["BALANCED"]["max_position_pct"])
        self.saved_symbol = config.DEFAULT_SYMBOL
        self.saved_timeframe = config.DEFAULT_TIMEFRAME
        self.saved_autonomous_enabled = True
        self.saved_auto_rotate_coins = True

        self.position: Optional[Dict[str, Any]] = None
        self.trade_history: List[Dict[str, Any]] = []
        self.chart_markers: List[Dict[str, Any]] = []
        self.equity_history: List[Dict[str, Any]] = [
            {"time": int(time.time()), "equity": self.initial_balance}
        ]

        if auto_load and self.state_file and self.state_file.exists():
            self.load_state()

    @staticmethod
    def _utc_day_str() -> str:
        return datetime.now(timezone.utc).strftime("%Y-%m-%d")

    def set_risk_profile(self, profile_name: str) -> Dict[str, Any]:
        with self._lock:
            key = str(profile_name or "BALANCED").upper()
            if key not in config.RISK_PROFILES:
                key = "BALANCED"
            prof = config.RISK_PROFILES[key]
            self.risk_profile = key
            self.risk_per_trade_pct = float(prof["risk_per_trade_pct"])
            self.max_position_pct = float(prof["max_position_pct"])
            self.save_state()
            return prof

    def update_bot_preferences(
        self,
        symbol: Optional[str] = None,
        timeframe: Optional[str] = None,
        autonomous_enabled: Optional[bool] = None,
        auto_rotate_coins: Optional[bool] = None,
    ) -> None:
        with self._lock:
            if symbol is not None:
                self.saved_symbol = symbol.upper()
            if timeframe is not None:
                self.saved_timeframe = timeframe.lower()
            if autonomous_enabled is not None:
                self.saved_autonomous_enabled = bool(autonomous_enabled)
            if auto_rotate_coins is not None:
                self.saved_auto_rotate_coins = bool(auto_rotate_coins)
            self.save_state()

    def _check_daily_rollover(self, current_equity: float) -> None:
        today = self._utc_day_str()
        if today != self.current_utc_day:
            self.current_utc_day = today
            self.day_start_equity = current_equity

    def get_total_equity(self, mark_price: Optional[float] = None) -> float:
        with self._lock:
            if self.position is None:
                return round(self.cash_balance, 2)

            price = float(mark_price if mark_price is not None else self.position.get("current_price", self.position["entry_price"]))
            side = self.position["side"]
            qty = float(self.position["qty"])
            entry = float(self.position["entry_price"])
            locked = float(self.position["margin_locked"])

            if side == "LONG":
                unrealized = (price - entry) * qty
            else:
                unrealized = (entry - price) * qty

            return round(self.cash_balance + locked + unrealized, 2)

    def get_daily_pnl(self, mark_price: Optional[float] = None) -> Dict[str, Any]:
        with self._lock:
            eq = self.get_total_equity(mark_price)
            self._check_daily_rollover(eq)
            pnl_usd = eq - self.day_start_equity
            pnl_pct = (pnl_usd / self.day_start_equity) * 100.0 if self.day_start_equity > 0 else 0.0
            return {
                "daily_pnl_usd": round(pnl_usd, 2),
                "daily_pnl_pct": round(pnl_pct, 2),
                "circuit_breaker_tripped": (pnl_pct / 100.0) <= config.DAILY_CIRCUIT_BREAKER_PCT,
            }

    def can_open_trade(self, mark_price: Optional[float] = None) -> tuple[bool, str]:
        with self._lock:
            if self.position is not None:
                return False, "Already in an active trade (max 1 trade at a time for safety)."
            daily = self.get_daily_pnl(mark_price)
            if daily["circuit_breaker_tripped"]:
                return False, f"Daily Safety Brake triggered ({daily['daily_pnl_pct']:.2f}% <= {config.DAILY_CIRCUIT_BREAKER_PCT * 100:.1f}%). Paused until 00:00 UTC."
            if self.cash_balance < 25.0:
                return False, "Insufficient free cash balance."
            return True, "Ready"

    def calculate_position_size(self, entry_price: float, stop_loss: float) -> Dict[str, float]:
        """
        Volatility-adjusted position sizing (USDT-M Perpetuals):
        Risks `self.risk_per_trade_pct` of total equity ($10 on $1,000) based on stop distance + 0.15% round-trip fee,
        allowing up to `self.max_position_pct` (2.5x on Balanced) notional while locking at most 50% of cash as margin.
        """
        with self._lock:
            equity = self.get_total_equity(entry_price)
            stop_dist_pct = abs(entry_price - stop_loss) / max(entry_price, 1e-9)
            effective_loss_pct = stop_dist_pct + (2.0 * config.EXCHANGE_FEE_RATE)

            target_risk_usd = equity * self.risk_per_trade_pct
            ideal_notional = target_risk_usd / max(effective_loss_pct, 1e-6)

            max_notional = equity * self.max_position_pct
            min_notional = min(max_notional, equity * config.MIN_POSITION_PCT)
            notional_usd = max(min_notional, min(max_notional, ideal_notional))
            margin_locked = min(notional_usd, self.cash_balance * config.MAX_MARGIN_LOCK_PCT)

            qty = notional_usd / max(entry_price, 1e-9)
            entry_fee = notional_usd * config.EXCHANGE_FEE_RATE
            actual_risk_usd = notional_usd * effective_loss_pct

            return {
                "notional_usd": round(float(notional_usd), 2),
                "margin_locked": round(float(margin_locked), 2),
                "qty": float(qty),
                "entry_fee": round(float(entry_fee), 4),
                "actual_risk_usd": round(float(actual_risk_usd), 2),
            }

    @staticmethod
    def _sanitize_levels(
        fill_price: float,
        atr_val: float,
        side: str,
        stop_loss: Optional[float],
        take_profit: Optional[float],
    ) -> Dict[str, float]:
        """
        Ensures any AI-suggested stop_loss or take_profit is strictly on the valid side of fill_price,
        never stretches beyond 1.35x of the standard ATR risk distance, and preserves 1:3 R:R geometry.
        """
        base = calculate_trade_levels(fill_price, atr_val, side)
        min_dist = fill_price * config.MIN_STOP_DISTANCE_PCT
        max_dist = max(base["risk_distance"] * 1.35, min_dist * 1.5)

        if side == "LONG":
            if stop_loss is not None and min_dist <= (fill_price - float(stop_loss)) <= max_dist:
                final_sl = float(stop_loss)
            else:
                final_sl = base["stop_loss"]
            risk_dist = abs(fill_price - final_sl)
            scale_2r = fill_price + (2.0 * risk_dist)
            if take_profit is not None and scale_2r < float(take_profit) <= (fill_price + 3.6 * risk_dist):
                final_tp = float(take_profit)
            else:
                final_tp = fill_price + (3.0 * risk_dist)
        else:
            if stop_loss is not None and min_dist <= (float(stop_loss) - fill_price) <= max_dist:
                final_sl = float(stop_loss)
            else:
                final_sl = base["stop_loss"]
            risk_dist = abs(final_sl - fill_price)
            scale_2r = fill_price - (2.0 * risk_dist)
            if take_profit is not None and (fill_price - 3.6 * risk_dist) <= float(take_profit) < scale_2r and float(take_profit) > 0:
                final_tp = float(take_profit)
            else:
                final_tp = fill_price - (3.0 * risk_dist)

        return {
            "stop_loss": round(final_sl, 4),
            "scale_out_2r": round(scale_2r, 4),
            "take_profit_3r": round(final_tp, 4),
            "breakeven_stop": base["breakeven_stop"],
        }

    @staticmethod
    def _compute_progress_pct(side: str, price: float, sl: float, tp: float) -> float:
        """Computes 0-100% progress between initial Stop-Loss (0%) and 3R Take-Profit (100%)."""
        total_span = abs(tp - sl)
        if total_span <= 1e-9:
            return 25.0
        if side == "LONG":
            raw = ((price - sl) / total_span) * 100.0
        else:
            raw = ((sl - price) / total_span) * 100.0
        return round(max(0.0, min(100.0, raw)), 1)

    def open_position(
        self,
        symbol: str,
        side: str,
        market_price: float,
        atr_val: float,
        candle_time: Optional[int] = None,
        stop_loss: Optional[float] = None,
        take_profit: Optional[float] = None,
        ai_confidence: int = 85,
        ai_reason: str = "",
    ) -> Optional[Dict[str, Any]]:
        with self._lock:
            can_open, _ = self.can_open_trade(market_price)
            if not can_open:
                return None

            side = side.upper()
            fill_price = market_price * (1.0 + config.SLIPPAGE_RATE if side == "LONG" else 1.0 - config.SLIPPAGE_RATE)
            sanitized = self._sanitize_levels(fill_price, atr_val, side, stop_loss, take_profit)

            final_sl = sanitized["stop_loss"]
            final_tp = sanitized["take_profit_3r"]
            scale_2r = sanitized["scale_out_2r"]
            breakeven_sl = sanitized["breakeven_stop"]

            sizing = self.calculate_position_size(fill_price, final_sl)
            notional_usd = sizing["notional_usd"]
            margin_locked = sizing["margin_locked"]
            entry_fee = sizing["entry_fee"]
            qty = sizing["qty"]

            if self.cash_balance < (margin_locked + entry_fee):
                return None

            self.cash_balance -= (margin_locked + entry_fee)
            self.total_fees_paid += entry_fee
            now_ts = int(candle_time or time.time())
            risk_usd = max(sizing["actual_risk_usd"], 1.0)

            self.position = {
                "id": f"TRD-{int(time.time() * 1000) % 1000000}",
                "symbol": symbol.upper(),
                "side": side,
                "side_plain": "BUY (Betting Price Goes Up)" if side == "LONG" else "SELL / SHORT (Betting Price Goes Down)",
                "entry_time": now_ts,
                "opened_wall_ts": int(time.time()),
                "entry_timestamp_iso": datetime.now(timezone.utc).strftime("%H:%M:%S UTC"),
                "entry_price": round(fill_price, 4),
                "current_price": round(fill_price, 4),
                "initial_qty": qty,
                "qty": qty,
                "initial_notional": notional_usd,
                "margin_locked": margin_locked,
                "stop_loss": final_sl,
                "initial_stop_loss": final_sl,
                "scale_out_2r": scale_2r,
                "take_profit_3r": final_tp,
                "breakeven_stop": breakeven_sl,
                "breakeven_locked": False,
                "atr_at_entry": round(float(atr_val), 4),
                "extreme_price": round(fill_price, 4),
                "scaled_out": False,
                "banked_pnl": 0.0,
                "realized_pnl": -entry_fee,
                "fees_paid": entry_fee,
                "initial_dollar_risk": risk_usd,
                "target_dollar_reward": round(risk_usd * 3.0, 2),
                "unrealized_pnl": 0.0,
                "unrealized_pnl_pct": 0.0,
                "total_trade_pnl": round(-entry_fee, 2),
                "current_r_multiple": 0.0,
                "progress_pct": 25.0,
                "ai_confidence": ai_confidence,
                "ai_reason": ai_reason,
            }

            self.chart_markers.append({
                "symbol": symbol.upper(),
                "time": now_ts,
                "position": "belowBar" if side == "LONG" else "aboveBar",
                "color": "#10b981" if side == "LONG" else "#f43f5e",
                "shape": "arrowUp" if side == "LONG" else "arrowDown",
                "text": f"{'BUY' if side == 'LONG' else 'SHORT'} @ ${fill_price:.2f}",
            })
            self.chart_markers = self.chart_markers[-80:]
            self.save_state()
            return dict(self.position)

    def on_price_tick(
        self,
        price: float,
        atr_val: Optional[float] = None,
        ema_21: Optional[float] = None,
        candle_time: Optional[int] = None,
    ) -> Optional[Dict[str, Any]]:
        """
        Evaluates open position on every sub-second WebSocket tick:
          1. Updates unrealized PnL, total trade PnL, progress bar, and R-multiple
          2. Triggers Hard Stop-Loss or Trailing Stop
          3. Triggers +2.0R 50% Partial Scale-Out & moves SL to Fee-Adjusted Breakeven (+0.20%)
          4. Updates Chandelier Trailing Stop once in Runner mode
          5. Triggers +3.0R Final Take-Profit
        """
        with self._lock:
            if self.position is None:
                return None

            pos = self.position
            side = pos["side"]
            entry = float(pos["entry_price"])
            qty = float(pos["qty"])
            atr = float(atr_val if atr_val and atr_val > 0 else pos.get("atr_at_entry", entry * 0.004))

            pos["current_price"] = round(price, 4)

            if side == "LONG":
                pos["extreme_price"] = round(max(float(pos["extreme_price"]), price), 4)
                unrealized = (price - entry) * qty
            else:
                pos["extreme_price"] = round(min(float(pos["extreme_price"]), price), 4)
                unrealized = (entry - price) * qty

            total_open_net = float(pos["realized_pnl"]) + unrealized
            pos["unrealized_pnl"] = round(unrealized, 2)
            pos["unrealized_pnl_pct"] = round((unrealized / max(float(pos["margin_locked"]), 1e-9)) * 100.0, 2)
            pos["total_trade_pnl"] = round(total_open_net, 2)
            pos["current_r_multiple"] = round(total_open_net / max(float(pos["initial_dollar_risk"]), 1e-9), 2)
            pos["progress_pct"] = self._compute_progress_pct(
                side, price, float(pos["initial_stop_loss"]), float(pos["take_profit_3r"])
            )

            # 1. Check Stop-Loss / Breakeven Shield / Trailing Stop
            if side == "LONG" and price <= float(pos["stop_loss"]):
                reason = "TRAILING_STOP" if pos["scaled_out"] else ("BREAKEVEN_STOP" if pos.get("breakeven_locked") else "STOP_LOSS")
                return self.close_position(price, reason=reason, candle_time=candle_time)
            if side == "SHORT" and price >= float(pos["stop_loss"]):
                reason = "TRAILING_STOP" if pos["scaled_out"] else ("BREAKEVEN_STOP" if pos.get("breakeven_locked") else "STOP_LOSS")
                return self.close_position(price, reason=reason, candle_time=candle_time)

            # 1B. Automatic +1.2R Breakeven Shield (protects winning trades in slow weekend markets)
            risk_1r = abs(entry - float(pos.get("initial_stop_loss", pos["stop_loss"])))
            if not pos.get("breakeven_locked") and risk_1r > 0:
                hit_be_shield = (side == "LONG" and price >= entry + (config.AUTO_BREAKEVEN_R_TRIGGER * risk_1r)) or (
                    side == "SHORT" and price <= entry - (config.AUTO_BREAKEVEN_R_TRIGGER * risk_1r)
                )
                if hit_be_shield:
                    if side == "LONG":
                        pos["stop_loss"] = round(max(float(pos["stop_loss"]), float(pos["breakeven_stop"])), 4)
                    else:
                        pos["stop_loss"] = round(min(float(pos["stop_loss"]), float(pos["breakeven_stop"])), 4)
                    pos["breakeven_locked"] = True
                    self.save_state()

            # 2. Check +2.0R Partial Scale-Out (50% position close + Breakeven Stop)
            if not pos["scaled_out"]:
                hit_2r = (side == "LONG" and price >= float(pos["scale_out_2r"])) or (
                    side == "SHORT" and price <= float(pos["scale_out_2r"])
                )
                if hit_2r:
                    self._execute_partial_scale_out(price, candle_time=candle_time)

            # 3. Update Chandelier Trailing Stop if already scaled out at 2R
            if self.position is not None and self.position["scaled_out"]:
                if side == "LONG":
                    chandelier = float(self.position["extreme_price"]) - (config.CHANDELIER_ATR_MULT * atr)
                    candidates = [float(self.position["stop_loss"]), float(self.position["breakeven_stop"]), chandelier]
                    if ema_21 is not None and price > ema_21:
                        candidates.append(float(ema_21))
                    self.position["stop_loss"] = round(max(candidates), 4)
                else:
                    chandelier = float(self.position["extreme_price"]) + (config.CHANDELIER_ATR_MULT * atr)
                    candidates = [float(self.position["stop_loss"]), float(self.position["breakeven_stop"]), chandelier]
                    if ema_21 is not None and price < ema_21:
                        candidates.append(float(ema_21))
                    self.position["stop_loss"] = round(min(candidates), 4)

            # 4. Check +3.0R Final Take-Profit
            if self.position is not None:
                if side == "LONG" and price >= float(self.position["take_profit_3r"]):
                    return self.close_position(price, reason="TAKE_PROFIT_3R", candle_time=candle_time)
                if side == "SHORT" and price <= float(self.position["take_profit_3r"]):
                    return self.close_position(price, reason="TAKE_PROFIT_3R", candle_time=candle_time)

            return None

    def move_stop_to_breakeven(self) -> Optional[Dict[str, Any]]:
        """Moves the active position's Stop-Loss to Fee-Adjusted Breakeven (+0.20%) on user command."""
        with self._lock:
            if self.position is None:
                return None
            pos = self.position
            side = pos["side"]
            be_stop = float(pos["breakeven_stop"])
            if side == "LONG":
                pos["stop_loss"] = round(max(float(pos["stop_loss"]), be_stop), 4)
            else:
                pos["stop_loss"] = round(min(float(pos["stop_loss"]), be_stop), 4)
            pos["breakeven_locked"] = True
            self.save_state()
            return dict(pos)

    def manual_scale_out_half(self, market_price: float, candle_time: Optional[int] = None) -> Optional[Dict[str, Any]]:
        """Allows the operator to manually bank 50% of the open trade and lock breakeven stop."""
        with self._lock:
            if self.position is None or self.position.get("scaled_out"):
                return None
            self._execute_partial_scale_out(market_price, candle_time=candle_time)
            return dict(self.position) if self.position else None

    def _execute_partial_scale_out(self, market_price: float, candle_time: Optional[int] = None) -> None:
        with self._lock:
            if self.position is None or self.position["scaled_out"]:
                return

            pos = self.position
            side = pos["side"]
            fill_price = market_price * (1.0 - config.SLIPPAGE_RATE if side == "LONG" else 1.0 + config.SLIPPAGE_RATE)
            qty_close = float(pos["qty"]) * config.PARTIAL_SCALE_OUT_FRACTION
            notional = qty_close * fill_price
            fee = notional * config.EXCHANGE_FEE_RATE

            if side == "LONG":
                gross = (fill_price - float(pos["entry_price"])) * qty_close
                new_sl = max(float(pos["stop_loss"]), float(pos["breakeven_stop"]))
            else:
                gross = (float(pos["entry_price"]) - fill_price) * qty_close
                new_sl = min(float(pos["stop_loss"]), float(pos["breakeven_stop"]))

            margin_released = float(pos["margin_locked"]) * config.PARTIAL_SCALE_OUT_FRACTION
            net_banked = gross - fee
            self.cash_balance += margin_released + net_banked
            self.total_fees_paid += fee

            pos["qty"] = float(pos["qty"]) - qty_close
            pos["margin_locked"] = round(float(pos["margin_locked"]) - margin_released, 2)
            pos["banked_pnl"] = round(float(pos.get("banked_pnl", 0.0)) + net_banked, 2)
            pos["realized_pnl"] = round(float(pos["realized_pnl"]) + net_banked, 4)
            pos["fees_paid"] = round(float(pos["fees_paid"]) + fee, 4)
            pos["scaled_out"] = True
            pos["stop_loss"] = round(new_sl, 4)

            now_ts = int(candle_time or time.time())
            self.chart_markers.append({
                "symbol": pos["symbol"],
                "time": now_ts,
                "position": "aboveBar" if side == "LONG" else "belowBar",
                "color": "#38bdf8",
                "shape": "circle",
                "text": f"50% Banked @ ${fill_price:.2f}",
            })
            self.chart_markers = self.chart_markers[-80:]
            self.save_state()

    def close_position(
        self,
        market_price: float,
        reason: str = "MANUAL_EXIT",
        candle_time: Optional[int] = None,
    ) -> Optional[Dict[str, Any]]:
        with self._lock:
            if self.position is None:
                return None

            pos = self.position
            side = pos["side"]
            fill_price = market_price * (1.0 - config.SLIPPAGE_RATE if side == "LONG" else 1.0 + config.SLIPPAGE_RATE)
            qty = float(pos["qty"])
            notional = qty * fill_price
            exit_fee = notional * config.EXCHANGE_FEE_RATE

            if side == "LONG":
                gross_final = (fill_price - float(pos["entry_price"])) * qty
            else:
                gross_final = (float(pos["entry_price"]) - fill_price) * qty

            self.cash_balance += float(pos["margin_locked"]) + gross_final - exit_fee
            self.total_fees_paid += exit_fee

            total_net_pnl = float(pos["realized_pnl"]) + gross_final - exit_fee
            total_fees = float(pos["fees_paid"]) + exit_fee
            total_gross_pnl = total_net_pnl + total_fees
            opened_wall = int(pos.get("opened_wall_ts") or pos["entry_time"])
            duration_sec = max(1, int(time.time()) - opened_wall)
            r_multiple = total_net_pnl / max(float(pos["initial_dollar_risk"]), 1e-9)

            now_ts = int(candle_time or time.time())
            record = {
                "id": pos["id"],
                "symbol": pos["symbol"],
                "side": side,
                "side_plain": "BUY" if side == "LONG" else "SHORT",
                "entry_time": pos["entry_time"],
                "exit_time": now_ts,
                "exit_timestamp_iso": datetime.now(timezone.utc).strftime("%H:%M:%S UTC"),
                "duration_sec": duration_sec,
                "entry_price": round(float(pos["entry_price"]), 2),
                "exit_price": round(fill_price, 2),
                "notional_usd": round(float(pos["initial_notional"]), 2),
                "gross_pnl": round(total_gross_pnl, 2),
                "fees": round(total_fees, 2),
                "net_pnl": round(total_net_pnl, 2),
                "net_pnl_pct": round((total_net_pnl / max(float(pos["initial_notional"]), 1e-9)) * 100.0, 2),
                "r_multiple": round(r_multiple, 2),
                "scaled_out_2r": bool(pos["scaled_out"]),
                "reason": reason,
                "reason_plain": REASON_PLAIN_LABELS.get(reason, reason),
            }

            self.trade_history.insert(0, record)
            self.trade_history = self.trade_history[:100]
            self.position = None

            self.chart_markers.append({
                "symbol": record["symbol"],
                "time": now_ts,
                "position": "aboveBar" if side == "LONG" else "belowBar",
                "color": "#22c55e" if total_net_pnl >= 0 else "#ef4444",
                "shape": "arrowDown" if side == "LONG" else "arrowUp",
                "text": f"EXIT {'+' if total_net_pnl >= 0 else ''}${total_net_pnl:.2f}",
            })
            self.chart_markers = self.chart_markers[-80:]

            self.equity_history.append({
                "time": now_ts,
                "equity": round(self.cash_balance, 2),
            })
            self.equity_history = self.equity_history[-300:]
            self.save_state()
            return record

    def get_summary(self, mark_price: Optional[float] = None, active_symbol: Optional[str] = None) -> Dict[str, Any]:
        with self._lock:
            total_eq = self.get_total_equity(mark_price)
            daily = self.get_daily_pnl(mark_price)
            total_pnl_usd = total_eq - self.initial_balance
            total_pnl_pct = (total_pnl_usd / self.initial_balance) * 100.0 if self.initial_balance > 0 else 0.0

            wins = [t for t in self.trade_history if t["net_pnl"] > 0]
            losses = [t for t in self.trade_history if t["net_pnl"] <= 0]
            total_trades = len(self.trade_history)
            win_rate = (len(wins) / total_trades * 100.0) if total_trades > 0 else 0.0

            gross_win = sum(t["net_pnl"] for t in wins)
            gross_loss = abs(sum(t["net_pnl"] for t in losses))
            profit_factor = (gross_win / gross_loss) if gross_loss > 0 else (99.9 if gross_win > 0 else 0.0)

            filtered_markers = [
                {k: v for k, v in m.items() if k != "symbol"}
                for m in self.chart_markers
                if (active_symbol is None or m.get("symbol", active_symbol) == active_symbol)
            ]

            pos_out: Optional[Dict[str, Any]] = None
            if self.position is not None:
                pos_out = dict(self.position)
                opened_ts = int(pos_out.get("opened_wall_ts") or pos_out.get("entry_time") or time.time())
                dur_sec = max(1, int(time.time()) - opened_ts)
                hrs = dur_sec // 3600
                mins = (dur_sec % 3600) // 60
                secs = dur_sec % 60
                pos_out["open_duration_sec"] = dur_sec
                pos_out["open_duration_str"] = f"{hrs}h {mins:02d}m" if hrs > 0 else f"{mins}m {secs:02d}s"

                entry_p = float(pos_out["entry_price"])
                init_sl = float(pos_out.get("initial_stop_loss", pos_out["stop_loss"]))
                risk_1r = abs(entry_p - init_sl)
                if pos_out["side"] == "LONG":
                    be_trig = entry_p + (config.AUTO_BREAKEVEN_R_TRIGGER * risk_1r)
                else:
                    be_trig = entry_p - (config.AUTO_BREAKEVEN_R_TRIGGER * risk_1r)
                pos_out["breakeven_trigger_price"] = round(be_trig, 4)
                pos_out["leverage"] = round(
                    float(pos_out.get("initial_notional", 500.0)) / max(float(pos_out.get("margin_locked", 500.0)), 1.0),
                    1,
                )

            return {
                "initial_balance": round(self.initial_balance, 2),
                "cash_balance": round(self.cash_balance, 2),
                "total_equity": round(total_eq, 2),
                "total_pnl_usd": round(total_pnl_usd, 2),
                "total_pnl_pct": round(total_pnl_pct, 2),
                "daily_pnl_usd": daily["daily_pnl_usd"],
                "daily_pnl_pct": daily["daily_pnl_pct"],
                "circuit_breaker_tripped": daily["circuit_breaker_tripped"],
                "risk_profile": self.risk_profile,
                "risk_per_trade_pct": round(self.risk_per_trade_pct * 100.0, 2),
                "risk_per_trade_usd": round(total_eq * self.risk_per_trade_pct, 2),
                "total_trades": total_trades,
                "wins": len(wins),
                "losses": len(losses),
                "win_rate": round(win_rate, 1),
                "profit_factor": round(profit_factor, 2),
                "total_fees_paid": round(self.total_fees_paid, 2),
                "position": pos_out,
                "trade_history": list(self.trade_history[:40]),
                "chart_markers": filtered_markers[-40:],
                "equity_history": list(self.equity_history[-120:]),
            }

    def reset(self) -> Dict[str, Any]:
        with self._lock:
            self.cash_balance = float(config.INITIAL_BALANCE_USDT)
            self.day_start_equity = float(config.INITIAL_BALANCE_USDT)
            self.current_utc_day = self._utc_day_str()
            self.total_fees_paid = 0.0
            self.position = None
            self.trade_history = []
            self.chart_markers = []
            self.equity_history = [{"time": int(time.time()), "equity": self.initial_balance}]
            self.save_state()
            return self.get_summary()

    def save_state(self) -> None:
        if not self.state_file:
            return
        with self._lock:
            try:
                payload = {
                    "cash_balance": self.cash_balance,
                    "day_start_equity": self.day_start_equity,
                    "current_utc_day": self.current_utc_day,
                    "total_fees_paid": self.total_fees_paid,
                    "risk_profile": self.risk_profile,
                    "risk_per_trade_pct": self.risk_per_trade_pct,
                    "max_position_pct": self.max_position_pct,
                    "saved_symbol": self.saved_symbol,
                    "saved_timeframe": self.saved_timeframe,
                    "saved_autonomous_enabled": self.saved_autonomous_enabled,
                    "saved_auto_rotate_coins": self.saved_auto_rotate_coins,
                    "position": self.position,
                    "trade_history": self.trade_history,
                    "chart_markers": self.chart_markers,
                    "equity_history": self.equity_history,
                }
                tmp_file = self.state_file.with_suffix(".tmp")
                tmp_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
                os.replace(str(tmp_file), str(self.state_file))
            except Exception:
                pass

    def load_state(self) -> None:
        if not self.state_file or not self.state_file.exists():
            return
        with self._lock:
            try:
                data = json.loads(self.state_file.read_text(encoding="utf-8"))
                self.cash_balance = float(data.get("cash_balance", config.INITIAL_BALANCE_USDT))
                self.day_start_equity = float(data.get("day_start_equity", config.INITIAL_BALANCE_USDT))
                self.current_utc_day = str(data.get("current_utc_day", self._utc_day_str()))
                self.total_fees_paid = float(data.get("total_fees_paid", 0.0))

                prof_name = str(data.get("risk_profile", "BALANCED")).upper()
                if prof_name not in config.RISK_PROFILES:
                    prof_name = "BALANCED"
                prof = config.RISK_PROFILES[prof_name]
                self.risk_profile = prof_name
                self.risk_per_trade_pct = float(prof["risk_per_trade_pct"])
                self.max_position_pct = float(prof["max_position_pct"])

                sym = str(data.get("saved_symbol", config.DEFAULT_SYMBOL)).upper()
                self.saved_symbol = sym if sym in config.SUPPORTED_SYMBOLS else config.DEFAULT_SYMBOL
                tf = str(data.get("saved_timeframe", config.DEFAULT_TIMEFRAME)).lower()
                self.saved_timeframe = tf if tf in config.SUPPORTED_TIMEFRAMES else config.DEFAULT_TIMEFRAME
                self.saved_autonomous_enabled = bool(data.get("saved_autonomous_enabled", True))
                self.saved_auto_rotate_coins = bool(data.get("saved_auto_rotate_coins", True))

                self.position = data.get("position", None)
                if self.position is not None and not self.position.get("scaled_out"):
                    entry_p = float(self.position.get("entry_price", 0.0))
                    atr_e = float(self.position.get("atr_at_entry", entry_p * 0.002))
                    side_e = str(self.position.get("side", "LONG")).upper()
                    cur_sl = float(self.position.get("stop_loss", 0.0))
                    new_levels = calculate_trade_levels(entry_p, atr_e, side_e)
                    # Upgrade legacy overly-wide stops (> 1.5x new risk_distance) to realistic ATR levels
                    if entry_p > 0 and abs(entry_p - cur_sl) > (new_levels["risk_distance"] * 1.5):
                        self.position["stop_loss"] = new_levels["stop_loss"]
                        self.position["initial_stop_loss"] = new_levels["stop_loss"]
                        self.position["scale_out_2r"] = new_levels["scale_out_2r"]
                        self.position["take_profit_3r"] = new_levels["take_profit_3r"]
                        self.position["breakeven_stop"] = new_levels["breakeven_stop"]
                self.trade_history = list(data.get("trade_history", []))
                self.chart_markers = list(data.get("chart_markers", []))
                self.equity_history = list(data.get("equity_history", [{"time": int(time.time()), "equity": self.cash_balance}]))
            except Exception:
                pass

"""
Multi-Bot Paper Incubation Portfolio & Edge-Decay Kill-Switch Engine (Rules #2 & #4).
Manages a shared cash-backed $1,000 Paper Wallet across graduated uncorrelated Crypto & Stock bots:
  - Volatility-adjusted ATR sizing with single-asset caps (25% Stock, 30-35% Crypto/ETF) & zero Martingale.
  - Realistic fee + slippage deductions and gap-through-stop fills.
  - Individual Bot Quarantine when live drawdown exceeds 1.5x Out-of-Sample Max Drawdown (or PF < 0.80 over 12+ trades).
  - Global Portfolio Kill-Switch (-12% from peak) and Daily Circuit Breaker (-3.5% UTC day).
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
from risk_engine import compute_position_size

REASON_LABELS = {
    "STOP_LOSS": "Initial ATR Stop-Loss Hit",
    "GAP_STOP_LOSS": "Overnight Gap Stop-Loss Fill",
    "TRAILING_STOP": "ATR Chandelier Trailing Stop Locked Profit",
    "GAP_TRAIL_STOP": "Gap Trailing Stop Fill",
    "TAKE_PROFIT": "Target Reached",
    "SIGNAL_EXIT": "Strategy Exit Rule (Closed Bar -> Next Open)",
    "TIME_STOP": "Max Hold Time-Stop Reached",
    "MANUAL_CLOSE": "Closed Manually by Operator",
    "BOT_QUARANTINED": "Auto-Closed: Bot Edge-Decay Kill-Switch",
    "GLOBAL_KILL_SWITCH": "Auto-Closed: Global -12% Portfolio Kill-Switch",
}


class MultiBotPortfolio:
    SCHEMA_VERSION = 2

    def __init__(self, state_file: Optional[Path] = config.STATE_FILE, auto_load: bool = True):
        self._lock = threading.RLock()
        self.state_file = state_file
        self.initial_balance = float(config.INITIAL_BALANCE_USD)
        self.cash_balance = float(config.INITIAL_BALANCE_USD)
        self.peak_equity = float(config.INITIAL_BALANCE_USD)
        self.day_start_equity = float(config.INITIAL_BALANCE_USD)
        self.current_utc_day = self._utc_day_str()
        self.total_fees_paid = 0.0
        self.global_kill_switch = False

        self.risk_profile = "BALANCED"
        self.risk_per_trade_pct = float(config.RISK_PROFILES["BALANCED"]["risk_per_trade_pct"])
        self.max_open_positions = int(config.RISK_PROFILES["BALANCED"]["max_open_positions"])
        self.autonomous_enabled = True
        self.selected_bot_id: Optional[str] = None

        self.positions: Dict[str, Dict[str, Any]] = {}
        self.bot_stats: Dict[str, Dict[str, Any]] = {}
        self.trade_history: List[Dict[str, Any]] = []
        self.chart_markers: List[Dict[str, Any]] = []
        self.equity_history: List[Dict[str, Any]] = [
            {"time": int(time.time()), "equity": self.initial_balance}
        ]
        self._last_cloud_sync_ts: float = 0.0

        if auto_load and self.state_file:
            self._try_restore_from_hf()
            if self.state_file.exists():
                self.load_state()

    @staticmethod
    def _utc_day_str() -> str:
        return datetime.now(timezone.utc).strftime("%Y-%m-%d")

    def register_roster_bots(self, roster: List[Dict[str, Any]]) -> None:
        with self._lock:
            for b in roster:
                bid = b["bot_id"]
                if bid not in self.bot_stats:
                    self.bot_stats[bid] = {
                        "bot_id": bid,
                        "symbol": b["symbol"],
                        "timeframe": b["timeframe"],
                        "strategy_id": b["strategy_id"],
                        "strategy_name": b["strategy_name"],
                        "strategy_family": b["strategy_family"],
                        "enabled": True,
                        "quarantined": False,
                        "quarantine_reason": "",
                        "realized_pnl": 0.0,
                        "peak_pnl": 0.0,
                        "max_live_dd_pct": 0.0,
                        "kill_dd_limit_pct": float(b.get("kill_dd_limit_pct", config.BOT_MIN_KILL_DD_PCT)),
                        "trades": 0,
                        "wins": 0,
                        "losses": 0,
                        "gross_win": 0.0,
                        "gross_loss": 0.0,
                    }
                else:
                    self.bot_stats[bid]["kill_dd_limit_pct"] = float(
                        b.get("kill_dd_limit_pct", self.bot_stats[bid].get("kill_dd_limit_pct", config.BOT_MIN_KILL_DD_PCT))
                    )
            if not self.selected_bot_id and roster:
                self.selected_bot_id = roster[0]["bot_id"]
            self.save_state()

    def set_risk_profile(self, profile_name: str) -> Dict[str, Any]:
        with self._lock:
            key = str(profile_name or "BALANCED").upper()
            if key not in config.RISK_PROFILES:
                key = "BALANCED"
            prof = config.RISK_PROFILES[key]
            self.risk_profile = key
            self.risk_per_trade_pct = float(prof["risk_per_trade_pct"])
            self.max_open_positions = int(prof["max_open_positions"])
            self.save_state()
            return prof

    def toggle_bot_enabled(self, bot_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            st = self.bot_stats.get(bot_id)
            if not st:
                return None
            if st["quarantined"]:
                st["quarantined"] = False
                st["quarantine_reason"] = ""
                st["enabled"] = True
            else:
                st["enabled"] = not st["enabled"]
            self.save_state()
            return dict(st)

    def get_total_equity(self, live_prices: Optional[Dict[str, float]] = None) -> float:
        with self._lock:
            mtm_positions = 0.0
            for pos in self.positions.values():
                sym = pos["symbol"]
                asset = config.ASSETS[sym]
                px = float((live_prices or {}).get(sym, pos.get("current_price", pos["entry_price"])))
                mtm_positions += float(pos["qty"]) * px * (1.0 - asset.fee_rate)
            return round(self.cash_balance + mtm_positions, 2)

    def _check_daily_rollover(self, current_eq: float) -> None:
        today = self._utc_day_str()
        if today != self.current_utc_day:
            self.current_utc_day = today
            self.day_start_equity = current_eq

    def get_risk_telemetry(self, live_prices: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
        with self._lock:
            eq = self.get_total_equity(live_prices)
            if eq > self.peak_equity:
                self.peak_equity = eq
            self._check_daily_rollover(eq)

            daily_usd = eq - self.day_start_equity
            daily_pct = (daily_usd / self.day_start_equity) * 100.0 if self.day_start_equity > 0 else 0.0
            dd_from_peak_pct = ((eq - self.peak_equity) / self.peak_equity) * 100.0 if self.peak_equity > 0 else 0.0

            daily_tripped = (daily_pct / 100.0) <= config.DAILY_CIRCUIT_BREAKER_PCT
            if (dd_from_peak_pct / 100.0) <= config.PORTFOLIO_KILL_SWITCH_DD_PCT:
                self.global_kill_switch = True

            deployed_cash = sum(float(p["notional_usd"]) for p in self.positions.values())
            exposure_pct = (deployed_cash / max(eq, 1.0)) * 100.0

            return {
                "total_equity": eq,
                "peak_equity": round(self.peak_equity, 2),
                "drawdown_from_peak_pct": round(dd_from_peak_pct, 2),
                "daily_pnl_usd": round(daily_usd, 2),
                "daily_pnl_pct": round(daily_pct, 2),
                "daily_circuit_breaker_tripped": daily_tripped,
                "global_kill_switch_tripped": self.global_kill_switch,
                "exposure_pct": round(exposure_pct, 1),
            }

    def can_open_for_bot(self, bot_id: str, symbol: str, live_prices: Optional[Dict[str, float]] = None) -> tuple[bool, str]:
        with self._lock:
            if not self.autonomous_enabled:
                return False, "Paper Autopilot is paused."
            tele = self.get_risk_telemetry(live_prices)
            if tele["global_kill_switch_tripped"]:
                return False, f"Global Portfolio Kill-Switch active ({tele['drawdown_from_peak_pct']:.2f}% <= {config.PORTFOLIO_KILL_SWITCH_DD_PCT * 100:.1f}%)."
            if tele["daily_circuit_breaker_tripped"]:
                return False, f"Daily Circuit Breaker active ({tele['daily_pnl_pct']:.2f}% today)."

            st = self.bot_stats.get(bot_id)
            if st and st.get("quarantined"):
                return False, f"Bot quarantined: {st.get('quarantine_reason', 'Edge decay')}"
            if st and not st.get("enabled", True):
                return False, "Bot slot disabled by user."

            if bot_id in self.positions:
                return False, "Bot already holds an open position."
            if any(p["symbol"] == symbol for p in self.positions.values()):
                return False, f"Another active bot already holds {symbol} (anti-correlation guard)."
            if len(self.positions) >= self.max_open_positions:
                return False, f"Max simultaneous positions reached ({self.max_open_positions})."
            if (tele["exposure_pct"] / 100.0) >= config.MAX_TOTAL_EXPOSURE_PCT:
                return False, "Max cash exposure cap reached."
            if self.cash_balance < config.MIN_NOTIONAL_USD:
                return False, "Insufficient free cash."
            return True, "Ready"

    def open_position(
        self,
        bot_id: str,
        symbol: str,
        timeframe: str,
        strategy_id: str,
        strategy_name: str,
        market_open_price: float,
        atr_val: float,
        stop_atr_mult: float = 2.2,
        trail_atr_mult: float = 3.2,
        max_hold_bars: int = 0,
        bar_time: Optional[int] = None,
        live_prices: Optional[Dict[str, float]] = None,
        allow_manual_override: bool = False,
    ) -> Optional[Dict[str, Any]]:
        with self._lock:
            if not allow_manual_override:
                ok, _ = self.can_open_for_bot(bot_id, symbol, live_prices=live_prices)
                if not ok:
                    return None
            else:
                if bot_id in self.positions or self.global_kill_switch:
                    return None

            sym = symbol.upper()
            asset = config.ASSETS[sym]
            fill_price = market_open_price * (1.0 + asset.slippage_rate)
            atr_clean = max(atr_val, fill_price * 0.002)
            init_stop = fill_price - (stop_atr_mult * atr_clean)

            eq = self.get_total_equity(live_prices)
            sizing = compute_position_size(
                equity=eq,
                available_cash=self.cash_balance,
                entry_price=fill_price,
                stop_loss=init_stop,
                asset=asset,
                risk_per_trade_pct=self.risk_per_trade_pct,
            )
            if sizing["qty"] <= 0:
                return None

            total_cost = sizing["notional_usd"] + sizing["entry_fee"]
            if self.cash_balance < total_cost:
                return None

            self.cash_balance -= total_cost
            self.total_fees_paid += sizing["entry_fee"]
            now_ts = int(bar_time or time.time())

            pos = {
                "id": f"TRD-{int(time.time() * 1000) % 1000000}",
                "bot_id": bot_id,
                "symbol": sym,
                "asset_label": asset.label,
                "asset_class": asset.asset_class,
                "timeframe": timeframe,
                "strategy_id": strategy_id,
                "strategy_name": strategy_name,
                "side": "LONG",
                "entry_time": now_ts,
                "opened_wall_ts": int(time.time()),
                "entry_price": round(fill_price, 4),
                "current_price": round(fill_price, 4),
                "qty": sizing["qty"],
                "notional_usd": sizing["notional_usd"],
                "entry_fee": sizing["entry_fee"],
                "risk_usd": sizing["risk_usd"],
                "stop_loss": round(init_stop, 4),
                "initial_stop_loss": round(init_stop, 4),
                "highest_close": round(fill_price, 4),
                "atr_at_entry": round(atr_clean, 4),
                "trail_atr_mult": trail_atr_mult,
                "max_hold_bars": int(max_hold_bars),
                "bars_held": 0,
                "last_closed_bar_seen": now_ts,
                "unrealized_pnl": round(-sizing["entry_fee"], 2),
                "unrealized_pnl_pct": 0.0,
                "r_multiple": 0.0,
            }
            self.positions[bot_id] = pos

            self.chart_markers.append({
                "bot_id": bot_id,
                "symbol": sym,
                "time": now_ts,
                "position": "belowBar",
                "color": "#10b981",
                "shape": "arrowUp",
                "text": f"BUY @ ${fill_price:,.2f}",
            })
            self.chart_markers = self.chart_markers[-120:]
            self.save_state()
            return dict(pos)

    def on_market_update(
        self,
        bot_id: str,
        bar_open: float,
        bar_high: float,
        bar_low: float,
        bar_close: float,
        bar_time: int,
        bar_closed: bool,
        atr_val: float,
        exit_signal_on_closed_bar: bool = False,
        live_prices: Optional[Dict[str, float]] = None,
    ) -> Optional[Dict[str, Any]]:
        """
        Updates an open position with live/bar data:
          - Enforces Gap-Open Stop-Loss & Intrabar Stop-Loss immediately.
          - On newly closed bars, ratchets Chandelier ATR trailing stop and evaluates Strategy / Time-Stop exits.
          - Enforces Global & Bot-Level Edge-Decay Kill-Switches.
        """
        with self._lock:
            pos = self.positions.get(bot_id)
            if pos is None:
                return None

            sym = pos["symbol"]
            asset = config.ASSETS[sym]
            pos["current_price"] = round(bar_close, 4)

            est_exit_fee = pos["qty"] * bar_close * asset.fee_rate
            net_open = (bar_close - pos["entry_price"]) * pos["qty"] - pos["entry_fee"] - est_exit_fee
            pos["unrealized_pnl"] = round(net_open, 2)
            pos["unrealized_pnl_pct"] = round((net_open / max(pos["notional_usd"], 1e-9)) * 100.0, 2)
            pos["r_multiple"] = round(net_open / max(pos["risk_usd"], 1e-9), 2)

            is_new_bar_after_entry = bar_time > int(pos["entry_time"])
            if is_new_bar_after_entry and bar_open <= float(pos["stop_loss"]):
                reason = "GAP_STOP_LOSS" if pos["stop_loss"] <= pos["initial_stop_loss"] else "GAP_TRAIL_STOP"
                return self.close_position(bot_id, bar_open, reason=reason, bar_time=bar_time)

            if bar_low <= float(pos["stop_loss"]):
                reason = "STOP_LOSS" if pos["stop_loss"] <= pos["initial_stop_loss"] else "TRAILING_STOP"
                return self.close_position(bot_id, float(pos["stop_loss"]), reason=reason, bar_time=bar_time)

            # Check Global Portfolio Kill-Switch
            tele = self.get_risk_telemetry(live_prices)
            if tele["global_kill_switch_tripped"]:
                return self.close_position(bot_id, bar_close, reason="GLOBAL_KILL_SWITCH", bar_time=bar_time)

            # Check Closed-Candle Trailing Ratchet & Strategy Exit
            if bar_closed and bar_time > int(pos.get("last_closed_bar_seen", 0)):
                pos["last_closed_bar_seen"] = bar_time
                pos["bars_held"] = int(pos.get("bars_held", 0)) + 1
                pos["highest_close"] = round(max(float(pos["highest_close"]), bar_close), 4)

                if float(pos["trail_atr_mult"]) > 0 and atr_val > 0:
                    cand = float(pos["highest_close"]) - (float(pos["trail_atr_mult"]) * atr_val)
                    if cand > float(pos["stop_loss"]):
                        pos["stop_loss"] = round(cand, 4)

                if exit_signal_on_closed_bar:
                    return self.close_position(bot_id, bar_close, reason="SIGNAL_EXIT", bar_time=bar_time)

                max_h = int(pos.get("max_hold_bars", 0))
                if max_h > 0 and int(pos["bars_held"]) >= max_h:
                    return self.close_position(bot_id, bar_close, reason="TIME_STOP", bar_time=bar_time)

                self.save_state()

            return None

    def close_position(
        self,
        bot_id: str,
        raw_exit_price: float,
        reason: str = "MANUAL_CLOSE",
        bar_time: Optional[int] = None,
    ) -> Optional[Dict[str, Any]]:
        with self._lock:
            pos = self.positions.get(bot_id)
            if pos is None:
                return None

            sym = pos["symbol"]
            asset = config.ASSETS[sym]
            fill_price = raw_exit_price * (1.0 - asset.slippage_rate)
            qty = float(pos["qty"])
            proceeds = qty * fill_price
            exit_fee = proceeds * asset.fee_rate

            self.cash_balance += proceeds - exit_fee
            self.total_fees_paid += exit_fee

            gross_pnl = (fill_price - float(pos["entry_price"])) * qty
            total_fees = float(pos["entry_fee"]) + exit_fee
            net_pnl = gross_pnl - total_fees
            r_mult = net_pnl / max(float(pos["risk_usd"]), 1e-9)
            now_ts = int(bar_time or time.time())

            record = {
                "id": pos["id"],
                "bot_id": bot_id,
                "symbol": sym,
                "asset_label": asset.label,
                "timeframe": pos["timeframe"],
                "strategy_name": pos["strategy_name"],
                "side": "LONG",
                "entry_time": pos["entry_time"],
                "exit_time": now_ts,
                "exit_timestamp_iso": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
                "entry_price": round(float(pos["entry_price"]), 4),
                "exit_price": round(fill_price, 4),
                "notional_usd": round(float(pos["notional_usd"]), 2),
                "gross_pnl": round(gross_pnl, 2),
                "fees": round(total_fees, 2),
                "net_pnl": round(net_pnl, 2),
                "r_multiple": round(r_mult, 2),
                "reason": reason,
                "reason_plain": REASON_LABELS.get(reason, reason),
            }

            self.trade_history.insert(0, record)
            self.trade_history = self.trade_history[:150]
            del self.positions[bot_id]

            # Update Bot Incubation Stats & Check Edge-Decay Quarantine Rules (Rule #4)
            st = self.bot_stats.get(bot_id)
            if st is not None:
                st["realized_pnl"] = round(float(st["realized_pnl"]) + net_pnl, 2)
                st["peak_pnl"] = round(max(float(st["peak_pnl"]), float(st["realized_pnl"])), 2)
                bot_dd_usd = float(st["realized_pnl"]) - float(st["peak_pnl"])
                bot_dd_pct = abs(bot_dd_usd / self.initial_balance) * 100.0
                st["max_live_dd_pct"] = round(max(float(st["max_live_dd_pct"]), bot_dd_pct), 2)
                st["trades"] = int(st["trades"]) + 1
                if net_pnl > 0:
                    st["wins"] = int(st["wins"]) + 1
                    st["gross_win"] = round(float(st["gross_win"]) + net_pnl, 2)
                else:
                    st["losses"] = int(st["losses"]) + 1
                    st["gross_loss"] = round(float(st["gross_loss"]) + abs(net_pnl), 2)

                if bot_dd_pct >= float(st["kill_dd_limit_pct"]):
                    st["quarantined"] = True
                    st["enabled"] = False
                    st["quarantine_reason"] = (
                        f"Live DD ({bot_dd_pct:.1f}%) breached 1.5x OOS limit ({st['kill_dd_limit_pct']:.1f}%)"
                    )
                elif int(st["trades"]) >= 12:
                    pf_live = float(st["gross_win"]) / max(float(st["gross_loss"]), 1e-6)
                    if pf_live < config.BOT_ROLLING_PF_MIN:
                        st["quarantined"] = True
                        st["enabled"] = False
                        st["quarantine_reason"] = f"Live Profit Factor decayed to {pf_live:.2f} (< {config.BOT_ROLLING_PF_MIN})"

            self.chart_markers.append({
                "bot_id": bot_id,
                "symbol": sym,
                "time": now_ts,
                "position": "aboveBar",
                "color": "#22c55e" if net_pnl >= 0 else "#ef4444",
                "shape": "arrowDown",
                "text": f"EXIT {'+' if net_pnl >= 0 else ''}${net_pnl:.2f}",
            })
            self.chart_markers = self.chart_markers[-120:]

            eq_now = self.get_total_equity()
            self.equity_history.append({"time": now_ts, "equity": eq_now})
            self.equity_history = self.equity_history[-300:]
            self.save_state()
            return record

    def get_summary(self, live_prices: Optional[Dict[str, float]] = None, active_symbol: Optional[str] = None) -> Dict[str, Any]:
        with self._lock:
            tele = self.get_risk_telemetry(live_prices)
            total_eq = tele["total_equity"]
            total_pnl_usd = total_eq - self.initial_balance
            total_pnl_pct = (total_pnl_usd / self.initial_balance) * 100.0 if self.initial_balance > 0 else 0.0

            wins = [t for t in self.trade_history if t["net_pnl"] > 0]
            losses = [t for t in self.trade_history if t["net_pnl"] <= 0]
            n_tr = len(self.trade_history)
            win_rate = (len(wins) / n_tr * 100.0) if n_tr > 0 else 0.0
            gw = sum(t["net_pnl"] for t in wins)
            gl = abs(sum(t["net_pnl"] for t in losses))
            pf = (gw / gl) if gl > 0 else (10.0 if gw > 0 else 0.0)

            markers = [
                {k: v for k, v in m.items() if k not in ("bot_id", "symbol")}
                for m in self.chart_markers
                if (active_symbol is None or m.get("symbol") == active_symbol)
            ]

            return {
                "initial_balance": round(self.initial_balance, 2),
                "cash_balance": round(self.cash_balance, 2),
                "total_equity": total_eq,
                "peak_equity": tele["peak_equity"],
                "drawdown_from_peak_pct": tele["drawdown_from_peak_pct"],
                "kill_switch_limit_pct": round(config.PORTFOLIO_KILL_SWITCH_DD_PCT * 100.0, 1),
                "total_pnl_usd": round(total_pnl_usd, 2),
                "total_pnl_pct": round(total_pnl_pct, 2),
                "daily_pnl_usd": tele["daily_pnl_usd"],
                "daily_pnl_pct": tele["daily_pnl_pct"],
                "daily_circuit_breaker_tripped": tele["daily_circuit_breaker_tripped"],
                "global_kill_switch_tripped": tele["global_kill_switch_tripped"],
                "exposure_pct": tele["exposure_pct"],
                "risk_profile": self.risk_profile,
                "risk_per_trade_pct": round(self.risk_per_trade_pct * 100.0, 2),
                "risk_per_trade_usd": round(total_eq * self.risk_per_trade_pct, 2),
                "max_open_positions": self.max_open_positions,
                "open_positions_count": len(self.positions),
                "positions": list(self.positions.values()),
                "bot_stats": self.bot_stats,
                "total_trades": n_tr,
                "wins": len(wins),
                "losses": len(losses),
                "win_rate": round(win_rate, 1),
                "profit_factor": round(min(pf, 99.9), 2),
                "total_fees_paid": round(self.total_fees_paid, 2),
                "trade_history": list(self.trade_history[:50]),
                "chart_markers": markers[-50:],
                "equity_history": list(self.equity_history[-150:]),
            }

    def reset(self) -> Dict[str, Any]:
        with self._lock:
            self.cash_balance = float(config.INITIAL_BALANCE_USD)
            self.peak_equity = float(config.INITIAL_BALANCE_USD)
            self.day_start_equity = float(config.INITIAL_BALANCE_USD)
            self.current_utc_day = self._utc_day_str()
            self.total_fees_paid = 0.0
            self.global_kill_switch = False
            self.positions = {}
            self.trade_history = []
            self.chart_markers = []
            self.equity_history = [{"time": int(time.time()), "equity": self.initial_balance}]
            for st in self.bot_stats.values():
                st.update({
                    "enabled": True,
                    "quarantined": False,
                    "quarantine_reason": "",
                    "realized_pnl": 0.0,
                    "peak_pnl": 0.0,
                    "max_live_dd_pct": 0.0,
                    "trades": 0,
                    "wins": 0,
                    "losses": 0,
                    "gross_win": 0.0,
                    "gross_loss": 0.0,
                })
            self.save_state()
            return self.get_summary()

    def save_state(self) -> None:
        if not self.state_file:
            return
        with self._lock:
            try:
                payload = {
                    "schema_version": self.SCHEMA_VERSION,
                    "cash_balance": self.cash_balance,
                    "peak_equity": self.peak_equity,
                    "day_start_equity": self.day_start_equity,
                    "current_utc_day": self.current_utc_day,
                    "total_fees_paid": self.total_fees_paid,
                    "global_kill_switch": self.global_kill_switch,
                    "risk_profile": self.risk_profile,
                    "autonomous_enabled": self.autonomous_enabled,
                    "selected_bot_id": self.selected_bot_id,
                    "positions": self.positions,
                    "bot_stats": self.bot_stats,
                    "trade_history": self.trade_history,
                    "chart_markers": self.chart_markers,
                    "equity_history": self.equity_history,
                }
                tmp = self.state_file.with_suffix(".tmp")
                tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
                os.replace(str(tmp), str(self.state_file))
                self._maybe_sync_to_hf_async()
            except Exception:
                pass

    def _try_restore_from_hf(self) -> None:
        if not (config.HF_TOKEN and config.HF_STATE_REPO and self.state_file == config.STATE_FILE):
            return
        try:
            import shutil
            from huggingface_hub import hf_hub_download
            dl = hf_hub_download(
                repo_id=config.HF_STATE_REPO,
                filename="portfolio_state.json",
                repo_type="dataset",
                token=config.HF_TOKEN,
            )
            shutil.copyfile(dl, str(self.state_file))
        except Exception:
            pass

    def _maybe_sync_to_hf_async(self) -> None:
        if not (config.HF_TOKEN and config.HF_STATE_REPO and self.state_file == config.STATE_FILE):
            return
        now = time.time()
        if (now - self._last_cloud_sync_ts) < 20.0:
            return
        self._last_cloud_sync_ts = now

        def _upload() -> None:
            try:
                from huggingface_hub import HfApi
                HfApi(token=config.HF_TOKEN).upload_file(
                    path_or_fileobj=str(self.state_file),
                    path_in_repo="portfolio_state.json",
                    repo_id=config.HF_STATE_REPO,
                    repo_type="dataset",
                    commit_message="Sync paper trading state",
                )
            except Exception:
                pass

        threading.Thread(target=_upload, daemon=True).start()

    def load_state(self) -> None:
        if not self.state_file or not self.state_file.exists():
            return
        with self._lock:
            try:
                data = json.loads(self.state_file.read_text(encoding="utf-8"))
                if int(data.get("schema_version", 1)) < self.SCHEMA_VERSION:
                    # Clean upgrade from legacy Oct 17 single-coin Argon schema
                    self.save_state()
                    return

                self.cash_balance = float(data.get("cash_balance", config.INITIAL_BALANCE_USD))
                self.peak_equity = float(data.get("peak_equity", max(self.cash_balance, config.INITIAL_BALANCE_USD)))
                self.day_start_equity = float(data.get("day_start_equity", config.INITIAL_BALANCE_USD))
                self.current_utc_day = str(data.get("current_utc_day", self._utc_day_str()))
                self.total_fees_paid = float(data.get("total_fees_paid", 0.0))
                self.global_kill_switch = bool(data.get("global_kill_switch", False))

                prof_key = str(data.get("risk_profile", "BALANCED")).upper()
                if prof_key not in config.RISK_PROFILES:
                    prof_key = "BALANCED"
                prof = config.RISK_PROFILES[prof_key]
                self.risk_profile = prof_key
                self.risk_per_trade_pct = float(prof["risk_per_trade_pct"])
                self.max_open_positions = int(prof["max_open_positions"])
                self.autonomous_enabled = bool(data.get("autonomous_enabled", True))
                self.selected_bot_id = data.get("selected_bot_id")

                self.positions = dict(data.get("positions", {}))
                self.bot_stats = dict(data.get("bot_stats", {}))
                self.trade_history = list(data.get("trade_history", []))
                self.chart_markers = list(data.get("chart_markers", []))
                self.equity_history = list(
                    data.get("equity_history", [{"time": int(time.time()), "equity": self.cash_balance}])
                )
            except Exception:
                pass

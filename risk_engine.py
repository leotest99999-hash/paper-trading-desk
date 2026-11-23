"""
Deterministic Risk Management & Causal Execution Boilerplate (Rules #2 & #3).
Shared rules enforced across both Historical Walk-Forward Backtests and Live Paper Incubation:
  1. Strict Closed-Candle Signal (bar `i`) -> Next-Bar Open Execution (bar `i + 1`). Zero lookahead.
  2. Realistic Fee + Slippage + Gap-Through-Stop modeling (if a stock gaps below stop-loss overnight,
     fills at the worse actual Open price minus slippage, never at the wishful stop level).
  3. Pessimistic Intrabar Priority: Stop-Loss is always evaluated BEFORE Take-Profit or Trailing-Stop ratchets.
  4. Volatility-Adjusted ATR Sizing with Single-Asset Cap (25% stocks, 30-35% crypto/ETF), Cash-Backed (no leverage),
     Zero Martingale (never doubles down after losses), and Max Drawdown Kill-Switch.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

import config
from config import AssetProfile


def compute_position_size(
    equity: float,
    available_cash: float,
    entry_price: float,
    stop_loss: float,
    asset: AssetProfile,
    risk_per_trade_pct: float = config.DEFAULT_RISK_PER_TRADE_PCT,
) -> Dict[str, float]:
    """
    Calculates cash-backed, volatility-adjusted position size.
    Strictly anti-Martingale: sizing scales linearly with current equity and inversely with ATR stop distance.
    """
    if equity <= 0 or available_cash < config.MIN_NOTIONAL_USD or entry_price <= 0:
        return {"qty": 0.0, "notional_usd": 0.0, "entry_fee": 0.0, "risk_usd": 0.0}

    stop_dist_pct = abs(entry_price - stop_loss) / entry_price
    round_trip_friction = 2.0 * (asset.fee_rate + asset.slippage_rate)
    effective_loss_pct = max(stop_dist_pct + round_trip_friction, 0.004)

    target_risk_usd = equity * risk_per_trade_pct
    ideal_notional = target_risk_usd / effective_loss_pct

    max_asset_notional = equity * asset.max_notional_pct
    max_cash_notional = available_cash / (1.0 + asset.fee_rate)
    notional_usd = min(ideal_notional, max_asset_notional, max_cash_notional)

    if notional_usd < config.MIN_NOTIONAL_USD:
        return {"qty": 0.0, "notional_usd": 0.0, "entry_fee": 0.0, "risk_usd": 0.0}

    qty = notional_usd / entry_price
    entry_fee = notional_usd * asset.fee_rate
    actual_risk_usd = notional_usd * effective_loss_pct
    return {
        "qty": float(qty),
        "notional_usd": round(float(notional_usd), 2),
        "entry_fee": round(float(entry_fee), 4),
        "risk_usd": round(float(actual_risk_usd), 2),
    }


def compute_buy_and_hold_benchmark(
    df: pd.DataFrame,
    asset: AssetProfile,
    timeframe: str,
    initial_balance: float = config.INITIAL_BALANCE_USD,
) -> Dict[str, Any]:
    """Computes realistic Buy & Hold over the exact same bar slice (after entry/exit fees & slippage)."""
    if df.empty or len(df) < 2:
        return {
            "net_return_pct": 0.0,
            "cagr_pct": 0.0,
            "max_drawdown_pct": 0.0,
            "calmar_ratio": 0.0,
            "final_equity": initial_balance,
            "equity_curve": [],
        }

    first_open = float(df["open"].iloc[0]) * (1.0 + asset.slippage_rate)
    investable = initial_balance / (1.0 + asset.fee_rate)
    qty = investable / max(first_open, 1e-9)

    closes = df["close"].to_numpy(dtype="float64")
    times = df["time"].to_numpy(dtype="int64")

    # Mark-to-market liquidation value at each bar
    mtm_equity = qty * closes * (1.0 - asset.slippage_rate) * (1.0 - asset.fee_rate)
    peaks = np.maximum.accumulate(np.maximum(mtm_equity, initial_balance))
    drawdowns_pct = np.where(peaks > 0, ((mtm_equity - peaks) / peaks) * 100.0, 0.0)
    max_dd_pct = float(np.min(drawdowns_pct)) if len(drawdowns_pct) else 0.0

    final_eq = float(mtm_equity[-1])
    net_ret_pct = ((final_eq - initial_balance) / initial_balance) * 100.0

    bars_per_yr = asset.bars_per_year_map.get(timeframe, 365)
    years = max(len(df) / float(bars_per_yr), 1.0 / 52.0)
    cagr = ((max(final_eq, 1.0) / initial_balance) ** (1.0 / years) - 1.0) * 100.0
    calmar = cagr / max(abs(max_dd_pct), 1.0)

    step = max(1, len(df) // 120)
    curve = [
        {"time": int(times[k]), "equity": round(float(mtm_equity[k]), 2)}
        for k in range(0, len(df), step)
    ]
    if curve[-1]["time"] != int(times[-1]):
        curve.append({"time": int(times[-1]), "equity": round(final_eq, 2)})

    return {
        "net_return_pct": round(net_ret_pct, 2),
        "cagr_pct": round(cagr, 2),
        "max_drawdown_pct": round(max_dd_pct, 2),
        "calmar_ratio": round(calmar, 2),
        "final_equity": round(final_eq, 2),
        "equity_curve": curve,
    }


def run_causal_backtest(
    df: pd.DataFrame,
    signals_df: pd.DataFrame,
    asset: AssetProfile,
    timeframe: str,
    initial_balance: float = config.INITIAL_BALANCE_USD,
    risk_per_trade_pct: float = config.DEFAULT_RISK_PER_TRADE_PCT,
    kill_switch_dd_pct: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Executes a strictly causal bar-by-bar backtest (Long-Only spot/cash-backed).
    `signals_df` must align index-for-index with `df` and contain columns computed ONLY from closed data <= bar `i`:
      - entry_long (bool): signal on closed bar `i` -> fills at bar `i + 1` Open
      - exit_long (bool): signal on closed bar `i` -> fills at bar `i + 1` Open
      - atr (float): ATR known at closed bar `i`
      - stop_atr_mult (float): initial stop ATR multiplier
      - trail_atr_mult (float): trailing stop ATR multiplier (0.0 = disabled)
      - tp_atr_mult (float): fixed take-profit ATR multiplier (0.0 = disabled / let winners run)
      - max_hold_bars (int): time-stop in bars (0 = unlimited)
    """
    n = len(df)
    benchmark = compute_buy_and_hold_benchmark(df, asset, timeframe, initial_balance=initial_balance)
    if n < 5 or signals_df.empty:
        return _empty_backtest_result(initial_balance, benchmark)

    times = df["time"].to_numpy(dtype="int64")
    opens = df["open"].to_numpy(dtype="float64")
    highs = df["high"].to_numpy(dtype="float64")
    lows = df["low"].to_numpy(dtype="float64")
    closes = df["close"].to_numpy(dtype="float64")
    closed_mask = df["closed"].to_numpy(dtype=bool) if "closed" in df.columns else np.ones(n, dtype=bool)

    sig_entry = signals_df["entry_long"].to_numpy(dtype=bool)
    sig_exit = signals_df["exit_long"].to_numpy(dtype=bool)
    atrs = signals_df["atr"].to_numpy(dtype="float64")
    stop_mults = signals_df["stop_atr_mult"].to_numpy(dtype="float64")
    trail_mults = signals_df["trail_atr_mult"].to_numpy(dtype="float64")
    tp_mults = signals_df["tp_atr_mult"].to_numpy(dtype="float64")
    max_holds = signals_df["max_hold_bars"].to_numpy(dtype="int64")

    cash = float(initial_balance)
    peak_equity = cash
    max_dd_pct = 0.0
    total_fees_paid = 0.0
    bars_in_market = 0
    kill_switch_triggered = False

    trades: List[Dict[str, Any]] = []
    eq_values = np.zeros(n, dtype="float64")

    pos: Optional[Dict[str, Any]] = None
    pending_entry: Optional[Dict[str, Any]] = None
    pending_signal_exit: bool = False
    pending_exit_reason: str = "SIGNAL_EXIT"

    for i in range(n):
        bar_open = opens[i]
        bar_high = highs[i]
        bar_low = lows[i]
        bar_close = closes[i]
        bar_time = int(times[i])

        # 1. Execute signal exit queued at previous bar's close -> fills at THIS bar's Open
        if pos is not None and pending_signal_exit:
            fill_p = bar_open * (1.0 - asset.slippage_rate)
            cash, trade_rec, fee = _close_long_pos(pos, fill_p, bar_time, cash, asset, pending_exit_reason)
            total_fees_paid += fee
            trades.append(trade_rec)
            pos = None
            pending_signal_exit = False

        # 2. Execute entry queued at previous bar's close -> fills at THIS bar's Open
        if pos is None and pending_entry is not None and not kill_switch_triggered:
            fill_p = bar_open * (1.0 + asset.slippage_rate)
            atr_prev = max(pending_entry["atr"], fill_p * 0.002)
            init_stop = fill_p - (pending_entry["stop_mult"] * atr_prev)
            sizing = compute_position_size(
                equity=cash,
                available_cash=cash,
                entry_price=fill_p,
                stop_loss=init_stop,
                asset=asset,
                risk_per_trade_pct=risk_per_trade_pct,
            )
            if sizing["qty"] > 0:
                cash -= (sizing["notional_usd"] + sizing["entry_fee"])
                total_fees_paid += sizing["entry_fee"]
                tp_price = (
                    fill_p + (pending_entry["tp_mult"] * atr_prev)
                    if pending_entry["tp_mult"] > 0
                    else 0.0
                )
                pos = {
                    "symbol": asset.symbol,
                    "entry_idx": i,
                    "entry_time": bar_time,
                    "entry_price": fill_p,
                    "qty": sizing["qty"],
                    "notional_usd": sizing["notional_usd"],
                    "entry_fee": sizing["entry_fee"],
                    "risk_usd": sizing["risk_usd"],
                    "stop_loss": init_stop,
                    "initial_stop_loss": init_stop,
                    "take_profit": tp_price,
                    "highest_close": fill_p,
                    "trail_mult": pending_entry["trail_mult"],
                    "max_hold_bars": pending_entry["max_hold_bars"],
                }
            pending_entry = None

        # 3. Intrabar Stop-Loss & Take-Profit evaluation (Pessimistic: Gap-Open Stop -> Low Stop -> High TP)
        if pos is not None:
            bars_in_market += 1
            entered_this_bar = (pos["entry_idx"] == i)
            stop_hit = False
            exit_fill = 0.0
            exit_reason = "STOP_LOSS"

            if (not entered_this_bar) and bar_open <= pos["stop_loss"]:
                # Overnight / weekend gap below stop-loss -> fills at actual worse Open!
                stop_hit = True
                exit_fill = bar_open * (1.0 - asset.slippage_rate)
                exit_reason = "GAP_STOP_LOSS" if pos["stop_loss"] <= pos["initial_stop_loss"] else "GAP_TRAIL_STOP"
            elif bar_low <= pos["stop_loss"]:
                stop_hit = True
                exit_fill = pos["stop_loss"] * (1.0 - asset.slippage_rate)
                exit_reason = "STOP_LOSS" if pos["stop_loss"] <= pos["initial_stop_loss"] else "TRAILING_STOP"

            if stop_hit:
                cash, trade_rec, fee = _close_long_pos(pos, exit_fill, bar_time, cash, asset, exit_reason)
                total_fees_paid += fee
                trades.append(trade_rec)
                pos = None
                pending_signal_exit = False
            elif pos["take_profit"] > 0 and bar_high >= pos["take_profit"]:
                tp_fill = pos["take_profit"] * (1.0 - asset.slippage_rate)
                cash, trade_rec, fee = _close_long_pos(pos, tp_fill, bar_time, cash, asset, "TAKE_PROFIT")
                total_fees_paid += fee
                trades.append(trade_rec)
                pos = None
                pending_signal_exit = False

        # 4. Mark-to-market equity & Check Portfolio Max Drawdown Kill-Switch
        mtm_val = 0.0
        if pos is not None:
            mtm_val = pos["qty"] * bar_close * (1.0 - asset.fee_rate)
        cur_eq = cash + mtm_val
        eq_values[i] = cur_eq
        if cur_eq > peak_equity:
            peak_equity = cur_eq
        dd_pct = ((cur_eq - peak_equity) / peak_equity) * 100.0 if peak_equity > 0 else 0.0
        if dd_pct < max_dd_pct:
            max_dd_pct = dd_pct

        if kill_switch_dd_pct is not None and (dd_pct / 100.0) <= kill_switch_dd_pct and not kill_switch_triggered:
            kill_switch_triggered = True
            pending_entry = None
            if pos is not None:
                pending_signal_exit = True
                pending_exit_reason = "KILL_SWITCH"

        # 5. End-of-Bar Closed-Candle Updates (ratchet trailing stop & queue signals for bar `i + 1` Open)
        if not closed_mask[i]:
            continue

        if pos is not None:
            pos["highest_close"] = max(pos["highest_close"], bar_close)
            if pos["trail_mult"] > 0 and atrs[i] > 0:
                candidate_trail = pos["highest_close"] - (pos["trail_mult"] * atrs[i])
                if candidate_trail > pos["stop_loss"]:
                    pos["stop_loss"] = candidate_trail

            bars_held = i - pos["entry_idx"] + 1
            if not pending_signal_exit:
                if sig_exit[i]:
                    pending_signal_exit = True
                    pending_exit_reason = "SIGNAL_EXIT"
                elif pos["max_hold_bars"] > 0 and bars_held >= int(pos["max_hold_bars"]):
                    pending_signal_exit = True
                    pending_exit_reason = "TIME_STOP"
        else:
            if (not kill_switch_triggered) and sig_entry[i] and atrs[i] > 0:
                pending_entry = {
                    "atr": float(atrs[i]),
                    "stop_mult": float(stop_mults[i]),
                    "trail_mult": float(trail_mults[i]),
                    "tp_mult": float(tp_mults[i]),
                    "max_hold_bars": int(max_holds[i]),
                }

    final_eq = float(eq_values[-1]) if n > 0 else initial_balance
    net_pnl = final_eq - initial_balance
    net_ret_pct = (net_pnl / initial_balance) * 100.0 if initial_balance > 0 else 0.0

    bars_per_yr = asset.bars_per_year_map.get(timeframe, 365)
    years = max(n / float(bars_per_yr), 1.0 / 52.0)
    cagr = ((max(final_eq, 1.0) / initial_balance) ** (1.0 / years) - 1.0) * 100.0
    calmar = cagr / max(abs(max_dd_pct), 1.0)

    # Bar-to-bar Sharpe Ratio
    bar_rets = np.diff(eq_values, prepend=initial_balance) / np.maximum(np.roll(eq_values, 1), 1e-9)
    bar_rets[0] = 0.0
    ret_std = float(np.std(bar_rets))
    sharpe = (float(np.mean(bar_rets)) / ret_std) * math.sqrt(bars_per_yr) if ret_std > 1e-12 else 0.0

    wins = [t for t in trades if t["net_pnl"] > 0]
    losses = [t for t in trades if t["net_pnl"] <= 0]
    gross_win = sum(t["net_pnl"] for t in wins)
    gross_loss = abs(sum(t["net_pnl"] for t in losses))
    profit_factor = (gross_win / gross_loss) if gross_loss > 0 else (10.0 if gross_win > 0 else 0.0)
    win_rate = (len(wins) / len(trades) * 100.0) if trades else 0.0
    exposure_pct = (bars_in_market / float(n)) * 100.0

    step = max(1, n // 120)
    curve = [{"time": int(times[k]), "equity": round(float(eq_values[k]), 2)} for k in range(0, n, step)]
    if curve[-1]["time"] != int(times[-1]):
        curve.append({"time": int(times[-1]), "equity": round(final_eq, 2)})

    return {
        "total_trades": len(trades),
        "wins": len(wins),
        "losses": len(losses),
        "win_rate": round(win_rate, 1),
        "profit_factor": round(min(profit_factor, 99.9), 2),
        "net_pnl": round(net_pnl, 2),
        "net_return_pct": round(net_ret_pct, 2),
        "cagr_pct": round(cagr, 2),
        "max_drawdown_pct": round(max_dd_pct, 2),
        "calmar_ratio": round(calmar, 2),
        "sharpe_ratio": round(sharpe, 2),
        "exposure_pct": round(exposure_pct, 1),
        "total_fees_paid": round(total_fees_paid, 2),
        "final_equity": round(final_eq, 2),
        "kill_switch_triggered": kill_switch_triggered,
        "vs_buy_hold_return_diff_pct": round(net_ret_pct - benchmark["net_return_pct"], 2),
        "vs_buy_hold_calmar_diff": round(calmar - benchmark["calmar_ratio"], 2),
        "vs_buy_hold_dd_saved_pct": round(abs(benchmark["max_drawdown_pct"]) - abs(max_dd_pct), 2),
        "buy_and_hold": benchmark,
        "trades": trades,
        "equity_curve": curve,
    }


def _close_long_pos(
    pos: Dict[str, Any],
    fill_price: float,
    exit_time: int,
    cash: float,
    asset: AssetProfile,
    reason: str,
) -> tuple[float, Dict[str, Any], float]:
    proceeds = pos["qty"] * fill_price
    exit_fee = proceeds * asset.fee_rate
    new_cash = cash + proceeds - exit_fee

    gross_pnl = (fill_price - pos["entry_price"]) * pos["qty"]
    total_fees = pos["entry_fee"] + exit_fee
    net_pnl = gross_pnl - total_fees
    r_mult = net_pnl / max(pos["risk_usd"], 1e-9)

    rec = {
        "symbol": pos["symbol"],
        "side": "LONG",
        "entry_time": pos["entry_time"],
        "exit_time": exit_time,
        "entry_price": round(float(pos["entry_price"]), 4),
        "exit_price": round(float(fill_price), 4),
        "notional_usd": round(float(pos["notional_usd"]), 2),
        "gross_pnl": round(float(gross_pnl), 2),
        "fees": round(float(total_fees), 2),
        "net_pnl": round(float(net_pnl), 2),
        "r_multiple": round(float(r_mult), 2),
        "reason": reason,
    }
    return new_cash, rec, exit_fee


def _empty_backtest_result(initial_balance: float, benchmark: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "total_trades": 0,
        "wins": 0,
        "losses": 0,
        "win_rate": 0.0,
        "profit_factor": 0.0,
        "net_pnl": 0.0,
        "net_return_pct": 0.0,
        "cagr_pct": 0.0,
        "max_drawdown_pct": 0.0,
        "calmar_ratio": 0.0,
        "sharpe_ratio": 0.0,
        "exposure_pct": 0.0,
        "total_fees_paid": 0.0,
        "final_equity": initial_balance,
        "kill_switch_triggered": False,
        "vs_buy_hold_return_diff_pct": round(-benchmark["net_return_pct"], 2),
        "vs_buy_hold_calmar_diff": round(-benchmark["calmar_ratio"], 2),
        "vs_buy_hold_dd_saved_pct": round(abs(benchmark["max_drawdown_pct"]), 2),
        "buy_and_hold": benchmark,
        "trades": [],
        "equity_curve": [],
    }

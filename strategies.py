"""
Deterministic, Causal Trading Strategy Library (Rule #1 & Rule #3).
- Zero LLM calls. Pure rolling/exponential math over closed candles (`<= t`).
- Each strategy exposes at most 2 free parameters (3x3 = 9-point grid) to prevent curve-fitting.
- Includes Trend-Following (Donchian Breakout, Time-Series Momentum) and Uncorrelated Mean Reversion (Panic Dip Snapback).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List

import numpy as np
import pandas as pd


def wilder_rma(values: np.ndarray, period: int) -> np.ndarray:
    s = pd.Series(values, dtype="float64")
    return s.ewm(alpha=1.0 / float(period), adjust=False, min_periods=1).mean().to_numpy()


def compute_core_features(df: pd.DataFrame) -> pd.DataFrame:
    """Computes shared causal indicators (ATR-14, ADX-14, RSI-3, RSI-14, EMAs, SMAs) with zero lookahead."""
    if df.empty:
        return pd.DataFrame()

    out = df.copy()
    close = out["close"].astype("float64")
    high = out["high"].astype("float64")
    low = out["low"].astype("float64")

    prev_close = close.shift(1).fillna(close)
    tr = np.maximum(
        high - low,
        np.maximum((high - prev_close).abs(), (low - prev_close).abs()),
    )
    atr_14 = wilder_rma(tr.to_numpy(), 14)
    out["atr_14"] = atr_14

    up_move = high.diff().fillna(0.0).to_numpy()
    down_move = (-low.diff()).fillna(0.0).to_numpy()
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)

    atr_safe = np.maximum(atr_14, 1e-12)
    plus_di = 100.0 * (wilder_rma(plus_dm, 14) / atr_safe)
    minus_di = 100.0 * (wilder_rma(minus_dm, 14) / atr_safe)
    dx = 100.0 * (np.abs(plus_di - minus_di) / np.maximum(plus_di + minus_di, 1e-12))
    out["adx_14"] = wilder_rma(dx, 14)
    out["plus_di"] = plus_di
    out["minus_di"] = minus_di

    delta = close.diff().fillna(0.0).to_numpy()
    gains = np.where(delta > 0, delta, 0.0)
    losses = np.where(delta < 0, -delta, 0.0)

    for rsi_len in (3, 14):
        avg_g = wilder_rma(gains, rsi_len)
        avg_l = wilder_rma(losses, rsi_len)
        rs = avg_g / np.maximum(avg_l, 1e-12)
        rsi = np.where(avg_l == 0, 100.0, 100.0 - (100.0 / (1.0 + rs)))
        rsi = np.where((avg_g == 0) & (avg_l == 0), 50.0, rsi)
        out[f"rsi_{rsi_len}"] = rsi

    out["ema_10"] = close.ewm(span=10, adjust=False).mean()
    out["ema_20"] = close.ewm(span=20, adjust=False).mean()
    out["sma_150"] = close.rolling(150, min_periods=150).mean()
    out["sma_200"] = close.rolling(200, min_periods=200).mean()
    return out


@dataclass(frozen=True)
class StrategySpec:
    strategy_id: str
    name: str
    family: str  # "TREND" or "MEAN_REVERSION"
    summary_plain: str
    default_params: Dict[str, Any]
    param_grid: List[Dict[str, Any]]


STRATEGIES: Dict[str, StrategySpec] = {
    "donchian_trend": StrategySpec(
        strategy_id="donchian_trend",
        name="Donchian Breakout Trend Rider",
        family="TREND",
        summary_plain=(
            "Waits in cash during chop/crashes, buys fresh multi-bar price breakouts above the 150-bar macro trend, "
            "and rides big winners with an ATR Chandelier trailing stop."
        ),
        default_params={"breakout_len": 35, "trail_atr": 3.2},
        param_grid=[
            {"breakout_len": b_len, "trail_atr": t_atr}
            for b_len in (20, 35, 55)
            for t_atr in (2.5, 3.2, 4.0)
        ],
    ),
    "tsmom_trend": StrategySpec(
        strategy_id="tsmom_trend",
        name="Adaptive Momentum Wave",
        family="TREND",
        summary_plain=(
            "Enters when medium-term EMA trend and rate-of-change align above the macro trend filter with active ADX, "
            "cutting losers fast and trailing winners with ATR."
        ),
        default_params={"fast_len": 20, "slow_len": 50, "trail_atr": 3.2},
        param_grid=[
            {"fast_len": f_l, "slow_len": s_l, "trail_atr": t_atr}
            for (f_l, s_l) in ((12, 36), (20, 50), (30, 80))
            for t_atr in (2.5, 3.2, 4.0)
        ],
    ),
    "panic_reversion": StrategySpec(
        strategy_id="panic_reversion",
        name="Panic Washout Dip Buyer",
        family="MEAN_REVERSION",
        summary_plain=(
            "Buys sharp, oversold multi-ATR panic flushes ONLY when the big 150-bar uptrend is intact, "
            "then locks in the quick snapback bounce to the 10-EMA average."
        ),
        default_params={"dip_atr": 1.8, "rsi_panic": 18.0},
        param_grid=[
            {"dip_atr": d_atr, "rsi_panic": r_p}
            for d_atr in (1.4, 1.8, 2.2)
            for r_p in (12.0, 18.0, 25.0)
        ],
    ),
}


def generate_signals(
    df: pd.DataFrame,
    strategy_id: str,
    params: Dict[str, Any],
    precomputed_features: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    Produces causal signal columns aligned with `df`:
      entry_long, exit_long, atr, stop_atr_mult, trail_atr_mult, tp_atr_mult, max_hold_bars,
      ema_fast_plot, ema_slow_plot, regime_plot
    """
    feat = precomputed_features if precomputed_features is not None else compute_core_features(df)
    n = len(feat)
    if n == 0:
        return pd.DataFrame()

    close = feat["close"]
    high = feat["high"]
    low = feat["low"]
    atr = feat["atr_14"]
    sma_150 = feat["sma_150"]
    idx_arr = np.arange(n)

    if strategy_id == "donchian_trend":
        b_len = int(params.get("breakout_len", 35))
        trail_atr = float(params.get("trail_atr", 3.2))
        exit_len = max(10, b_len // 2)

        # Strictly shift(1) so bar `i` close compares against PRIOR `b_len` bars (zero self-inclusion / lookahead)
        upper_chan = high.shift(1).rolling(b_len, min_periods=b_len).max()
        lower_chan = low.shift(1).rolling(exit_len, min_periods=exit_len).min()

        warmup_ok = idx_arr >= max(150, b_len + 1)
        entry_long = warmup_ok & (close > upper_chan) & (close > sma_150)
        exit_long = warmup_ok & (close < lower_chan)

        return pd.DataFrame({
            "entry_long": entry_long.fillna(False).to_numpy(dtype=bool),
            "exit_long": exit_long.fillna(False).to_numpy(dtype=bool),
            "atr": atr.to_numpy(dtype="float64"),
            "stop_atr_mult": np.full(n, 2.2, dtype="float64"),
            "trail_atr_mult": np.full(n, trail_atr, dtype="float64"),
            "tp_atr_mult": np.zeros(n, dtype="float64"),
            "max_hold_bars": np.zeros(n, dtype="int64"),
            "line_fast": upper_chan.bfill().fillna(close).to_numpy(dtype="float64"),
            "line_slow": lower_chan.bfill().fillna(close).to_numpy(dtype="float64"),
            "line_regime": sma_150.bfill().fillna(close).to_numpy(dtype="float64"),
        })

    if strategy_id == "tsmom_trend":
        fast_len = int(params.get("fast_len", 20))
        slow_len = int(params.get("slow_len", 50))
        trail_atr = float(params.get("trail_atr", 3.2))

        ema_fast = close.ewm(span=fast_len, adjust=False).mean()
        ema_slow = close.ewm(span=slow_len, adjust=False).mean()
        roc = close.pct_change(slow_len).fillna(0.0)

        cross_up = (ema_fast > ema_slow) & (ema_fast.shift(1) <= ema_slow.shift(1))
        reclaim_up = (ema_fast > ema_slow) & (close > ema_fast) & (close.shift(1) <= ema_fast.shift(1))

        warmup_ok = idx_arr >= max(150, slow_len + 2)
        entry_long = (
            warmup_ok
            & (cross_up | reclaim_up)
            & (close > sma_150)
            & (roc > 0.0)
            & (feat["adx_14"] >= 18.0)
        )
        exit_long = warmup_ok & (ema_fast < ema_slow) & (close < ema_slow)

        return pd.DataFrame({
            "entry_long": entry_long.fillna(False).to_numpy(dtype=bool),
            "exit_long": exit_long.fillna(False).to_numpy(dtype=bool),
            "atr": atr.to_numpy(dtype="float64"),
            "stop_atr_mult": np.full(n, 2.2, dtype="float64"),
            "trail_atr_mult": np.full(n, trail_atr, dtype="float64"),
            "tp_atr_mult": np.zeros(n, dtype="float64"),
            "max_hold_bars": np.zeros(n, dtype="int64"),
            "line_fast": ema_fast.to_numpy(dtype="float64"),
            "line_slow": ema_slow.to_numpy(dtype="float64"),
            "line_regime": sma_150.bfill().fillna(close).to_numpy(dtype="float64"),
        })

    if strategy_id == "panic_reversion":
        dip_atr = float(params.get("dip_atr", 1.8))
        rsi_panic = float(params.get("rsi_panic", 18.0))

        ema_10 = feat["ema_10"]
        ema_20 = feat["ema_20"]
        rsi_3 = feat["rsi_3"]
        lower_band = ema_20 - (dip_atr * atr)

        warmup_ok = idx_arr >= 152
        entry_long = (
            warmup_ok
            & (close > sma_150)
            & (close <= lower_band)
            & (rsi_3 <= rsi_panic)
        )
        exit_long = warmup_ok & (close >= ema_10)

        return pd.DataFrame({
            "entry_long": entry_long.fillna(False).to_numpy(dtype=bool),
            "exit_long": exit_long.fillna(False).to_numpy(dtype=bool),
            "atr": atr.to_numpy(dtype="float64"),
            "stop_atr_mult": np.full(n, 2.5, dtype="float64"),
            "trail_atr_mult": np.zeros(n, dtype="float64"),
            "tp_atr_mult": np.zeros(n, dtype="float64"),
            "max_hold_bars": np.full(n, 10, dtype="int64"),
            "line_fast": ema_10.to_numpy(dtype="float64"),
            "line_slow": lower_band.to_numpy(dtype="float64"),
            "line_regime": sma_150.bfill().fillna(close).to_numpy(dtype="float64"),
        })

    raise ValueError(f"Unknown strategy_id: {strategy_id}")


def describe_latest_bar(
    df: pd.DataFrame,
    strategy_id: str,
    params: Dict[str, Any],
) -> Dict[str, Any]:
    """Returns plain-English live status for the latest closed candle of a specific bot."""
    if df.empty or len(df) < 30:
        return {
            "status": "WARMING_UP",
            "headline": "Warming up candle history...",
            "plain_english": "Need more historical bars before trend filters are ready.",
            "entry_signal": False,
            "exit_signal": False,
            "indicators": {},
        }

    feat = compute_core_features(df)
    sig_df = generate_signals(df, strategy_id, params, precomputed_features=feat)

    # Strictly inspect the latest CLOSED candle for signal decisions (Rule #3: never evaluate unclosed candle!)
    closed_indices = np.flatnonzero(df["closed"].to_numpy(dtype=bool))
    eval_idx = int(closed_indices[-1]) if len(closed_indices) > 0 else (len(df) - 2)

    r_feat = feat.iloc[eval_idx]
    r_sig = sig_df.iloc[eval_idx]
    live_price = float(df["close"].iloc[-1])

    closed_price = float(r_feat["close"])
    sma_150 = float(r_feat["sma_150"]) if not pd.isna(r_feat["sma_150"]) else closed_price
    atr_14 = float(r_feat["atr_14"])
    adx_14 = float(r_feat["adx_14"])
    rsi_14 = float(r_feat["rsi_14"])
    rsi_3 = float(r_feat["rsi_3"])
    above_regime = closed_price > sma_150

    entry_sig = bool(r_sig["entry_long"])
    exit_sig = bool(r_sig["exit_long"])
    spec = STRATEGIES[strategy_id]

    trend_gap_pct = ((closed_price - sma_150) / max(sma_150, 1e-9)) * 100.0
    fast_lvl = float(r_sig["line_fast"])
    slow_lvl = float(r_sig["line_slow"])

    if entry_sig:
        readiness_pct = 100.0
        headline = f"Buy signal ready at ${closed_price:,.2f}"
        plain = f"{spec.name} rules passed on the last finished candle. Queued to buy at next candle open."
    elif not above_regime:
        # Closer to 0% below sma_150 -> higher readiness (e.g. -3% -> 72%, -25% -> 10%)
        readiness_pct = max(5.0, min(80.0, 85.0 - abs(trend_gap_pct) * 3.0))
        headline = f"In cash ({abs(trend_gap_pct):.1f}% below ${sma_150:,.2f} safety line)"
        plain = (
            f"Latest close (${closed_price:,.2f}) needs +{abs(trend_gap_pct):.1f}% to reclaim its 150-bar average "
            f"(${sma_150:,.2f}) before this bot turns green."
        )
    else:
        if strategy_id == "panic_reversion":
            dip_gap_pct = max(0.0, ((closed_price - slow_lvl) / max(closed_price, 1e-9)) * 100.0)
            readiness_pct = max(82.0, min(98.0, 98.0 - dip_gap_pct * 2.5))
            headline = f"Green light: buys dip under ${slow_lvl:,.2f} (RSI-3: {rsi_3:.0f})"
            plain = (
                f"Long-term uptrend is healthy (+{trend_gap_pct:.1f}% above safety line). "
                f"Bot buys if price flushes {dip_gap_pct:.1f}% down to ${slow_lvl:,.2f} with RSI-3 under {params.get('rsi_panic', 18)}."
            )
        else:
            brk_gap_pct = max(0.0, ((fast_lvl - closed_price) / max(closed_price, 1e-9)) * 100.0)
            readiness_pct = max(82.0, min(99.0, 99.0 - brk_gap_pct * 2.0))
            headline = f"Green light: {brk_gap_pct:.1f}% away from ${fast_lvl:,.2f} breakout"
            plain = (
                f"Long-term uptrend is healthy (+{trend_gap_pct:.1f}% above safety line). "
                f"Bot buys as soon as a candle closes above ${fast_lvl:,.2f}."
            )

    return {
        "eval_bar_time": int(df["time"].iloc[eval_idx]),
        "live_price": round(live_price, 4),
        "closed_price": round(closed_price, 4),
        "entry_signal": entry_sig,
        "exit_signal": exit_sig,
        "above_macro_trend": above_regime,
        "trend_gap_pct": round(trend_gap_pct, 2),
        "readiness_pct": round(readiness_pct, 1),
        "headline": headline,
        "plain_english": plain,
        "indicators": {
            "price": round(live_price, 4),
            "sma_150": round(sma_150, 4),
            "atr_14": round(atr_14, 4),
            "adx_14": round(adx_14, 1),
            "rsi_14": round(rsi_14, 1),
            "rsi_3": round(rsi_3, 1),
            "line_fast": round(float(r_sig["line_fast"]), 4),
            "line_slow": round(float(r_sig["line_slow"]), 4),
            "stop_atr_mult": float(r_sig["stop_atr_mult"]),
            "trail_atr_mult": float(r_sig["trail_atr_mult"]),
            "max_hold_bars": int(r_sig["max_hold_bars"]),
        },
    }

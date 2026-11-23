"""
Quantitative Indicators, Multi-Factor Alpha Signal Engine, Opportunity Scorer, and Historical Backtester.
Computes EMA 9/21/200, Wilder's ADX-14 (+DI/-DI/Slope), ATR-14, RSI-14, Rolling VWAP, and RVOL-20,
and translates every technical condition into plain, easy-to-understand English.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd

import config


def _wilder_smooth(values: np.ndarray, period: int) -> np.ndarray:
    """Wilder's RMA smoothing (alpha = 1 / period)."""
    s = pd.Series(values, dtype="float64")
    return s.ewm(alpha=1.0 / period, adjust=False, min_periods=1).mean().to_numpy()


def compute_indicators(candles: List[Dict[str, Any]]) -> pd.DataFrame:
    """
    Takes a list of OHLCV candle dicts:
      [{"time": int_sec, "open": float, "high": float, "low": float, "close": float, "volume": float, "closed": bool}, ...]
    Returns a DataFrame enriched with quantitative indicators and crossover tracking.
    """
    if not candles:
        return pd.DataFrame()

    df = pd.DataFrame(candles).copy()
    for col in ("open", "high", "low", "close", "volume"):
        df[col] = pd.to_numeric(df[col], errors="coerce").ffill().fillna(0.0).astype("float64")

    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"].clip(lower=0.0)

    # 1. Exponential Moving Averages (9, 21, 200)
    df["ema_9"] = close.ewm(span=config.EMA_FAST_LEN, adjust=False).mean()
    df["ema_21"] = close.ewm(span=config.EMA_SLOW_LEN, adjust=False).mean()
    df["ema_200"] = close.ewm(span=config.EMA_TREND_LEN, adjust=False).mean()
    df["ema_200_slope"] = df["ema_200"].diff(3).fillna(0.0)

    # 2. True Range & Wilder's ATR-14
    prev_close = close.shift(1).fillna(close)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = np.maximum(tr1, np.maximum(tr2, tr3))
    df["tr"] = tr
    df["atr_14"] = _wilder_smooth(tr.to_numpy(), config.ATR_LEN)
    df["atr_pct"] = np.where(close > 0, (df["atr_14"] / close) * 100.0, 0.0)

    # 3. Wilder's ADX-14 (+DI, -DI, ADX, ADX Slope)
    up_move = high.diff().fillna(0.0)
    down_move = -low.diff().fillna(0.0)

    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)

    atr_arr = np.maximum(df["atr_14"].to_numpy(), 1e-12)
    plus_di = 100.0 * (_wilder_smooth(plus_dm, config.ADX_LEN) / atr_arr)
    minus_di = 100.0 * (_wilder_smooth(minus_dm, config.ADX_LEN) / atr_arr)

    di_sum = np.maximum(plus_di + minus_di, 1e-12)
    dx = 100.0 * (np.abs(plus_di - minus_di) / di_sum)
    adx = _wilder_smooth(dx, config.ADX_LEN)

    df["plus_di"] = plus_di
    df["minus_di"] = minus_di
    df["adx_14"] = adx
    df["adx_slope"] = pd.Series(adx).diff(1).fillna(0.0).to_numpy()

    # 4. Wilder's RSI-14
    delta = close.diff().fillna(0.0).to_numpy()
    gains = np.where(delta > 0, delta, 0.0)
    losses = np.where(delta < 0, -delta, 0.0)
    avg_gain = _wilder_smooth(gains, config.RSI_LEN)
    avg_loss = _wilder_smooth(losses, config.RSI_LEN)
    rs = np.divide(avg_gain, np.maximum(avg_loss, 1e-12))
    rsi = np.where(avg_loss == 0, 100.0, 100.0 - (100.0 / (1.0 + rs)))
    rsi = np.where((avg_gain == 0) & (avg_loss == 0), 50.0, rsi)
    df["rsi_14"] = rsi

    # 5. Rolling Institutional VWAP
    typical_price = (high + low + close) / 3.0
    tp_vol = typical_price * volume
    vol_roll = volume.rolling(config.VWAP_ROLLING_LEN, min_periods=1).sum()
    tp_vol_roll = tp_vol.rolling(config.VWAP_ROLLING_LEN, min_periods=1).sum()
    df["vwap"] = np.where(vol_roll > 0, tp_vol_roll / vol_roll, close)

    # 6. Relative Volume (RVOL-20)
    vol_sma = volume.rolling(config.RVOL_LEN, min_periods=1).mean()
    df["rvol_20"] = np.where(vol_sma > 0, volume / vol_sma, 1.0)
    df["rvol_3bar_max"] = df["rvol_20"].rolling(3, min_periods=1).max()

    # 7. Recent 20-bar Swing Structure
    df["swing_high_20"] = high.rolling(20, min_periods=1).max()
    df["swing_low_20"] = low.rolling(20, min_periods=1).min()

    # 8. Crossover Detection & Unique Cross Timestamp Tracking
    ema_diff = df["ema_9"] - df["ema_21"]
    prev_ema_diff = ema_diff.shift(1).fillna(0.0)
    df["bull_cross"] = (ema_diff > 0) & (prev_ema_diff <= 0)
    df["bear_cross"] = (ema_diff < 0) & (prev_ema_diff >= 0)

    # Track the exact candle timestamp of the most recent crossover so we never double-enter the same cross
    cross_times = np.where(df["bull_cross"] | df["bear_cross"], df["time"], np.nan)
    df["last_cross_time"] = pd.Series(cross_times).ffill().fillna(0).astype("int64").to_numpy()

    # 1A. Allow up to 6-bar confirmation window if ADX/RVOL confirms after the 9/21 cross
    bull_recent_6 = df["bull_cross"].rolling(6, min_periods=1).max().astype(bool)
    bear_recent_6 = df["bear_cross"].rolling(6, min_periods=1).max().astype(bool)
    df["bull_cross_recent"] = bull_recent_6 & (ema_diff > 0)
    df["bear_cross_recent"] = bear_recent_6 & (ema_diff < 0)

    # 1B. Active Trend Pullback / Continuation trigger within first 12 bars of the 9/21 cross
    bull_recent_12 = df["bull_cross"].rolling(12, min_periods=1).max().astype(bool)
    bear_recent_12 = df["bear_cross"].rolling(12, min_periods=1).max().astype(bool)
    dist_ema9 = (close - df["ema_9"]).abs()
    df["bull_pullback"] = (
        bull_recent_12
        & (ema_diff > 0)
        & (close >= df["ema_21"])
        & (dist_ema9 <= (0.85 * df["atr_14"]))
        & (close >= df["open"])
    )
    df["bear_pullback"] = (
        bear_recent_12
        & (ema_diff < 0)
        & (close <= df["ema_21"])
        & (dist_ema9 <= (0.85 * df["atr_14"]))
        & (close <= df["open"])
    )

    return df


def calculate_trade_levels(entry_price: float, atr_val: float, side: str) -> Dict[str, float]:
    """
    Calculates Asymmetric 1:3 Risk-to-Reward levels with fee-aware minimum stop distance:
      1R Risk Distance = max(1.5 * ATR, entry_price * MIN_STOP_DISTANCE_PCT)
      2R Scale-Out     = 2.0 * Risk Distance (3.0 * ATR)
      3R Take-Profit   = 3.0 * Risk Distance (4.5 * ATR -> True 1:3 R:R)
    """
    raw_risk = config.ATR_STOP_MULTIPLIER * max(atr_val, 0.0)
    min_risk = entry_price * config.MIN_STOP_DISTANCE_PCT
    risk_dist = max(raw_risk, min_risk)

    if side.upper() == "LONG":
        stop_loss = entry_price - risk_dist
        scale_out_2r = entry_price + (2.0 * risk_dist)
        take_profit_3r = entry_price + (3.0 * risk_dist)
        breakeven_stop = entry_price * (1.0 + config.BREAKEVEN_BUFFER_PCT)
    else:
        stop_loss = entry_price + risk_dist
        scale_out_2r = entry_price - (2.0 * risk_dist)
        take_profit_3r = entry_price - (3.0 * risk_dist)
        breakeven_stop = entry_price * (1.0 - config.BREAKEVEN_BUFFER_PCT)

    return {
        "risk_distance": round(float(risk_dist), 4),
        "risk_pct": round(float((risk_dist / entry_price) * 100.0), 4) if entry_price > 0 else 0.0,
        "stop_loss": round(float(stop_loss), 4),
        "scale_out_2r": round(float(scale_out_2r), 4),
        "take_profit_3r": round(float(take_profit_3r), 4),
        "breakeven_stop": round(float(breakeven_stop), 4),
        "reward_to_risk": 3.0,
    }


def evaluate_row_signal(
    df: pd.DataFrame,
    idx: int = -1,
    allow_shorts: bool = True,
    adx_min_override: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Evaluates the quantitative signal and all alpha filters at row `idx` of `df`.
    Returns both technical telemetry and plain-English explanations for the UI.
    """
    if df.empty or len(df) < 25:
        return {
            "signal": "NONE",
            "side": None,
            "bias_side": "LONG",
            "passed_all_filters": False,
            "rules_passed_count": 0,
            "rules_total_count": 6,
            "opportunity_score": 0,
            "cross_time": 0,
            "headline": "Warming Up Market Data...",
            "plain_english": "Loading historical price candles so all trend lines are accurate.",
            "reason": "Warming up indicator buffers (<25 candles)",
            "indicators": {},
            "checklist": {},
            "checklist_details": [],
            "levels": {},
        }

    row = df.iloc[idx]
    price = float(row["close"])
    ema_9 = float(row["ema_9"])
    ema_21 = float(row["ema_21"])
    ema_200 = float(row["ema_200"])
    adx_14 = float(row["adx_14"])
    adx_slope = float(row["adx_slope"])
    plus_di = float(row["plus_di"])
    minus_di = float(row["minus_di"])
    atr_14 = float(row["atr_14"])
    atr_pct = float(row["atr_pct"])
    rsi_14 = float(row["rsi_14"])
    vwap = float(row["vwap"])
    rvol_20 = float(row["rvol_20"])
    rvol_3bar = float(row["rvol_3bar_max"])
    cross_time = int(row.get("last_cross_time", 0))

    bull_cross = bool(row["bull_cross_recent"])
    bear_cross = bool(row["bear_cross_recent"])
    bull_pullback = bool(row.get("bull_pullback", False))
    bear_pullback = bool(row.get("bear_pullback", False))

    adx_threshold = float(adx_min_override if adx_min_override is not None else config.ADX_CHOP_THRESHOLD)

    # Determine bias & candidate trigger (Fresh Cross OR Active Trend Pullback)
    ema_bullish = ema_9 > ema_21
    candidate_side: Optional[str] = None
    trigger_type: Optional[str] = None
    if bull_cross:
        candidate_side = "LONG"
        trigger_type = "Fresh Cross"
    elif bear_cross and allow_shorts:
        candidate_side = "SHORT"
        trigger_type = "Fresh Cross"
    elif bull_pullback:
        candidate_side = "LONG"
        trigger_type = "Trend Pullback"
    elif bear_pullback and allow_shorts:
        candidate_side = "SHORT"
        trigger_type = "Trend Pullback"

    bias_side = candidate_side or ("LONG" if ema_bullish else "SHORT")
    direction_word = "BUY (Long)" if bias_side == "LONG" else "SELL (Short)"

    # 1. Chop Filter (ADX >= threshold and (ADX >= 25 or rising ADX slope))
    adx_not_chop = adx_14 >= adx_threshold
    adx_momentum_ok = (adx_14 >= config.ADX_STRONG_THRESHOLD) or (adx_slope > 0.0)
    di_aligned = (plus_di > minus_di) if bias_side == "LONG" else (minus_di > plus_di)
    adx_filter_pass = adx_not_chop and adx_momentum_ok and di_aligned

    # 2. Macro Trend & Institutional VWAP Filter
    if bias_side == "LONG":
        macro_trend_pass = (price >= ema_200) or (price >= vwap)
    else:
        macro_trend_pass = (price <= ema_200) or (price <= vwap)

    # 3. Relative Volume Filter (3-bar surge + current bar not dead volume)
    rvol_pass = (rvol_3bar >= config.RVOL_MIN_THRESHOLD) and (rvol_20 >= 0.65)

    # 4. RSI Regime Guardrails
    if bias_side == "LONG":
        rsi_pass = config.RSI_LONG_MIN <= rsi_14 <= config.RSI_LONG_MAX
    else:
        rsi_pass = config.RSI_SHORT_MIN <= rsi_14 <= config.RSI_SHORT_MAX

    # 5. Anti-Exhaustion Pullback Distance from 9 EMA
    dist_from_ema9_atr = abs(price - ema_9) / max(atr_14, 1e-9)
    pullback_ok = dist_from_ema9_atr <= config.MAX_PULLBACK_ATR_DIST

    checklist = {
        "ema_crossover": bool(candidate_side is not None),
        "adx_trend_filter": bool(adx_filter_pass),
        "macro_vwap_ema200": bool(macro_trend_pass),
        "rvol_breakout": bool(rvol_pass),
        "rsi_guardrail": bool(rsi_pass),
        "anti_exhaustion": bool(pullback_ok),
    }

    checklist_details = [
        {
            "key": "ema_crossover",
            "title": "1. Trend Entry Trigger",
            "passed": bool(candidate_side is not None),
            "status_text": trigger_type if trigger_type else "Waiting for Cross / Pullback",
            "plain_desc": "Passes on a fresh 9/21 crossover (within 6 bars) OR a trend pullback near the 9-EMA line.",
        },
        {
            "key": "adx_trend_filter",
            "title": "2. Strong Trend (No Chop)",
            "passed": bool(adx_filter_pass),
            "status_text": f"Strong ({adx_14:.0f}/22+)" if adx_filter_pass else f"Choppy ({adx_14:.0f}, needs {adx_threshold:.0f}+)",
            "plain_desc": "Blocks trades when the market is flat and sideways so we don't get chopped up.",
        },
        {
            "key": "macro_vwap_ema200",
            "title": "3. Big-Picture Trend",
            "passed": bool(macro_trend_pass),
            "status_text": "Aligned with Trend" if macro_trend_pass else "Against Big Trend",
            "plain_desc": "Only buys when price is above long-term support (200-line or Fair Value VWAP), and only sells below.",
        },
        {
            "key": "rvol_breakout",
            "title": "4. Healthy Trading Volume",
            "passed": bool(rvol_pass),
            "status_text": f"Active ({rvol_3bar:.1f}x normal)" if rvol_pass else f"Quiet ({rvol_3bar:.1f}x normal)",
            "plain_desc": "Makes sure real buyers and sellers are active so the move isn't a fakeout.",
        },
        {
            "key": "rsi_guardrail",
            "title": "5. Safe Momentum Zone",
            "passed": bool(rsi_pass),
            "status_text": f"Healthy (RSI {rsi_14:.0f})" if rsi_pass else f"Stretched (RSI {rsi_14:.0f})",
            "plain_desc": "Prevents buying at the very top (overbought) or selling at the very bottom (oversold).",
        },
        {
            "key": "anti_exhaustion",
            "title": "6. Fair Entry Price",
            "passed": bool(pullback_ok),
            "status_text": f"Good Price ({dist_from_ema9_atr:.1f}x ATR)" if pullback_ok else f"Chasing Spike ({dist_from_ema9_atr:.1f}x ATR)",
            "plain_desc": "Prevents chasing a sudden giant price spike too far away from the fast trend line.",
        },
    ]

    rules_passed_count = sum(1 for v in checklist.values() if v)
    passed_all = (rules_passed_count == 6)

    # Calculate Opportunity Score (0 - 100) for ranking coins
    opp_score = 15
    if adx_not_chop:
        opp_score += min(25, int((adx_14 - adx_threshold) * 1.8) + 12)
    if adx_slope > 0:
        opp_score += 10
    if di_aligned:
        opp_score += 10
    if macro_trend_pass:
        opp_score += 12
    if rvol_pass:
        opp_score += min(13, int(rvol_3bar * 6))
    if rsi_pass:
        opp_score += 10
    if candidate_side is not None:
        opp_score += 15
    else:
        # Bonus if 9 EMA and 21 EMA are tight and close to crossing
        spread_pct = abs((ema_9 - ema_21) / max(price, 1e-9)) * 100.0
        if spread_pct < 0.12:
            opp_score += 8
    opportunity_score = int(max(5, min(99, opp_score)))

    signal_name = "NONE"
    side_out: Optional[str] = None

    if candidate_side is not None:
        trig_label = trigger_type or "Fresh Cross"
        if passed_all:
            signal_name = "BULLISH_CROSSOVER" if candidate_side == "LONG" else "BEARISH_CROSSOVER"
            side_out = candidate_side
            headline = f"Action: {direction_word} Signal Confirmed ({trig_label})!"
            plain_english = (
                f"All 6 safety rules passed! A {direction_word} {trig_label.lower()} setup just triggered with strong momentum "
                f"(Trend Strength {adx_14:.0f}) and healthy volume ({rvol_3bar:.1f}x normal). Sending to AI for final approval."
            )
            reason = (
                f"{signal_name} ({trig_label}) confirmed: ADX {adx_14:.1f} "
                f"(+DI {plus_di:.1f} / -DI {minus_di:.1f}), RVOL {rvol_3bar:.2f}x, RSI {rsi_14:.1f}"
            )
        else:
            failed_titles = [item["title"].split(". ")[1] for item in checklist_details if not item["passed"] and item["key"] != "ema_crossover"]
            failed_keys = [k for k, v in checklist.items() if not v and k != "ema_crossover"]
            headline = f"Skipping {direction_word} {trig_label} — Safety Filter Blocked It"
            plain_english = (
                f"A {direction_word} {trig_label.lower()} formed, but the bot is protecting your money because "
                f"these safety checks weren't met: {', '.join(failed_titles)}."
            )
            reason = f"{candidate_side} {trig_label} filtered out by: {', '.join(failed_keys)}"
    else:
        if adx_14 < adx_threshold:
            headline = "Sitting Out — Market is Choppy & Sideways"
            plain_english = (
                f"Trend strength is only {adx_14:.0f} (needs at least {adx_threshold:.0f}). When prices bounce sideways with no clear direction, "
                f"the bot sits on its hands so you don't lose money to false breakouts."
            )
            reason = f"Chop Filter Active: ADX is {adx_14:.1f} (< {adx_threshold:.1f}). Sitting on hands."
        else:
            trend_dir = "Upward (Bullish)" if ema_bullish else "Downward (Bearish)"
            headline = f"Watching {trend_dir} Trend — Waiting for Fresh Entry"
            plain_english = (
                f"The market has a strong {trend_dir.lower()} trend (Strength {adx_14:.0f}), but the crossover happened earlier. "
                f"The bot never chases late moves—it is waiting for the next fresh 9/21 line crossover."
            )
            reason = f"Active {trend_dir} trend (ADX {adx_14:.1f}, RSI {rsi_14:.1f}). Awaiting next 9/21 crossover."

    levels = calculate_trade_levels(price, atr_14, bias_side)

    regime_code = (
        "CHOP / FLAT"
        if adx_14 < adx_threshold
        else ("BULL TREND" if ema_bullish and plus_di >= minus_di else "BEAR TREND" if not ema_bullish and minus_di > plus_di else "TRANSITION")
    )
    regime_plain = {
        "CHOP / FLAT": "Sideways / Choppy (No Trend)",
        "BULL TREND": "Strong Uptrend (Buyers in Control)",
        "BEAR TREND": "Strong Downtrend (Sellers in Control)",
        "TRANSITION": "Shifting Trend (Mixed Signals)",
    }.get(regime_code, "Scanning Market")

    indicators_dict = {
        "price": round(price, 4),
        "ema_9": round(ema_9, 4),
        "ema_21": round(ema_21, 4),
        "ema_200": round(ema_200, 4),
        "ema_spread_pct": round(((ema_9 - ema_21) / price) * 100.0, 4) if price > 0 else 0.0,
        "vwap": round(vwap, 4),
        "adx_14": round(adx_14, 2),
        "adx_slope": round(adx_slope, 3),
        "plus_di": round(plus_di, 2),
        "minus_di": round(minus_di, 2),
        "rsi_14": round(rsi_14, 2),
        "atr_14": round(atr_14, 4),
        "atr_pct": round(atr_pct, 3),
        "rvol_20": round(rvol_20, 2),
        "rvol_3bar_max": round(rvol_3bar, 2),
        "swing_high_20": round(float(row["swing_high_20"]), 4),
        "swing_low_20": round(float(row["swing_low_20"]), 4),
        "regime": regime_code,
        "regime_plain": regime_plain,
    }

    return {
        "signal": signal_name,
        "side": side_out,
        "bias_side": bias_side,
        "trigger_type": trigger_type,
        "passed_all_filters": passed_all,
        "rules_passed_count": rules_passed_count,
        "rules_total_count": 6,
        "opportunity_score": opportunity_score,
        "cross_time": cross_time,
        "headline": headline,
        "plain_english": plain_english,
        "reason": reason,
        "indicators": indicators_dict,
        "checklist": checklist,
        "checklist_details": checklist_details,
        "levels": levels,
    }


def run_backtest(
    candles: List[Dict[str, Any]],
    initial_balance: float = config.INITIAL_BALANCE_USDT,
    allow_shorts: bool = True,
    adx_min_override: Optional[float] = None,
    risk_per_trade_pct: float = config.RISK_PER_TRADE_PCT,
) -> Dict[str, Any]:
    """
    Runs a realistic historical backtest over the provided candle dataset.
    Tracks `last_traded_cross_time` so each unique 9/21 crossover is traded at most once.
    """
    df = compute_indicators(candles)
    if df.empty or len(df) < 35:
        return {
            "total_trades": 0,
            "wins": 0,
            "losses": 0,
            "win_rate": 0.0,
            "net_pnl": 0.0,
            "net_return_pct": 0.0,
            "profit_factor": 0.0,
            "max_drawdown_pct": 0.0,
            "final_equity": initial_balance,
            "trades": [],
            "equity_curve": [],
        }

    balance = float(initial_balance)
    peak_equity = balance
    max_dd_pct = 0.0
    trades: List[Dict[str, Any]] = []
    equity_curve: List[Dict[str, Any]] = []

    pos: Optional[Dict[str, Any]] = None
    last_traded_cross_time: int = -1
    last_entry_bar_idx: int = -10

    for i in range(25, len(df)):
        row = df.iloc[i]
        bar_time = int(row["time"])
        high_p = float(row["high"])
        low_p = float(row["low"])
        close_p = float(row["close"])
        atr_val = float(row["atr_14"])

        # 1. Manage open position on current bar's High/Low
        if pos is not None:
            side = pos["side"]
            if side == "LONG":
                pos["extreme_price"] = max(pos["extreme_price"], high_p)
                if low_p <= pos["stop_loss"]:
                    exit_price = pos["stop_loss"] * (1.0 - config.SLIPPAGE_RATE)
                    notional = pos["qty"] * exit_price
                    fee = notional * config.EXCHANGE_FEE_RATE
                    gross = (exit_price - pos["entry_price"]) * pos["qty"]
                    net_leg = gross - fee
                    balance += pos["margin_locked"] + gross - fee

                    total_net = pos["realized_pnl"] + net_leg
                    total_fees = pos["fees_paid"] + fee
                    r_mult = total_net / max(pos["initial_dollar_risk"], 1e-9)
                    exit_reason = "TRAILING_STOP" if pos["scaled_out"] else ("BREAKEVEN_STOP" if pos.get("breakeven_locked") else "STOP_LOSS")
                    trades.append({
                        "entry_time": pos["entry_time"],
                        "exit_time": bar_time,
                        "side": side,
                        "entry_price": round(pos["entry_price"], 2),
                        "exit_price": round(exit_price, 2),
                        "reason": exit_reason,
                        "net_pnl": round(total_net, 2),
                        "fees": round(total_fees, 2),
                        "r_multiple": round(r_mult, 2),
                    })
                    if exit_reason == "BREAKEVEN_STOP" and not pos.get("reentered_cross"):
                        last_traded_cross_time = -1
                        last_entry_bar_idx = i - 3
                    pos = None
                else:
                    # Automatic +1.2R Breakeven Shield
                    risk_1r = abs(pos["entry_price"] - pos["initial_stop_loss"])
                    if high_p >= pos["entry_price"] + (config.AUTO_BREAKEVEN_R_TRIGGER * risk_1r):
                        pos["stop_loss"] = max(pos["stop_loss"], pos["breakeven_stop"])
                        pos["breakeven_locked"] = True

                    if (not pos["scaled_out"]) and (high_p >= pos["scale_out_2r"]):
                        scale_price = pos["scale_out_2r"]
                        qty_close = pos["qty"] * config.PARTIAL_SCALE_OUT_FRACTION
                        notional = qty_close * scale_price
                        fee = notional * config.EXCHANGE_FEE_RATE
                        gross = (scale_price - pos["entry_price"]) * qty_close
                        margin_released = pos["margin_locked"] * config.PARTIAL_SCALE_OUT_FRACTION

                        balance += margin_released + gross - fee
                        pos["qty"] -= qty_close
                        pos["margin_locked"] -= margin_released
                        pos["realized_pnl"] += (gross - fee)
                        pos["fees_paid"] += fee
                        pos["scaled_out"] = True
                        pos["stop_loss"] = max(pos["stop_loss"], pos["breakeven_stop"])

                    if pos is not None and pos["scaled_out"]:
                        chandelier_sl = pos["extreme_price"] - (config.CHANDELIER_ATR_MULT * atr_val)
                        pos["stop_loss"] = max(pos["stop_loss"], chandelier_sl, float(row["ema_21"]))

                    if pos is not None and high_p >= pos["take_profit_3r"]:
                        exit_price = pos["take_profit_3r"]
                        notional = pos["qty"] * exit_price
                        fee = notional * config.EXCHANGE_FEE_RATE
                        gross = (exit_price - pos["entry_price"]) * pos["qty"]
                        net_leg = gross - fee
                        balance += pos["margin_locked"] + gross - fee

                        total_net = pos["realized_pnl"] + net_leg
                        total_fees = pos["fees_paid"] + fee
                        r_mult = total_net / max(pos["initial_dollar_risk"], 1e-9)
                        trades.append({
                            "entry_time": pos["entry_time"],
                            "exit_time": bar_time,
                            "side": side,
                            "entry_price": round(pos["entry_price"], 2),
                            "exit_price": round(exit_price, 2),
                            "reason": "TAKE_PROFIT_3R",
                            "net_pnl": round(total_net, 2),
                            "fees": round(total_fees, 2),
                            "r_multiple": round(r_mult, 2),
                        })
                        pos = None

            else:  # SHORT
                pos["extreme_price"] = min(pos["extreme_price"], low_p)
                if high_p >= pos["stop_loss"]:
                    exit_price = pos["stop_loss"] * (1.0 + config.SLIPPAGE_RATE)
                    notional = pos["qty"] * exit_price
                    fee = notional * config.EXCHANGE_FEE_RATE
                    gross = (pos["entry_price"] - exit_price) * pos["qty"]
                    net_leg = gross - fee
                    balance += pos["margin_locked"] + gross - fee

                    total_net = pos["realized_pnl"] + net_leg
                    total_fees = pos["fees_paid"] + fee
                    r_mult = total_net / max(pos["initial_dollar_risk"], 1e-9)
                    exit_reason = "TRAILING_STOP" if pos["scaled_out"] else ("BREAKEVEN_STOP" if pos.get("breakeven_locked") else "STOP_LOSS")
                    trades.append({
                        "entry_time": pos["entry_time"],
                        "exit_time": bar_time,
                        "side": side,
                        "entry_price": round(pos["entry_price"], 2),
                        "exit_price": round(exit_price, 2),
                        "reason": exit_reason,
                        "net_pnl": round(total_net, 2),
                        "fees": round(total_fees, 2),
                        "r_multiple": round(r_mult, 2),
                    })
                    if exit_reason == "BREAKEVEN_STOP" and not pos.get("reentered_cross"):
                        last_traded_cross_time = -1
                        last_entry_bar_idx = i - 3
                    pos = None
                else:
                    # Automatic +1.2R Breakeven Shield
                    risk_1r = abs(pos["initial_stop_loss"] - pos["entry_price"])
                    if low_p <= pos["entry_price"] - (config.AUTO_BREAKEVEN_R_TRIGGER * risk_1r):
                        pos["stop_loss"] = min(pos["stop_loss"], pos["breakeven_stop"])
                        pos["breakeven_locked"] = True

                    if (not pos["scaled_out"]) and (low_p <= pos["scale_out_2r"]):
                        scale_price = pos["scale_out_2r"]
                        qty_close = pos["qty"] * config.PARTIAL_SCALE_OUT_FRACTION
                        notional = qty_close * scale_price
                        fee = notional * config.EXCHANGE_FEE_RATE
                        gross = (pos["entry_price"] - scale_price) * qty_close
                        margin_released = pos["margin_locked"] * config.PARTIAL_SCALE_OUT_FRACTION

                        balance += margin_released + gross - fee
                        pos["qty"] -= qty_close
                        pos["margin_locked"] -= margin_released
                        pos["realized_pnl"] += (gross - fee)
                        pos["fees_paid"] += fee
                        pos["scaled_out"] = True
                        pos["stop_loss"] = min(pos["stop_loss"], pos["breakeven_stop"])

                    if pos is not None and pos["scaled_out"]:
                        chandelier_sl = pos["extreme_price"] + (config.CHANDELIER_ATR_MULT * atr_val)
                        pos["stop_loss"] = min(pos["stop_loss"], chandelier_sl, float(row["ema_21"]))

                    if pos is not None and low_p <= pos["take_profit_3r"]:
                        exit_price = pos["take_profit_3r"]
                        notional = pos["qty"] * exit_price
                        fee = notional * config.EXCHANGE_FEE_RATE
                        gross = (pos["entry_price"] - exit_price) * pos["qty"]
                        net_leg = gross - fee
                        balance += pos["margin_locked"] + gross - fee

                        total_net = pos["realized_pnl"] + net_leg
                        total_fees = pos["fees_paid"] + fee
                        r_mult = total_net / max(pos["initial_dollar_risk"], 1e-9)
                        trades.append({
                            "entry_time": pos["entry_time"],
                            "exit_time": bar_time,
                            "side": side,
                            "entry_price": round(pos["entry_price"], 2),
                            "exit_price": round(exit_price, 2),
                            "reason": "TAKE_PROFIT_3R",
                            "net_pnl": round(total_net, 2),
                            "fees": round(total_fees, 2),
                            "r_multiple": round(r_mult, 2),
                        })
                        pos = None

        # 2. Check for new entry signal if flat and this unique crossover hasn't been traded yet
        if pos is None and (i - last_entry_bar_idx) >= 6:
            sig = evaluate_row_signal(df, idx=i, allow_shorts=allow_shorts, adx_min_override=adx_min_override)
            cross_time = int(sig.get("cross_time", 0))
            if sig["passed_all_filters"] and sig["side"] in ("LONG", "SHORT") and cross_time > 0 and cross_time != last_traded_cross_time:
                side = sig["side"]
                entry_price = close_p * (1.0 + config.SLIPPAGE_RATE if side == "LONG" else 1.0 - config.SLIPPAGE_RATE)
                levels = calculate_trade_levels(entry_price, atr_val, side)

                stop_dist_pct = abs(entry_price - levels["stop_loss"]) / entry_price
                effective_risk_pct = stop_dist_pct + (2.0 * config.EXCHANGE_FEE_RATE)
                dollar_risk = balance * risk_per_trade_pct
                ideal_notional = dollar_risk / max(effective_risk_pct, 1e-6)
                position_notional = min(balance * config.MAX_POSITION_PCT, max(balance * config.MIN_POSITION_PCT, ideal_notional))
                margin_locked = min(position_notional, balance * config.MAX_MARGIN_LOCK_PCT)

                entry_fee = position_notional * config.EXCHANGE_FEE_RATE
                if balance > margin_locked + entry_fee:
                    qty = position_notional / entry_price
                    balance -= (margin_locked + entry_fee)
                    pos = {
                        "side": side,
                        "entry_time": bar_time,
                        "entry_price": entry_price,
                        "qty": qty,
                        "margin_locked": margin_locked,
                        "stop_loss": levels["stop_loss"],
                        "initial_stop_loss": levels["stop_loss"],
                        "scale_out_2r": levels["scale_out_2r"],
                        "take_profit_3r": levels["take_profit_3r"],
                        "breakeven_stop": levels["breakeven_stop"],
                        "extreme_price": entry_price,
                        "scaled_out": False,
                        "realized_pnl": -entry_fee,
                        "fees_paid": entry_fee,
                        "initial_dollar_risk": position_notional * effective_risk_pct,
                    }
                    last_traded_cross_time = cross_time
                    last_entry_bar_idx = i

        # Track mark-to-market equity
        unrealized = 0.0
        locked = 0.0
        if pos is not None:
            locked = pos["margin_locked"]
            if pos["side"] == "LONG":
                unrealized = (close_p - pos["entry_price"]) * pos["qty"]
            else:
                unrealized = (pos["entry_price"] - close_p) * pos["qty"]

        current_eq = balance + locked + unrealized
        peak_equity = max(peak_equity, current_eq)
        dd_pct = ((current_eq - peak_equity) / peak_equity) * 100.0 if peak_equity > 0 else 0.0
        max_dd_pct = min(max_dd_pct, dd_pct)

        equity_curve.append({
            "time": bar_time,
            "equity": round(current_eq, 2),
        })

    final_equity = equity_curve[-1]["equity"] if equity_curve else initial_balance
    wins = [t for t in trades if t["net_pnl"] > 0]
    losses = [t for t in trades if t["net_pnl"] <= 0]
    gross_profit = sum(t["net_pnl"] for t in wins)
    gross_loss = abs(sum(t["net_pnl"] for t in losses))
    win_rate = (len(wins) / len(trades) * 100.0) if trades else 0.0
    profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else (99.9 if gross_profit > 0 else 0.0)
    net_pnl = final_equity - initial_balance
    net_return_pct = (net_pnl / initial_balance) * 100.0 if initial_balance > 0 else 0.0

    return {
        "total_trades": len(trades),
        "wins": len(wins),
        "losses": len(losses),
        "win_rate": round(win_rate, 1),
        "net_pnl": round(net_pnl, 2),
        "net_return_pct": round(net_return_pct, 2),
        "profit_factor": round(profit_factor, 2),
        "max_drawdown_pct": round(max_dd_pct, 2),
        "final_equity": round(final_equity, 2),
        "trades": trades[-30:],
        "equity_curve": equity_curve[::max(1, len(equity_curve) // 120)],
    }

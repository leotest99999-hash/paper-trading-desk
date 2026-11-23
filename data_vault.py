"""
Multi-Year Historical Data Vault & Clean Market Poller (Crypto + US Stocks).
- Crypto (BTCUSDT, ETHUSDT, SOLUSDT): Paginates 5 years of real OHLCV candles from Binance Public REST API.
- US Stocks (NVDA, AMD, QQQ): Fetches split- & dividend-adjusted multi-year OHLCV candles via Yahoo Finance (`yfinance`).
- Stores clean Parquet files locally in `data/` and strictly marks unclosed live candles (`closed=False`)
  so no strategy or backtest ever evaluates an incomplete candle.
- Zero synthetic/random disconnect ticks.
"""
from __future__ import annotations

import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Optional

import pandas as pd
import requests
import yfinance as yf

import config

TIMEFRAME_SECONDS: Dict[str, int] = {
    "1h": 3600,
    "4h": 14400,
    "1d": 86400,
}


def cache_path(symbol: str, timeframe: str) -> Path:
    return config.DATA_DIR / f"{symbol.upper()}_{timeframe.lower()}.parquet"


def _fetch_binance_paginated(
    symbol: str,
    timeframe: str,
    start_ms: int,
    end_ms: Optional[int] = None,
) -> pd.DataFrame:
    tf_ms = TIMEFRAME_SECONDS[timeframe] * 1000
    target_end_ms = end_ms or int(time.time() * 1000)
    cursor_ms = start_ms
    rows: list[dict] = []

    session = requests.Session()
    while cursor_ms < target_end_ms:
        batch = None
        for base_url in config.BINANCE_REST_BASES:
            try:
                resp = session.get(
                    base_url,
                    params={
                        "symbol": symbol.upper(),
                        "interval": timeframe.lower(),
                        "startTime": cursor_ms,
                        "endTime": target_end_ms,
                        "limit": 1000,
                    },
                    timeout=12,
                )
                if resp.status_code == 200:
                    data = resp.json()
                    if isinstance(data, list):
                        batch = data
                        break
            except Exception:
                continue

        if not batch:
            break

        now_ms = int(time.time() * 1000)
        for k in batch:
            open_ms = int(k[0])
            close_ms = int(k[6])
            rows.append({
                "time": open_ms // 1000,
                "open": float(k[1]),
                "high": float(k[2]),
                "low": float(k[3]),
                "close": float(k[4]),
                "volume": float(k[5]),
                "closed": close_ms < now_ms,
            })

        last_open_ms = int(batch[-1][0])
        if last_open_ms <= cursor_ms and len(batch) == 1:
            break
        cursor_ms = last_open_ms + tf_ms
        if len(batch) < 1000:
            break
        time.sleep(0.05)

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    df = df.drop_duplicates(subset=["time"], keep="last").sort_values("time").reset_index(drop=True)
    return df


def _fetch_stock_yfinance(symbol: str, timeframe: str, period: Optional[str] = None) -> pd.DataFrame:
    tf = timeframe.lower()
    if period is None:
        period = "5y" if tf == "1d" else "729d"

    ticker = yf.Ticker(symbol.upper())
    hist = ticker.history(period=period, interval=tf, auto_adjust=True, actions=False)
    if hist is None or hist.empty:
        return pd.DataFrame()

    hist = hist.dropna(subset=["Open", "High", "Low", "Close"]).copy()
    if hist.empty:
        return pd.DataFrame()

    idx_utc = pd.to_datetime(hist.index, utc=True)
    epoch_utc = pd.Timestamp("1970-01-01", tz="UTC")
    times_sec = ((idx_utc - epoch_utc) // pd.Timedelta("1s")).to_numpy(dtype="int64")
    now_sec = int(time.time())
    bar_dur = TIMEFRAME_SECONDS.get(tf, 86400)

    if tf == "1d":
        today_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        us_close_utc_hour = 21  # 16:00 EST = 21:00 UTC
        cur_utc_hour = datetime.now(timezone.utc).hour
        bar_dates = idx_utc.strftime("%Y-%m-%d")
        closed_flags = [
            not (d == today_utc and cur_utc_hour < us_close_utc_hour)
            for d in bar_dates
        ]
    else:
        closed_flags = [(int(t) + bar_dur) <= now_sec for t in times_sec]

    df = pd.DataFrame({
        "time": times_sec.astype("int64"),
        "open": hist["Open"].astype("float64").to_numpy(),
        "high": hist["High"].astype("float64").to_numpy(),
        "low": hist["Low"].astype("float64").to_numpy(),
        "close": hist["Close"].astype("float64").to_numpy(),
        "volume": hist["Volume"].fillna(0.0).astype("float64").to_numpy(),
        "closed": closed_flags,
    })
    df = df[(df["open"] > 0) & (df["high"] > 0) & (df["low"] > 0) & (df["close"] > 0)]
    df = df.drop_duplicates(subset=["time"], keep="last").sort_values("time").reset_index(drop=True)
    return df


def load_or_fetch_candles(
    symbol: str,
    timeframe: str,
    years: float = 5.0,
    force_refresh: bool = False,
    max_cache_age_sec: int = 900,
) -> pd.DataFrame:
    """
    Loads historical + latest OHLCV candles for any supported Crypto or Stock symbol.
    Uses incremental local Parquet caching so multi-year backtests run in milliseconds.
    """
    sym = symbol.upper()
    tf = timeframe.lower()
    profile = config.ASSETS[sym]
    p_file = cache_path(sym, tf)

    cached_df = pd.DataFrame()
    if p_file.exists() and not force_refresh:
        try:
            cached_df = pd.read_parquet(p_file)
            age_sec = time.time() - p_file.stat().st_mtime
            if not cached_df.empty and age_sec <= max_cache_age_sec:
                return cached_df
        except Exception:
            cached_df = pd.DataFrame()

    now_ms = int(time.time() * 1000)
    if profile.asset_class == "CRYPTO":
        if not cached_df.empty and not force_refresh:
            # Re-fetch from 3 bars before the last cached bar to cleanly update closed status
            overlap_sec = int(cached_df["time"].iloc[max(0, len(cached_df) - 4)])
            fresh_df = _fetch_binance_paginated(sym, tf, start_ms=overlap_sec * 1000, end_ms=now_ms)
            if not fresh_df.empty:
                merged = pd.concat([cached_df, fresh_df], ignore_index=True)
                merged = merged.drop_duplicates(subset=["time"], keep="last").sort_values("time").reset_index(drop=True)
                merged.to_parquet(p_file, index=False)
                return merged
            return cached_df

        lookback_ms = int(years * 365.25 * 86400 * 1000)
        df = _fetch_binance_paginated(sym, tf, start_ms=now_ms - lookback_ms, end_ms=now_ms)
    else:
        if not cached_df.empty and not force_refresh:
            tail_period = "30d" if tf == "1d" else "10d"
            fresh_df = _fetch_stock_yfinance(sym, tf, period=tail_period)
            if not fresh_df.empty:
                merged = pd.concat([cached_df, fresh_df], ignore_index=True)
                merged = merged.drop_duplicates(subset=["time"], keep="last").sort_values("time").reset_index(drop=True)
                merged.to_parquet(p_file, index=False)
                return merged
            return cached_df

        df = _fetch_stock_yfinance(sym, tf)

    if not df.empty:
        df.to_parquet(p_file, index=False)
        return df
    return cached_df


def sync_all_universe_data(years: float = 5.0, force_refresh: bool = False) -> Dict[str, int]:
    """Downloads and caches the entire multi-asset universe across all default timeframes."""
    summary: Dict[str, int] = {}
    for sym, prof in config.ASSETS.items():
        for tf in prof.default_timeframes:
            df = load_or_fetch_candles(sym, tf, years=years, force_refresh=force_refresh)
            summary[f"{sym}_{tf}"] = len(df)
    return summary

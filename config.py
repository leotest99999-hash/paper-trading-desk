"""
Centralized deterministic configuration for the Multi-Asset Quant Trading Lab & Paper Incubation Engine.
Rule #1: Zero LLM in the live trading loop. All entries, sizing, exits, and kill-switches are 100% rule-based.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
ENV_FILE = BASE_DIR / ".env"
load_dotenv(ENV_FILE)

DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)
STATIC_DIR = BASE_DIR / "static"
STATE_FILE = BASE_DIR / "portfolio_state.json"
RESEARCH_FILE = BASE_DIR / "research_results.json"

HOST = os.getenv("HOST", "127.0.0.1")
PORT = int(os.getenv("PORT", "8000"))
DISCORD_WEBHOOK_URL = os.getenv("DISCORD_WEBHOOK_URL", "").strip()
ADMIN_PIN = os.getenv("ADMIN_PIN", "").strip()
HF_TOKEN = os.getenv("HF_TOKEN", "").strip()
HF_STATE_REPO = os.getenv("HF_STATE_REPO", "").strip()


@dataclass(frozen=True)
class AssetProfile:
    symbol: str
    label: str
    asset_class: str          # "CRYPTO" or "STOCK"
    bucket: str               # "CRYPTO", "AI_TECH", "INDEX_ETF", "HARD_ASSET"
    quote_currency: str
    fee_rate: float           # Per-side commission / taker fee (decimal)
    slippage_rate: float      # Per-side realistic spread + slippage (decimal)
    max_notional_pct: float   # Max fraction of account equity in one position (gap protection)
    allow_shorts: bool        # Never short single stocks (overnight gap risk)
    bars_per_year_map: Dict[str, int]
    default_timeframes: List[str]


ASSETS: Dict[str, AssetProfile] = {
    # --- Bucket 1: 24/7 Major Crypto ---
    "BTCUSDT": AssetProfile(
        symbol="BTCUSDT",
        label="Bitcoin",
        asset_class="CRYPTO",
        bucket="CRYPTO",
        quote_currency="USDT",
        fee_rate=0.00075,
        slippage_rate=0.00030,
        max_notional_pct=0.30,
        allow_shorts=False,
        bars_per_year_map={"1h": 8760, "4h": 2190, "1d": 365},
        default_timeframes=["4h", "1d"],
    ),
    "ETHUSDT": AssetProfile(
        symbol="ETHUSDT",
        label="Ethereum",
        asset_class="CRYPTO",
        bucket="CRYPTO",
        quote_currency="USDT",
        fee_rate=0.00075,
        slippage_rate=0.00030,
        max_notional_pct=0.30,
        allow_shorts=False,
        bars_per_year_map={"1h": 8760, "4h": 2190, "1d": 365},
        default_timeframes=["4h", "1d"],
    ),
    "SOLUSDT": AssetProfile(
        symbol="SOLUSDT",
        label="Solana",
        asset_class="CRYPTO",
        bucket="CRYPTO",
        quote_currency="USDT",
        fee_rate=0.00075,
        slippage_rate=0.00040,
        max_notional_pct=0.25,
        allow_shorts=False,
        bars_per_year_map={"1h": 8760, "4h": 2190, "1d": 365},
        default_timeframes=["4h", "1d"],
    ),
    "BNBUSDT": AssetProfile(
        symbol="BNBUSDT",
        label="BNB",
        asset_class="CRYPTO",
        bucket="CRYPTO",
        quote_currency="USDT",
        fee_rate=0.00075,
        slippage_rate=0.00035,
        max_notional_pct=0.25,
        allow_shorts=False,
        bars_per_year_map={"1h": 8760, "4h": 2190, "1d": 365},
        default_timeframes=["4h", "1d"],
    ),
    "XRPUSDT": AssetProfile(
        symbol="XRPUSDT",
        label="XRP",
        asset_class="CRYPTO",
        bucket="CRYPTO",
        quote_currency="USDT",
        fee_rate=0.00075,
        slippage_rate=0.00040,
        max_notional_pct=0.25,
        allow_shorts=False,
        bars_per_year_map={"1h": 8760, "4h": 2190, "1d": 365},
        default_timeframes=["4h", "1d"],
    ),

    # --- Bucket 2: AI & Semiconductor / Mega-Cap Tech Stocks ---
    "NVDA": AssetProfile(
        symbol="NVDA",
        label="NVIDIA",
        asset_class="STOCK",
        bucket="AI_TECH",
        quote_currency="USD",
        fee_rate=0.00000,
        slippage_rate=0.00050,
        max_notional_pct=0.25,
        allow_shorts=False,
        bars_per_year_map={"1h": 1764, "1d": 252},
        default_timeframes=["1d", "1h"],
    ),
    "AMD": AssetProfile(
        symbol="AMD",
        label="AMD",
        asset_class="STOCK",
        bucket="AI_TECH",
        quote_currency="USD",
        fee_rate=0.00000,
        slippage_rate=0.00050,
        max_notional_pct=0.25,
        allow_shorts=False,
        bars_per_year_map={"1h": 1764, "1d": 252},
        default_timeframes=["1d", "1h"],
    ),
    "TSM": AssetProfile(
        symbol="TSM",
        label="TSMC",
        asset_class="STOCK",
        bucket="AI_TECH",
        quote_currency="USD",
        fee_rate=0.00000,
        slippage_rate=0.00050,
        max_notional_pct=0.25,
        allow_shorts=False,
        bars_per_year_map={"1h": 1764, "1d": 252},
        default_timeframes=["1d", "1h"],
    ),
    "META": AssetProfile(
        symbol="META",
        label="Meta Platforms",
        asset_class="STOCK",
        bucket="AI_TECH",
        quote_currency="USD",
        fee_rate=0.00000,
        slippage_rate=0.00045,
        max_notional_pct=0.25,
        allow_shorts=False,
        bars_per_year_map={"1h": 1764, "1d": 252},
        default_timeframes=["1d", "1h"],
    ),
    "GOOGL": AssetProfile(
        symbol="GOOGL",
        label="Alphabet (Google)",
        asset_class="STOCK",
        bucket="AI_TECH",
        quote_currency="USD",
        fee_rate=0.00000,
        slippage_rate=0.00045,
        max_notional_pct=0.25,
        allow_shorts=False,
        bars_per_year_map={"1h": 1764, "1d": 252},
        default_timeframes=["1d", "1h"],
    ),
    "MSFT": AssetProfile(
        symbol="MSFT",
        label="Microsoft",
        asset_class="STOCK",
        bucket="AI_TECH",
        quote_currency="USD",
        fee_rate=0.00000,
        slippage_rate=0.00040,
        max_notional_pct=0.25,
        allow_shorts=False,
        bars_per_year_map={"1h": 1764, "1d": 252},
        default_timeframes=["1d", "1h"],
    ),

    # --- Bucket 3: US Broad Index ETFs ---
    "QQQ": AssetProfile(
        symbol="QQQ",
        label="Nasdaq 100 ETF",
        asset_class="STOCK",
        bucket="INDEX_ETF",
        quote_currency="USD",
        fee_rate=0.00000,
        slippage_rate=0.00030,
        max_notional_pct=0.30,
        allow_shorts=False,
        bars_per_year_map={"1h": 1764, "1d": 252},
        default_timeframes=["1d", "1h"],
    ),
    "SPY": AssetProfile(
        symbol="SPY",
        label="S&P 500 ETF",
        asset_class="STOCK",
        bucket="INDEX_ETF",
        quote_currency="USD",
        fee_rate=0.00000,
        slippage_rate=0.00025,
        max_notional_pct=0.30,
        allow_shorts=False,
        bars_per_year_map={"1h": 1764, "1d": 252},
        default_timeframes=["1d", "1h"],
    ),

    # --- Bucket 4: Uncorrelated Safe-Haven / Hard Asset ETFs ---
    "GLD": AssetProfile(
        symbol="GLD",
        label="Gold ETF",
        asset_class="STOCK",
        bucket="HARD_ASSET",
        quote_currency="USD",
        fee_rate=0.00000,
        slippage_rate=0.00030,
        max_notional_pct=0.30,
        allow_shorts=False,
        bars_per_year_map={"1h": 1764, "1d": 252},
        default_timeframes=["1d", "1h"],
    ),
    "SLV": AssetProfile(
        symbol="SLV",
        label="Silver ETF",
        asset_class="STOCK",
        bucket="HARD_ASSET",
        quote_currency="USD",
        fee_rate=0.00000,
        slippage_rate=0.00040,
        max_notional_pct=0.25,
        allow_shorts=False,
        bars_per_year_map={"1h": 1764, "1d": 252},
        default_timeframes=["1d", "1h"],
    ),
}

SUPPORTED_SYMBOLS = list(ASSETS.keys())
CRYPTO_SYMBOLS = [s for s, a in ASSETS.items() if a.asset_class == "CRYPTO"]
STOCK_SYMBOLS = [s for s, a in ASSETS.items() if a.asset_class == "STOCK"]

BINANCE_REST_BASES = [
    "https://data-api.binance.vision/api/v3/klines",
    "https://api.binance.us/api/v3/klines",
    "https://api.binance.com/api/v3/klines",
    "https://api1.binance.com/api/v3/klines",
]

BINANCE_WS_BASES = [
    "wss://data-stream.binance.vision/ws",
    "wss://stream.binance.us:9443/ws",
    "wss://stream.binance.com:9443/ws",
    "wss://stream.binance.com:443/ws",
]

WS_BACKOFF_INITIAL = 1.5
WS_BACKOFF_MAX = 15.0
WS_PING_INTERVAL = 20
WS_PING_TIMEOUT = 20

# --- Portfolio, Sizing & Hard Kill-Switches (Rule #2 & Rule #4) ---
INITIAL_BALANCE_USD = 1000.00
DEFAULT_RISK_PER_TRADE_PCT = 0.010   # 1.0% risk per trade ($10 on $1,000), zero Martingale
MIN_NOTIONAL_USD = 25.00
MAX_TOTAL_EXPOSURE_PCT = 0.95        # Cash-backed cap (<= 95% cash deployed across all bots)
MAX_OPEN_POSITIONS = 5               # Max simultaneous uncorrelated positions
DAILY_CIRCUIT_BREAKER_PCT = -0.035   # Pause new entries if portfolio drops -3.5% in a single UTC day
PORTFOLIO_KILL_SWITCH_DD_PCT = -0.12 # Global kill-switch if total equity drops -12.0% from peak

# Individual Bot Edge-Decay Retirement Rules (Rule #4)
BOT_EDGE_DECAY_DD_MULT = 1.50        # Quarantine bot if live paper DD exceeds 1.5x its Out-of-Sample Max DD
BOT_MIN_KILL_DD_PCT = 6.0            # Minimum 6.0% bot-slot DD floor before edge-decay triggers
BOT_ROLLING_PF_MIN = 0.80            # Quarantine bot if >= 12 live trades and rolling Profit Factor < 0.80

RISK_PROFILES = {
    "SAFE": {
        "label": "Low risk ($5 per trade)",
        "risk_per_trade_pct": 0.005,
        "max_open_positions": 4,
    },
    "BALANCED": {
        "label": "Normal risk ($10 per trade)",
        "risk_per_trade_pct": 0.010,
        "max_open_positions": 5,
    },
    "ACTIVE": {
        "label": "Higher risk ($15 per trade)",
        "risk_per_trade_pct": 0.015,
        "max_open_positions": 6,
    },
}

# --- Anti-Overfitting & Walk-Forward Validation Rules (Rule #3) ---
TRAIN_SPLIT_RATIO = 0.70             # First 70% = In-Sample Train, Last 30% = Untouched Out-of-Sample Holdout
WALK_FORWARD_FOLDS = 4               # 4 sequential Out-of-Sample Walk-Forward periods
OOS_MIN_PROFIT_FACTOR = 1.25         # Must achieve >= 1.25 Profit Factor on untouched 30% holdout AFTER fees/slippage
OOS_MAX_DRAWDOWN_PCT = 22.0          # Reject any strategy with > 22% Out-of-Sample Max Drawdown
OOS_MIN_NEIGHBOR_PASS_RATIO = 0.55   # At least 55% of neighboring parameter sets must also be profitable
MAX_ROSTER_BOTS = 8                  # Top 8 uncorrelated graduated bots across Crypto, Stocks, Indices, & Gold/Silver

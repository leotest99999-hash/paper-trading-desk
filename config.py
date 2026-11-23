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
load_dotenv(BASE_DIR / ".env")

DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)
STATIC_DIR = BASE_DIR / "static"
STATE_FILE = BASE_DIR / "portfolio_state.json"
RESEARCH_FILE = BASE_DIR / "research_results.json"

HOST = os.getenv("HOST", "127.0.0.1")
PORT = int(os.getenv("PORT", "8000"))


@dataclass(frozen=True)
class AssetProfile:
    symbol: str
    label: str
    asset_class: str          # "CRYPTO" or "STOCK"
    quote_currency: str
    fee_rate: float           # Per-side commission / taker fee (decimal, e.g. 0.00075 = 0.075%)
    slippage_rate: float      # Per-side realistic spread + slippage (decimal)
    max_notional_pct: float   # Max fraction of account equity in one position (gap protection)
    allow_shorts: bool        # Never short single stocks (overnight gap risk)
    bars_per_year_map: Dict[str, int]
    default_timeframes: List[str]


ASSETS: Dict[str, AssetProfile] = {
    "BTCUSDT": AssetProfile(
        symbol="BTCUSDT",
        label="Bitcoin (BTC)",
        asset_class="CRYPTO",
        quote_currency="USDT",
        fee_rate=0.00075,
        slippage_rate=0.00030,
        max_notional_pct=0.35,
        allow_shorts=False,
        bars_per_year_map={"1h": 8760, "4h": 2190, "1d": 365},
        default_timeframes=["4h", "1d"],
    ),
    "ETHUSDT": AssetProfile(
        symbol="ETHUSDT",
        label="Ethereum (ETH)",
        asset_class="CRYPTO",
        quote_currency="USDT",
        fee_rate=0.00075,
        slippage_rate=0.00030,
        max_notional_pct=0.35,
        allow_shorts=False,
        bars_per_year_map={"1h": 8760, "4h": 2190, "1d": 365},
        default_timeframes=["4h", "1d"],
    ),
    "SOLUSDT": AssetProfile(
        symbol="SOLUSDT",
        label="Solana (SOL)",
        asset_class="CRYPTO",
        quote_currency="USDT",
        fee_rate=0.00075,
        slippage_rate=0.00040,
        max_notional_pct=0.30,
        allow_shorts=False,
        bars_per_year_map={"1h": 8760, "4h": 2190, "1d": 365},
        default_timeframes=["4h", "1d"],
    ),
    "NVDA": AssetProfile(
        symbol="NVDA",
        label="NVIDIA (NVDA)",
        asset_class="STOCK",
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
        label="AMD (AMD)",
        asset_class="STOCK",
        quote_currency="USD",
        fee_rate=0.00000,
        slippage_rate=0.00050,
        max_notional_pct=0.25,
        allow_shorts=False,
        bars_per_year_map={"1h": 1764, "1d": 252},
        default_timeframes=["1d", "1h"],
    ),
    "QQQ": AssetProfile(
        symbol="QQQ",
        label="Nasdaq 100 ETF (QQQ)",
        asset_class="STOCK",
        quote_currency="USD",
        fee_rate=0.00000,
        slippage_rate=0.00030,
        max_notional_pct=0.35,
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
    "https://api.binance.com/api/v3/klines",
    "https://api1.binance.com/api/v3/klines",
]

BINANCE_WS_BASES = [
    "wss://data-stream.binance.vision/ws",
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
MAX_TOTAL_EXPOSURE_PCT = 0.95        # Spot/Cash-backed cap (<= 95% cash deployed across all bots, zero leverage wipeouts)
MAX_OPEN_POSITIONS = 4               # Max simultaneous uncorrelated positions across Crypto + Stocks
DAILY_CIRCUIT_BREAKER_PCT = -0.035   # Pause new entries if portfolio drops -3.5% in a single UTC day
PORTFOLIO_KILL_SWITCH_DD_PCT = -0.12 # Global kill-switch if total equity drops -12.0% from peak

# Individual Bot Edge-Decay Retirement Rules (Rule #4)
BOT_EDGE_DECAY_DD_MULT = 1.50        # Quarantine bot if live paper DD exceeds 1.5x its Out-of-Sample Max DD
BOT_MIN_KILL_DD_PCT = 6.0            # Minimum 6.0% bot-slot DD floor before edge-decay triggers
BOT_ROLLING_PF_MIN = 0.80            # Quarantine bot if >= 12 live trades and rolling Profit Factor < 0.80

RISK_PROFILES = {
    "SAFE": {
        "label": "Conservative (0.5% Risk / Trade)",
        "risk_per_trade_pct": 0.005,
        "max_open_positions": 3,
    },
    "BALANCED": {
        "label": "Balanced (1.0% Risk / Trade)",
        "risk_per_trade_pct": 0.010,
        "max_open_positions": 4,
    },
    "ACTIVE": {
        "label": "Growth (1.5% Risk / Trade)",
        "risk_per_trade_pct": 0.015,
        "max_open_positions": 5,
    },
}

# --- Anti-Overfitting & Walk-Forward Validation Rules (Rule #3) ---
TRAIN_SPLIT_RATIO = 0.70             # First 70% = In-Sample Train, Last 30% = Untouched Out-of-Sample Holdout
WALK_FORWARD_FOLDS = 4               # 4 sequential Out-of-Sample Walk-Forward periods
OOS_MIN_PROFIT_FACTOR = 1.25         # Must achieve >= 1.25 Profit Factor on untouched 30% holdout AFTER fees/slippage
OOS_MAX_DRAWDOWN_PCT = 22.0          # Reject any strategy with > 22% Out-of-Sample Max Drawdown
OOS_MIN_NEIGHBOR_PASS_RATIO = 0.55   # At least 55% of neighboring parameter sets must also be profitable
MAX_ROSTER_BOTS = 5                  # Top uncorrelated graduated bots deployed into Paper Incubation

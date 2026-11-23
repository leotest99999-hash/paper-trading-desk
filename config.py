"""
Centralized configuration for the Autonomous Crypto Trading Bot (Argon 4 Engine).
"""
import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

# --- Exchange & Feed Configuration ---
SUPPORTED_SYMBOLS = ["ETHUSDT", "BTCUSDT", "SOLUSDT", "BNBUSDT"]
COIN_LABELS = {
    "ETHUSDT": "Ethereum (ETH)",
    "BTCUSDT": "Bitcoin (BTC)",
    "SOLUSDT": "Solana (SOL)",
    "BNBUSDT": "BNB (BNB)",
}
SUPPORTED_TIMEFRAMES = ["1m", "5m", "15m"]

DEFAULT_SYMBOL = os.getenv("DEFAULT_SYMBOL", "ETHUSDT").upper()
DEFAULT_TIMEFRAME = os.getenv("DEFAULT_TIMEFRAME", "5m").lower()

BINANCE_WS_BASES = [
    "wss://stream.binance.com:9443/ws",
    "wss://stream.binance.com:443/ws",
    "wss://data-stream.binance.vision/ws",
    "wss://stream.binance.us:9443/ws",
]

BINANCE_REST_BASES = [
    "https://api.binance.com/api/v3/klines",
    "https://data-api.binance.vision/api/v3/klines",
    "https://api1.binance.com/api/v3/klines",
    "https://api.binance.us/api/v3/klines",
]

HISTORICAL_WARMUP_CANDLES = 500
MAX_CANDLE_BUFFER = 600

# --- WebSocket Watchdog & Reconnect ---
WS_BACKOFF_INITIAL = 1.0
WS_BACKOFF_MAX = 10.0
WS_PING_INTERVAL = 20
WS_PING_TIMEOUT = 20

# --- Quantitative Strategy Parameters ---
EMA_FAST_LEN = 9
EMA_SLOW_LEN = 21
EMA_TREND_LEN = 200
ADX_LEN = 14
ATR_LEN = 14
RSI_LEN = 14
RVOL_LEN = 20
VWAP_ROLLING_LEN = 96  # ~8 hours on 5m candles

# Chop & Alpha Filters
ADX_CHOP_THRESHOLD = 22.0      # Below 22 = strict chop filter (NO trades)
ADX_STRONG_THRESHOLD = 30.0    # >= 30 or (>= 22 and rising ADX slope) = trend active
RVOL_MIN_THRESHOLD = 0.95      # Relative volume vs 20-SMA (3-bar max)
RSI_LONG_MIN = 45.0
RSI_LONG_MAX = 70.0
RSI_SHORT_MIN = 30.0
RSI_SHORT_MAX = 55.0
MAX_PULLBACK_ATR_DIST = 1.25   # Max distance from 9 EMA on entry (in ATRs) to avoid buying exhausted spikes

# --- Asymmetric 1:3 Risk-to-Reward & Exit Engine ---
ATR_STOP_MULTIPLIER = 1.5      # 1R = 1.5 * ATR
ATR_SCALE_OUT_MULTIPLIER = 3.0 # 2R = 3.0 * ATR (close 50% of position, move SL to Breakeven+)
ATR_TP_MULTIPLIER = 4.5        # 3R = 4.5 * ATR (True 1:3 Risk/Reward ratio)
CHANDELIER_ATR_MULT = 2.0      # Trailing stop distance after 2R scale-out

MIN_STOP_DISTANCE_PCT = 0.0020 # Minimum 0.20% stop distance so targets match real 5m ATR while beating 0.15% round-trip fee
BREAKEVEN_BUFFER_PCT = 0.0022  # +0.22% above entry (covers 0.15% round-trip fee + 0.02% slippage + net profit)
AUTO_BREAKEVEN_R_TRIGGER = 1.2 # Automatically move Stop-Loss to Breakeven once trade reaches +1.2R
PARTIAL_SCALE_OUT_FRACTION = 0.50

# --- Virtual Portfolio & Risk Management ---
INITIAL_BALANCE_USDT = 1000.00
RISK_PER_TRADE_PCT = 0.01      # Risk 1.0% of total equity ($10 on $1,000) per trade
MAX_POSITION_PCT = 2.50        # Max 2.5x notional position size (USDT-M perpetuals) so $10 risk pays $30 at +3R
MAX_MARGIN_LOCK_PCT = 0.50     # Lock at most 50% of available cash as margin per trade
MIN_POSITION_PCT = 0.10        # Min 10% of portfolio
MAX_OPEN_POSITIONS = 1
DAILY_CIRCUIT_BREAKER_PCT = -0.030  # Pause trading if daily drawdown hits -3.0%

RISK_PROFILES = {
    "SAFE": {
        "label": "Safe ($5 Risk / Trade)",
        "risk_per_trade_pct": 0.005,
        "max_position_pct": 1.50,
        "adx_min": 25.0,
    },
    "BALANCED": {
        "label": "Balanced ($10 Risk / Trade)",
        "risk_per_trade_pct": 0.010,
        "max_position_pct": 2.50,
        "adx_min": 22.0,
    },
    "AGGRESSIVE": {
        "label": "Active ($20 Risk / Trade)",
        "risk_per_trade_pct": 0.020,
        "max_position_pct": 3.50,
        "adx_min": 20.0,
    },
}

EXCHANGE_FEE_RATE = 0.00075    # 0.075% per fill (0.15% round-trip)
SLIPPAGE_RATE = 0.00010        # 0.01% realistic simulated slippage on market orders
ALLOW_SHORTS = True            # Simulated USDT-M perpetuals allow both LONG and SHORT signals

# --- Gemini 4 Argon / Vertex AI Validation ---
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
VERTEX_PROJECT = os.getenv("GOOGLE_CLOUD_PROJECT", "gen-lang-client-0222706944").strip()
VERTEX_LOCATION = os.getenv("GOOGLE_CLOUD_LOCATION", "global").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-4-argon").strip()
AI_MIN_CONFIDENCE = 75         # Minimum AI confidence (0-100) required to execute a trade
AI_REGIME_CHECK_INTERVAL_SEC = 3600  # 1 hour sentiment/regime review

# --- Server & Persistence ---
HOST = os.getenv("HOST", "127.0.0.1")
PORT = int(os.getenv("PORT", "8000"))
STATE_FILE = BASE_DIR / "portfolio_state.json"
STATIC_DIR = BASE_DIR / "static"

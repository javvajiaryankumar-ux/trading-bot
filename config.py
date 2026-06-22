import os
from dotenv import load_dotenv

load_dotenv()

# Alpaca
ALPACA_API_KEY = os.getenv("ALPACA_API_KEY")
ALPACA_SECRET_KEY = os.getenv("ALPACA_SECRET_KEY")
ALPACA_PAPER = os.getenv("ALPACA_PAPER", "true").lower() == "true"

# Claude
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
CLAUDE_MODEL = "claude-opus-4-8"

# Underlying — QQQ tracks NASDAQ-100 and has full Alpaca options support
UNDERLYING = "QQQ"

# Risk parameters
MAX_POSITION_RISK_PCT = 0.02     # Max 2% of account equity per trade
MAX_DAILY_LOSS_PCT = 0.05        # Halt trading if daily loss exceeds 5%
MAX_OPEN_POSITIONS = 3
STOP_LOSS_PCT = 0.50             # Close if position loses 50% of premium
TAKE_PROFIT_PCT = 1.00           # Close at 100% gain on premium

# Strategy
DEFAULT_DTE_MIN = 7
DEFAULT_DTE_MAX = 21
DEFAULT_DELTA_TARGET = 0.35      # Target delta for directional trades

# Time-of-day filtering
AVOID_OPEN_MINUTES = 30          # Skip first 30 min (9:30–10:00) — wide spreads, erratic moves

# Earnings avoidance
EARNINGS_AVOID_DAYS = 3          # Flag if a top-10 QQQ holding has earnings within N days
QQQ_TOP_HOLDINGS = [
    "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "GOOG",
    "META", "TSLA", "AVGO", "COST",
]

# Volatility strategy thresholds (ATM IV of nearest expiry)
IV_LOW_THRESHOLD = 0.15          # Below this → favour long vol (straddle)
IV_HIGH_THRESHOLD = 0.30         # Above this → favour short vol (iron condor)

# Iron condor
CONDOR_SHORT_DELTA = 0.20        # Target delta for short strikes (~1 SD OTM)
CONDOR_WING_WIDTH = 3            # Number of strikes between short and long legs

# Scheduling
RUN_INTERVAL_MINUTES = 15
MARKET_OPEN = "09:30"
MARKET_CLOSE = "15:45"           # Stop 15 min before close
TIMEZONE = "America/New_York"

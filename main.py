import logging
import os
import sys
from datetime import datetime

import config
from agent import TradingAgent
from broker import AlpacaBroker
from intelligence import MarketIntelligence
from market_data import MarketDataFeed
from risk import RiskManager
from stream import RealTimeEngine

os.makedirs("logs", exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(f"logs/trading_{datetime.now().strftime('%Y%m%d')}.log"),
    ],
)
logger = logging.getLogger(__name__)


def main():
    missing = [
        k for k in ("ANTHROPIC_API_KEY", "ALPACA_API_KEY", "ALPACA_SECRET_KEY")
        if not getattr(config, k, None)
    ]
    if missing:
        logger.error(f"Missing env vars: {', '.join(missing)} — add them to .env")
        sys.exit(1)

    broker       = AlpacaBroker()
    market_data  = MarketDataFeed()
    intelligence = MarketIntelligence()
    risk         = RiskManager()
    agent        = TradingAgent(broker, market_data, intelligence, risk)
    engine       = RealTimeEngine(agent, intelligence)

    mode = "PAPER" if config.ALPACA_PAPER else "LIVE"
    logger.info(
        f"QQQ Options Agent | Alpaca {mode} | "
        f"Streaming real-time bars + quotes | "
        f"Market hours {config.MARKET_OPEN}–{config.MARKET_CLOSE} ET | "
        f"Opening skip={config.AVOID_OPEN_MINUTES}min | "
        f"Risk/trade={config.MAX_POSITION_RISK_PCT:.0%} | "
        f"Max daily loss={config.MAX_DAILY_LOSS_PCT:.0%}"
    )
    logger.info("Connecting to Alpaca WebSocket… (bars arrive when market opens)")

    try:
        engine.run()   # blocks — runs the asyncio event loop
    except KeyboardInterrupt:
        logger.info("Shutdown requested — stopping stream.")


if __name__ == "__main__":
    main()

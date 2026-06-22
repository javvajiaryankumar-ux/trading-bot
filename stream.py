"""
Real-time streaming engine.

Flow per bar (every 1 minute during market hours):
  1. Append bar to rolling buffer
  2. Run fast signal pre-filter (pure Python, no LLM)
  3. If ≥2 signals align AND cooldown elapsed → call Claude agent
  4. Claude gathers full data, selects strategy, places order immediately

Quote ticks (sub-second) are used only to track the live price for logging.
"""

import asyncio
import logging
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd
import ta as ta_lib
from alpaca.data.live import StockDataStream

import config
from intelligence import MarketIntelligence

logger = logging.getLogger(__name__)

ET = ZoneInfo("America/New_York")

# Minimum gap between consecutive Claude calls to avoid thrashing
AGENT_COOLDOWN = timedelta(minutes=5)


class RealTimeEngine:
    def __init__(self, agent, intelligence: MarketIntelligence):
        self.agent = agent
        self.intelligence = intelligence
        self.stream = StockDataStream(
            api_key=config.ALPACA_API_KEY,
            secret_key=config.ALPACA_SECRET_KEY,
        )
        self.bars: deque = deque(maxlen=200)   # rolling 1-min OHLCV bars
        self.latest_price: float | None = None
        self.last_agent_call: datetime | None = None
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="agent")

    # ------------------------------------------------------------------
    # WebSocket callbacks
    # ------------------------------------------------------------------

    async def _on_bar(self, bar):
        """Fires on every new 1-min QQQ bar."""
        self.bars.append({
            "open":   float(bar.open),
            "high":   float(bar.high),
            "low":    float(bar.low),
            "close":  float(bar.close),
            "volume": float(bar.volume),
            "ts":     bar.timestamp,
        })
        self.latest_price = float(bar.close)

        now = datetime.now(ET)
        logger.debug(f"Bar close  {bar.symbol} @ {self.latest_price:.2f}  {now.strftime('%H:%M:%S')}")

        if not self._in_trading_window(now):
            return

        # Check trailing stops on every bar — fires within 1 minute, no Claude needed
        await self._check_trailing_stops()

        if len(self.bars) < 50:
            logger.info(f"Warming up indicators… ({len(self.bars)}/50 bars)")
            return

        if not getattr(self, "_warmup_done", False):
            self._warmup_done = True
            logger.info("Warm-up complete (50/50 bars) — signal detection active")

        score, reasons = self._signal_score()
        if score >= 2:
            logger.info(f"Technical pre-filter hit (score={score}): {', '.join(reasons)}")
            # Quick conviction check before waking Claude (saves API cost)
            await self._conviction_gate(now)

    async def _on_quote(self, quote):
        """Fires on every bid/ask update (sub-second). Used only for live price display."""
        if quote.ask_price and quote.bid_price:
            self.latest_price = (float(quote.ask_price) + float(quote.bid_price)) / 2

    # ------------------------------------------------------------------
    # Market hours gate
    # ------------------------------------------------------------------

    def _in_trading_window(self, now: datetime) -> bool:
        if now.weekday() >= 5:
            return False

        open_h, open_m = map(int, config.MARKET_OPEN.split(":"))
        close_h, close_m = map(int, config.MARKET_CLOSE.split(":"))
        market_open  = now.replace(hour=open_h,  minute=open_m,  second=0, microsecond=0)
        market_close = now.replace(hour=close_h, minute=close_m, second=0, microsecond=0)
        avoid_until  = market_open + timedelta(minutes=config.AVOID_OPEN_MINUTES)

        if now < avoid_until:
            return False   # opening volatility window
        if now > market_close:
            return False
        return True

    # ------------------------------------------------------------------
    # Trailing stop check  (runs every bar — no LLM, immediate exit)
    # ------------------------------------------------------------------

    async def _check_trailing_stops(self):
        """
        Check all agent-managed positions against their trailing stop every bar.
        Closes immediately without calling Claude — stops must be automatic.
        """
        tracker = self.agent.position_tracker
        if not tracker.tracked_symbols():
            return

        loop = asyncio.get_event_loop()
        try:
            positions = await loop.run_in_executor(
                self._executor, self.agent.broker.get_open_positions
            )
        except Exception:
            return

        for pos in positions:
            sym = pos.get("symbol", "")
            current_price = pos.get("current_price")
            if not current_price or sym not in tracker.tracked_symbols():
                continue

            stop_info = tracker.update_and_check(sym, float(current_price))
            if not stop_info or not stop_info.get("stop_triggered"):
                continue

            stop_price = stop_info["stop_price"]
            entry      = stop_info["entry"]
            peak       = stop_info["peak"]
            pnl_pct    = stop_info["pnl_pct"]
            phase      = stop_info["phase"]

            logger.warning(
                f"TRAILING STOP HIT  {sym}  "
                f"current={current_price:.2f}  stop={stop_price:.2f}  "
                f"entry={entry:.2f}  peak={peak:.2f}  pnl={pnl_pct:+.1%}  phase={phase}"
            )
            try:
                qty = int(abs(pos.get("qty", 1)))
                reason = (
                    f"Trailing stop triggered: current {current_price:.2f} <= stop {stop_price:.2f} "
                    f"(entry={entry:.2f}, peak={peak:.2f}, pnl={pnl_pct:+.1%}, phase={phase})"
                )
                # Close the long leg
                await loop.run_in_executor(
                    self._executor,
                    lambda s=sym, q=qty: self.agent.broker.close_position(s, q)
                )
                # If this is a spread, close the short leg too
                short_leg = tracker.get_short_leg(sym)
                if short_leg:
                    await loop.run_in_executor(
                        self._executor,
                        lambda s=short_leg, q=qty: self.agent.broker.close_position(s, q)
                    )
                    self.agent._agent_positions.discard(short_leg)
                    logger.info(f"TRAILING STOP CLOSED short leg  {short_leg}")

                tracker.remove(sym)
                self.agent._agent_positions.discard(sym)
                logger.info(f"TRAILING STOP CLOSED  {sym}  reason: {reason}")
            except Exception as exc:
                logger.error(f"Trailing stop close failed for {sym}: {exc}")

    # ------------------------------------------------------------------
    # Fast signal pre-filter  (no LLM — runs every bar)
    # ------------------------------------------------------------------

    def _signal_score(self) -> tuple[int, list[str]]:
        """
        Lightweight indicator check. Returns (score, reasons).
        Claude is only invoked when score ≥ 2.
        """
        df = pd.DataFrame(list(self.bars))
        close = df["close"]
        high  = df["high"]
        low   = df["low"]

        rsi       = ta_lib.momentum.RSIIndicator(close, window=14).rsi()
        macd_diff = ta_lib.trend.MACD(close, window_slow=26, window_fast=12, window_sign=9).macd_diff()
        sma20     = ta_lib.trend.SMAIndicator(close, window=20).sma_indicator()
        sma50     = ta_lib.trend.SMAIndicator(close, window=50).sma_indicator()
        bb        = ta_lib.volatility.BollingerBands(close, window=20, window_dev=2)

        rsi_now      = rsi.iloc[-1]
        rsi_prev     = rsi.iloc[-2]
        macd_now     = macd_diff.iloc[-1]
        macd_prev    = macd_diff.iloc[-2]
        price        = close.iloc[-1]
        sma20_now    = sma20.iloc[-1]
        sma50_now    = sma50.iloc[-1]
        bb_upper     = bb.bollinger_hband().iloc[-1]
        bb_lower     = bb.bollinger_lband().iloc[-1]

        score = 0
        reasons = []

        # RSI momentum: extreme reading or cross through 50
        if rsi_now >= 65:
            score += 1; reasons.append(f"RSI overbought ({rsi_now:.1f})")
        elif rsi_now <= 35:
            score += 1; reasons.append(f"RSI oversold ({rsi_now:.1f})")
        elif (rsi_prev < 50 <= rsi_now):
            score += 1; reasons.append(f"RSI bullish cross 50 ({rsi_now:.1f})")
        elif (rsi_prev > 50 >= rsi_now):
            score += 1; reasons.append(f"RSI bearish cross 50 ({rsi_now:.1f})")

        # MACD histogram sign change (crossover)
        if macd_prev < 0 < macd_now:
            score += 1; reasons.append("MACD bullish crossover")
        elif macd_prev > 0 > macd_now:
            score += 1; reasons.append("MACD bearish crossover")
        elif abs(macd_now) > 0.15:
            score += 1; reasons.append(f"MACD strong {'bull' if macd_now > 0 else 'bear'} ({macd_now:.2f})")

        # Price vs moving averages
        if price > sma20_now and price > sma50_now:
            score += 1; reasons.append("Price above SMA20 & SMA50 (uptrend)")
        elif price < sma20_now and price < sma50_now:
            score += 1; reasons.append("Price below SMA20 & SMA50 (downtrend)")

        # Bollinger Band squeeze/expansion
        if price >= bb_upper:
            score += 1; reasons.append("Price at/above upper BB (breakout)")
        elif price <= bb_lower:
            score += 1; reasons.append("Price at/below lower BB (reversal candidate)")

        return score, reasons

    # ------------------------------------------------------------------
    # Claude agent trigger (rate-limited)
    # ------------------------------------------------------------------

    async def _conviction_gate(self, now: datetime):
        """
        Fast conviction check using the intelligence module.
        Only calls Claude if score ≥ 4 (avoids expensive LLM calls on weak setups).
        """
        if self.last_agent_call and (now - self.last_agent_call) < AGENT_COOLDOWN:
            remaining = int((AGENT_COOLDOWN - (now - self.last_agent_call)).total_seconds() / 60)
            logger.info(f"Agent cooldown — {remaining} min remaining.")
            return

        loop = asyncio.get_event_loop()
        try:
            conviction = await loop.run_in_executor(
                self._executor, self.intelligence.get_conviction_score
            )
            score = conviction.get("conviction_score", 0)
            direction = conviction.get("direction", "neutral")
            signal = conviction.get("trade_signal", "WEAK")

            logger.info(f"Conviction score: {score:+.1f} ({direction}) — {signal}")

            if abs(score) < 3:
                logger.info("Conviction too low — skipping Claude call.")
                return

            self.last_agent_call = now
            logger.info(f"=== Conviction ({score:+.1f}) meets threshold — triggering Claude at {now.strftime('%H:%M:%S')} ET ===")
            await loop.run_in_executor(self._executor, self.agent.run_cycle)

        except Exception:
            logger.exception("Conviction gate or agent cycle error")

    # ------------------------------------------------------------------
    # Start
    # ------------------------------------------------------------------

    def run(self):
        logger.info(
            f"Real-time stream starting | "
            f"symbol={config.UNDERLYING} | "
            f"window={config.MARKET_OPEN}–{config.MARKET_CLOSE} ET | "
            f"opening_skip={config.AVOID_OPEN_MINUTES}min | "
            f"agent_cooldown={int(AGENT_COOLDOWN.total_seconds() // 60)}min"
        )
        self.stream.subscribe_bars(self._on_bar, config.UNDERLYING)
        self.stream.subscribe_quotes(self._on_quote, config.UNDERLYING)
        self.stream.run()

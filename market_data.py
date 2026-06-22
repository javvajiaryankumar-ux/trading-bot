import logging
from datetime import date, datetime, timedelta
from typing import Optional
from zoneinfo import ZoneInfo

import pandas as pd
import ta as ta_lib
from alpaca.data.historical.stock import StockHistoricalDataClient
from alpaca.data.historical.option import OptionHistoricalDataClient
from alpaca.data.historical.news import NewsClient
from alpaca.data.requests import (
    StockBarsRequest,
    StockLatestQuoteRequest,
    OptionChainRequest,
    NewsRequest,
)
from alpaca.data.timeframe import TimeFrame

import config

logger = logging.getLogger(__name__)

ET = ZoneInfo("America/New_York")

EARNINGS_KEYWORDS = {"earnings", "eps", "quarterly", "q1", "q2", "q3", "q4", "results", "revenue"}


class MarketDataFeed:
    def __init__(self):
        self.stock_client = StockHistoricalDataClient(
            api_key=config.ALPACA_API_KEY,
            secret_key=config.ALPACA_SECRET_KEY,
        )
        self.option_client = OptionHistoricalDataClient(
            api_key=config.ALPACA_API_KEY,
            secret_key=config.ALPACA_SECRET_KEY,
        )
        self.news_client = NewsClient(
            api_key=config.ALPACA_API_KEY,
            secret_key=config.ALPACA_SECRET_KEY,
        )

    # ------------------------------------------------------------------
    # Snapshot
    # ------------------------------------------------------------------

    def get_snapshot(self) -> dict:
        """Current QQQ and VIXY (VIX proxy) price + intraday data."""
        symbols = [config.UNDERLYING, "VIXY"]
        req = StockLatestQuoteRequest(symbol_or_symbols=symbols)
        quotes = self.stock_client.get_stock_latest_quote(req)

        qqq = quotes.get(config.UNDERLYING)
        vixy = quotes.get("VIXY")

        qqq_mid = _mid(qqq)
        vixy_mid = _mid(vixy)

        prev_close = self._get_prev_close(config.UNDERLYING)
        change_pct = None
        if qqq_mid and prev_close:
            change_pct = round((qqq_mid - prev_close) / prev_close * 100, 2)

        return {
            "qqq_price": qqq_mid,
            "qqq_bid": float(qqq.bid_price) if qqq else None,
            "qqq_ask": float(qqq.ask_price) if qqq else None,
            "qqq_change_pct": change_pct,
            "vixy": vixy_mid,
            "vix_regime": _vix_regime(vixy_mid),
        }

    def _get_prev_close(self, symbol: str) -> Optional[float]:
        try:
            req = StockBarsRequest(
                symbol_or_symbols=symbol,
                timeframe=TimeFrame.Day,
                start=datetime.now(ET) - timedelta(days=5),
                limit=2,
            )
            bars = self.stock_client.get_stock_bars(req)
            df = bars.df
            if df is None or len(df) < 1:
                return None
            return float(df["close"].iloc[-2]) if len(df) >= 2 else float(df["close"].iloc[-1])
        except Exception:
            return None

    # ------------------------------------------------------------------
    # Historical bars
    # ------------------------------------------------------------------

    def get_historical_bars(
        self,
        symbol: Optional[str] = None,
        days: int = 10,
        timeframe: TimeFrame = TimeFrame.Minute,
    ) -> Optional[pd.DataFrame]:
        symbol = symbol or config.UNDERLYING
        req = StockBarsRequest(
            symbol_or_symbols=symbol,
            timeframe=timeframe,
            start=datetime.now(ET) - timedelta(days=days),
        )
        bars = self.stock_client.get_stock_bars(req)
        df = bars.df
        if df is None or df.empty:
            return None
        if isinstance(df.index, pd.MultiIndex):
            df = df.xs(symbol, level="symbol")
        return df

    # ------------------------------------------------------------------
    # Technical indicators
    # ------------------------------------------------------------------

    def get_technical_indicators(self) -> dict:
        """RSI-14, MACD(12,26,9), Bollinger Bands(20,2), ATR-14, SMA-20/50, EMA-9 on 15-min QQQ bars."""
        df = self.get_historical_bars(days=10, timeframe=TimeFrame.Minute)
        if df is None or df.empty or len(df) < 50:
            logger.warning("Not enough bars for technical indicators")
            return {}

        df = df.resample("15min").agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna()
        if len(df) < 50:
            return {}

        close = df["close"]
        high = df["high"]
        low = df["low"]

        rsi = ta_lib.momentum.RSIIndicator(close, window=14).rsi()
        macd_ind = ta_lib.trend.MACD(close, window_slow=26, window_fast=12, window_sign=9)
        macd_val = macd_ind.macd()
        macd_sig = macd_ind.macd_signal()
        macd_hist = macd_ind.macd_diff()
        bb_ind = ta_lib.volatility.BollingerBands(close, window=20, window_dev=2)
        bb_upper = bb_ind.bollinger_hband()
        bb_middle = bb_ind.bollinger_mavg()
        bb_lower = bb_ind.bollinger_lband()
        atr = ta_lib.volatility.AverageTrueRange(high, low, close, window=14).average_true_range()
        sma20 = ta_lib.trend.SMAIndicator(close, window=20).sma_indicator()
        sma50 = ta_lib.trend.SMAIndicator(close, window=50).sma_indicator()
        ema9 = ta_lib.trend.EMAIndicator(close, window=9).ema_indicator()

        last_close = close.iloc[-1]
        prev_close_val = close.iloc[-2]

        return {
            "rsi_14": _r(rsi.iloc[-1]),
            "rsi_signal": _rsi_signal(rsi.iloc[-1]),
            "macd": _r(macd_val.iloc[-1]),
            "macd_signal": _r(macd_sig.iloc[-1]),
            "macd_hist": _r(macd_hist.iloc[-1]),
            "macd_trend": "bullish" if macd_hist.iloc[-1] > 0 else "bearish",
            "bb_upper": _r(bb_upper.iloc[-1]),
            "bb_middle": _r(bb_middle.iloc[-1]),
            "bb_lower": _r(bb_lower.iloc[-1]),
            "bb_position": _bb_position(last_close, bb_upper.iloc[-1], bb_middle.iloc[-1], bb_lower.iloc[-1]),
            "atr_14": _r(atr.iloc[-1]),
            "sma_20": _r(sma20.iloc[-1]),
            "sma_50": _r(sma50.iloc[-1]),
            "ema_9": _r(ema9.iloc[-1]),
            "price_vs_sma20": "above" if last_close > sma20.iloc[-1] else "below",
            "price_vs_sma50": "above" if last_close > sma50.iloc[-1] else "below",
            "momentum": "up" if last_close > prev_close_val else "down",
        }

    # ------------------------------------------------------------------
    # IV analysis
    # ------------------------------------------------------------------

    def get_iv_analysis(self) -> dict:
        """
        Fetch ATM option snapshots for the nearest expiry and return:
        - atm_iv: implied volatility of the nearest ATM call
        - iv_skew: put IV minus call IV (positive = fear, negative = greed)
        - iv_level: low / normal / elevated / high
        - strategy_bias: directional / long_vol / short_vol
        """
        expiries = self.get_available_expiries()
        if not expiries:
            return {"error": "No expiries available"}

        nearest_expiry = expiries[0]

        try:
            chain = self.option_client.get_option_chain(
                OptionChainRequest(
                    underlying_symbol=config.UNDERLYING,
                    expiration_date=nearest_expiry,
                    limit=30,
                )
            )
        except Exception as exc:
            logger.warning(f"IV analysis failed: {exc}")
            return {"error": str(exc)}

        if not chain:
            return {"error": "Empty options chain"}

        # Get current price for ATM selection
        snapshot = self.get_snapshot()
        current_price = snapshot.get("qqq_price")

        atm_call_iv = None
        atm_put_iv = None
        call_ivs = []
        put_ivs = []

        for occ_sym, snap in chain.items():
            iv = snap.implied_volatility
            if iv is None:
                continue
            # OCC symbol: QQQ YYMMDD C/P 00000000
            right = occ_sym[len(config.UNDERLYING) + 6]  # character after YYMMDD
            try:
                strike = int(occ_sym[-8:]) / 1000
            except ValueError:
                continue

            if right == "C":
                call_ivs.append((abs(strike - current_price) if current_price else 999, iv))
            elif right == "P":
                put_ivs.append((abs(strike - current_price) if current_price else 999, iv))

        if call_ivs:
            atm_call_iv = sorted(call_ivs)[0][1]
        if put_ivs:
            atm_put_iv = sorted(put_ivs)[0][1]

        atm_iv = atm_call_iv or atm_put_iv
        skew = None
        if atm_put_iv and atm_call_iv:
            skew = round(atm_put_iv - atm_call_iv, 4)

        iv_level = _iv_level(atm_iv)
        strategy_bias = _strategy_bias(atm_iv)

        return {
            "nearest_expiry": nearest_expiry,
            "atm_call_iv": _r(atm_call_iv, 4),
            "atm_put_iv": _r(atm_put_iv, 4),
            "iv_skew": skew,
            "skew_interpretation": (
                "put premium elevated (fear/downside hedge demand)" if skew and skew > 0.02
                else "call premium elevated (upside demand)" if skew and skew < -0.02
                else "neutral skew"
            ),
            "iv_level": iv_level,
            "strategy_bias": strategy_bias,
            "iv_thresholds": {
                "low_below": config.IV_LOW_THRESHOLD,
                "high_above": config.IV_HIGH_THRESHOLD,
            },
        }

    # ------------------------------------------------------------------
    # Earnings risk
    # ------------------------------------------------------------------

    def check_earnings_risk(self) -> dict:
        """
        Search recent Alpaca news for earnings mentions in top QQQ holdings
        over the next EARNINGS_AVOID_DAYS days.
        Returns flagged symbols and a risk summary.
        """
        now = datetime.now(ET)
        try:
            news_items = self.news_client.get_news(
                NewsRequest(
                    symbols=",".join(config.QQQ_TOP_HOLDINGS),
                    start=now - timedelta(days=1),
                    end=now + timedelta(days=config.EARNINGS_AVOID_DAYS),
                    limit=50,
                    include_content=False,
                )
            )
        except Exception as exc:
            logger.warning(f"Earnings news fetch failed: {exc}")
            return {"error": str(exc), "earnings_risk": False}

        flagged = []
        for article in (news_items if isinstance(news_items, list) else []):
            headline = (article.headline or "").lower()
            if any(kw in headline for kw in EARNINGS_KEYWORDS):
                flagged.append({
                    "symbols": article.symbols,
                    "headline": article.headline,
                    "published": str(article.created_at),
                })

        risk_detected = len(flagged) > 0
        return {
            "earnings_risk": risk_detected,
            "avoid_trading": risk_detected,
            "flagged_articles": flagged[:5],  # cap at 5 for brevity
            "checked_holdings": config.QQQ_TOP_HOLDINGS,
            "look_ahead_days": config.EARNINGS_AVOID_DAYS,
            "recommendation": (
                "Avoid new positions or use iron condors with wide wings if earnings risk detected."
                if risk_detected else
                "No earnings risk detected. Proceed with normal strategy selection."
            ),
        }

    # ------------------------------------------------------------------
    # Option expiries
    # ------------------------------------------------------------------

    def get_available_expiries(self) -> list:
        """Upcoming Friday expiries within DTE_MIN–DTE_MAX window."""
        expiries = []
        d = datetime.now(ET).date()
        for _ in range(90):
            d += timedelta(days=1)
            if d.weekday() == 4:  # Friday
                delta = (d - datetime.now(ET).date()).days
                if config.DEFAULT_DTE_MIN <= delta <= config.DEFAULT_DTE_MAX:
                    expiries.append(d.strftime("%Y-%m-%d"))
        return expiries


# --- helpers ---

def _mid(quote) -> Optional[float]:
    try:
        return round((float(quote.bid_price) + float(quote.ask_price)) / 2, 2)
    except (TypeError, AttributeError, ValueError):
        return None


def _r(val, decimals: int = 2):
    try:
        return round(float(val), decimals)
    except (TypeError, ValueError):
        return None


def _vix_regime(vixy: Optional[float]) -> str:
    if vixy is None:
        return "unknown"
    if vixy < 12:
        return "low (complacent)"
    if vixy < 18:
        return "normal"
    if vixy < 25:
        return "elevated"
    if vixy < 40:
        return "high (volatile)"
    return "extreme"


def _iv_level(iv: Optional[float]) -> str:
    if iv is None:
        return "unknown"
    if iv < config.IV_LOW_THRESHOLD:
        return "low"
    if iv < config.IV_HIGH_THRESHOLD:
        return "normal"
    if iv < 0.45:
        return "elevated"
    return "high"


def _strategy_bias(iv: Optional[float]) -> str:
    if iv is None:
        return "unknown"
    if iv < config.IV_LOW_THRESHOLD:
        return "long_vol (straddle/strangle — IV cheap, buy vol)"
    if iv > config.IV_HIGH_THRESHOLD:
        return "short_vol (iron condor — IV rich, sell vol)"
    return "directional (long call or put with clear bias)"


def _rsi_signal(rsi: Optional[float]) -> str:
    if rsi is None:
        return "unknown"
    if rsi >= 70:
        return "overbought"
    if rsi <= 30:
        return "oversold"
    if rsi >= 55:
        return "bullish momentum"
    if rsi <= 45:
        return "bearish momentum"
    return "neutral"


def _bb_position(price: float, upper: float, mid: float, lower: float) -> str:
    if price >= upper:
        return "above upper band (overbought)"
    if price <= lower:
        return "below lower band (oversold)"
    if price > mid:
        return "upper half"
    return "lower half"

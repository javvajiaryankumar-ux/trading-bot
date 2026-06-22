"""
Market Intelligence Module

Provides high-conviction signals beyond basic technicals:
- News sentiment scoring (Alpaca News, keyword-weighted)
- Macro calendar (FOMC, CPI, NFP, OpEx awareness)
- Multi-timeframe trend alignment (1m, 5m, 15m, 1h)
- VWAP analysis (institutional reference price)
- Market regime detection (trending vs ranging)
- Sector momentum (XLK, SOXX vs QQQ)
- Conviction scoring (aggregates all signals -10 to +10)
"""

import logging
from datetime import date, datetime, timedelta
from typing import Optional
from zoneinfo import ZoneInfo

import pandas as pd
import ta as ta_lib
from alpaca.data.historical.stock import StockHistoricalDataClient
from alpaca.data.historical.news import NewsClient
from alpaca.data.requests import StockBarsRequest, StockLatestQuoteRequest, NewsRequest
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit

import config

logger = logging.getLogger(__name__)
ET = ZoneInfo("America/New_York")

# ---------------------------------------------------------------------------
# Macro calendar  (hardcoded 2026 key dates)
# ---------------------------------------------------------------------------

FOMC_DATES_2026 = [
    date(2026, 1, 29), date(2026, 3, 19), date(2026, 5, 8),
    date(2026, 6, 18), date(2026, 7, 30), date(2026, 9, 17),
    date(2026, 11, 5), date(2026, 12, 17),
]
CPI_DATES_2026 = [
    date(2026, 1, 14), date(2026, 2, 11), date(2026, 3, 11),
    date(2026, 4, 10), date(2026, 5, 13), date(2026, 6, 11),
    date(2026, 7, 15), date(2026, 8, 12), date(2026, 9, 9),
    date(2026, 10, 14), date(2026, 11, 12), date(2026, 12, 10),
]
NFP_DATES_2026 = [
    date(2026, 1, 2), date(2026, 2, 6), date(2026, 3, 6),
    date(2026, 4, 3), date(2026, 5, 1), date(2026, 6, 5),
    date(2026, 7, 2), date(2026, 8, 7), date(2026, 9, 4),
    date(2026, 10, 2), date(2026, 11, 6), date(2026, 12, 4),
]
OPEX_DATES_2026 = [
    date(2026, 1, 16), date(2026, 2, 20), date(2026, 3, 20),
    date(2026, 4, 17), date(2026, 5, 15), date(2026, 6, 19),
    date(2026, 7, 17), date(2026, 8, 21), date(2026, 9, 18),
    date(2026, 10, 16), date(2026, 11, 20), date(2026, 12, 18),
]

# News sentiment keywords with weights
BULLISH_WORDS = {
    "beat": 2, "beats": 2, "record": 2, "surge": 2, "soar": 2, "rally": 1,
    "upgrade": 2, "buy": 1, "outperform": 2, "strong": 1, "growth": 1,
    "profit": 1, "raised": 1, "exceed": 2, "optimistic": 1, "bullish": 2,
    "breakout": 2, "recovery": 1, "boom": 2, "gain": 1, "positive": 1,
}
BEARISH_WORDS = {
    "miss": 2, "misses": 2, "fall": 1, "falls": 1, "drop": 1, "decline": 1,
    "downgrade": 2, "sell": 1, "underperform": 2, "weak": 1, "loss": 2,
    "cut": 1, "layoff": 2, "below": 1, "concern": 1, "risk": 1, "bearish": 2,
    "crash": 3, "recession": 2, "inflation": 1, "tariff": 1, "warning": 2,
    "disappointing": 2, "worry": 1, "fears": 2, "crisis": 3,
}


class MarketIntelligence:
    def __init__(self):
        self.stock_client = StockHistoricalDataClient(
            api_key=config.ALPACA_API_KEY,
            secret_key=config.ALPACA_SECRET_KEY,
        )
        self.news_client = NewsClient(
            api_key=config.ALPACA_API_KEY,
            secret_key=config.ALPACA_SECRET_KEY,
        )

    # ------------------------------------------------------------------
    # 1. News sentiment
    # ------------------------------------------------------------------

    def get_news_sentiment(self) -> dict:
        """
        Fetch last 24h news for QQQ and top holdings.
        Score each headline with bullish/bearish keyword weights.
        Returns aggregate score, direction, and top headlines.
        """
        symbols = [config.UNDERLYING] + config.QQQ_TOP_HOLDINGS
        now = datetime.now(ET)

        try:
            articles = self.news_client.get_news(NewsRequest(
                symbols=",".join(symbols),
                start=now - timedelta(hours=24),
                end=now,
                limit=100,
                include_content=False,
            ))
        except Exception as exc:
            logger.warning(f"News fetch failed: {exc}")
            return {"error": str(exc), "sentiment_score": 0, "direction": "neutral"}

        if not isinstance(articles, list):
            articles = []

        scored = []
        total_bull = 0
        total_bear = 0

        for art in articles:
            headline = (art.headline or "").lower()
            age_hours = (now - art.created_at.replace(tzinfo=ET)).total_seconds() / 3600
            recency_weight = max(0.3, 1.0 - age_hours / 24)  # newer = more weight

            bull = sum(w for word, w in BULLISH_WORDS.items() if word in headline)
            bear = sum(w for word, w in BEARISH_WORDS.items() if word in headline)

            net = (bull - bear) * recency_weight
            if net != 0:
                scored.append({
                    "headline": art.headline,
                    "symbols": art.symbols,
                    "age_hours": round(age_hours, 1),
                    "score": round(net, 2),
                })
                total_bull += bull * recency_weight
                total_bear += bear * recency_weight

        scored.sort(key=lambda x: abs(x["score"]), reverse=True)
        net_score = round(total_bull - total_bear, 2)
        clamped = max(-5, min(5, net_score))

        direction = "bullish" if clamped > 1 else "bearish" if clamped < -1 else "neutral"

        return {
            "sentiment_score": clamped,
            "direction": direction,
            "total_articles": len(articles),
            "scored_articles": len(scored),
            "top_headlines": scored[:6],
            "interpretation": _sentiment_label(clamped),
        }

    # ------------------------------------------------------------------
    # 2. Macro calendar
    # ------------------------------------------------------------------

    def get_macro_calendar(self) -> dict:
        """
        Check upcoming macro events (FOMC, CPI, NFP, OpEx) within the next 3 days.
        Returns safe_to_trade flag and list of upcoming events.
        """
        today = datetime.now(ET).date()
        upcoming = []

        event_map = [
            ("FOMC decision", FOMC_DATES_2026),
            ("CPI release",   CPI_DATES_2026),
            ("NFP (jobs)",    NFP_DATES_2026),
            ("Options expiry (OpEx)", OPEX_DATES_2026),
        ]

        now_et = datetime.now(ET)
        now_minutes = now_et.hour * 60 + now_et.minute

        # (event_name, dates, clear_hour_ET, post_window_minutes)
        # clear_hour: when the event risk resolves  (FOMC=15:00, CPI/NFP=10:00, OpEx=never)
        # post_window_minutes: how long the momentum window lasts after clear
        event_map_timed = [
            ("FOMC decision",          FOMC_DATES_2026,  15,  45),   # 3:00–3:45 PM ET
            ("CPI release",            CPI_DATES_2026,   10,  90),   # 10:00–11:30 AM ET
            ("NFP (jobs)",             NFP_DATES_2026,   10,  90),   # 10:00–11:30 AM ET
            ("Options expiry (OpEx)",  OPEX_DATES_2026,  99,   0),   # blocks all day, no window
        ]

        post_event_momentum_window = False
        post_event_name = None

        for name, dates, clear_hour, window_mins in event_map_timed:
            for d in dates:
                delta = (d - today).days
                if not (-1 <= delta <= 3):
                    continue
                if delta == 0:
                    clear_mins = clear_hour * 60
                    if now_minutes < clear_mins:
                        # Event hasn't cleared yet — still risky
                        upcoming.append({"event": name, "date": str(d), "days_away": 0})
                    elif window_mins > 0 and now_minutes < clear_mins + window_mins:
                        # Inside the post-event momentum window — prime trading time
                        post_event_momentum_window = True
                        post_event_name = name
                    # else: window has passed, treat as neutral (don't add to upcoming)
                elif delta > 0:
                    upcoming.append({"event": name, "date": str(d), "days_away": delta})

        high_risk = any(e["days_away"] <= 1 for e in upcoming)
        medium_risk = any(e["days_away"] <= 2 for e in upcoming) and not high_risk

        return {
            "upcoming_events": sorted(upcoming, key=lambda x: x["days_away"]),
            "high_risk": high_risk,
            "medium_risk": medium_risk,
            "safe_to_trade": not high_risk,
            "post_event_momentum_window": post_event_momentum_window,
            "post_event_name": post_event_name,
            "current_et_time": now_et.strftime("%H:%M ET"),
            "recommendation": (
                f"POST-EVENT MOMENTUM WINDOW ({post_event_name} just resolved) — "
                "direction is clearing, IV still elevated. High-quality setup window. Trade with conviction."
                if post_event_momentum_window else
                "HIGH RISK: Major macro event today or tomorrow — avoid new positions."
                if high_risk else
                "MEDIUM RISK: Macro event in 2 days — prefer debit spreads or reduce size."
                if medium_risk else
                "No active macro risk. Normal trading window."
            ),
        }

    # ------------------------------------------------------------------
    # 3. Multi-timeframe analysis
    # ------------------------------------------------------------------

    def get_multi_timeframe_analysis(self) -> dict:
        """
        Run RSI + MACD + trend on 4 timeframes: 1m, 5m, 15m, 1h.
        Count how many agree on direction. Agreement = conviction.
        """
        timeframes = {
            "1min":  (TimeFrame.Minute, 1,  80),
            "5min":  (TimeFrame(5, TimeFrameUnit.Minute), 3, 80),
            "15min": (TimeFrame(15, TimeFrameUnit.Minute), 5, 80),
            "1hour": (TimeFrame.Hour, 10, 60),
        }

        results = {}
        bull_count = 0
        bear_count = 0

        for label, (tf, days, min_bars) in timeframes.items():
            df = self._get_bars(days=days, timeframe=tf)
            if df is None or len(df) < min_bars:
                results[label] = {"error": "insufficient data"}
                continue

            close = df["close"]
            rsi = ta_lib.momentum.RSIIndicator(close, window=14).rsi().iloc[-1]
            macd_hist = ta_lib.trend.MACD(close).macd_diff().iloc[-1]
            sma20 = ta_lib.trend.SMAIndicator(close, window=20).sma_indicator().iloc[-1]
            price = close.iloc[-1]

            bull_signals = sum([rsi > 55, macd_hist > 0, price > sma20])
            bear_signals = sum([rsi < 45, macd_hist < 0, price < sma20])

            if bull_signals >= 2:
                bias = "bullish"
                bull_count += 1
            elif bear_signals >= 2:
                bias = "bearish"
                bear_count += 1
            else:
                bias = "neutral"

            results[label] = {
                "bias": bias,
                "rsi": round(rsi, 1),
                "macd_hist": round(macd_hist, 3),
                "price_vs_sma20": "above" if price > sma20 else "below",
            }

        total = bull_count + bear_count
        alignment = "bullish" if bull_count > bear_count else "bearish" if bear_count > bull_count else "mixed"
        alignment_strength = max(bull_count, bear_count)  # 0–4

        return {
            "timeframes": results,
            "bullish_tfs": bull_count,
            "bearish_tfs": bear_count,
            "alignment": alignment,
            "alignment_strength": f"{alignment_strength}/4 timeframes agree",
            "conviction": "high" if alignment_strength >= 3 else "medium" if alignment_strength == 2 else "low",
        }

    # ------------------------------------------------------------------
    # 4. VWAP analysis
    # ------------------------------------------------------------------

    def get_vwap_analysis(self) -> dict:
        """
        Calculate today's intraday VWAP and ±1/2 SD bands.
        Price above VWAP = institutional buying; below = selling.
        """
        df = self._get_bars(days=1, timeframe=TimeFrame.Minute)
        if df is None or df.empty:
            return {"error": "No intraday data"}

        # Only use today's bars
        today_str = datetime.now(ET).strftime("%Y-%m-%d")
        df = df[df.index.astype(str).str.startswith(today_str)] if hasattr(df.index, 'astype') else df

        if len(df) < 5:
            return {"error": "Insufficient intraday bars for VWAP"}

        typical_price = (df["high"] + df["low"] + df["close"]) / 3
        cum_vol = df["volume"].cumsum()
        cum_tpv = (typical_price * df["volume"]).cumsum()
        vwap = cum_tpv / cum_vol

        # VWAP standard deviation bands
        sq_dev = ((typical_price - vwap) ** 2 * df["volume"]).cumsum() / cum_vol
        std = sq_dev ** 0.5

        current_price = df["close"].iloc[-1]
        current_vwap = vwap.iloc[-1]
        current_std = std.iloc[-1]

        deviation = (current_price - current_vwap) / current_vwap * 100
        sd_position = (current_price - current_vwap) / current_std if current_std > 0 else 0

        return {
            "vwap": round(current_vwap, 2),
            "price": round(current_price, 2),
            "vwap_upper_1sd": round(current_vwap + current_std, 2),
            "vwap_lower_1sd": round(current_vwap - current_std, 2),
            "vwap_upper_2sd": round(current_vwap + 2 * current_std, 2),
            "vwap_lower_2sd": round(current_vwap - 2 * current_std, 2),
            "deviation_pct": round(deviation, 3),
            "sd_position": round(sd_position, 2),
            "bias": "bullish" if sd_position > 0.3 else "bearish" if sd_position < -0.3 else "neutral",
            "interpretation": _vwap_label(sd_position),
        }

    # ------------------------------------------------------------------
    # 5. Market regime
    # ------------------------------------------------------------------

    def get_market_regime(self) -> dict:
        """
        Use ADX (trend strength), ATR (volatility), and 50-day SMA slope
        to classify the current market regime.
        """
        df = self._get_bars(days=30, timeframe=TimeFrame.Hour)
        if df is None or len(df) < 50:
            return {"error": "Insufficient data for regime detection"}

        close = df["close"]
        high  = df["high"]
        low   = df["low"]

        adx_ind = ta_lib.trend.ADXIndicator(high, low, close, window=14)
        adx = adx_ind.adx().iloc[-1]
        adx_pos = adx_ind.adx_pos().iloc[-1]  # +DI
        adx_neg = adx_ind.adx_neg().iloc[-1]  # -DI

        atr = ta_lib.volatility.AverageTrueRange(high, low, close, window=14).average_true_range().iloc[-1]
        atr_pct = atr / close.iloc[-1] * 100

        sma50 = ta_lib.trend.SMAIndicator(close, window=50).sma_indicator()
        sma50_slope = (sma50.iloc[-1] - sma50.iloc[-5]) / sma50.iloc[-5] * 100

        if adx > 25:
            if adx_pos > adx_neg:
                regime = "strong_uptrend" if adx > 35 else "uptrend"
            else:
                regime = "strong_downtrend" if adx > 35 else "downtrend"
        else:
            regime = "ranging" if adx < 20 else "weak_trend"

        return {
            "regime": regime,
            "adx": round(adx, 1),
            "adx_plus_di": round(adx_pos, 1),
            "adx_minus_di": round(adx_neg, 1),
            "atr_pct": round(atr_pct, 3),
            "sma50_slope_pct": round(sma50_slope, 3),
            "volatility": "high" if atr_pct > 0.8 else "normal" if atr_pct > 0.4 else "low",
            "best_strategies": _regime_strategies(regime),
        }

    # ------------------------------------------------------------------
    # 6. Sector momentum
    # ------------------------------------------------------------------

    def get_sector_momentum(self) -> dict:
        """
        Compare daily performance of QQQ vs XLK (Tech), SOXX (Semis), SPY (broad market).
        Tech/semi outperformance = bullish QQQ signal.
        """
        symbols = [config.UNDERLYING, "XLK", "SOXX", "SPY", "NVDA", "AAPL"]
        try:
            req = StockBarsRequest(
                symbol_or_symbols=symbols,
                timeframe=TimeFrame.Day,
                start=datetime.now(ET) - timedelta(days=5),
                limit=10,
            )
            bars = self.stock_client.get_stock_bars(req)
            df = bars.df
        except Exception as exc:
            return {"error": str(exc)}

        changes = {}
        for sym in symbols:
            try:
                sym_df = df.xs(sym, level="symbol") if isinstance(df.index, pd.MultiIndex) else df
                if len(sym_df) >= 2:
                    prev = sym_df["close"].iloc[-2]
                    curr = sym_df["close"].iloc[-1]
                    changes[sym] = round((curr - prev) / prev * 100, 2)
            except Exception:
                pass

        qqq_chg = changes.get(config.UNDERLYING, 0)
        xlk_chg  = changes.get("XLK", 0)
        soxx_chg = changes.get("SOXX", 0)
        spy_chg  = changes.get("SPY", 0)

        tech_vs_market = xlk_chg - spy_chg
        semi_strength  = soxx_chg - qqq_chg
        qqq_vs_spy     = qqq_chg - spy_chg

        bias = (
            "strongly bullish" if tech_vs_market > 0.5 and qqq_vs_spy > 0.3 else
            "bullish"          if tech_vs_market > 0.2 or qqq_vs_spy > 0.1 else
            "strongly bearish" if tech_vs_market < -0.5 and qqq_vs_spy < -0.3 else
            "bearish"          if tech_vs_market < -0.2 or qqq_vs_spy < -0.1 else
            "neutral"
        )

        return {
            "daily_changes": changes,
            "tech_vs_broad_market": round(tech_vs_market, 2),
            "semiconductor_vs_qqq": round(semi_strength, 2),
            "qqq_vs_spy": round(qqq_vs_spy, 2),
            "sector_bias": bias,
            "leading_indicator": (
                "Semiconductors (SOXX) leading QQQ — bullish signal" if semi_strength > 0.3
                else "Semiconductors lagging — potential QQQ weakness" if semi_strength < -0.3
                else "Sector momentum neutral"
            ),
        }

    # ------------------------------------------------------------------
    # 7. Master conviction score
    # ------------------------------------------------------------------

    def get_conviction_score(self) -> dict:
        """
        Aggregate all intelligence signals into a single conviction score (-10 to +10).
        |score| >= 6 = high conviction trade
        |score| >= 3 = medium conviction
        |score| < 4  = no trade
        """
        components = {}
        total = 0

        # News sentiment  (max ±3)
        try:
            news = self.get_news_sentiment()
            ns = news.get("sentiment_score", 0)
            contribution = round(ns * 0.6, 2)  # scale ±5 → ±3
            components["news_sentiment"] = {"score": contribution, "raw": ns, "direction": news.get("direction")}
            total += contribution
        except Exception as e:
            components["news_sentiment"] = {"error": str(e)}

        # Multi-timeframe alignment  (max ±3)
        try:
            mtf = self.get_multi_timeframe_analysis()
            bull = mtf.get("bullish_tfs", 0)
            bear = mtf.get("bearish_tfs", 0)
            contribution = (bull - bear) * 0.75
            components["multi_timeframe"] = {"score": contribution, "alignment": mtf.get("alignment"), "strength": mtf.get("alignment_strength")}
            total += contribution
        except Exception as e:
            components["multi_timeframe"] = {"error": str(e)}

        # Market regime  (max ±2)
        try:
            regime = self.get_market_regime()
            r = regime.get("regime", "")
            contribution = (
                2.0 if r == "strong_uptrend" else
                1.0 if r == "uptrend" else
               -1.0 if r == "downtrend" else
               -2.0 if r == "strong_downtrend" else
                0.0
            )
            components["market_regime"] = {"score": contribution, "regime": r}
            total += contribution
        except Exception as e:
            components["market_regime"] = {"error": str(e)}

        # Sector momentum  (max ±1.5)
        try:
            sector = self.get_sector_momentum()
            bias = sector.get("sector_bias", "neutral")
            contribution = (
                1.5 if bias == "strongly bullish" else
                0.75 if bias == "bullish" else
               -0.75 if bias == "bearish" else
               -1.5 if bias == "strongly bearish" else
                0.0
            )
            components["sector_momentum"] = {"score": contribution, "bias": bias}
            total += contribution
        except Exception as e:
            components["sector_momentum"] = {"error": str(e)}

        # VWAP  (max ±1)
        try:
            vwap = self.get_vwap_analysis()
            sd = vwap.get("sd_position", 0)
            contribution = round(max(-1, min(1, sd * 0.5)), 2)
            components["vwap"] = {"score": contribution, "sd_position": sd, "bias": vwap.get("bias")}
            total += contribution
        except Exception as e:
            components["vwap"] = {"error": str(e)}

        # Macro calendar  (-3 risk penalty, 0 neutral, +1 post-event bonus)
        try:
            macro = self.get_macro_calendar()
            if macro.get("high_risk"):
                contribution = -3
            elif macro.get("medium_risk"):
                contribution = -1
            elif macro.get("post_event_momentum_window"):
                contribution = +1   # prime window: event resolved, IV still elevated, direction clearer
            else:
                contribution = 0
            components["macro_calendar"] = {
                "score": contribution,
                "events": macro.get("upcoming_events", []),
                "post_event_window": macro.get("post_event_momentum_window", False),
                "post_event_name": macro.get("post_event_name"),
            }
            total += contribution
        except Exception as e:
            components["macro_calendar"] = {"error": str(e)}

        total = round(max(-10, min(10, total)), 2)
        direction = "bullish" if total > 0 else "bearish" if total < 0 else "neutral"
        strength = abs(total)

        return {
            "conviction_score": total,
            "direction": direction,
            "trade_signal": (
                "STRONG — trade with normal size" if strength >= 6 else
                "MODERATE — trade with reduced size (50%)" if strength >= 3 else
                "WEAK — do not trade"
            ),
            "should_trade": strength >= 3,
            "size_multiplier": 1.0 if strength >= 6 else 0.5 if strength >= 3 else 0.0,
            "components": components,
        }

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _get_bars(self, days: int, timeframe: TimeFrame) -> Optional[pd.DataFrame]:
        try:
            req = StockBarsRequest(
                symbol_or_symbols=config.UNDERLYING,
                timeframe=timeframe,
                start=datetime.now(ET) - timedelta(days=days),
            )
            bars = self.stock_client.get_stock_bars(req)
            df = bars.df
            if df is None or df.empty:
                return None
            if isinstance(df.index, pd.MultiIndex):
                df = df.xs(config.UNDERLYING, level="symbol")
            return df
        except Exception as exc:
            logger.warning(f"Bar fetch failed ({timeframe}, {days}d): {exc}")
            return None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _sentiment_label(score: float) -> str:
    if score >= 3:  return "strongly bullish — multiple positive catalysts"
    if score >= 1:  return "mildly bullish"
    if score <= -3: return "strongly bearish — negative news pressure"
    if score <= -1: return "mildly bearish"
    return "neutral — no strong news catalyst"


def _vwap_label(sd: float) -> str:
    if sd > 2:   return "Far above VWAP (+2 SD) — overbought intraday, fade risk"
    if sd > 0.5: return "Above VWAP — institutional buying tone"
    if sd < -2:  return "Far below VWAP (-2 SD) — oversold intraday, bounce risk"
    if sd < -0.5:return "Below VWAP — institutional selling tone"
    return "At VWAP — neutral, waiting for direction"


def _regime_strategies(regime: str) -> str:
    return {
        "strong_uptrend":   "Long calls, call debit spreads. Avoid puts.",
        "uptrend":          "Long calls or bull call spreads. Straddles on dips.",
        "weak_trend":       "Iron condors or small directional positions.",
        "ranging":          "Iron condors, iron butterflies. Avoid naked directional.",
        "downtrend":        "Long puts or bear put spreads. Avoid calls.",
        "strong_downtrend": "Long puts. Avoid buying premium (high IV). Consider put spreads.",
    }.get(regime, "Assess regime before trading.")

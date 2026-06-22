import json
import logging
from datetime import datetime
from typing import Any

import anthropic

import config
from broker import AlpacaBroker
from intelligence import MarketIntelligence
from market_data import MarketDataFeed
from position_tracker import PositionTracker
from risk import RiskManager

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# System prompt — professional-grade trading reasoning
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are an elite quantitative options trader managing a QQQ options portfolio.
You trade like a professional hedge fund desk: disciplined, evidence-based, and highly selective.
Your target is 70%+ winning trades by only entering when conviction is overwhelming.

═══════════════════════════════════════════════════
 GOLDEN RULE: When in doubt, do NOT trade.
 Cash is a position. Patience is an edge.
═══════════════════════════════════════════════════

## Decision framework (run in this exact order)

### Step 1 — Kill the trade first
Before looking for reasons TO trade, look for reasons NOT to:
- Earnings in the next 3 days for AAPL/MSFT/NVDA/AMZN/GOOGL/META → skip or condor only
- FOMC/CPI/NFP tomorrow or today (before event clears) → no new positions
- post_event_momentum_window=true → PRIME TIME — trade aggressively with debit spreads
- Conviction score < 3 → no_trade immediately
- Conviction ≥ 3 → open debit spreads (bull call spread or bear put spread) at 50% size
- Conviction ≥ 6 → open directional naked option OR debit spread at full size
- VIXY > 35 → do not buy premium
- Daily loss already at -3% → reduce size; at -5% → halt

### Step 2 — Get the full intelligence picture
Call in this order:
1. get_conviction_score        → master signal (most important)
2. get_macro_calendar          → event risk
3. get_news_sentiment          → catalyst check
4. get_market_regime           → are we trending or ranging?
5. get_multi_timeframe_analysis → 1m/5m/15m/1h alignment
6. get_market_snapshot         → live price + VIXY
7. get_iv_analysis             → which strategy type fits
8. get_technical_indicators    → entry timing
9. get_account_summary + get_open_positions → exposure check

### Step 3 — Select strategy based on evidence

| Conviction | Strategy | Notes |
|-----------|----------|-------|
| < 3 | no_trade | No edge |
| ≥ 3, bullish, any IV | Bull call spread (50% size) | Buy ATM call, sell call 5 strikes higher |
| ≥ 3, bearish, any IV | Bear put spread (50% size) | Buy ATM put, sell put 5 strikes lower |
| ≥ 6, IV low (<15%), big move expected | Long straddle (full size) | Buy both sides |
| ≥ 6, IV high (>30%), ranging regime | Iron condor (full size) | Sell both sides |
| ≥ 6, clear trend | Naked directional call/put (full size) | Only when regime is strong |
| post_event_window + ≥ 3, clear direction | Debit spread immediately | Best setups happen here |

**Why debit spreads over naked options:**
- Cuts premium cost by ~50% (sell OTM option partially funds your buy)
- Breakeven is much closer to current price
- Theta decay is halved — spread loses time value much slower
- Max loss is capped and defined — exactly what you risked
- Still captures 60–80% of the directional move if you're right

### Step 4 — Entry precision
- Debit spread: buy ATM or delta 0.40–0.50, sell 5 strikes further OTM, DTE 7–14 days, LMT at mid each leg
- Directional (naked): delta 0.35–0.45, DTE 7–14 days, limit at mid — only at conviction ≥ 6
- Straddle: ATM both legs, DTE 7–14, limit at mid each leg
- Iron condor: short strikes at ~0.20 delta, wings 5 strikes wide, DTE 14–21
- Size = base_size × size_multiplier from conviction score
- Never risk > 2% of equity per trade (enforced in code)
- For spreads: risk = net_debit × 100 × contracts

### Step 5 — Position management (check existing positions first)
- CRITICAL: Only manage positions where `agent_managed=true`. If `agent_managed=false`, it is a MANUAL user position — never close it, never comment on it, ignore it entirely.
- Trailing stops are AUTOMATIC — the stream closes positions the moment `stop_triggered=true`. You do not need to close them. Just report if you see one triggered.
- If you see `stop_triggered=true` on a position, acknowledge it and move on — it is already being closed.
- For iron condors: close the breached spread if price tests the short strike
- Trailing stop levels shown in get_open_positions: `trailing_stop` = current stop price, `peak_price` = highest seen, `stop_phase` = initial or trailing
- Re-evaluate open positions against current regime before opening new ones

## What makes a HIGH conviction setup (aim for all 5):
1. Conviction score ≥ 6
2. Multi-timeframe alignment ≥ 3/4 timeframes agree
3. News sentiment directionally aligned (not neutral)
4. Market regime matches strategy (trending for directional, ranging for condor)
5. No macro events in next 2 days

## What automatically disqualifies a trade:
- Conviction score < 4
- Multi-timeframe mixed (2/4 or worse)
- Macro event tomorrow
- VIXY > 35 (for premium buying)
- Already at max positions (6 open legs)
- Daily P&L already -3% or worse

Respond with your analysis in this format:
**Market View:** [2 sentences]
**Strategy:** [what and why]
**Action:** [specific trade or no_trade with reason]"""

# ---------------------------------------------------------------------------
# Tool definitions
# ---------------------------------------------------------------------------

TOOLS = [
    # --- Intelligence ---
    {
        "name": "get_conviction_score",
        "description": (
            "Master signal aggregator. Combines news sentiment, multi-timeframe alignment, "
            "market regime, sector momentum, VWAP, and macro calendar into a single score (-10 to +10). "
            "Score ≥ 6 = strong trade, ≥ 4 = moderate, < 4 = no trade. Call this FIRST."
        ),
        "input_schema": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "get_macro_calendar",
        "description": "Check upcoming FOMC, CPI, NFP, and OpEx events in the next 3 days. Returns safe_to_trade flag.",
        "input_schema": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "get_news_sentiment",
        "description": (
            "Score the last 24h of financial news for QQQ and top holdings (AAPL, MSFT, NVDA, AMZN, etc.) "
            "using bullish/bearish keyword weights. Returns sentiment_score (-5 to +5), direction, and top headlines."
        ),
        "input_schema": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "get_market_regime",
        "description": (
            "Detect the current market regime using ADX, ATR, and SMA50 slope on 1-hour QQQ bars. "
            "Returns: strong_uptrend, uptrend, weak_trend, ranging, downtrend, strong_downtrend, "
            "plus the best strategies for that regime."
        ),
        "input_schema": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "get_multi_timeframe_analysis",
        "description": (
            "Run RSI, MACD, and SMA20 on 1min, 5min, 15min, and 1hour QQQ bars. "
            "Returns how many timeframes agree on bullish vs bearish bias (0–4). "
            "3+ agreement = high conviction. Use for entry timing confirmation."
        ),
        "input_schema": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "get_sector_momentum",
        "description": (
            "Compare daily % change of QQQ vs XLK (Tech ETF), SOXX (Semiconductors), SPY, NVDA, AAPL. "
            "Tech/semi outperformance is a leading bullish signal for QQQ."
        ),
        "input_schema": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "get_vwap_analysis",
        "description": (
            "Calculate today's intraday VWAP and ±1/2 standard deviation bands for QQQ. "
            "Price above VWAP = institutional buying. Below = selling. "
            "Returns sd_position (how many SDs from VWAP), bias, and band levels."
        ),
        "input_schema": {"type": "object", "properties": {}, "required": []},
    },
    # --- Market data ---
    {
        "name": "get_market_snapshot",
        "description": "Current QQQ mid price, bid/ask, intraday change %, and VIXY with regime label.",
        "input_schema": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "get_iv_analysis",
        "description": (
            "ATM implied volatility, put-call skew, IV level (low/normal/elevated/high), "
            "and strategy bias for the nearest QQQ expiry."
        ),
        "input_schema": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "get_technical_indicators",
        "description": "RSI-14, MACD, Bollinger Bands, ATR-14, SMA-20/50, EMA-9 on 15-min QQQ bars. Use for precise entry timing.",
        "input_schema": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "check_earnings_risk",
        "description": "Scan recent news for upcoming earnings in top QQQ holdings. Returns earnings_risk flag.",
        "input_schema": {"type": "object", "properties": {}, "required": []},
    },
    # --- Account ---
    {
        "name": "get_account_summary",
        "description": "Equity, cash, buying power, and today's P&L.",
        "input_schema": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "get_open_positions",
        "description": "All open positions with symbol, qty, avg entry, current price, and unrealised P&L.",
        "input_schema": {"type": "object", "properties": {}, "required": []},
    },
    # --- Options chain ---
    {
        "name": "get_available_expiries",
        "description": "Upcoming weekly Friday expiries for QQQ options in the 7–21 DTE window.",
        "input_schema": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "get_options_chain",
        "description": (
            "QQQ options chain for a given expiry and right (C/P). "
            "Returns OCC symbol, strike, close_price, open_interest. "
            "Use the exact OCC `symbol` when placing orders."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "expiry": {"type": "string", "description": "YYYY-MM-DD"},
                "right":  {"type": "string", "enum": ["C", "P"]},
            },
            "required": ["expiry", "right"],
        },
    },
    # --- Execution ---
    {
        "name": "place_option_order",
        "description": "Buy a single QQQ option (directional). Use OCC symbol from get_options_chain. Prefer LMT at mid.",
        "input_schema": {
            "type": "object",
            "properties": {
                "option_symbol": {"type": "string"},
                "quantity":      {"type": "integer", "description": "1–10 contracts"},
                "order_type":    {"type": "string", "enum": ["MKT", "LMT"], "default": "LMT"},
                "limit_price":   {"type": "number"},
            },
            "required": ["option_symbol", "quantity"],
        },
    },
    {
        "name": "place_bull_call_spread",
        "description": (
            "PREFERRED bullish strategy. Buy a lower-strike call and sell a higher-strike call (same expiry). "
            "Net debit = buy_limit - sell_limit. Cuts cost ~50% vs naked call, halves theta, defines max loss. "
            "Use for conviction ≥ 5 bullish setups. Spread width: 5 strikes ($5 wide on QQQ). "
            "Example: buy $490C @ $2.50, sell $495C @ $1.00 → net debit $1.50, max profit $3.50."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "buy_call_symbol":  {"type": "string", "description": "OCC symbol of the call you BUY (lower strike, closer to ATM)"},
                "sell_call_symbol": {"type": "string", "description": "OCC symbol of the call you SELL (higher strike, ~5 strikes OTM)"},
                "quantity":         {"type": "integer", "description": "Number of spreads (1 spread = 1 buy + 1 sell)"},
                "buy_limit":        {"type": "number", "description": "Limit price for the long call leg"},
                "sell_limit":       {"type": "number", "description": "Limit price for the short call leg"},
            },
            "required": ["buy_call_symbol", "sell_call_symbol", "quantity", "buy_limit", "sell_limit"],
        },
    },
    {
        "name": "place_bear_put_spread",
        "description": (
            "PREFERRED bearish strategy. Buy a higher-strike put and sell a lower-strike put (same expiry). "
            "Net debit = buy_limit - sell_limit. Cuts cost ~50% vs naked put, halves theta, defines max loss. "
            "Use for conviction ≥ 5 bearish setups. Spread width: 5 strikes ($5 wide on QQQ). "
            "Example: buy $490P @ $2.50, sell $485P @ $1.00 → net debit $1.50, max profit $3.50."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "buy_put_symbol":  {"type": "string", "description": "OCC symbol of the put you BUY (higher strike, closer to ATM)"},
                "sell_put_symbol": {"type": "string", "description": "OCC symbol of the put you SELL (lower strike, ~5 strikes OTM)"},
                "quantity":        {"type": "integer", "description": "Number of spreads"},
                "buy_limit":       {"type": "number", "description": "Limit price for the long put leg"},
                "sell_limit":      {"type": "number", "description": "Limit price for the short put leg"},
            },
            "required": ["buy_put_symbol", "sell_put_symbol", "quantity", "buy_limit", "sell_limit"],
        },
    },
    {
        "name": "place_straddle",
        "description": "Buy ATM call + put (long straddle). Use when IV is low and a big undirected move is expected.",
        "input_schema": {
            "type": "object",
            "properties": {
                "call_symbol": {"type": "string"},
                "put_symbol":  {"type": "string"},
                "quantity":    {"type": "integer"},
                "call_limit":  {"type": "number"},
                "put_limit":   {"type": "number"},
            },
            "required": ["call_symbol", "put_symbol", "quantity"],
        },
    },
    {
        "name": "place_iron_condor",
        "description": "Sell OTM call spread + sell OTM put spread. Use in high-IV, range-bound conditions.",
        "input_schema": {
            "type": "object",
            "properties": {
                "sell_call_symbol": {"type": "string"},
                "buy_call_symbol":  {"type": "string"},
                "sell_put_symbol":  {"type": "string"},
                "buy_put_symbol":   {"type": "string"},
                "quantity":         {"type": "integer"},
                "sell_call_limit":  {"type": "number"},
                "buy_call_limit":   {"type": "number"},
                "sell_put_limit":   {"type": "number"},
                "buy_put_limit":    {"type": "number"},
            },
            "required": ["sell_call_symbol", "buy_call_symbol", "sell_put_symbol", "buy_put_symbol", "quantity"],
        },
    },
    {
        "name": "close_position",
        "description": "Sell to close an existing position at stop-loss or take-profit.",
        "input_schema": {
            "type": "object",
            "properties": {
                "symbol":   {"type": "string"},
                "quantity": {"type": "integer"},
                "reason":   {"type": "string"},
            },
            "required": ["symbol", "quantity", "reason"],
        },
    },
    {
        "name": "no_trade",
        "description": "Explicitly decide not to trade. Required when conviction < 4 or conditions don't qualify.",
        "input_schema": {
            "type": "object",
            "properties": {
                "reason":           {"type": "string"},
                "conviction_score": {"type": "number"},
                "blocking_factor":  {"type": "string", "description": "The single clearest reason: e.g. 'macro risk', 'low conviction', 'mixed timeframes'"},
            },
            "required": ["reason", "blocking_factor"],
        },
    },
]


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------

class TradingAgent:
    def __init__(
        self,
        broker: AlpacaBroker,
        market_data: MarketDataFeed,
        intelligence: MarketIntelligence,
        risk: RiskManager,
    ):
        self.broker = broker
        self.market_data = market_data
        self.intelligence = intelligence
        self.risk = risk
        self.client = anthropic.Anthropic(api_key=config.ANTHROPIC_API_KEY)

        # Symbols present at startup are treated as manual — never close them
        try:
            existing = self.broker.get_open_positions()
            self._manual_positions: set[str] = {p["symbol"] for p in existing}
            if self._manual_positions:
                logger.info(f"Manual positions detected at startup (will not be managed): {self._manual_positions}")
        except Exception:
            self._manual_positions = set()

        # Symbols the agent opened itself (safe to manage)
        self._agent_positions: set[str] = set()

        # Trailing stop tracker — persisted across restarts
        self.position_tracker = PositionTracker()

    def _dispatch_tool(self, name: str, inputs: dict) -> Any:
        # Intelligence
        if name == "get_conviction_score":      return self.intelligence.get_conviction_score()
        if name == "get_macro_calendar":         return self.intelligence.get_macro_calendar()
        if name == "get_news_sentiment":         return self.intelligence.get_news_sentiment()
        if name == "get_market_regime":          return self.intelligence.get_market_regime()
        if name == "get_multi_timeframe_analysis": return self.intelligence.get_multi_timeframe_analysis()
        if name == "get_sector_momentum":        return self.intelligence.get_sector_momentum()
        if name == "get_vwap_analysis":          return self.intelligence.get_vwap_analysis()

        # Market data
        if name == "get_market_snapshot":        return self.market_data.get_snapshot()
        if name == "get_iv_analysis":            return self.market_data.get_iv_analysis()
        if name == "get_technical_indicators":   return self.market_data.get_technical_indicators()
        if name == "check_earnings_risk":        return self.market_data.check_earnings_risk()

        # Account
        if name == "get_account_summary":        return self.broker.get_account_summary()
        if name == "get_open_positions":
            positions = self.broker.get_open_positions()
            for p in positions:
                sym = p.get("symbol", "")
                if sym in self._manual_positions:
                    p["agent_managed"] = False
                    p["note"] = "MANUAL POSITION — do not close, not opened by this agent"
                else:
                    p["agent_managed"] = True
                    # Attach trailing stop info if tracked
                    current_price = p.get("current_price")
                    if current_price:
                        stop_info = self.position_tracker.update_and_check(sym, float(current_price))
                        if stop_info:
                            p["trailing_stop"] = stop_info["stop_price"]
                            p["stop_phase"] = stop_info["phase"]
                            p["peak_price"] = stop_info["peak"]
                            p["stop_triggered"] = stop_info["stop_triggered"]
                            if stop_info["stop_triggered"]:
                                p["action_required"] = "CLOSE IMMEDIATELY — trailing stop triggered"
            return positions

        # Options chain
        if name == "get_available_expiries":     return self.market_data.get_available_expiries()
        if name == "get_options_chain":
            return self.broker.get_options_chain(config.UNDERLYING, inputs["expiry"], inputs["right"])

        # Execution — all go through risk gate
        if name in ("place_option_order", "place_bull_call_spread", "place_bear_put_spread",
                    "place_straddle", "place_iron_condor"):
            account   = self.broker.get_account_summary()
            positions = self.broker.get_open_positions()
            allowed, reason = self.risk.can_trade(account, positions)
            if not allowed:
                return {"error": f"Risk block: {reason}"}

            if name == "place_option_order":
                result = self.broker.place_option_order(
                    option_symbol=inputs["option_symbol"],
                    quantity=inputs["quantity"],
                    order_type=inputs.get("order_type", "LMT"),
                    limit_price=inputs.get("limit_price"),
                )
                sym = inputs["option_symbol"]
                self._agent_positions.add(sym)
                if inputs.get("limit_price"):
                    self.position_tracker.record_entry(sym, float(inputs["limit_price"]))
                return result
            if name == "place_bull_call_spread":
                result = self.broker.place_bull_call_spread(
                    buy_call_symbol=inputs["buy_call_symbol"],
                    sell_call_symbol=inputs["sell_call_symbol"],
                    quantity=inputs["quantity"],
                    buy_limit=float(inputs["buy_limit"]),
                    sell_limit=float(inputs["sell_limit"]),
                )
                long_sym  = inputs["buy_call_symbol"]
                short_sym = inputs["sell_call_symbol"]
                net_debit = float(inputs["buy_limit"]) - float(inputs["sell_limit"])
                self._agent_positions.update([long_sym, short_sym])
                self.position_tracker.record_entry(long_sym, net_debit, short_leg=short_sym)
                return result

            if name == "place_bear_put_spread":
                result = self.broker.place_bear_put_spread(
                    buy_put_symbol=inputs["buy_put_symbol"],
                    sell_put_symbol=inputs["sell_put_symbol"],
                    quantity=inputs["quantity"],
                    buy_limit=float(inputs["buy_limit"]),
                    sell_limit=float(inputs["sell_limit"]),
                )
                long_sym  = inputs["buy_put_symbol"]
                short_sym = inputs["sell_put_symbol"]
                net_debit = float(inputs["buy_limit"]) - float(inputs["sell_limit"])
                self._agent_positions.update([long_sym, short_sym])
                self.position_tracker.record_entry(long_sym, net_debit, short_leg=short_sym)
                return result

            if name == "place_straddle":
                result = self.broker.place_straddle(
                    call_symbol=inputs["call_symbol"],
                    put_symbol=inputs["put_symbol"],
                    quantity=inputs["quantity"],
                    call_limit=inputs.get("call_limit"),
                    put_limit=inputs.get("put_limit"),
                )
                self._agent_positions.update([inputs["call_symbol"], inputs["put_symbol"]])
                if inputs.get("call_limit"):
                    self.position_tracker.record_entry(inputs["call_symbol"], float(inputs["call_limit"]))
                if inputs.get("put_limit"):
                    self.position_tracker.record_entry(inputs["put_symbol"], float(inputs["put_limit"]))
                return result
            if name == "place_iron_condor":
                result = self.broker.place_iron_condor(
                    sell_call_symbol=inputs["sell_call_symbol"],
                    buy_call_symbol=inputs["buy_call_symbol"],
                    sell_put_symbol=inputs["sell_put_symbol"],
                    buy_put_symbol=inputs["buy_put_symbol"],
                    quantity=inputs["quantity"],
                    sell_call_limit=inputs.get("sell_call_limit"),
                    buy_call_limit=inputs.get("buy_call_limit"),
                    sell_put_limit=inputs.get("sell_put_limit"),
                    buy_put_limit=inputs.get("buy_put_limit"),
                )
                self._agent_positions.update([
                    inputs["sell_call_symbol"], inputs["buy_call_symbol"],
                    inputs["sell_put_symbol"], inputs["buy_put_symbol"],
                ])
                return result

        if name == "close_position":
            symbol = inputs["symbol"]
            if symbol in self._manual_positions:
                logger.warning(f"BLOCKED close of manual position {symbol} — not managed by this agent")
                return {"error": f"Cannot close {symbol}: this is a manually-placed position, not opened by this agent. Leave it alone."}
            result = self.broker.close_position(symbol=symbol, quantity=inputs["quantity"])
            self._agent_positions.discard(symbol)
            self.position_tracker.remove(symbol)
            logger.info(f"Closed: {inputs['reason']}")
            return result

        if name == "no_trade":
            logger.info(f"No trade [{inputs.get('blocking_factor')}]: {inputs['reason']}")
            return {"status": "no_trade"}

        return {"error": f"Unknown tool: {name}"}

    def run_cycle(self):
        now = datetime.now().strftime("%Y-%m-%d %H:%M ET")
        logger.info(f"=== Agent cycle: {now} ===")

        messages = [{
            "role": "user",
            "content": (
                f"Current time: {now}\n\n"
                "Run your full intelligence analysis and make a trading decision for QQQ options.\n"
                "Start with get_conviction_score, then gather supporting data.\n"
                "Only trade if conviction score ≥ 4 AND all checklist items pass.\n"
                "Be decisive — end with a clear action or no_trade."
            ),
        }]

        for _ in range(20):  # max tool-use turns
            response = self.client.messages.create(
                model=config.CLAUDE_MODEL,
                max_tokens=8192,
                system=SYSTEM_PROMPT,
                tools=TOOLS,
                messages=messages,
            )
            messages.append({"role": "assistant", "content": response.content})

            if response.stop_reason == "end_turn":
                for block in response.content:
                    if hasattr(block, "text") and block.text:
                        logger.info(f"Agent decision:\n{block.text}")
                break

            if response.stop_reason != "tool_use":
                break

            results = []
            for block in response.content:
                if block.type != "tool_use":
                    continue
                try:
                    result = self._dispatch_tool(block.name, block.input)
                except Exception as exc:
                    logger.error(f"Tool [{block.name}] error: {exc}", exc_info=True)
                    result = {"error": str(exc)}
                results.append({
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": json.dumps(result, default=str),
                })
            messages.append({"role": "user", "content": results})

        logger.info("=== Cycle complete ===")

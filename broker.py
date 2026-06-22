import logging
from datetime import date, timedelta
from typing import Optional, List

from alpaca.trading.client import TradingClient
from alpaca.trading.requests import (
    GetOptionContractsRequest,
    MarketOrderRequest,
    LimitOrderRequest,
    ClosePositionRequest,
)
from alpaca.trading.enums import OrderSide, TimeInForce, AssetClass, ContractType

import config

logger = logging.getLogger(__name__)


class AlpacaBroker:
    def __init__(self):
        self.client = TradingClient(
            api_key=config.ALPACA_API_KEY,
            secret_key=config.ALPACA_SECRET_KEY,
            paper=config.ALPACA_PAPER,
        )
        mode = "PAPER" if config.ALPACA_PAPER else "LIVE"
        logger.info(f"Alpaca broker initialised ({mode})")

    # ------------------------------------------------------------------
    # Account
    # ------------------------------------------------------------------

    def get_account_summary(self) -> dict:
        acct = self.client.get_account()
        return {
            "equity": float(acct.equity),
            "cash": float(acct.cash),
            "buying_power": float(acct.buying_power),
            "daily_pnl": float(acct.equity) - float(acct.last_equity),
            "portfolio_value": float(acct.portfolio_value),
        }

    # ------------------------------------------------------------------
    # Positions
    # ------------------------------------------------------------------

    def get_open_positions(self) -> List[dict]:
        positions = []
        for pos in self.client.get_all_positions():
            positions.append({
                "symbol": pos.symbol,
                "asset_class": str(pos.asset_class),
                "qty": float(pos.qty),
                "avg_entry_price": float(pos.avg_entry_price),
                "current_price": float(pos.current_price) if pos.current_price else None,
                "unrealized_pl": float(pos.unrealized_pl) if pos.unrealized_pl else None,
                "unrealized_plpc": float(pos.unrealized_plpc) if pos.unrealized_plpc else None,
            })
        return positions

    # ------------------------------------------------------------------
    # Options chain
    # ------------------------------------------------------------------

    def get_options_chain(self, underlying: str, expiry: str, right: str) -> List[dict]:
        """
        Get option contracts for `underlying` expiring on `expiry` (YYYY-MM-DD)
        with the given right ('C' or 'P').
        Returns strikes sorted by distance from ATM.
        """
        contract_type = ContractType.CALL if right == "C" else ContractType.PUT

        req = GetOptionContractsRequest(
            underlying_symbols=[underlying],
            expiration_date=expiry,
            type=contract_type,
            limit=100,
        )
        contracts = self.client.get_option_contracts(req)
        items = contracts.option_contracts if hasattr(contracts, "option_contracts") else []

        result = []
        for c in items:
            result.append({
                "symbol": c.symbol,                   # OCC symbol — use this for orders
                "underlying": c.underlying_symbol,
                "expiry": str(c.expiration_date),
                "strike": float(c.strike_price),
                "right": "C" if c.type == ContractType.CALL else "P",
                "open_interest": int(c.open_interest) if c.open_interest else None,
                "close_price": float(c.close_price) if c.close_price else None,
            })

        return sorted(result, key=lambda x: x["strike"])

    # ------------------------------------------------------------------
    # Orders
    # ------------------------------------------------------------------

    def place_option_order(
        self,
        option_symbol: str,
        quantity: int,
        order_type: str = "LMT",
        limit_price: Optional[float] = None,
    ) -> dict:
        """
        Buy an option contract.
        option_symbol: OCC format, e.g. 'QQQ250117C00490000'
        """
        if order_type == "MKT":
            req = MarketOrderRequest(
                symbol=option_symbol,
                qty=quantity,
                side=OrderSide.BUY,
                time_in_force=TimeInForce.DAY,
            )
        else:
            if limit_price is None:
                raise ValueError("limit_price required for LMT orders")
            req = LimitOrderRequest(
                symbol=option_symbol,
                qty=quantity,
                side=OrderSide.BUY,
                time_in_force=TimeInForce.DAY,
                limit_price=limit_price,
            )

        order = self.client.submit_order(req)
        logger.info(
            f"ORDER: BUY {quantity}x {option_symbol} "
            f"@ {'MKT' if order_type == 'MKT' else limit_price} | id={order.id}"
        )
        return {
            "order_id": str(order.id),
            "status": str(order.status),
            "symbol": option_symbol,
            "qty": quantity,
        }

    def close_position(self, symbol: str, quantity: int) -> dict:
        """Sell to close an existing option position."""
        result = self.client.close_position(
            symbol,
            ClosePositionRequest(qty=str(quantity)),
        )
        logger.info(f"CLOSE: SELL {quantity}x {symbol} | id={result.id}")
        return {
            "order_id": str(result.id),
            "status": str(result.status),
        }

    # ------------------------------------------------------------------
    # Multi-leg strategies (legged in as separate orders)
    # ------------------------------------------------------------------

    def place_bull_call_spread(
        self,
        buy_call_symbol: str,
        sell_call_symbol: str,
        quantity: int,
        buy_limit: float,
        sell_limit: float,
    ) -> dict:
        """
        Bull call debit spread: buy lower-strike call, sell higher-strike call.
        Net debit = buy_limit - sell_limit. Max profit = spread_width - net_debit.
        Use when bullish but want to cut cost and reduce theta exposure.
        """
        net_debit = round(buy_limit - sell_limit, 2)
        buy_result  = self._buy(buy_call_symbol, quantity, buy_limit)
        sell_result = self._sell(sell_call_symbol, quantity, sell_limit)
        logger.info(
            f"BULL CALL SPREAD: BUY {quantity}x {buy_call_symbol} @ {buy_limit} | "
            f"SELL {quantity}x {sell_call_symbol} @ {sell_limit} | net_debit={net_debit}"
        )
        return {
            "strategy": "bull_call_spread",
            "buy_call": buy_result,
            "sell_call": sell_result,
            "net_debit": net_debit,
            "max_loss_per_contract": net_debit * 100,
        }

    def place_bear_put_spread(
        self,
        buy_put_symbol: str,
        sell_put_symbol: str,
        quantity: int,
        buy_limit: float,
        sell_limit: float,
    ) -> dict:
        """
        Bear put debit spread: buy higher-strike put, sell lower-strike put.
        Net debit = buy_limit - sell_limit. Max profit = spread_width - net_debit.
        Use when bearish but want to cut cost and reduce theta exposure.
        """
        net_debit = round(buy_limit - sell_limit, 2)
        buy_result  = self._buy(buy_put_symbol, quantity, buy_limit)
        sell_result = self._sell(sell_put_symbol, quantity, sell_limit)
        logger.info(
            f"BEAR PUT SPREAD: BUY {quantity}x {buy_put_symbol} @ {buy_limit} | "
            f"SELL {quantity}x {sell_put_symbol} @ {sell_limit} | net_debit={net_debit}"
        )
        return {
            "strategy": "bear_put_spread",
            "buy_put": buy_result,
            "sell_put": sell_result,
            "net_debit": net_debit,
            "max_loss_per_contract": net_debit * 100,
        }

    def place_straddle(
        self,
        call_symbol: str,
        put_symbol: str,
        quantity: int,
        call_limit: Optional[float] = None,
        put_limit: Optional[float] = None,
    ) -> dict:
        """
        Long straddle: buy ATM call + ATM put at the same strike/expiry.
        Profits from a large move in either direction.
        """
        call_result = self._buy(call_symbol, quantity, call_limit)
        put_result = self._buy(put_symbol, quantity, put_limit)
        logger.info(f"STRADDLE: {quantity}x {call_symbol} + {quantity}x {put_symbol}")
        return {
            "strategy": "long_straddle",
            "call_order": call_result,
            "put_order": put_result,
        }

    def place_iron_condor(
        self,
        sell_call_symbol: str,
        buy_call_symbol: str,
        sell_put_symbol: str,
        buy_put_symbol: str,
        quantity: int,
        sell_call_limit: Optional[float] = None,
        buy_call_limit: Optional[float] = None,
        sell_put_limit: Optional[float] = None,
        buy_put_limit: Optional[float] = None,
    ) -> dict:
        """
        Iron condor: sell OTM call spread + sell OTM put spread.
        Profits when QQQ stays range-bound (high IV environment).
        All four legs are legged in as separate orders.
        """
        sc = self._sell(sell_call_symbol, quantity, sell_call_limit)
        bc = self._buy(buy_call_symbol, quantity, buy_call_limit)
        sp = self._sell(sell_put_symbol, quantity, sell_put_limit)
        bp = self._buy(buy_put_symbol, quantity, buy_put_limit)
        logger.info(
            f"IRON CONDOR: sell {sell_call_symbol}, buy {buy_call_symbol}, "
            f"sell {sell_put_symbol}, buy {buy_put_symbol} | qty={quantity}"
        )
        return {
            "strategy": "iron_condor",
            "sell_call": sc,
            "buy_call": bc,
            "sell_put": sp,
            "buy_put": bp,
        }

    def _buy(self, symbol: str, qty: int, limit_price: Optional[float]) -> dict:
        if limit_price:
            req = LimitOrderRequest(
                symbol=symbol, qty=qty, side=OrderSide.BUY,
                time_in_force=TimeInForce.DAY, limit_price=limit_price,
            )
        else:
            req = MarketOrderRequest(
                symbol=symbol, qty=qty, side=OrderSide.BUY,
                time_in_force=TimeInForce.DAY,
            )
        order = self.client.submit_order(req)
        return {"order_id": str(order.id), "status": str(order.status), "symbol": symbol}

    def _sell(self, symbol: str, qty: int, limit_price: Optional[float]) -> dict:
        if limit_price:
            req = LimitOrderRequest(
                symbol=symbol, qty=qty, side=OrderSide.SELL,
                time_in_force=TimeInForce.DAY, limit_price=limit_price,
            )
        else:
            req = MarketOrderRequest(
                symbol=symbol, qty=qty, side=OrderSide.SELL,
                time_in_force=TimeInForce.DAY,
            )
        order = self.client.submit_order(req)
        return {"order_id": str(order.id), "status": str(order.status), "symbol": symbol}

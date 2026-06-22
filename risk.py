import logging
from typing import List, Tuple
import config

logger = logging.getLogger(__name__)


class RiskManager:
    def can_trade(self, account: dict, positions: List[dict]) -> Tuple[bool, str]:
        """Return (allowed, reason). Must pass before any new position is opened."""
        net_liq = account.get("net_liquidation", 0)
        if net_liq <= 0:
            return False, "Net liquidation is zero — check account connection."

        daily_pnl = account.get("daily_pnl", 0)
        daily_loss_pct = daily_pnl / net_liq
        if daily_loss_pct < -config.MAX_DAILY_LOSS_PCT:
            return False, (
                f"Daily loss limit hit: {daily_loss_pct:.1%} loss "
                f"(limit: -{config.MAX_DAILY_LOSS_PCT:.1%}). Trading halted for today."
            )

        options_count = sum(1 for p in positions if p.get("secType") == "OPT" and p.get("position", 0) > 0)
        if options_count >= config.MAX_OPEN_POSITIONS:
            return False, (
                f"Max open positions reached: {options_count}/{config.MAX_OPEN_POSITIONS}. "
                "Close an existing position before opening a new one."
            )

        return True, "Risk checks passed."

    def position_size(self, account: dict, mid_price: float) -> int:
        """Number of contracts to buy given the mid price per contract."""
        net_liq = account.get("net_liquidation", 0)
        max_risk_dollars = net_liq * config.MAX_POSITION_RISK_PCT
        cost_per_contract = mid_price * 100  # 1 equity option = 100 shares
        if cost_per_contract <= 0:
            return 1
        contracts = int(max_risk_dollars / cost_per_contract)
        return max(1, min(contracts, 10))  # floor=1, ceiling=10

    def positions_to_close(self, positions: List[dict], current_prices: dict) -> List[dict]:
        """
        Return positions that have breached stop-loss or take-profit.
        current_prices: {conId: current_mid_price}
        """
        to_close = []
        for pos in positions:
            if pos.get("secType") != "OPT":
                continue
            con_id = pos.get("conId")
            current_mid = current_prices.get(con_id)
            if current_mid is None:
                continue

            avg_cost_per_share = pos.get("avg_cost", 0) / 100  # avg_cost is per contract
            if avg_cost_per_share <= 0:
                continue

            pnl_pct = (current_mid - avg_cost_per_share) / avg_cost_per_share

            if pnl_pct <= -config.STOP_LOSS_PCT:
                reason = f"Stop loss: {pnl_pct:.1%} loss on {pos['symbol']} {pos.get('strike')} {pos.get('right')}"
                logger.warning(reason)
                to_close.append({**pos, "close_reason": reason})
            elif pnl_pct >= config.TAKE_PROFIT_PCT:
                reason = f"Take profit: {pnl_pct:.1%} gain on {pos['symbol']} {pos.get('strike')} {pos.get('right')}"
                logger.info(reason)
                to_close.append({**pos, "close_reason": reason})

        return to_close

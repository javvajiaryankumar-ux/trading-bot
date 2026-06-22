"""
Tracks entry price and peak price for each agent-opened position.
Computes a dynamic trailing stop that:
  - Phase 1 (price <= entry): stop = entry * INITIAL_STOP_PCT  (50% loss allowed)
  - Phase 2 (price > entry):  stop = max(initial_stop, peak * TRAILING_STOP_PCT)  (80% of peak)

This means once an option goes into profit, the stop locks in gains and trails up
but never moves back down.

State is persisted to position_state.json so restarts don't lose tracking.
"""

import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

STATE_FILE = Path("position_state.json")

INITIAL_STOP_PCT   = 0.50   # Allow 50% loss from entry before stopping out
TRAILING_STOP_PCT  = 0.80   # Once in profit, stop = 80% of peak price


class PositionTracker:
    def __init__(self):
        self._state: dict[str, dict] = self._load()

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def _load(self) -> dict:
        if STATE_FILE.exists():
            try:
                return json.loads(STATE_FILE.read_text())
            except Exception:
                return {}
        return {}

    def _save(self):
        try:
            STATE_FILE.write_text(json.dumps(self._state, indent=2))
        except Exception as exc:
            logger.warning(f"PositionTracker save failed: {exc}")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def record_entry(self, symbol: str, entry_price: float, short_leg: str = None):
        """
        Call immediately after a position is opened by the agent.
        For debit spreads, pass short_leg so both legs can be closed together.
        entry_price should be the NET DEBIT for spreads.
        """
        self._state[symbol] = {
            "entry":     entry_price,
            "peak":      entry_price,
            "short_leg": short_leg,   # None for naked options, OCC symbol for spreads
        }
        self._save()
        initial_stop = entry_price * INITIAL_STOP_PCT
        spread_note = f" (spread short_leg={short_leg})" if short_leg else ""
        logger.info(
            f"TrailingStop NEW  {symbol}{spread_note}  entry={entry_price:.2f}  "
            f"initial_stop={initial_stop:.2f} ({INITIAL_STOP_PCT:.0%} of entry)"
        )

    def update_and_check(self, symbol: str, current_price: float) -> dict:
        """
        Update the peak price and return stop info.
        Returns dict with: stop_price, stop_triggered, peak, entry, pnl_pct
        Returns empty dict if symbol is not tracked.
        """
        if symbol not in self._state:
            return {}

        s = self._state[symbol]
        entry = s["entry"]
        old_peak = s["peak"]

        # Ratchet peak upward only
        if current_price > old_peak:
            s["peak"] = current_price
            self._save()

        peak = s["peak"]
        stop = self._compute_stop(entry, peak)
        triggered = current_price <= stop
        pnl_pct = (current_price - entry) / entry

        if triggered:
            logger.warning(
                f"TrailingStop TRIGGERED  {symbol}  "
                f"current={current_price:.2f}  stop={stop:.2f}  "
                f"entry={entry:.2f}  peak={peak:.2f}  pnl={pnl_pct:+.1%}"
            )

        return {
            "symbol":          symbol,
            "entry":           entry,
            "peak":            peak,
            "current_price":   current_price,
            "stop_price":      round(stop, 2),
            "stop_triggered":  triggered,
            "pnl_pct":         round(pnl_pct, 4),
            "phase":           "trailing" if peak > entry else "initial",
        }

    def get_stop(self, symbol: str) -> float | None:
        """Return current stop price for a symbol, or None if not tracked."""
        if symbol not in self._state:
            return None
        s = self._state[symbol]
        return self._compute_stop(s["entry"], s["peak"])

    def get_short_leg(self, symbol: str) -> str | None:
        """Return the short leg OCC symbol if this is a debit spread, else None."""
        return self._state.get(symbol, {}).get("short_leg")

    def remove(self, symbol: str):
        """Call after a position is closed."""
        if symbol in self._state:
            del self._state[symbol]
            self._save()
            logger.info(f"TrailingStop REMOVED  {symbol}")

    def tracked_symbols(self) -> list[str]:
        return list(self._state.keys())

    def summary(self) -> list[dict]:
        """Return stop info for all tracked positions (for logging/Claude context)."""
        return [
            {
                "symbol":     sym,
                "entry":      s["entry"],
                "peak":       s["peak"],
                "stop_price": round(self._compute_stop(s["entry"], s["peak"]), 2),
                "phase":      "trailing" if s["peak"] > s["entry"] else "initial",
            }
            for sym, s in self._state.items()
        ]

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _compute_stop(self, entry: float, peak: float) -> float:
        initial_stop = entry * INITIAL_STOP_PCT
        if peak <= entry:
            return initial_stop
        trailing_stop = peak * TRAILING_STOP_PCT
        return max(initial_stop, trailing_stop)

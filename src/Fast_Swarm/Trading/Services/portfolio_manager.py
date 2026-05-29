"""Shared portfolio manager for paper trading simulation.

All live paper agents draw from a single $100k pool.
Per-agent budget = equity / roster_size (equal share per active agent).
Position size = per_agent_budget * kelly_fraction (from risk_tolerance trait).
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from datetime import datetime, UTC
from typing import Optional

logger = logging.getLogger(__name__)

DEFAULT_BALANCE = 100_000.0
DEFAULT_ROSTER_SIZE = 1  # updated via update_roster_size() after each roster sync


@dataclass
class _State:
    balance: float
    peak_equity: float
    total_pnl: float = 0.0
    trade_count: int = 0
    open_exposure: dict = field(default_factory=dict)  # agent_id -> allocated $


class PortfolioManager:
    """Thread-safe shared portfolio for paper trading agents."""

    def __init__(
        self,
        initial_balance: float = DEFAULT_BALANCE,
        roster_size: int = DEFAULT_ROSTER_SIZE,
    ) -> None:
        self.initial_balance = initial_balance
        self.roster_size = max(roster_size, 1)
        self._state = _State(balance=initial_balance, peak_equity=initial_balance)
        self._lock = asyncio.Lock()

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def equity(self) -> float:
        """Cash + all open exposure."""
        return self._state.balance + sum(self._state.open_exposure.values())

    def update_roster_size(self, n: int) -> None:
        """Call after each roster sync so per-agent budget stays current."""
        self.roster_size = max(n, 1)

    def max_allocation(self) -> float:
        """Per-agent budget: equal share of current equity across active roster."""
        return self.equity / self.roster_size

    # ------------------------------------------------------------------
    # Core operations
    # ------------------------------------------------------------------

    async def allocate(self, agent_id: str, requested_usd: float) -> float:
        """Reserve cash for a new position.

        Returns the actual amount allocated, which may be less than requested
        if the agent is already at its cap or free cash is limited.
        """
        async with self._lock:
            cap = self.max_allocation()
            existing = self._state.open_exposure.get(agent_id, 0.0)
            headroom = max(0.0, cap - existing)
            actual = min(requested_usd, headroom, self._state.balance)
            if actual < 1.0:
                return 0.0
            self._state.balance -= actual
            self._state.open_exposure[agent_id] = existing + actual
            return actual

    async def release(self, agent_id: str, allocated: float, pnl_usd: float) -> None:
        """Return principal + P&L to the pool when a position closes."""
        async with self._lock:
            returned = allocated + pnl_usd
            self._state.balance = max(0.0, self._state.balance + returned)
            existing = self._state.open_exposure.get(agent_id, 0.0)
            self._state.open_exposure[agent_id] = max(0.0, existing - allocated)
            self._state.total_pnl += pnl_usd
            self._state.trade_count += 1
            new_equity = self.equity
            if new_equity > self._state.peak_equity:
                self._state.peak_equity = new_equity

    def reset(self) -> None:
        """Reset to initial state (call before walk-forward warmup)."""
        self._state = _State(
            balance=self.initial_balance,
            peak_equity=self.initial_balance,
        )

    # ------------------------------------------------------------------
    # Reporting
    # ------------------------------------------------------------------

    def get_stats(self) -> dict:
        eq = self.equity
        pct_return = (eq - self.initial_balance) / self.initial_balance * 100 if self.initial_balance else 0
        dd = (self._state.peak_equity - eq) / self._state.peak_equity * 100 if self._state.peak_equity else 0
        return {
            "initial_balance": round(self.initial_balance, 2),
            "cash": round(self._state.balance, 2),
            "open_exposure": round(sum(self._state.open_exposure.values()), 2),
            "equity": round(eq, 2),
            "peak_equity": round(self._state.peak_equity, 2),
            "total_pnl": round(self._state.total_pnl, 2),
            "pct_return": round(pct_return, 2),
            "max_drawdown_pct": round(dd, 2),
            "trade_count": self._state.trade_count,
            "per_agent_budget_usd": round(self.max_allocation(), 2),
            "roster_size": self.roster_size,
            "per_agent_exposure": {k: round(v, 2) for k, v in self._state.open_exposure.items() if v > 0},
        }


# Singleton
_portfolio: Optional[PortfolioManager] = None


def get_portfolio_manager() -> PortfolioManager:
    global _portfolio
    if _portfolio is None:
        _portfolio = PortfolioManager()
    return _portfolio

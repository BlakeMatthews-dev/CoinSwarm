"""
Paper Trading State Manager - Owns all in-memory session state for paper trading.

Responsibilities:
- active_positions dict: agent_id -> position info
- _peak_balances dict: agent_id -> highest balance seen (circuit-breaker high-water mark)
- Circuit breaker evaluation
- DB persistence: restore / persist / remove PaperTradingSession rows
- Pure query helpers: get_active_agents, is_paused, pause_trading, resume_trading
"""

import json
import logging
from datetime import UTC, datetime

from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

logger = logging.getLogger(__name__)


class PaperTradingStateManager:
    MAX_DRAWDOWN_PCT = 25.0

    def __init__(self) -> None:
        self.active_positions: dict[str, dict] = {}
        self._peak_balances: dict[str, float] = {}
        self._restored: bool = False

    # ------------------------------------------------------------------
    # Circuit breaker
    # ------------------------------------------------------------------

    def check_circuit_breaker(self, agent_id: str, current_balance: float, initial_balance: float) -> bool:
        """Return True if the agent has exceeded max drawdown and should stop trading."""
        peak = self._peak_balances.get(agent_id, initial_balance)
        if current_balance > peak:
            self._peak_balances[agent_id] = current_balance
            peak = current_balance

        if peak > 0:
            drawdown_pct = ((peak - current_balance) / peak) * 100
            if drawdown_pct >= self.MAX_DRAWDOWN_PCT:
                logger.warning(
                    "CIRCUIT BREAKER: Agent %s drawdown %.1f%% >= %.1f%% (balance: $%.2f, peak: $%.2f). STOPPING.",
                    agent_id[:8],
                    drawdown_pct,
                    self.MAX_DRAWDOWN_PCT,
                    current_balance,
                    peak,
                )
                return True
        return False

    # ------------------------------------------------------------------
    # DB persistence
    # ------------------------------------------------------------------

    async def restore_sessions(self, session: AsyncSession) -> int:
        """Rebuild active_positions from DB after restart. Returns sessions restored."""
        from Fast_Swarm.Infrastructure.Models.exchange_models import LiveTradeUnified
        from Fast_Swarm.Trading.Models.trading_models import PaperTradingSession

        if self._restored:
            return 0

        try:
            from Fast_Swarm.Database import get_async_engine

            async with get_async_engine().begin() as conn:
                await conn.run_sync(PaperTradingSession.metadata.create_all)

            result = await session.exec(
                select(PaperTradingSession).where(
                    PaperTradingSession.state != "stopped"
                )
            )
            sessions = result.all()

            restored = 0
            for s in sessions:
                symbols = json.loads(s.symbols) if s.symbols else ["BTC-USDT"]

                self.active_positions[s.agent_id] = {
                    "agent_id": s.agent_id,
                    "agent_name": s.agent_name,
                    "balance": s.current_balance,
                    "initial_balance": s.initial_balance,
                    "symbols": symbols,
                    "positions": {},
                    "started_at": s.started_at or datetime.now(UTC),
                    "trades_count": s.trades_count,
                    "total_pnl": s.total_pnl,
                    "paused": s.paused,
                    "dominant_role": s.dominant_role if hasattr(s, "dominant_role") else "generalist",
                    "specialist_regime": s.specialist_regime if hasattr(s, "specialist_regime") else None,
                }

                open_trades = await session.exec(
                    select(LiveTradeUnified).where(
                        LiveTradeUnified.agent_id == s.agent_id,
                        LiveTradeUnified.source == "paper",
                        LiveTradeUnified.status == "open",
                    )
                )
                for trade in open_trades.all():
                    self.active_positions[s.agent_id]["positions"][trade.symbol] = {
                        "trade_id": trade.trade_id,
                        "side": trade.side,
                        "entry_price": float(trade.entry_price or 0),
                        "size": float(trade.size or 0),
                        "size_usd": float(trade.size_usd or 0),
                        "entry_time": trade.entry_time or datetime.now(UTC),
                    }

                self._peak_balances[s.agent_id] = max(
                    s.peak_balance if s.peak_balance is not None else s.initial_balance,
                    s.current_balance,
                )
                restored += 1
                open_count = len(self.active_positions[s.agent_id]["positions"])
                logger.info(
                    "Restored paper trading: %s (%s) bal=$%.2f pnl=$%.2f open=%d",
                    s.agent_id[:8],
                    s.agent_name,
                    s.current_balance,
                    s.total_pnl,
                    open_count,
                )

            self._restored = True
            if restored:
                logger.info("Restored %d paper trading sessions from DB", restored)
            return restored

        except Exception as e:
            logger.error("Failed to restore paper trading sessions: %s", e)
            self._restored = True
            return 0

    async def persist_session(self, session: AsyncSession, agent_id: str) -> None:
        """Write current session state to the DB."""
        from Fast_Swarm.Trading.Models.trading_models import PaperTradingSession

        if agent_id not in self.active_positions:
            return

        info = self.active_positions[agent_id]
        now = datetime.now(UTC)

        try:
            result = await session.exec(
                select(PaperTradingSession).where(PaperTradingSession.agent_id == agent_id)
            )
            existing = result.first()

            if existing:
                existing.current_balance = info["balance"]
                existing.trades_count = info["trades_count"]
                existing.total_pnl = info["total_pnl"]
                existing.paused = info.get("paused", False)
                existing.symbols = json.dumps(info["symbols"])
                existing.peak_balance = self._peak_balances.get(agent_id, info["balance"])
                existing.updated_at = now
                existing.state = "active"
                session.add(existing)
            else:
                new_session = PaperTradingSession(
                    agent_id=agent_id,
                    agent_name=info["agent_name"],
                    initial_balance=info["balance"],
                    current_balance=info["balance"],
                    symbols=json.dumps(info["symbols"]),
                    trades_count=info["trades_count"],
                    total_pnl=info["total_pnl"],
                    paused=info.get("paused", False),
                    peak_balance=self._peak_balances.get(agent_id, info["balance"]),
                    started_at=info["started_at"],
                    updated_at=now,
                )
                session.add(new_session)

            await session.commit()
        except Exception as e:
            logger.warning("Failed to persist session for %s: %s", agent_id[:8], e)

    async def remove_session(self, session: AsyncSession, agent_id: str) -> None:
        """Delete the DB row for a stopped session."""
        from Fast_Swarm.Trading.Models.trading_models import PaperTradingSession

        try:
            result = await session.exec(
                select(PaperTradingSession).where(PaperTradingSession.agent_id == agent_id)
            )
            existing = result.first()
            if existing:
                await session.delete(existing)
                await session.commit()
        except Exception as e:
            logger.warning("Failed to remove session for %s: %s", agent_id[:8], e)

    # ------------------------------------------------------------------
    # Query helpers
    # ------------------------------------------------------------------

    async def get_active_agents(self) -> list[dict]:
        return [
            {
                "agent_id": info["agent_id"],
                "agent_name": info["agent_name"],
                "balance": info["balance"],
                "positions": len(info["positions"]),
                "trades_count": info["trades_count"],
                "total_pnl": info["total_pnl"],
            }
            for info in self.active_positions.values()
        ]

    async def get_agent_positions(self, agent_id: str) -> dict | None:
        if agent_id not in self.active_positions:
            return None
        info = self.active_positions[agent_id]
        return {
            "agent_id": agent_id,
            "balance": info["balance"],
            "positions": info["positions"],
            "trades_count": info["trades_count"],
            "total_pnl": info["total_pnl"],
        }

    def get_all_active_agents(self) -> dict[str, dict]:
        return self.active_positions

    def is_paused(self, agent_id: str) -> bool:
        if agent_id not in self.active_positions:
            return False
        return self.active_positions[agent_id].get("paused", False)

    async def pause_trading(self, agent_id: str) -> dict:
        if agent_id not in self.active_positions:
            return {"error": "Agent not actively trading"}
        position_info = self.active_positions[agent_id]
        if position_info.get("paused", False):
            return {"error": "Agent already paused", "agent_id": agent_id}
        position_info["paused"] = True
        position_info["paused_at"] = datetime.now(UTC)
        logger.info("Paused trading for agent %s", agent_id[:8])
        return {
            "status": "paused",
            "agent_id": agent_id,
            "open_positions": len(position_info["positions"]),
            "balance": position_info["balance"],
        }

    async def resume_trading(self, agent_id: str) -> dict:
        if agent_id not in self.active_positions:
            return {"error": "Agent not actively trading"}
        position_info = self.active_positions[agent_id]
        if not position_info.get("paused", False):
            return {"error": "Agent not paused", "agent_id": agent_id}
        position_info["paused"] = False
        paused_at = position_info.pop("paused_at", None)
        pause_duration = 0.0
        if paused_at:
            pause_duration = (datetime.now(UTC) - paused_at).total_seconds()
        logger.info("Resumed trading for agent %s (paused %.0fs)", agent_id[:8], pause_duration)
        return {
            "status": "resumed",
            "agent_id": agent_id,
            "pause_duration_seconds": pause_duration,
        }

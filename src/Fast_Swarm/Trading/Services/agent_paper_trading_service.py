"""
Agent Paper Trading Service - Direct agent -> paper trading bridge for MVP.

This service bypasses the coach/trio system and allows a single agent
to paper trade directly against live market data.

Flow:
1. Agent evaluates market conditions using its patterns
2. Agent generates a signal (buy/sell/hold)
3. Service executes paper trade at current market price
4. Trade is recorded to LiveTradeUnified table

This is the MVP path: Pattern -> Agent -> Paper Trade -> (later) Live Trade
The full path (Coach -> Trio -> Vote) is added post-MVP.

State Persistence:
- Sessions persisted to paper_trading_sessions table (survives restarts)
- Open positions restored from LiveTradeUnified on startup
- Balance/PnL recalculated from trade history
"""

import json
import logging
import uuid
from datetime import UTC, datetime
from decimal import Decimal

from sqlalchemy import Column, DateTime
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import Field, SQLModel, select

# Import validators for paper trading safety
from Fast_Swarm.Validation.paper_trading_validator import (
    validate_kelly_fraction,
)

from ...Agents.Models.agent_models import Agent, AgentLiveStatus
from ...Infrastructure.Models.exchange_models import LiveTradeUnified
from ..halt_state import is_halted

logger = logging.getLogger(__name__)


class PaperTradingSession(SQLModel, table=True):
    """Persists paper trading session state across restarts."""

    __tablename__ = "paper_trading_sessions"
    __table_args__ = ({"extend_existing": True},)

    id: int | None = Field(default=None, primary_key=True)
    agent_id: str = Field(unique=True, index=True)
    agent_name: str = ""
    initial_balance: float = 10000.0
    current_balance: float = 10000.0
    symbols: str = "[]"  # JSON list
    trades_count: int = 0
    total_pnl: float = 0.0
    paused: bool = False
    peak_balance: float | None = None
    started_at: datetime | None = Field(default=None, sa_column=Column(DateTime(timezone=True)))
    updated_at: datetime | None = Field(default=None, sa_column=Column(DateTime(timezone=True)))


class AgentPaperTradingService:
    """
    Direct agent -> paper trading bridge.

    For MVP: One agent trades directly without coach/trio overhead.

    Circuit breaker: Auto-stops agent if drawdown exceeds MAX_DRAWDOWN_PCT.
    State persistence: Sessions survive container restarts via DB.
    """

    MAX_DRAWDOWN_PCT = 25.0  # Kill switch: stop trading if drawdown > 25%
    # NOTE: This is absolute drawdown. In a bear market, agents that outperform
    # buy-and-hold may still hit this. TODO: Track benchmark drawdown and compare
    # agent drawdown relative to benchmark (alpha drawdown) instead of absolute.

    def __init__(self):
        self.active_positions: dict[str, dict] = {}  # agent_id -> position info
        self._peak_balances: dict[str, float] = {}  # agent_id -> highest balance seen
        self._restored = False  # Track if we've restored from DB

    def _check_circuit_breaker(self, agent_id: str, current_balance: float, initial_balance: float) -> bool:
        """
        Check if agent has exceeded max drawdown. Returns True if trading should stop.

        Tracks peak balance and calculates drawdown from peak.
        """
        peak = self._peak_balances.get(agent_id, initial_balance)
        if current_balance > peak:
            self._peak_balances[agent_id] = current_balance
            peak = current_balance

        if peak > 0:
            drawdown_pct = ((peak - current_balance) / peak) * 100
            if drawdown_pct >= self.MAX_DRAWDOWN_PCT:
                print(
                    f"[CIRCUIT BREAKER] Agent {agent_id}: drawdown {drawdown_pct:.1f}% >= {self.MAX_DRAWDOWN_PCT}% "
                    f"(balance: ${current_balance:.2f}, peak: ${peak:.2f}). STOPPING."
                )
                return True
        return False

    async def restore_sessions(self, session: AsyncSession) -> int:
        """
        Restore paper trading sessions from DB after restart.

        Rebuilds active_positions from PaperTradingSession rows and
        reloads open positions from LiveTradeUnified.
        Returns number of sessions restored.
        """
        if self._restored:
            return 0

        try:
            # Ensure table exists
            from ...Database import get_async_engine

            async with get_async_engine().begin() as conn:
                await conn.run_sync(PaperTradingSession.metadata.create_all)

            # Load all active sessions
            result = await session.exec(select(PaperTradingSession))
            sessions = result.all()

            restored = 0
            for s in sessions:
                symbols = json.loads(s.symbols) if s.symbols else ["BTC-USDT"]

                self.active_positions[s.agent_id] = {
                    "agent_id": s.agent_id,
                    "agent_name": s.agent_name,
                    "balance": s.current_balance,
                    "symbols": symbols,
                    "positions": {},
                    "started_at": s.started_at or datetime.now(UTC),
                    "trades_count": s.trades_count,
                    "total_pnl": s.total_pnl,
                    "paused": s.paused,
                }

                # Restore open positions from LiveTradeUnified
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

                # Restore peak balance for circuit breaker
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

    async def _persist_session(self, session: AsyncSession, agent_id: str) -> None:
        """Persist current session state to DB."""
        if agent_id not in self.active_positions:
            return

        info = self.active_positions[agent_id]
        now = datetime.now(UTC)

        try:
            result = await session.exec(select(PaperTradingSession).where(PaperTradingSession.agent_id == agent_id))
            existing = result.first()

            if existing:
                existing.current_balance = info["balance"]
                existing.trades_count = info["trades_count"]
                existing.total_pnl = info["total_pnl"]
                existing.paused = info.get("paused", False)
                existing.symbols = json.dumps(info["symbols"])
                existing.peak_balance = self._peak_balances.get(agent_id, info["balance"])
                existing.updated_at = now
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

    async def _remove_session(self, session: AsyncSession, agent_id: str) -> None:
        """Remove a session from DB (on stop)."""
        try:
            result = await session.exec(select(PaperTradingSession).where(PaperTradingSession.agent_id == agent_id))
            existing = result.first()
            if existing:
                await session.delete(existing)
                await session.commit()
        except Exception as e:
            logger.warning("Failed to remove session for %s: %s", agent_id[:8], e)

    async def start_paper_trading(
        self,
        session: AsyncSession,
        agent_id: str,
        symbols: list[str] | None = None,
        initial_balance: float = 10000.0,
        bypass_crucible_check: bool = False,
    ) -> dict:
        """
        Start paper trading for an agent.

        CRUCIBLE GATE: By default, only agents that have passed the Crucible
        (status='completed' in crucible_entries with fitness >= threshold)
        are allowed to paper trade. Set bypass_crucible_check=True for
        testing or manual override.

        Args:
            session: Database session
            agent_id: Agent to start trading
            symbols: Symbols to trade (default: BTC-USDT)
            initial_balance: Starting paper balance
            bypass_crucible_check: Skip crucible graduation check (testing only)

        Returns:
            Status dict with agent info
        """
        # Get agent
        result = await session.exec(select(Agent).where(Agent.agent_id == agent_id))
        agent = result.first()

        if not agent:
            return {"error": "Agent not found", "agent_id": agent_id}

        if agent.status != "active":
            return {"error": "Agent not active", "status": agent.status}

        # Crucible graduation gate
        if not bypass_crucible_check:
            from ...System.Models.crucible_models import CrucibleEntry

            crucible_result = await session.exec(
                select(CrucibleEntry)
                .where(CrucibleEntry.agent_id == agent_id)
                .where(CrucibleEntry.status == "completed")
                .order_by(CrucibleEntry.completed_at.desc())
            )
            crucible_entry = crucible_result.first()

            if not crucible_entry:
                return {"error": "Agent has not passed Crucible", "agent_id": agent_id}

            GRADUATION_THRESHOLD = 40.0
            if not crucible_entry.overall_fitness or crucible_entry.overall_fitness < GRADUATION_THRESHOLD:
                return {
                    "error": f"Agent Crucible fitness ({crucible_entry.overall_fitness}) below threshold ({GRADUATION_THRESHOLD})",
                    "agent_id": agent_id,
                }

            # PROMO-2: full re-validation against current population rankings.
            # Runs after the cheap Crucible lookup so we only hit the ranking
            # queries when the Crucible gate has already passed.
            from ...Agents.Services.regime_ranking_service import get_regime_ranking
            from ...Validation.promotion_validator import validate_promotion_eligibility

            overall_result = await session.execute(
                select(Agent).where(Agent.is_active).order_by(Agent.fitness_score.desc())
            )
            overall_ranking = overall_result.scalars().all()
            regime_rankings = await get_regime_ranking().rank_agents_by_regime(session)

            is_valid, reason = validate_promotion_eligibility(
                agent=agent.model_dump(),
                ranking=[a.model_dump() for a in overall_ranking],
                regime_rankings={r: [a.model_dump() for a in rs] for r, rs in regime_rankings.items()},
            )
            if not is_valid:
                return {"error": f"Promotion validation failed: {reason}", "agent_id": agent_id}

        # PROMO-1: atomically record promotion in the agent row before updating
        # in-memory state, so a crash between the two leaves a consistent audit
        # trail (live_status=paper_trading means the agent was promoted).
        agent.live_status = AgentLiveStatus.PAPER_TRADING
        session.add(agent)
        await session.flush()

        symbols = symbols or ["BTC-USDT"]

        # Initialize position tracking
        self.active_positions[agent_id] = {
            "agent_id": agent_id,
            "agent_name": agent.name,
            "balance": initial_balance,
            "symbols": symbols,
            "positions": {},  # symbol -> position
            "started_at": datetime.now(UTC),
            "trades_count": 0,
            "total_pnl": 0.0,
        }

        logger.info(
            "Started paper trading for agent %s (%s) with $%.2f on %s",
            agent_id[:8],
            agent.name,
            initial_balance,
            symbols,
        )

        # Persist to DB so session survives restarts
        await self._persist_session(session, agent_id)

        return {
            "status": "started",
            "agent_id": agent_id,
            "agent_name": agent.name,
            "balance": initial_balance,
            "symbols": symbols,
        }

    async def stop_paper_trading(self, session: AsyncSession, agent_id: str) -> dict:
        """Stop paper trading for an agent."""
        if agent_id not in self.active_positions:
            return {"error": "Agent not actively trading", "agent_id": agent_id}

        # Remove from DB
        await self._remove_session(session, agent_id)

        # PROMO-1: revert live_status so the agent re-enters the promotion queue
        # (best-effort — do not fail stop on DB error).
        try:
            result = await session.exec(select(Agent).where(Agent.agent_id == agent_id))
            agent = result.first()
            if agent:
                agent.live_status = AgentLiveStatus.BACKTEST
                session.add(agent)
                await session.commit()
        except Exception as exc:
            logger.warning("Could not revert live_status for %s: %s", agent_id[:8], exc)

        position_info = self.active_positions.pop(agent_id)
        duration = datetime.now(UTC) - position_info["started_at"]

        return {
            "status": "stopped",
            "agent_id": agent_id,
            "duration_seconds": duration.total_seconds(),
            "trades_count": position_info["trades_count"],
            "total_pnl": position_info["total_pnl"],
            "final_balance": position_info["balance"],
        }

    async def evaluate_and_trade(
        self,
        session: AsyncSession,
        agent_id: str,
        symbol: str,
        current_price: float,
        candle_data: dict,
        regime: str = "unknown",
    ) -> dict | None:
        """
        Evaluate market conditions and potentially execute a paper trade.

        Args:
            session: Database session
            agent_id: Agent making the decision
            symbol: Trading symbol
            current_price: Current market price
            candle_data: OHLCV + indicators for pattern matching
            regime: Current market regime

        Returns:
            Trade info if a trade was executed, None otherwise
        """
        # RISK-2: synchronous panic flag — checked before any async work.
        if is_halted():
            return None

        if agent_id not in self.active_positions:
            return None

        # Get agent
        result = await session.exec(select(Agent).where(Agent.agent_id == agent_id))
        agent = result.first()

        if not agent or not agent.assigned_patterns:
            return None

        position_info = self.active_positions[agent_id]

        # =================================================================
        # Circuit Breaker Check - drawdown kill switch
        # If drawdown exceeds MAX_DRAWDOWN_PCT, stop the agent entirely
        # and persist the removal to the DB so it doesn't restart.
        # =================================================================
        initial_balance = 10000.0  # Default; try to get from DB session record
        try:
            cb_result = await session.exec(select(PaperTradingSession).where(PaperTradingSession.agent_id == agent_id))
            cb_record = cb_result.first()
            if cb_record:
                initial_balance = cb_record.initial_balance
        except Exception:
            pass

        if self._check_circuit_breaker(agent_id, position_info["balance"], initial_balance):
            logger.warning(
                "Circuit breaker tripped for agent %s — removing from DB and active positions",
                agent_id[:8],
            )
            # Persist removal to DB so session doesn't resurrect on restart
            await self._remove_session(session, agent_id)
            # Remove from in-memory state
            self.active_positions.pop(agent_id, None)
            self._peak_balances.pop(agent_id, None)
            return {"action": "circuit_breaker", "agent_id": agent_id, "balance": position_info["balance"]}

        current_position = position_info["positions"].get(symbol)

        # =================================================================
        # Bear Protection Check - VETO POWER
        # If defensive_trigger is active, block new positions and may force exit
        # =================================================================
        defensive_trigger = candle_data.get("defensive_trigger")
        if defensive_trigger == 1:
            logger.warning(
                "BEAR PROTECTION: Blocking trade for %s - defensive_trigger active (acc=%.2f, adx_jerk=%.2f)",
                symbol,
                candle_data.get("close_acceleration_zscore", 0),
                candle_data.get("adx_14_jerk_zscore", 0),
            )
            # If we have an open position during defensive trigger, force close
            # EXCEPT: BTC positions -- hold through any market condition
            if current_position is not None:
                _sym_upper = symbol.upper()
                _is_btc = (
                    _sym_upper in {"BTC", "BTC-USD", "BTCUSDT", "BTCUSD"}
                    or _sym_upper.replace("-USD", "").replace("USDT", "").replace("USD", "") == "BTC"
                )
                if not _is_btc:
                    logger.warning("BEAR PROTECTION: Force closing position for %s", symbol)
                    return await self._close_position(session, agent, symbol, current_price, candle_data, "defensive")
            # Block new positions during defensive mode
            return None

        # Inject sentiment + regime data into candle_data for pattern evaluation
        try:
            from Fast_Swarm.Infrastructure.Services.sentiment_service import SentimentService

            sentiment = SentimentService()
            fg = await sentiment.get_fear_greed_current(session)
            if fg:
                candle_data["fear_greed"] = fg.value
                candle_data["fear_greed_class"] = fg.classification
        except Exception:
            pass  # Sentiment is optional

        # Auto-detect market regime from current indicators
        try:
            from Fast_Swarm.local_agents.trading_utilities.pattern_matching import classify_regime

            # Derive missing regime inputs from available indicators
            # return_10/return_20: approximate from price vs MA percentages
            if "return_10" not in candle_data:
                pve9 = candle_data.get("price_vs_ema_9_pct")
                if pve9 is not None:
                    candle_data["return_10"] = pve9  # Short-term momentum proxy
            if "return_20" not in candle_data:
                pve21 = candle_data.get("price_vs_ema_21_pct")
                if pve21 is not None:
                    candle_data["return_20"] = pve21  # Medium-term momentum proxy

            # volatility_percentile: derive from NATR (0-100 scale approx)
            if "volatility_percentile" not in candle_data:
                natr = candle_data.get("natr_14")
                if natr is not None:
                    # NATR < 1 = very low vol (~10th pctile), > 5 = very high (~90th)
                    candle_data["volatility_percentile"] = min(100, max(0, natr * 15))

            detected_regime = classify_regime(candle_data)
            candle_data["regime"] = detected_regime
            if regime == "unknown":
                regime = detected_regime
        except Exception:
            pass

        # Evaluate patterns — thread through actual position state so the
        # matcher doesn't emit "close" when nothing is open.
        signal = await self._evaluate_patterns(agent, candle_data, has_position=current_position is not None)

        if signal == "hold" and current_position is not None:
            # Accumulation assets: BTC never force-closed, ETH/SOL only on
            # large drawdown (50%) or if signal says sell. No fallback TP/SL/time.
            symbol_upper = symbol.upper()
            is_btc = (
                symbol_upper in {"BTC", "BTC-USD", "BTCUSDT", "BTCUSD"}
                or symbol_upper.replace("-USD", "").replace("USDT", "").replace("USD", "") == "BTC"
            )
            is_eth_sol = not is_btc and (
                symbol_upper in {"ETH", "SOL", "ETH-USD", "SOL-USD", "ETHUSDT", "SOLUSDT", "ETHUSD", "SOLUSD"}
                or symbol_upper.replace("-USD", "").replace("USDT", "").replace("USD", "") in {"ETH", "SOL"}
            )

            if is_btc:
                pass  # BTC: hold forever, patient capital, no fallback exits
            elif is_eth_sol:
                # ETH/SOL: only force-close on large drawdown (>50%)
                entry_price = current_position.get("entry_price", 0)
                if entry_price and entry_price > 0:
                    side = current_position.get("side", "long")
                    if side == "long":
                        unrealized_pnl = (current_price - entry_price) / entry_price
                    else:
                        unrealized_pnl = (entry_price - current_price) / entry_price
                    if unrealized_pnl <= -0.50:
                        logger.warning(
                            "ETH/SOL accumulation max drawdown hit for %s (%.1f%%), closing to BTC",
                            symbol,
                            unrealized_pnl * 100,
                        )
                        return await self._close_position(
                            session, agent, symbol, current_price, candle_data, "accumulation_max_dd"
                        )
                # No fallback TP, SL, or time exit for ETH/SOL
            else:
                # Non-accumulation assets: normal fallback exits + trailing stop
                entry_price = current_position.get("entry_price", 0)
                if entry_price and entry_price > 0:
                    side = current_position.get("side", "long")
                    if side == "long":
                        unrealized_pnl = (current_price - entry_price) / entry_price
                    else:
                        unrealized_pnl = (entry_price - current_price) / entry_price

                    # Trailing stop: 2% trail from peak unrealized profit
                    peak_pnl = current_position.get("peak_pnl", 0)
                    if unrealized_pnl > peak_pnl:
                        current_position["peak_pnl"] = unrealized_pnl
                        peak_pnl = unrealized_pnl

                    if peak_pnl > 0.02 and unrealized_pnl < (peak_pnl - 0.02):
                        logger.info(
                            "Trailing stop hit for %s (peak=%.1f%%, current=%.1f%%)",
                            symbol,
                            peak_pnl * 100,
                            unrealized_pnl * 100,
                        )
                        return await self._close_position(
                            session, agent, symbol, current_price, candle_data, "trailing_stop"
                        )

                    if unrealized_pnl >= 0.05:
                        logger.info(
                            "Fallback TP hit for %s (%.1f%% gain), closing",
                            symbol,
                            unrealized_pnl * 100,
                        )
                        return await self._close_position(
                            session, agent, symbol, current_price, candle_data, "fallback_tp"
                        )
                    elif unrealized_pnl <= -0.03:
                        logger.info(
                            "Fallback SL hit for %s (%.1f%% loss), closing",
                            symbol,
                            unrealized_pnl * 100,
                        )
                        return await self._close_position(
                            session, agent, symbol, current_price, candle_data, "fallback_sl"
                        )

                entry_time = current_position.get("entry_time")
                if entry_time:
                    age_hours = (datetime.now(UTC) - entry_time).total_seconds() / 3600
                    if age_hours > 24:
                        logger.info(
                            "Fallback time exit for %s (%.1fh old), closing",
                            symbol,
                            age_hours,
                        )
                        return await self._close_position(
                            session, agent, symbol, current_price, candle_data, "fallback_time"
                        )

        if signal == "hold":
            return None

        # Determine action
        if current_position is None and signal in ("buy", "long"):
            return await self._open_position(session, agent, symbol, "long", current_price, candle_data, regime)
        elif current_position is None and signal in ("sell", "short"):
            return await self._open_position(session, agent, symbol, "short", current_price, candle_data, regime)
        elif current_position is not None and signal == "close":
            return await self._close_position(session, agent, symbol, current_price, candle_data, regime)

        return None

    @staticmethod
    def _get_first_pattern_id(agent: Agent) -> str | None:
        """Extract the first pattern_id string from assigned_patterns (any format)."""
        ap = agent.assigned_patterns
        if not ap:
            return None
        if isinstance(ap, list):
            for p in ap:
                if isinstance(p, dict) and "pattern_id" in p:
                    return p["pattern_id"]
        elif isinstance(ap, dict):
            for key, value in ap.items():
                if isinstance(value, list):
                    for p in value:
                        if isinstance(p, dict) and "pattern_id" in p:
                            return p["pattern_id"]
                elif isinstance(value, dict) and "pattern_id" in value:
                    return value["pattern_id"]
                elif isinstance(key, str) and len(key) > 8:
                    return key  # Legacy format: key IS the pattern_id
        return None

    async def _evaluate_patterns(
        self,
        agent: Agent,
        candle_data: dict,
        has_position: bool = True,
    ) -> str:
        """
        Evaluate agent's patterns against current market data.

        Uses PatternMatcher.evaluate_conditions() to check each pattern's
        entry/exit conditions against candle indicator values. Weighted
        majority vote determines the signal.

        Args:
            agent: Agent whose patterns to evaluate.
            candle_data: Indicator + price dict for the current bar.
            has_position: True when the agent has an open position.
                When False, exit_conditions are NOT evaluated (no position
                to close), so the signal can only be "buy", "sell", or
                "hold". Callers aware of position state should pass the
                actual value; the default True preserves pre-kwarg
                behavior for callers that don't.

        Returns: "buy", "sell", "close", or "hold"
        """
        if not agent.assigned_patterns:
            return "hold"

        try:
            from Fast_Swarm.local_agents.backtest.pattern_matcher import evaluate_conditions
        except ImportError:
            logger.warning("PatternMatcher not available - returning hold")
            return "hold"

        buy_votes = 0.0
        sell_votes = 0.0
        close_votes = 0.0

        # Multi-timeframe confidence: for each base indicator, check ALL timeframe
        # versions. If rsi_14 < 30 matches on 1m AND rsi_14_1h also < 30, that's
        # higher confidence than matching on 1m alone.
        # The base indicator value stays as-is (fastest TF), but we count how many
        # TFs agree and boost confidence accordingly.
        TF_SUFFIXES = ["_1m", "_5m", "_15m", "_1h", "_4h", "_1d"]
        tf_agreement = {}
        for key, val in candle_data.items():
            # Skip TF-suffixed keys and non-indicator keys
            if any(key.endswith(s) for s in TF_SUFFIXES):
                continue
            if key in ("time", "exchange", "symbol", "timeframe", "open", "high", "low", "close", "volume"):
                continue
            if val is None:
                continue
            # Count how many TFs have this indicator with same sign/direction
            agree = 0
            total_tf = 0
            for suffix in TF_SUFFIXES:
                tf_val = candle_data.get(f"{key}{suffix}")
                if tf_val is not None:
                    total_tf += 1
                    # "Agreement" = same sign (both positive or both negative)
                    try:
                        if (
                            (float(val) > 0 and float(tf_val) > 0)
                            or (float(val) < 0 and float(tf_val) < 0)
                            or (float(val) == 0 and float(tf_val) == 0)
                        ):
                            agree += 1
                    except (ValueError, TypeError):
                        pass
            if total_tf > 0:
                tf_agreement[key] = agree / total_tf  # 0.0 = no agreement, 1.0 = all TFs agree

        # Overall multi-TF confidence multiplier
        if tf_agreement:
            avg_agreement = sum(tf_agreement.values()) / len(tf_agreement)
            htf_bias = 0.5 + avg_agreement  # 0.5 (no agreement) to 1.5 (full agreement)
        else:
            htf_bias = 1.0

        # Flatten assigned_patterns: supports all formats
        # Format A (legacy dict): {pattern_id: {entry_conditions, ...}}
        # Format B (nested dict): {"base": [{pattern_id, ...}, ...]}
        # Format C (flat list): [{pattern_id, entry_conditions, ...}, ...]
        patterns_flat = []
        ap = agent.assigned_patterns
        if isinstance(ap, list):
            # Format C: direct list of pattern dicts
            for p in ap:
                if isinstance(p, dict):
                    patterns_flat.append(p)
        elif isinstance(ap, dict):
            for key, value in ap.items():
                if isinstance(value, list):
                    # Format B: "base" or "situational" → list of pattern dicts
                    for p in value:
                        if isinstance(p, dict):
                            patterns_flat.append(p)
                elif isinstance(value, dict):
                    # Format A: pattern_id → pattern data
                    value["_pattern_id"] = key
                    patterns_flat.append(value)

        for pattern_data in patterns_flat:
            pattern_id = pattern_data.get("pattern_id", pattern_data.get("_pattern_id", "unknown"))
            weight = pattern_data.get("weight", (agent.pattern_weights or {}).get(pattern_id, 1.0))

            entry_conditions = pattern_data.get("entry_conditions", {})
            exit_conditions = pattern_data.get("exit_conditions", {})
            direction = pattern_data.get("direction", "long")

            # Weighted confidence sum: each condition contributes 1/N scaled by
            # logarithmic depth past threshold. Total must exceed 0.3 to trigger.
            _PAPER_MATCH_THRESHOLD = 0.6

            if entry_conditions:
                try:
                    entry_result = evaluate_conditions(
                        entry_conditions,
                        candle_data,
                        match_threshold=_PAPER_MATCH_THRESHOLD,
                    )
                    if entry_result.matched:
                        if direction == "long":
                            buy_votes += weight * entry_result.confidence * htf_bias
                        else:
                            sell_votes += weight * entry_result.confidence * htf_bias
                except Exception as e:
                    logger.debug("Entry eval error for pattern %s: %s", pattern_id, e)

            if exit_conditions and has_position:
                try:
                    exit_result = evaluate_conditions(
                        exit_conditions,
                        candle_data,
                        match_threshold=_PAPER_MATCH_THRESHOLD,
                    )
                    if exit_result.matched:
                        close_votes += weight * exit_result.confidence
                except Exception as e:
                    logger.debug("Exit eval error for pattern %s: %s", pattern_id, e)

        if close_votes > 0.5:
            return "close"

        total_entry_votes = buy_votes + sell_votes
        if total_entry_votes == 0:
            return "hold"

        if buy_votes > sell_votes * 1.5 and buy_votes >= 0.5:
            return "buy"
        elif sell_votes > buy_votes * 1.5 and sell_votes >= 0.5:
            return "sell"

        return "hold"

    MAX_CONCURRENT_POSITIONS = 5  # Portfolio-level position limit

    async def _open_position(
        self,
        session: AsyncSession,
        agent: Agent,
        symbol: str,
        side: str,
        price: float,
        candle_data: dict,
        regime: str,
    ) -> dict:
        """Open a new paper position."""
        position_info = self.active_positions[agent.agent_id]

        # Portfolio-level position limit
        open_count = len(position_info.get("positions", {}))
        if open_count >= self.MAX_CONCURRENT_POSITIONS:
            logger.info(
                "Position limit reached for agent %s (%d/%d), skipping %s",
                agent.agent_id[:8],
                open_count,
                self.MAX_CONCURRENT_POSITIONS,
                symbol,
            )
            return {"status": "skipped", "reason": "position_limit"}

        # Adaptive position sizing: Kelly fraction scaled by volatility
        # High volatility → smaller position, low volatility → larger position
        kelly_fraction = (
            agent.kelly_fraction
            if agent.kelly_fraction is not None and agent.kelly_fraction > 0
            else (agent.traits or {}).get("kelly_fraction", 0.1)
        )
        vol_scale = 1.0
        atr_pct = candle_data.get("atr_14_pct") or candle_data.get("atr_pct")
        if atr_pct and atr_pct > 0:
            # Normal ATR ~2-3%, scale down if >4%, scale up if <1.5%
            vol_scale = min(1.5, max(0.3, 2.5 / atr_pct))
        adjusted_kelly = kelly_fraction * vol_scale
        # Cap at 25% of balance per position
        adjusted_kelly = min(0.25, adjusted_kelly)

        # Validate Kelly fraction before using it
        is_kelly_valid, kelly_error, kelly_validated = validate_kelly_fraction(adjusted_kelly, position_info["balance"])
        if not is_kelly_valid:
            logger.error(f"[AgentPaperTrading] Invalid Kelly: {kelly_error}")
            adjusted_kelly = kelly_validated

        position_size_usd = position_info["balance"] * adjusted_kelly

        if price <= 0:
            print(f"[PaperTrading] Skipping trade for agent {agent.agent_id}: invalid price {price}")
            return None

        size = position_size_usd / price

        trade_id = str(uuid.uuid4())

        # Create trade record
        trade = LiveTradeUnified(
            trade_id=trade_id,
            source="paper",
            agent_id=agent.agent_id,
            agent_name=agent.name,
            pattern_id=self._get_first_pattern_id(agent),
            exchange="paper",
            venue_type="paper",
            symbol=symbol,
            side=side,
            entry_time=datetime.now(UTC),
            entry_price=Decimal(str(price)),
            requested_price=Decimal(str(price)),
            size=Decimal(str(size)),
            size_usd=Decimal(str(position_size_usd)),
            status="open",
            order_type="market",
            regime=regime,
            trading_mode="mvp_direct",
            created_at=datetime.now(UTC),
        )

        session.add(trade)
        await session.commit()
        await session.refresh(trade)

        # Track position locally
        position_info["positions"][symbol] = {
            "trade_id": trade_id,
            "side": side,
            "entry_price": price,
            "size": size,
            "size_usd": position_size_usd,
            "entry_time": datetime.now(UTC),
        }

        position_info["trades_count"] += 1

        # Persist updated state
        await self._persist_session(session, agent.agent_id)

        logger.info(
            "Agent %s opened %s %s @ %.2f (size: %.4f, $%.2f)",
            agent.agent_id[:8],
            side,
            symbol,
            price,
            size,
            position_size_usd,
        )

        return {
            "action": "open",
            "trade_id": trade_id,
            "symbol": symbol,
            "side": side,
            "price": price,
            "size": size,
            "size_usd": position_size_usd,
        }

    async def _close_position(
        self,
        session: AsyncSession,
        agent: Agent,
        symbol: str,
        price: float,
        candle_data: dict,
        regime: str,
    ) -> dict:
        """Close an existing paper position."""
        position_info = self.active_positions[agent.agent_id]
        position = position_info["positions"].get(symbol)

        if not position:
            return {"error": "No position to close", "symbol": symbol}

        # Calculate P&L
        entry_price = position["entry_price"]
        position["size"]
        side = position["side"]

        # RISK-7: use shared CostModel so paper and live use identical fee assumptions.
        from ..costs import CRYPTO_COM

        TOTAL_COST_PCT = CRYPTO_COM.assumed_round_trip_pct(symbol)

        if side == "long":
            pnl_pct = (price - entry_price) / entry_price - TOTAL_COST_PCT
        else:  # short
            pnl_pct = (entry_price - price) / entry_price - TOTAL_COST_PCT

        pnl_usd = position["size_usd"] * pnl_pct
        duration = (datetime.now(UTC) - position["entry_time"]).total_seconds()

        # Update trade record
        result = await session.exec(select(LiveTradeUnified).where(LiveTradeUnified.trade_id == position["trade_id"]))
        trade = result.first()

        if trade:
            trade.exit_time = datetime.now(UTC)
            trade.exit_price = Decimal(str(price))
            trade.pnl_pct = pnl_pct * 100  # Store as percentage
            trade.pnl_usd = Decimal(str(pnl_usd))
            trade.realized_pnl = Decimal(str(pnl_usd))
            trade.duration_seconds = int(duration)
            trade.status = "closed"
            trade.exit_reason = "signal"
            trade.updated_at = datetime.now(UTC)

            session.add(trade)
            await session.commit()

        # Update local tracking
        position_info["balance"] += pnl_usd
        position_info["total_pnl"] += pnl_usd
        del position_info["positions"][symbol]

        # Persist updated state
        await self._persist_session(session, agent.agent_id)

        logger.info(
            "Agent %s closed %s %s @ %.2f (P&L: %.2f%%, $%.2f)",
            agent.agent_id[:8],
            side,
            symbol,
            price,
            pnl_pct * 100,
            pnl_usd,
        )

        return {
            "action": "close",
            "trade_id": position["trade_id"],
            "symbol": symbol,
            "side": side,
            "entry_price": entry_price,
            "exit_price": price,
            "pnl_pct": pnl_pct * 100,
            "pnl_usd": pnl_usd,
            "duration_seconds": duration,
        }

    async def get_active_agents(self) -> list[dict]:
        """Get all agents currently paper trading."""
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
        """Get current positions for an agent."""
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

    async def force_close_position(
        self,
        session: AsyncSession,
        agent_id: str,
        symbol: str,
        current_price: float,
    ) -> dict:
        """
        Force close a position (user override).

        Args:
            session: Database session
            agent_id: Agent ID
            symbol: Symbol to close
            current_price: Current market price

        Returns:
            Close result
        """
        if agent_id not in self.active_positions:
            return {"error": "Agent not actively trading"}

        result = await session.exec(select(Agent).where(Agent.agent_id == agent_id))
        agent = result.first()

        if not agent:
            return {"error": "Agent not found"}

        return await self._close_position(session, agent, symbol, current_price, {}, "manual_override")

    async def pause_trading(self, agent_id: str) -> dict:
        """
        Pause trading for an agent (keeps positions, stops new trades).

        Args:
            agent_id: Agent to pause

        Returns:
            Status dict
        """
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
        """
        Resume trading for a paused agent.

        Args:
            agent_id: Agent to resume

        Returns:
            Status dict
        """
        if agent_id not in self.active_positions:
            return {"error": "Agent not actively trading"}

        position_info = self.active_positions[agent_id]

        if not position_info.get("paused", False):
            return {"error": "Agent not paused", "agent_id": agent_id}

        position_info["paused"] = False
        paused_at = position_info.pop("paused_at", None)
        pause_duration = 0
        if paused_at:
            pause_duration = (datetime.now(UTC) - paused_at).total_seconds()

        logger.info("Resumed trading for agent %s (paused %.0fs)", agent_id[:8], pause_duration)

        return {
            "status": "resumed",
            "agent_id": agent_id,
            "pause_duration_seconds": pause_duration,
        }

    async def close_all_positions(
        self,
        session: AsyncSession,
        agent_id: str,
        current_prices: dict[str, float],
    ) -> dict:
        """
        Close all positions for an agent (emergency exit).

        Args:
            session: Database session
            agent_id: Agent ID
            current_prices: Dict of symbol -> current price

        Returns:
            Summary of closed positions
        """
        if agent_id not in self.active_positions:
            return {"error": "Agent not actively trading"}

        result = await session.exec(select(Agent).where(Agent.agent_id == agent_id))
        agent = result.first()

        if not agent:
            return {"error": "Agent not found"}

        position_info = self.active_positions[agent_id]
        positions_to_close = list(position_info["positions"].keys())

        if not positions_to_close:
            return {
                "status": "no_positions",
                "agent_id": agent_id,
                "message": "No open positions to close",
            }

        closed = []
        errors = []

        for symbol in positions_to_close:
            price = current_prices.get(symbol)
            if price is None:
                errors.append({"symbol": symbol, "error": "No price provided"})
                continue

            close_result = await self._close_position(session, agent, symbol, price, {}, "close_all_override")

            if "error" in close_result:
                errors.append({"symbol": symbol, "error": close_result["error"]})
            else:
                closed.append(close_result)

        total_pnl = sum(c.get("pnl_usd", 0) for c in closed)

        logger.info(
            "Closed all positions for agent %s: %d closed, %d errors, P&L: $%.2f",
            agent_id[:8],
            len(closed),
            len(errors),
            total_pnl,
        )

        return {
            "status": "closed_all",
            "agent_id": agent_id,
            "positions_closed": len(closed),
            "total_pnl_usd": total_pnl,
            "closed": closed,
            "errors": errors if errors else None,
        }

    def get_all_active_agents(self) -> dict[str, dict]:
        """Get all active paper trading agents (sync, for background loop)."""
        return self.active_positions

    def is_paused(self, agent_id: str) -> bool:
        """Check if an agent is paused."""
        if agent_id not in self.active_positions:
            return False
        return self.active_positions[agent_id].get("paused", False)


# Module-level singleton for use in Main.py background loop
paper_trading_service = AgentPaperTradingService()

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

Collaborators:
- PaperTradingStateManager  -- owns active_positions / peak_balances / DB persistence
- check_promotion_gate       -- Crucible + PROMO-2 eligibility check
"""

import asyncio
import logging
import uuid
from datetime import UTC, datetime
from decimal import Decimal

from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

# Import validators for paper trading safety
from Fast_Swarm.Constants.trading_rules import PATTERN_MATCH_THRESHOLD
from Fast_Swarm.Validation.paper_trading_validator import (
    validate_kelly_fraction,
)

# Bear protection regime multipliers — must match backtest engine constants
# (local_agents/backtest/engine.py _BP_MAX_NEUTRAL / _BP_MAX_AGGRESSIVE).
_BP_MULT_NEUTRAL = 0.65
_BP_MULT_AGGRESSIVE = 0.90
# Thresholds match engine _BP_VEL_AGG / _BP_ACC_AGG
_BP_VEL_AGG_THRESHOLD = -0.5
_BP_ACC_AGG_THRESHOLD = 1.5


def _bear_protection_mult(candle_data: dict) -> float:
    """Return the bear-protection regime position multiplier for this bar.

    Mirrors _compute_bear_regime_arr in local_agents/backtest/engine.py:
      AGGRESSIVE (0.90): vel_z < -0.5 AND acc_z > 1.5
      NEUTRAL    (0.65): everything else (default)
      DEFENSIVE  (0.00): already vetoed before _open_position is called

    Uses pre-computed z-scores from enriched candle data, so no rolling
    window computation is needed at trade time.
    """
    vel_z = candle_data.get("close_velocity_zscore")
    acc_z = candle_data.get("close_acceleration_zscore")
    if vel_z is not None and acc_z is not None:
        if vel_z < _BP_VEL_AGG_THRESHOLD and acc_z > _BP_ACC_AGG_THRESHOLD:
            return _BP_MULT_AGGRESSIVE
    return _BP_MULT_NEUTRAL

from ...Agents.Models.agent_models import Agent, AgentLiveStatus
from ...Infrastructure.Models.exchange_models import LiveTradeUnified
from ..halt_state import is_halted
from .paper_trading_state_manager import PaperTradingStateManager
from .paper_trading_validator import check_promotion_gate

logger = logging.getLogger(__name__)

_sentiment_service = None


def _get_sentiment_service():
    global _sentiment_service
    if _sentiment_service is None:
        from Fast_Swarm.Infrastructure.Services.sentiment_service import SentimentService
        _sentiment_service = SentimentService()
    return _sentiment_service


def _is_btc(symbol: str) -> bool:
    u = symbol.upper()
    return (
        u in {"BTC", "BTC-USD", "BTCUSDT", "BTCUSD"}
        or u.replace("-USD", "").replace("USDT", "").replace("USD", "") == "BTC"
    )


def _is_eth_sol(symbol: str) -> bool:
    u = symbol.upper()
    return u in {"ETH", "SOL", "ETH-USD", "SOL-USD", "ETHUSDT", "SOLUSDT", "ETHUSD", "SOLUSD"} or u.replace(
        "-USD", ""
    ).replace("USDT", "").replace("USD", "") in {"ETH", "SOL"}


class AgentPaperTradingService:
    """
    Direct agent -> paper trading bridge.

    For MVP: One agent trades directly without coach/trio overhead.

    Circuit breaker: Auto-stops agent if drawdown exceeds MAX_DRAWDOWN_PCT.
    State persistence: Sessions survive container restarts via DB.

    State is managed by PaperTradingStateManager. The active_positions and
    _peak_balances properties delegate to it so existing call-sites are unchanged.
    """

    MAX_DRAWDOWN_PCT = 25.0  # Kill switch: stop trading if drawdown > 25%
    # NOTE: This is absolute drawdown. In a bear market, agents that outperform
    # buy-and-hold may still hit this. TODO: Track benchmark drawdown and compare
    # agent drawdown relative to benchmark (alpha drawdown) instead of absolute.

    MAX_CONCURRENT_POSITIONS = 5  # Portfolio-level position limit

    def __init__(self) -> None:
        self._state = PaperTradingStateManager()
        self._lock = asyncio.Lock()

    # ------------------------------------------------------------------
    # Backward-compat properties — tests and callers access these directly
    # ------------------------------------------------------------------

    @property
    def active_positions(self) -> dict[str, dict]:
        return self._state.active_positions

    @property
    def _peak_balances(self) -> dict[str, float]:
        return self._state._peak_balances

    # ------------------------------------------------------------------
    # State-manager delegation
    # ------------------------------------------------------------------

    def _check_circuit_breaker(self, agent_id: str, current_balance: float, initial_balance: float) -> bool:
        return self._state.check_circuit_breaker(agent_id, current_balance, initial_balance)

    async def restore_sessions(self, session: AsyncSession) -> int:
        return await self._state.restore_sessions(session)

    async def _persist_session(self, session: AsyncSession, agent_id: str) -> None:
        await self._state.persist_session(session, agent_id)

    async def _remove_session(self, session: AsyncSession, agent_id: str) -> None:
        await self._state.remove_session(session, agent_id)

    async def get_active_agents(self) -> list[dict]:
        return await self._state.get_active_agents()

    async def get_agent_positions(self, agent_id: str) -> dict | None:
        return await self._state.get_agent_positions(agent_id)

    def get_all_active_agents(self) -> dict[str, dict]:
        return self._state.get_all_active_agents()

    def clear_all_positions(self) -> None:
        """Clear in-memory open positions for all agents before walk-forward warmup.

        Wipes the positions sub-dict only — session metadata (balance, symbols,
        started_at) is preserved. Does NOT write any DB records; the warmup will
        re-enter and re-exit positions based on historical signals.
        """
        for agent_id, info in self.active_positions.items():
            info["positions"] = {}

    def is_paused(self, agent_id: str) -> bool:
        return self._state.is_paused(agent_id)

    async def pause_trading(self, agent_id: str) -> dict:
        return await self._state.pause_trading(agent_id)

    async def resume_trading(self, agent_id: str) -> dict:
        return await self._state.resume_trading(agent_id)

    # ------------------------------------------------------------------
    # Orchestration methods
    # ------------------------------------------------------------------

    async def start_paper_trading(
        self,
        session: AsyncSession,
        agent_id: str,
        symbols: list[str] | None = None,
        initial_balance: float = 10000.0,
        bypass_crucible_check: bool = False,
    ) -> dict:
        async with self._lock:
            return await self._start_paper_trading_locked(session, agent_id, symbols, initial_balance, bypass_crucible_check)

    async def _start_paper_trading_locked(
        self,
        session: AsyncSession,
        agent_id: str,
        symbols: list[str] | None,
        initial_balance: float,
        bypass_crucible_check: bool,
    ) -> dict:
        result = await session.exec(select(Agent).where(Agent.agent_id == agent_id))
        agent = result.first()

        if not agent:
            return {"error": "Agent not found", "agent_id": agent_id}

        if agent.status != "active":
            return {"error": "Agent not active", "status": agent.status}

        gate_error = await check_promotion_gate(session, agent_id, agent, bypass_crucible_check)
        if gate_error:
            return gate_error

        # PROMO-1: atomically record promotion in the agent row before updating
        # in-memory state, so a crash between the two leaves a consistent audit
        # trail (live_status=paper_trading means the agent was promoted).
        agent.live_status = AgentLiveStatus.PAPER_TRADING
        session.add(agent)
        await session.flush()

        # Asset-selection (flag-gated, default OFF): when no explicit symbols
        # are requested, derive the traded set from the agent's own
        # traits["assets"]; otherwise fall back to the BTC-core default.
        if symbols is None:
            from Fast_Swarm.Config.asset_selection import (
                asset_selection_enabled,
                normalize_asset,
            )

            if asset_selection_enabled():
                agent_assets = (agent.traits or {}).get("assets")
                if agent_assets:
                    symbols = [f"{normalize_asset(a)}-USDT" for a in agent_assets]
        symbols = symbols or ["BTC-USDT"]

        # Initialize position tracking
        self.active_positions[agent_id] = {
            "agent_id": agent_id,
            "agent_name": agent.name,
            "balance": initial_balance,
            "initial_balance": initial_balance,
            "symbols": symbols,
            "positions": {},
            "started_at": datetime.now(UTC),
            "trades_count": 0,
            "total_pnl": 0.0,
            "dominant_role": "generalist",
            "specialist_regime": None,
        }

        logger.info(
            "Started paper trading for agent %s (%s) with $%.2f on %s",
            agent_id[:8],
            agent.name,
            initial_balance,
            symbols,
        )

        await self._persist_session(session, agent_id)

        return {
            "status": "started",
            "agent_id": agent_id,
            "agent_name": agent.name,
            "balance": initial_balance,
            "symbols": symbols,
        }

    async def stop_paper_trading(self, session: AsyncSession, agent_id: str) -> dict:
        """Stop paper trading for an agent.

        If the agent has open positions, enters wind-down mode: the agent
        stays active in memory so the 15s loop continues managing exits
        (trailing stops, fallback SL/TP, pattern closes).  New entries are
        blocked.  When the last position closes the agent is auto-cleaned up.

        If no positions are open the agent is removed immediately.
        """
        async with self._lock:
            if agent_id not in self.active_positions:
                return {"error": "Agent not actively trading", "agent_id": agent_id}

            position_info = self.active_positions[agent_id]
            open_positions = position_info.get("positions", {})

            if open_positions:
                await self._set_session_state(session, agent_id, "winding_down")
                logger.info(
                    "Agent %s entering wind-down: %d open positions, trailing stops active",
                    agent_id[:8],
                    len(open_positions),
                )
                return {
                    "status": "winding_down",
                    "agent_id": agent_id,
                    "open_positions": len(open_positions),
                    "symbols": list(open_positions.keys()),
                    "message": "Trailing stops active. Agent will be fully stopped when all positions close.",
                }

            await self._remove_session(session, agent_id)

            try:
                result = await session.exec(select(Agent).where(Agent.agent_id == agent_id))
                agent = result.first()
                if agent:
                    agent.live_status = AgentLiveStatus.BACKTEST
                    session.add(agent)
                    await session.commit()
            except Exception as exc:
                logger.warning("Could not revert live_status for %s: %s", agent_id[:8], exc)

            self.active_positions.pop(agent_id)
            self._peak_balances.pop(agent_id, None)
            duration = datetime.now(UTC) - position_info["started_at"]

            return {
                "status": "stopped",
                "agent_id": agent_id,
                "duration_seconds": duration.total_seconds(),
                "trades_count": position_info["trades_count"],
                "total_pnl": position_info["total_pnl"],
                "final_balance": position_info["balance"],
            }

    async def _set_session_state(self, session: AsyncSession, agent_id: str, state: str) -> None:
        """Update the paper_trading_sessions.state column for an agent."""
        try:
            from sqlalchemy import text as _text
            await session.execute(
                _text("UPDATE paper_trading_sessions SET state = :state, updated_at = :now WHERE agent_id = :aid"),
                {"state": state, "now": datetime.now(UTC), "aid": agent_id},
            )
            await session.commit()
        except Exception as exc:
            logger.warning("Could not set session state=%s for %s: %s", state, agent_id[:8], exc)

    async def _try_complete_winddown(self, session: AsyncSession, agent_id: str) -> None:
        """After closing a position, check if a winding-down agent has zero
        positions left.  If so, fully stop it (remove session, revert
        live_status, clean up memory).

        Only triggers when the session state is 'winding_down'. Normal agents
        with zero positions are left alone.
        """
        if agent_id not in self.active_positions:
            return
        position_info = self.active_positions[agent_id]
        if position_info.get("positions"):
            return

        is_winding = False
        try:
            from sqlalchemy import text as _text
            sres = await session.execute(
                _text("SELECT state FROM paper_trading_sessions WHERE agent_id = :aid"),
                {"aid": agent_id},
            )
            srow = sres.first()
            if srow and srow[0] == "winding_down":
                is_winding = True
        except Exception:
            pass

        if not is_winding:
            return

        async with self._lock:
            if agent_id not in self.active_positions:
                return
            if self.active_positions[agent_id].get("positions"):
                return

            logger.info("Agent %s wind-down complete: all positions closed, removing", agent_id[:8])
            await self._remove_session(session, agent_id)

            try:
                result = await session.exec(select(Agent).where(Agent.agent_id == agent_id))
                agent = result.first()
                if agent:
                    agent.live_status = AgentLiveStatus.BACKTEST
                    session.add(agent)
                    await session.commit()
            except Exception as exc:
                logger.warning("Could not revert live_status for wind-down %s: %s", agent_id[:8], exc)

            self.active_positions.pop(agent_id, None)
            self._peak_balances.pop(agent_id, None)

    async def evaluate_and_trade(
        self,
        session: AsyncSession,
        agent_id: str,
        symbol: str,
        current_price: float,
        candle_data: dict,
        regime: str = "unknown",
        as_of_time: datetime | None = None,
        bear_state: object | None = None,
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
            bear_state: Optional RegimeState from BearStateService. When
                provided, DEFENSIVE detection uses this instead of the
                candle_data["defensive_trigger"] dict key.

        Returns:
            Trade info if a trade was executed, None otherwise
        """
        # RISK-2: synchronous panic flag — checked before any async work.
        if is_halted():
            return None

        if agent_id not in self.active_positions:
            return None

        result = await session.exec(select(Agent).where(Agent.agent_id == agent_id))
        agent = result.first()

        if not agent or not agent.assigned_patterns:
            return None

        position_info = self.active_positions[agent_id]

        # =================================================================
        # Wind-down state check (live-roster pipeline)
        # When the live roster sync removes this agent, it sets state to
        # 'winding_down'. In that state we still manage existing positions
        # (exits, TP/SL, trailing, pattern-close) but block NEW entries.
        # The agent stays in this state until all its positions close
        # naturally; then RosterSyncService fully stops it.
        # =================================================================
        is_winding_down = False
        try:
            from sqlalchemy import text as _text  # local import to avoid top-level churn
            sres = await session.execute(
                _text("SELECT state FROM paper_trading_sessions WHERE agent_id = :aid"),
                {"aid": agent_id},
            )
            srow = sres.first()
            if srow and srow[0] == "winding_down":
                is_winding_down = True
        except Exception as exc:
            logger.debug("[paper_trading] could not read session.state for %s: %s", agent_id[:8], exc)

        # =================================================================
        # Circuit Breaker Check - drawdown kill switch
        # If drawdown exceeds MAX_DRAWDOWN_PCT, stop the agent entirely
        # and persist the removal to the DB so it doesn't restart.
        # =================================================================
        initial_balance = position_info.get("initial_balance", 10000.0)

        if self._check_circuit_breaker(agent_id, position_info["balance"], initial_balance):
            logger.warning(
                "Circuit breaker tripped for agent %s -- entering wind-down",
                agent_id[:8],
            )
            await self._set_session_state(session, agent_id, "winding_down")
            return {"action": "circuit_breaker_winddown", "agent_id": agent_id, "balance": position_info["balance"],
                    "message": "Circuit breaker triggered. Trailing stops active on open positions."}

        current_position = position_info["positions"].get(symbol)

        # Decimal/float safety: current_price may arrive as Decimal (from DB
        # numeric columns via get_latest_enriched_candle).  Cast once so all
        # downstream arithmetic is float-vs-float.
        current_price = float(current_price)

        # =================================================================
        # Bear Protection Check - VETO POWER
        # High-confidence downtrend signal blocks new entries and force-closes
        # existing positions (except BTC which is always held as accumulation).
        # Regime is sourced from BearStateService (bear_state kwarg) which
        # applies a 4-hour hysteresis cooldown to prevent re-entry during the
        # decline. Falls back to candle_data["defensive_trigger"] if bear_state
        # is not available (cold start, test context).
        # =================================================================
        try:
            from Fast_Swarm.Infrastructure.Services.bear_protection_service import Regime as _Regime
            _is_defensive = (
                bear_state is not None and bear_state.regime == _Regime.DEFENSIVE
            ) or candle_data.get("defensive_trigger") == 1
        except Exception:
            _is_defensive = candle_data.get("defensive_trigger") == 1

        if _is_defensive:
            logger.warning(
                "BEAR PROTECTION: Blocking trade for %s - DEFENSIVE regime active (regime=%s)",
                symbol,
                getattr(getattr(bear_state, "regime", None), "value", "unknown"),
            )
            # If we have an open position during defensive regime, force close
            # EXCEPT: BTC positions -- held through any market condition
            if current_position is not None:
                if not _is_btc(symbol):
                    logger.warning("BEAR PROTECTION: Force closing position for %s", symbol)
                    return await self._close_position(session, agent, symbol, current_price, candle_data, "defensive", as_of_time)
            # Block new positions during defensive regime
            return None

        # Inject sentiment + regime data into candle_data for pattern evaluation
        try:
            sentiment = _get_sentiment_service()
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
            if _is_btc(symbol):
                pass
            elif _is_eth_sol(symbol):
                # ETH/SOL: only force-close on large drawdown (>50%)
                entry_price = float(current_position.get("entry_price", 0))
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
                            session, agent, symbol, current_price, candle_data, "accumulation_max_dd", as_of_time
                        )
                # No fallback TP, SL, or time exit for ETH/SOL
            else:
                # Non-accumulation assets: normal fallback exits + trailing stop
                entry_price = float(current_position.get("entry_price", 0))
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
                            session, agent, symbol, current_price, candle_data, "trailing_stop", as_of_time
                        )

                    if unrealized_pnl >= 0.05:
                        logger.info(
                            "Fallback TP hit for %s (%.1f%% gain), closing",
                            symbol,
                            unrealized_pnl * 100,
                        )
                        return await self._close_position(
                            session, agent, symbol, current_price, candle_data, "fallback_tp", as_of_time
                        )
                    elif unrealized_pnl <= -0.03:
                        logger.info(
                            "Fallback SL hit for %s (%.1f%% loss), closing",
                            symbol,
                            unrealized_pnl * 100,
                        )
                        return await self._close_position(
                            session, agent, symbol, current_price, candle_data, "fallback_sl", as_of_time
                        )

                entry_time = current_position.get("entry_time")
                if entry_time:
                    _ref_time = as_of_time or datetime.now(UTC)
                    age_hours = (_ref_time - entry_time).total_seconds() / 3600
                    if age_hours > 24:
                        logger.info(
                            "Fallback time exit for %s (%.1fh old), closing",
                            symbol,
                            age_hours,
                        )
                        return await self._close_position(
                            session, agent, symbol, current_price, candle_data, "fallback_time", as_of_time
                        )

        if signal == "hold":
            return None

        if current_position is None and signal in ("buy", "sell", "long", "short"):
            should_proceed, _ai_consulted = self._ai_zone_gate(agent, candle_data)
            if not should_proceed:
                logger.debug(
                    "AI zone gate blocked %s entry for agent %s",
                    signal,
                    agent.agent_id[:8],
                )
                return None

            # Asset-selection gate (flag-gated, default OFF): block NEW entries
            # for excluded / regime-gated / non-agent assets. Exits are managed
            # above, so an excluded asset's open position still winds down.
            from Fast_Swarm.Config.asset_selection import (
                asset_selection_enabled,
                entry_allowed,
                load_asset_config,
                record_block,
            )

            if asset_selection_enabled():
                agent_assets = (agent.traits or {}).get("assets")
                asset_cfg = await load_asset_config(session)
                allowed, reason = entry_allowed(symbol, regime, agent_assets, asset_cfg)
                if not allowed:
                    record_block(symbol, f"{signal} {agent.agent_id[:8]}: {reason}")
                    return None

        # Determine action
        # In wind-down state, block NEW entries but always allow closes.
        if current_position is None and signal in ("buy", "long"):
            if is_winding_down:
                logger.debug("[paper_trading] %s in wind-down; skipping long entry on %s", agent_id[:8], symbol)
                return None
            return await self._open_position(session, agent, symbol, "long", current_price, candle_data, regime, as_of_time)
        elif current_position is None and signal in ("sell", "short"):
            if is_winding_down:
                logger.debug("[paper_trading] %s in wind-down; skipping short entry on %s", agent_id[:8], symbol)
                return None
            return await self._open_position(session, agent, symbol, "short", current_price, candle_data, regime, as_of_time)
        elif current_position is not None and signal == "close":
            return await self._close_position(session, agent, symbol, current_price, candle_data, regime, as_of_time)

        return None

    @staticmethod
    def _get_first_pattern_id(agent: Agent) -> str | None:
        """Extract the first pattern_id string from assigned_patterns (any format)."""
        ap = agent.assigned_patterns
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
                elif isinstance(value, dict):
                    return key
                elif isinstance(value, str):
                    return value
        return None

    def _ai_zone_gate(
        self,
        agent: Agent,
        candle_data: dict,
    ) -> tuple[bool, bool]:
        confidence = self._estimate_confidence(candle_data)
        traits = agent.traits or {}
        min_threshold = float(traits.get("min_threshold", PATTERN_MATCH_THRESHOLD))
        ai_threshold = float(traits.get("ai_threshold", 0.65))

        if confidence < min_threshold:
            return False, False
        if confidence >= ai_threshold:
            return True, False

        from Fast_Swarm.local_agents.shared.llm_client import AIZoneHandler, AIZoneMode
        handler = AIZoneHandler(mode=AIZoneMode.LLM)
        indicators = {
            "RSI_14": candle_data.get("rsi_14", 50),
            "MACDh_12_26_9": candle_data.get("macd_histogram", 0),
            "ADX_14": candle_data.get("adx_14", 20),
        }
        should_trade, _reasoning, ai_consulted = handler.decide(
            confidence=confidence,
            pattern_name="paper_trading",
            indicators=indicators,
            traits=traits,
        )
        return should_trade, ai_consulted

    @staticmethod
    def _num(candle_data: dict, key: str, default: float) -> float:
        """None-safe numeric read: dict.get(key, default) returns None when the
        key is PRESENT with a null value (common in partially-enriched candles),
        and float(None) crashes. Fall back to default on None/missing/non-numeric.
        """
        v = candle_data.get(key)
        if v is None:
            return default
        try:
            return float(v)
        except (TypeError, ValueError):
            return default

    @staticmethod
    def _estimate_confidence(candle_data: dict) -> float:
        _num = AgentPaperTradingService._num
        rsi = _num(candle_data, "rsi_14", 50)
        macd_h = _num(candle_data, "macd_histogram", 0)
        adx = _num(candle_data, "adx_14", 20)
        stoch_k = _num(candle_data, "stoch_k", 50)

        conf = 0.0
        if rsi < 30 or rsi > 70:
            conf += 0.3
        elif rsi < 40 or rsi > 60:
            conf += 0.15

        if abs(macd_h) > 0.5:
            conf += 0.2
        elif abs(macd_h) > 0.2:
            conf += 0.1

        if adx > 25:
            conf += 0.2
        elif adx > 20:
            conf += 0.1

        if stoch_k < 20 or stoch_k > 80:
            conf += 0.2
        elif stoch_k < 30 or stoch_k > 70:
            conf += 0.1

        bb_pct = _num(candle_data, "bb_percent", 0.5)
        if bb_pct < 0.1 or bb_pct > 0.9:
            conf += 0.1

        return min(1.0, conf)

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
                    # Format B: "base" or "situational" -> list of pattern dicts
                    for p in value:
                        if isinstance(p, dict):
                            patterns_flat.append(p)
                elif isinstance(value, dict):
                    # Format A: pattern_id -> pattern data
                    value["_pattern_id"] = key
                    patterns_flat.append(value)

        agent_traits = agent.traits or {}
        min_threshold = float(agent_traits.get("min_threshold", PATTERN_MATCH_THRESHOLD))

        for pattern_data in patterns_flat:
            pattern_id = pattern_data.get("pattern_id", pattern_data.get("_pattern_id", "unknown"))
            _w = pattern_data.get("weight")
            weight = float(_w) if _w is not None else float(
                (agent.pattern_weights or {}).get(pattern_id, 1.0)
            )

            entry_conditions = pattern_data.get("entry_conditions", {})
            exit_conditions = pattern_data.get("exit_conditions", {})
            direction = pattern_data.get("direction") or "long"

            if entry_conditions:
                try:
                    entry_result = evaluate_conditions(
                        entry_conditions,
                        candle_data,
                        match_threshold=min_threshold,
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
                        match_threshold=min_threshold,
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

    async def _open_position(
        self,
        session: AsyncSession,
        agent: Agent,
        symbol: str,
        side: str,
        price: float,
        candle_data: dict,
        regime: str,
        as_of_time: datetime | None = None,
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

        # Position sizing: risk_tolerance (0.1-1.0) × vol_scale × bp_mult
        # applied to per-agent budget (portfolio equity / roster size)
        kelly_fraction = float((agent.traits or {}).get("risk_tolerance", 0.25))
        kelly_fraction = max(0.1, min(1.0, kelly_fraction))
        vol_scale = 1.0
        atr_pct = candle_data.get("atr_14_pct") or candle_data.get("atr_pct")
        if atr_pct and atr_pct > 0:
            vol_scale = min(1.5, max(0.3, 2.5 / atr_pct))
        bp_mult = _bear_protection_mult(candle_data)
        adjusted_kelly = min(1.0, kelly_fraction * vol_scale * bp_mult)

        # Validate Kelly fraction before using it
        is_kelly_valid, kelly_error, kelly_validated = validate_kelly_fraction(adjusted_kelly, position_info["balance"])
        if not is_kelly_valid:
            logger.error("[AgentPaperTrading] Invalid Kelly: %s", kelly_error)
            adjusted_kelly = kelly_validated

        # Size from shared portfolio (per-agent budget = equity / roster_size)
        from Fast_Swarm.Trading.Services.portfolio_manager import get_portfolio_manager
        portfolio = get_portfolio_manager()
        requested_usd = portfolio.max_allocation() * adjusted_kelly
        position_size_usd = await portfolio.allocate(agent.agent_id, requested_usd)
        if position_size_usd < 1.0:
            logger.debug("Portfolio cap reached for %s, skipping %s entry", agent.agent_id[:8], symbol)
            return {"status": "skipped", "reason": "portfolio_cap"}

        if price <= 0:
            logger.warning("Skipping trade for agent %s: invalid price %s", agent.agent_id[:8], price)
            return None

        from ..costs import CRYPTO_COM

        slippage_pct = CRYPTO_COM.per_side_slippage_pct(symbol)
        if side == "long":
            fill_price = price * (1 + slippage_pct)
        else:
            fill_price = price * (1 - slippage_pct)

        size = position_size_usd / fill_price

        trade_id = str(uuid.uuid4())

        # Create trade record
        _now = as_of_time or datetime.now(UTC)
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
            entry_time=_now,
            entry_price=Decimal(str(fill_price)),
            requested_price=Decimal(str(price)),
            size=Decimal(str(size)),
            size_usd=Decimal(str(position_size_usd)),
            status="open",
            order_type="market",
            regime=regime,
            trading_mode="mvp_direct",
            created_at=_now,
        )

        session.add(trade)
        await session.commit()
        await session.refresh(trade)

        # Track position locally
        position_info["positions"][symbol] = {
            "trade_id": trade_id,
            "side": side,
            "entry_price": fill_price,
            "size": size,
            "size_usd": position_size_usd,
            "allocated_usd": position_size_usd,
            "entry_time": _now,
            "peak_pnl": 0.0,
        }

        position_info["trades_count"] += 1

        await self._persist_session(session, agent.agent_id)

        logger.info(
            "Agent %s opened %s %s @ %.2f (fill, mid=%.2f, size: %.4f, $%.2f)",
            agent.agent_id[:8],
            side,
            symbol,
            fill_price,
            price,
            size,
            position_size_usd,
        )

        return {
            "action": "open",
            "trade_id": trade_id,
            "symbol": symbol,
            "side": side,
            "price": fill_price,
            "mid_price": price,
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
        reason: str,
        as_of_time: datetime | None = None,
    ) -> dict:
        """Close an existing paper position."""
        position_info = self.active_positions[agent.agent_id]
        position = position_info["positions"].get(symbol)

        if not position:
            return {"error": "No position to close", "symbol": symbol}

        entry_price = float(position["entry_price"])
        size_usd = float(position["size_usd"])
        side = position["side"]

        from ..costs import CRYPTO_COM

        slippage_pct = CRYPTO_COM.per_side_slippage_pct(symbol)
        if side == "long":
            exit_fill = price * (1 - slippage_pct)
        else:
            exit_fill = price * (1 + slippage_pct)

        fee_pct = CRYPTO_COM.round_trip_fee_only_pct()

        if side == "long":
            pnl_pct = (exit_fill - entry_price) / entry_price - fee_pct
        else:
            pnl_pct = (entry_price - exit_fill) / entry_price - fee_pct

        pnl_usd = size_usd * pnl_pct
        _now = as_of_time or datetime.now(UTC)
        duration = (_now - position["entry_time"]).total_seconds()

        # Return allocation + P&L to shared portfolio
        from .portfolio_manager import get_portfolio_manager as _get_pm
        allocated = float(position.get("allocated_usd", size_usd))
        await _get_pm().release(agent.agent_id, allocated, pnl_usd)

        result = await session.exec(select(LiveTradeUnified).where(LiveTradeUnified.trade_id == position["trade_id"]))
        trade = result.first()

        if trade:
            trade.exit_time = _now
            trade.exit_price = Decimal(str(exit_fill))
            trade.requested_price = Decimal(str(price))
            trade.pnl_pct = pnl_pct * 100
            trade.pnl_usd = Decimal(str(pnl_usd))
            trade.realized_pnl = Decimal(str(pnl_usd))
            trade.duration_seconds = int(duration)
            trade.status = "closed"
            trade.exit_reason = reason
            trade.updated_at = datetime.now(UTC)

            session.add(trade)
            await session.commit()

        # Update local tracking
        position_info["balance"] += pnl_usd
        position_info["total_pnl"] += pnl_usd
        del position_info["positions"][symbol]

        await self._persist_session(session, agent.agent_id)

        logger.info(
            "Agent %s closed %s %s @ %.2f (fill, mid=%.2f, P&L: %.2f%%, $%.2f)",
            agent.agent_id[:8],
            side,
            symbol,
            exit_fill,
            price,
            pnl_pct * 100,
            pnl_usd,
        )

        await self._try_complete_winddown(session, agent.agent_id)

        return {
            "action": "close",
            "trade_id": position["trade_id"],
            "symbol": symbol,
            "side": side,
            "entry_price": entry_price,
            "exit_price": exit_fill,
            "mid_price": price,
            "pnl_pct": pnl_pct * 100,
            "pnl_usd": pnl_usd,
            "duration_seconds": duration,
        }

    async def force_close_position(
        self,
        session: AsyncSession,
        agent_id: str,
        symbol: str,
        current_price: float,
    ) -> dict:
        """Force close a position (user override -- bypasses wind-down)."""
        async with self._lock:
            if agent_id not in self.active_positions:
                return {"error": "Agent not actively trading"}

            result = await session.exec(select(Agent).where(Agent.agent_id == agent_id))
            agent = result.first()

            if not agent:
                return {"error": "Agent not found"}

            return await self._close_position(session, agent, symbol, current_price, {}, "manual_override")

    async def close_all_positions(
        self,
        session: AsyncSession,
        agent_id: str,
        current_prices: dict[str, float],
    ) -> dict:
        """Close all positions for an agent (emergency exit -- bypasses wind-down)."""
        async with self._lock:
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


# Module-level singleton — shared by the router and the background paper_trading_loop.
paper_trading_service = AgentPaperTradingService()

"""
Agent Live Trading Service - Direct agent -> Crypto.com execution bridge.

Mirrors the AgentPaperTradingService pattern but places real orders on
the Crypto.com exchange. Uses limit orders with buffer for entries and
market orders for emergency exits (bear protection).

Flow:
1. Agent evaluates market conditions using its patterns (same as paper)
2. Agent generates a signal (buy/sell/hold)
3. Service places limit order on Crypto.com (with 0.1% buffer)
4. Order fill is confirmed via status polling
5. Trade is recorded to LiveTradeUnified (source="live")

Key differences from paper trading:
- Real exchange API calls (not simulated fills)
- Order confirmation required before recording position
- Market orders for urgent exits (bear protection DEFENSIVE)
- Exchange position sync for reconciliation
- Rate limit and error handling for exchange API

This is the MVP live path: Pattern -> Agent -> Exchange Order -> Fill -> Record
"""

import asyncio
import logging
import os
import uuid
from datetime import UTC, datetime
from decimal import Decimal

from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from Fast_Swarm.Constants.trading_rules import PATTERN_MATCH_THRESHOLD
from ...Agents.Models.agent_models import Agent
from ...exchanges.cryptocom_rest import (
    CryptoComRESTClient,
    OrderRejectedError,
    create_cryptocom_client,
)
from ...Infrastructure.Models.exchange_models import LiveTradeUnified
from ...Validation.live_trading_validator import (
    MAX_NOTIONAL_USD_PER_TRADE,
    MIN_ORDER_SIZE_USD,
    validate_pre_order,
    validate_slippage,
)
from ..halt_state import is_halted

logger = logging.getLogger(__name__)


class AgentLiveTradingService:
    """
    Direct agent -> Crypto.com execution bridge for MVP live trading.

    Mirrors AgentPaperTradingService structure but executes real orders.
    Uses limit orders with a buffer for entries and market orders for
    bear protection emergency exits.
    """

    LIMIT_BUFFER_PCT = 0.001  # 0.1% buffer from signal price
    ORDER_POLL_INTERVAL = 5  # seconds between order status checks
    ORDER_TIMEOUT = 300  # 5 minutes before cancelling unfilled limit orders
    MAX_DRAWDOWN_PCT = 0.25  # 25% drawdown triggers halt
    MAX_CONSECUTIVE_FAILURES = 5
    # EXEC-8: protective stop placed on the exchange immediately after entry fill,
    # so process death does not equal naked exposure. 5% gives meaningful room
    # for normal volatility while capping worst-case loss per position.
    STOP_LOSS_PCT = 0.05
    STOP_PLACEMENT_RETRIES = 3
    STOP_PLACEMENT_BACKOFF_SEC = 1.0

    def __init__(
        self,
        api_key: str | None = None,
        api_secret: str | None = None,
        use_sandbox: bool = False,
    ):
        self.api_key = api_key or os.getenv("CRYPTOCOM_API_KEY", "")
        self.api_secret = api_secret or os.getenv("CRYPTOCOM_API_SECRET", "")
        self.use_sandbox = use_sandbox

        self.active_agents: dict[str, dict] = {}  # agent_id -> session info
        self._client: CryptoComRESTClient | None = None
        self._initialized = False
        self._meta_refresh_task: asyncio.Task | None = None
        # EXEC-2 follow-up: dedupe per-fill events by (order_id, cumulative_qty).
        # Under polling this guards against concurrent check_order_fills invocations
        # double-processing a single fill state. Future-proofs for webhook-based
        # fill streams where the exchange may resend events on retry.
        self._processed_fills: set[tuple[str, float]] = set()
        self._lock = asyncio.Lock()
        self._peak_equities: dict[str, float] = {}
        self._consecutive_failures: dict[str, int] = {}
        # Task 2.5: slippage-abort cooldown — keyed by agent_id, value is monotonic deadline
        self._abort_entry_until: dict[str, float] = {}

    # =========================================================================
    # INITIALIZATION
    # =========================================================================

    async def initialize(self) -> bool:
        """
        Initialize the Crypto.com REST client.

        Must be called before any trading operations. Checks for valid
        API credentials and creates the HTTP client connection.

        Returns:
            True if initialized successfully, False if credentials missing
        """
        if not self.api_key or not self.api_secret:
            logger.warning(
                "Crypto.com API credentials not configured. Set CRYPTOCOM_API_KEY and CRYPTOCOM_API_SECRET env vars."
            )
            return False

        # RISK-1: fail fast if the notional cap is misconfigured so the
        # operator learns about it at startup rather than at order time.
        if MAX_NOTIONAL_USD_PER_TRADE <= 0 or MAX_NOTIONAL_USD_PER_TRADE < MIN_ORDER_SIZE_USD:
            logger.error(
                "MAX_NOTIONAL_USD_PER_TRADE=%.2f is invalid (must be >= MIN_ORDER_SIZE_USD=%.2f). "
                "Set a valid value via the environment variable and restart.",
                MAX_NOTIONAL_USD_PER_TRADE,
                MIN_ORDER_SIZE_USD,
            )
            return False
        logger.info("RISK-1 notional cap active: $%.2f per trade", MAX_NOTIONAL_USD_PER_TRADE)

        try:
            self._client = create_cryptocom_client(
                api_key=self.api_key,
                api_secret=self.api_secret,
                use_sandbox=self.use_sandbox,
            )

            # EXEC-9: load per-symbol precision/min cache before allowing trades.
            # Native CryptoComRESTClient supports this; the ccxt backend does
            # not yet — log a warning so the gap is visible in production logs.
            if hasattr(self._client, "load_instrument_meta"):
                cached = await self._client.load_instrument_meta()
                if cached == 0:
                    logger.error(
                        "Instrument metadata cache is empty after load_instrument_meta(); "
                        "refusing to initialize live trading."
                    )
                    return False
                logger.info("Loaded exchange precision metadata for %d instruments", cached)
            else:
                logger.warning(
                    "Exchange client (%s) has no load_instrument_meta(); "
                    "EXEC-9 precision quantization is NOT enforced on this backend.",
                    type(self._client).__name__,
                )

            self._initialized = True
            env = "SANDBOX" if self.use_sandbox else "PRODUCTION"
            logger.info("Live trading service initialized (%s)", env)

            # EXEC-9 follow-up: refresh instrument-meta cache every 24h so
            # exchange-side precision/min changes propagate without a full
            # restart. The loop is cancelled in close().
            if hasattr(self._client, "load_instrument_meta") and self._meta_refresh_task is None:
                self._meta_refresh_task = asyncio.create_task(self._instrument_meta_refresh_loop())

            return True
        except Exception as e:
            logger.error("Failed to initialize exchange client: %s", e)
            return False

    async def close(self):
        """Close the exchange client and clean up."""
        if self._meta_refresh_task is not None:
            self._meta_refresh_task.cancel()
            try:
                await self._meta_refresh_task
            except (asyncio.CancelledError, Exception):
                pass
            self._meta_refresh_task = None
        if self._client:
            await self._client.close()
            self._client = None

    async def _instrument_meta_refresh_loop(self):
        """
        Refresh exchange instrument-meta cache every 24h.

        Modeled on window_pool_refresh_loop in Main.py. Exceptions are
        swallowed and retried in 1h so a transient public-API hiccup does
        not kill the loop. The cache itself preserves prior data on empty
        fetch (load_instrument_meta is defensive about that), so a failed
        refresh degrades to "stale but usable", not "wiped".
        """
        REFRESH_INTERVAL_SEC = 24 * 3600
        ERROR_BACKOFF_SEC = 3600
        while True:
            try:
                await asyncio.sleep(REFRESH_INTERVAL_SEC)
                cached = await self._client.load_instrument_meta()
                logger.info("Periodic instrument-meta refresh: %d symbols cached", cached)
            except asyncio.CancelledError:
                logger.info("Instrument-meta refresh loop cancelled")
                raise
            except Exception as e:
                logger.warning("Instrument-meta refresh failed: %s — retrying in 1h", e)
                self._initialized = False
                try:
                    await asyncio.sleep(ERROR_BACKOFF_SEC)
                except asyncio.CancelledError:
                    raise

    def is_ready(self) -> bool:
        """Check if service has valid exchange connection."""
        return self._initialized and self._client is not None

    # =========================================================================
    # SESSION MANAGEMENT
    # =========================================================================

    async def start_live_trading(
        self,
        session: AsyncSession,
        agent_id: str,
        symbols: list[str] | None = None,
        risk_limits: dict | None = None,
    ) -> dict:
        """
        Start live trading for an agent.

        Validates the agent exists, checks exchange connection, and begins
        tracking the agent for live market evaluation.

        Args:
            session: Database session
            agent_id: Agent to start trading
            symbols: Symbols to trade (default: BTC-USDT)
            risk_limits: Optional risk config (max_position_pct, max_daily_trades)

        Returns:
            Status dict with agent info and exchange state
        """
        if not self.is_ready():
            return {"error": "Exchange not initialized. Call initialize() first."}

        # Validate agent
        result = await session.exec(select(Agent).where(Agent.agent_id == agent_id))
        agent = result.first()

        if not agent:
            return {"error": "Agent not found", "agent_id": agent_id}

        if agent.status != "active":
            return {"error": "Agent not active", "status": agent.status}

        symbols = symbols or ["BTC-USDT"]
        risk = risk_limits or {}

        # Initialize agent session
        self.active_agents[agent_id] = {
            "agent_id": agent_id,
            "agent_name": agent.name,
            "symbols": symbols,
            "positions": {},  # symbol -> position info
            "open_orders": {},  # order_id -> order info
            "started_at": datetime.now(UTC),
            "trades_count": 0,
            "total_pnl": 0.0,
            "paused": False,
            "max_position_pct": risk.get("max_position_pct", 0.25),
            "max_daily_trades": risk.get("max_daily_trades", 10),
            "daily_trades": 0,
            "daily_reset": datetime.now(UTC).date(),
        }

        await self._persist_session(agent_id)

        logger.info(
            "Started LIVE trading for agent %s (%s) on %s [%s]",
            agent_id[:8],
            agent.name,
            symbols,
            "SANDBOX" if self.use_sandbox else "PRODUCTION",
        )

        return {
            "status": "started",
            "agent_id": agent_id,
            "agent_name": agent.name,
            "symbols": symbols,
            "exchange": "crypto.com",
            "environment": "sandbox" if self.use_sandbox else "production",
        }

    async def stop_live_trading(self, agent_id: str, reason: str = "manual") -> dict:
        """
        Stop live trading for an agent.

        Cancels any open orders but does NOT close positions.
        User must explicitly close positions before stopping.

        Args:
            agent_id: Agent to stop
            reason: Why trading was stopped (manual, circuit_breaker, etc.)

        Returns:
            Session summary with trade statistics
        """
        if agent_id not in self.active_agents:
            return {"error": "Agent not actively live trading", "agent_id": agent_id}

        await self._mark_session_stopped(agent_id)

        agent_info = self.active_agents.pop(agent_id)
        duration = datetime.now(UTC) - agent_info["started_at"]

        # Cancel any open orders for this agent
        cancelled = await self._cancel_open_orders(agent_id, agent_info)

        open_positions = len(agent_info["positions"])
        if open_positions > 0:
            logger.warning(
                "Agent %s stopped with %d open positions! Close them manually.",
                agent_id[:8],
                open_positions,
            )

        return {
            "status": "stopped",
            "agent_id": agent_id,
            "reason": reason,
            "duration_seconds": duration.total_seconds(),
            "trades_count": agent_info["trades_count"],
            "total_pnl": agent_info["total_pnl"],
            "open_positions": open_positions,
            "orders_cancelled": cancelled,
            "warning": (f"{open_positions} positions still open on exchange!" if open_positions > 0 else None),
        }

    # =========================================================================
    # SESSION PERSISTENCE AND RECOVERY
    # =========================================================================

    async def restore_live_sessions(self) -> int:
        """Restore live trading sessions from DB after restart."""
        from Fast_Swarm.Database import async_session_maker
        from Fast_Swarm.Trading.Models.trading_models import LiveTradingSession

        try:
            async with async_session_maker() as session:
                result = await session.execute(select(LiveTradingSession).where(LiveTradingSession.status == "active"))
                active_sessions = result.scalars().all()

                restored = 0
                for s in active_sessions:
                    try:
                        self.active_agents[s.agent_id] = {
                            "agent_id": s.agent_id,
                            "symbols": s.symbols or ["BTC-USDT"],
                            "status": "restoring",
                            "total_pnl": float(s.total_pnl or 0),
                            "peak_equity": float(s.peak_equity or 0),
                            "started_at": s.started_at,
                        }
                        restored += 1
                    except Exception as e:
                        logger.warning("Failed to restore session for %s: %s", s.agent_id[:8], e)

                try:
                    report = await self._reconcile_in_flight_trades(session)
                    if report["pending_no_exchange_match"] or report["open_positions_without_stop"]:
                        logger.warning(
                            "Restart reconciliation: %d pending orders unmatched on exchange, "
                            "%d open positions without a resting stop. Manual review required.",
                            len(report["pending_no_exchange_match"]),
                            len(report["open_positions_without_stop"]),
                        )
                except Exception as e:
                    logger.warning("Reconciliation pass failed (non-fatal): %s", e)

                if restored:
                    logger.info("Restored %d live trading sessions from DB", restored)
                return restored
        except Exception as e:
            logger.error("Failed to restore live trading sessions: %s", e)
            return 0

    async def _reconcile_in_flight_trades(self, session) -> dict:
        """
        Detect orphaned pending orders and positions missing protective stops.

        Returns a structured report:
            {
                "pending_no_exchange_match": [trade_id, ...],   # EXEC-1 anomaly
                "pending_matched": [trade_id, ...],
                "open_positions_without_stop": [trade_id, ...], # EXEC-8 anomaly
                "open_positions_with_stop": [trade_id, ...],
            }

        Pure detection: writes nothing, places no orders. Operators (or a
        future auto-remediation pass) consume the report. The exchange
        client must already be initialized; if not, all sets are empty.
        """
        report = {
            "pending_no_exchange_match": [],
            "pending_matched": [],
            "open_positions_without_stop": [],
            "open_positions_with_stop": [],
        }
        if self._client is None or not self._initialized:
            return report

        # Pull pending and open trades from the DB.
        pending_q = await session.execute(select(LiveTradeUnified).where(LiveTradeUnified.status == "pending"))
        pending_trades = pending_q.scalars().all()

        open_q = await session.execute(
            select(LiveTradeUnified).where(LiveTradeUnified.status.in_(["open", "open_partial"]))
        )
        open_trades = open_q.scalars().all()

        # Snapshot exchange-side open orders, indexed by client_oid for
        # constant-time lookup. Empty on transient failure — we treat
        # absence as "unable to verify" rather than "definitely orphaned".
        exchange_oids: set[str] = set()
        try:
            exchange_orders = await self._client.get_open_orders()
            for o in exchange_orders or []:
                oid = o.get("client_oid")
                if oid:
                    exchange_oids.add(oid)
        except Exception as e:
            logger.warning("Reconciliation: get_open_orders failed: %s", e)
            return report

        for trade in pending_trades:
            tid = trade.trade_id
            if trade.client_oid and trade.client_oid in exchange_oids:
                report["pending_matched"].append(tid)
            else:
                report["pending_no_exchange_match"].append(tid)

        for trade in open_trades:
            tid = trade.trade_id
            if trade.stop_order_id:
                report["open_positions_with_stop"].append(tid)
            else:
                report["open_positions_without_stop"].append(tid)

        return report

    async def sync_all_positions(self):
        """Reconcile all active agents with exchange positions."""
        from Fast_Swarm.Database import async_session_maker

        session = async_session_maker()
        try:
            await self.sync_positions(session)
        except Exception as e:
            logger.error("Position sync failed: %s", e)
        finally:
            await session.close()

    async def _persist_session(self, agent_id: str):
        """Persist a live trading session to DB."""
        from Fast_Swarm.Database import async_session_maker
        from Fast_Swarm.Trading.Models.trading_models import LiveTradingSession

        session = async_session_maker()
        try:
            result = await session.execute(select(LiveTradingSession).where(LiveTradingSession.agent_id == agent_id))
            record = result.scalar_one_or_none()

            agent_info = self.active_agents.get(agent_id, {})

            if record:
                record.status = "active"
                record.total_pnl = agent_info.get("total_pnl", 0)
                record.peak_equity = agent_info.get("peak_equity", 0)
                record.updated_at = datetime.now(UTC)
            else:
                record = LiveTradingSession(
                    agent_id=agent_id,
                    status="active",
                    symbols=agent_info.get("symbols", ["BTC-USDT"]),
                    total_pnl=0,
                    peak_equity=0,
                    started_at=datetime.now(UTC),
                )
                session.add(record)

            await session.commit()
        except Exception as e:
            logger.warning("Failed to persist session for %s: %s", agent_id[:8], e)
        finally:
            await session.close()

    async def _mark_session_stopped(self, agent_id: str):
        """Mark a live trading session as stopped in DB."""
        from Fast_Swarm.Database import async_session_maker
        from Fast_Swarm.Trading.Models.trading_models import LiveTradingSession

        session = async_session_maker()
        try:
            result = await session.execute(select(LiveTradingSession).where(LiveTradingSession.agent_id == agent_id))
            record = result.scalar_one_or_none()
            if record:
                record.status = "stopped"
                record.updated_at = datetime.now(UTC)
                await session.commit()
        except Exception as e:
            logger.warning("Failed to mark session stopped for %s: %s", agent_id[:8], e)
        finally:
            await session.close()

    # =========================================================================
    # EVALUATION AND EXECUTION
    # =========================================================================

    async def evaluate_and_execute(
        self,
        session: AsyncSession,
        agent_id: str,
        symbol: str,
        current_price: float,
        candle_data: dict,
        regime: str = "unknown",
    ) -> dict | None:
        """
        Evaluate market conditions and potentially execute a live trade.

        Same evaluation logic as paper trading, but executes real orders.

        Args:
            session: Database session
            agent_id: Agent making the decision
            symbol: Trading symbol
            current_price: Current market price
            candle_data: OHLCV + indicators
            regime: Current market regime

        Returns:
            Execution result if action was taken, None otherwise
        """
        # RISK-2: synchronous panic flag — checked before any async work.
        if is_halted():
            return None

        # DATA-1: quote freshness gates (age, reconnect warmup, cross-exchange spread)
        from Fast_Swarm.Dependencies import get_stream_manager

        from ..data_freshness import (
            ORDER_REJECTED_CODE_STALE_QUOTE,
            validate_cross_exchange_spread,
            validate_quote_freshness,
        )

        _stream = get_stream_manager()
        _fresh_ok, _fresh_msg = validate_quote_freshness(
            symbol,
            _stream.get_last_quote_at(symbol),
            _stream.get_freshness_blocked_until(),
        )
        if not _fresh_ok:
            logger.warning("DATA-1 order blocked: %s", _fresh_msg)
            raise OrderRejectedError(
                code=ORDER_REJECTED_CODE_STALE_QUOTE,
                message=_fresh_msg,
                raw={"symbol": symbol, "agent_id": agent_id},
            )

        _spread_ok, _spread_msg = validate_cross_exchange_spread(
            symbol,
            _stream.get_cross_exchange_prices(symbol),
        )
        if not _spread_ok:
            logger.warning("DATA-1 order blocked: %s", _spread_msg)
            raise OrderRejectedError(
                code=ORDER_REJECTED_CODE_STALE_QUOTE,
                message=_spread_msg,
                raw={"symbol": symbol, "agent_id": agent_id},
            )

        if agent_id not in self.active_agents:
            return None

        agent_info = self.active_agents[agent_id]

        # Check if paused
        if agent_info.get("paused", False):
            return None

        # Circuit breaker: halt if excessive drawdown
        if await self._check_circuit_breaker(agent_id):
            return {"action": "circuit_breaker_triggered", "agent_id": agent_id}

        # Exchange health: skip if too many consecutive failures
        if not await self._check_exchange_health(agent_id):
            return None

        # Slippage-abort cooldown: gate new entries after excessive slippage
        if self._is_entry_aborted(agent_id):
            return None

        # Reset daily trade counter if new day
        today = datetime.now(UTC).date()
        if agent_info["daily_reset"] != today:
            agent_info["daily_trades"] = 0
            agent_info["daily_reset"] = today

        # Check daily trade limit
        if agent_info["daily_trades"] >= agent_info["max_daily_trades"]:
            return None

        # Get agent
        result = await session.exec(select(Agent).where(Agent.agent_id == agent_id))
        agent = result.first()
        if not agent or not agent.assigned_patterns:
            return None

        # =====================================================================
        # Bear Protection: Force close on DEFENSIVE trigger
        # =====================================================================
        defensive_trigger = candle_data.get("defensive_trigger")
        if defensive_trigger == 1:
            current_position = agent_info["positions"].get(symbol)
            if current_position is not None:
                logger.warning(
                    "BEAR PROTECTION: DEFENSIVE - force closing LIVE %s position via MARKET order",
                    symbol,
                )
                return await self._emergency_close(session, agent_id, symbol, current_price, "defensive_regime")
            # Block new entries during DEFENSIVE
            return None

        # =====================================================================
        # Evaluate patterns (same logic as paper trading)
        # =====================================================================
        signal = await self._evaluate_patterns(agent, candle_data)

        if signal == "hold":
            return None

        current_position = agent_info["positions"].get(symbol)

        # Asset-selection gate (flag-gated, default OFF): block NEW entries for
        # excluded / regime-gated / non-agent assets. Exits are never gated.
        if current_position is None and signal in ("buy", "sell", "long", "short"):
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
                    record_block(symbol, f"live {signal} {agent_id[:8]}: {reason}")
                    return None

            # Gate 3: positive-alpha enrollment (default OFF). Only let an agent
            # open a live position in a symbol it has demonstrated positive mean
            # backtested alpha for (agent_backtest_runs, populated by P1). No
            # data => blocked (unproven agents never trade live).
            from ...Config.live_trading_gates import passes_alpha_gate, require_positive_alpha_enabled

            if require_positive_alpha_enabled():
                mean_alpha = await self._mean_symbol_alpha(session, agent_id, symbol)
                if not passes_alpha_gate(mean_alpha):
                    record_block(symbol, f"live {signal} {agent_id[:8]}: alpha gate (mean={mean_alpha})")
                    return {"action": "blocked", "reason": "alpha_gate", "agent_id": agent_id}

        # Entry signals
        if current_position is None and signal in ("buy", "long"):
            result = await self._place_entry_order(session, agent, symbol, "long", current_price, candle_data, regime)
            self._record_exchange_result(agent_id, "error" not in result)
            return result
        elif current_position is None and signal in ("sell", "short"):
            # LONG_ONLY gate (default OFF): block short entries for the
            # long-only canary. Exits of existing positions are never gated.
            from ...Config.live_trading_gates import long_only_enabled

            if long_only_enabled():
                from ...Config.asset_selection import record_block

                record_block(symbol, f"live short blocked (LONG_ONLY) {agent_id[:8]}")
                return {"action": "blocked", "reason": "long_only", "agent_id": agent_id}
            result = await self._place_entry_order(session, agent, symbol, "short", current_price, candle_data, regime)
            self._record_exchange_result(agent_id, "error" not in result)
            return result
        # Exit signal
        elif current_position is not None and signal == "close":
            result = await self._place_exit_order(session, agent_id, symbol, current_price, "signal")
            self._record_exchange_result(agent_id, "error" not in result)
            return result

        return None

    async def _evaluate_patterns(
        self,
        agent: Agent,
        candle_data: dict,
        has_position: bool = True,
    ) -> str:
        """
        Evaluate agent's patterns against current market data.

        Aligned with AgentPaperTradingService._evaluate_patterns():
        - Handles 3 pattern formats (dict, nested dict, flat list)
        - Multi-TF confidence (htf_bias)
        - has_position guard for exit conditions
        - Uses PATTERN_MATCH_THRESHOLD (same as paper trading and backtest)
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

        TF_SUFFIXES = ["_1m", "_5m", "_15m", "_1h", "_4h", "_1d"]
        tf_agreement = {}
        for key, val in candle_data.items():
            if any(key.endswith(s) for s in TF_SUFFIXES):
                continue
            if key in ("time", "exchange", "symbol", "timeframe", "open", "high", "low", "close", "volume"):
                continue
            if val is None:
                continue
            agree = 0
            total_tf = 0
            for suffix in TF_SUFFIXES:
                tf_val = candle_data.get(f"{key}{suffix}")
                if tf_val is not None:
                    total_tf += 1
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
                tf_agreement[key] = agree / total_tf

        if tf_agreement:
            avg_agreement = sum(tf_agreement.values()) / len(tf_agreement)
            htf_bias = 0.5 + avg_agreement
        else:
            htf_bias = 1.0

        patterns_flat = []
        ap = agent.assigned_patterns
        if isinstance(ap, list):
            for p in ap:
                if isinstance(p, dict):
                    patterns_flat.append(p)
        elif isinstance(ap, dict):
            for key, value in ap.items():
                if isinstance(value, list):
                    for p in value:
                        if isinstance(p, dict):
                            patterns_flat.append(p)
                elif isinstance(value, dict):
                    value["_pattern_id"] = key
                    patterns_flat.append(value)

        agent_traits = agent.traits or {}
        min_threshold = float(agent_traits.get("min_threshold", PATTERN_MATCH_THRESHOLD))

        for pattern_data in patterns_flat:
            pattern_id = pattern_data.get("pattern_id", pattern_data.get("_pattern_id", "unknown"))
            weight = pattern_data.get("weight", (agent.pattern_weights or {}).get(pattern_id, 1.0))

            entry_conditions = pattern_data.get("entry_conditions", {})
            exit_conditions = pattern_data.get("exit_conditions", {})
            direction = pattern_data.get("direction", "long")

            if entry_conditions:
                try:
                    entry_result = evaluate_conditions(
                        entry_conditions, candle_data, match_threshold=min_threshold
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
                        exit_conditions, candle_data, match_threshold=min_threshold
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

    # =========================================================================
    # ORDER PLACEMENT
    # =========================================================================

    async def _place_entry_order(
        self,
        session: AsyncSession,
        agent: Agent,
        symbol: str,
        side: str,
        price: float,
        candle_data: dict,
        regime: str,
    ) -> dict:
        """
        Place a limit entry order on the exchange.

        Calculates position size from Kelly fraction, applies buffer to price,
        places order via Crypto.com API, and records to database on fill.

        Args:
            session: Database session
            agent: Agent placing the order
            symbol: Trading symbol
            side: "long" or "short"
            price: Signal price
            candle_data: Market data
            regime: Market regime

        Returns:
            Order result dict
        """
        agent_info = self.active_agents[agent.agent_id]

        # Get account balance for position sizing
        balance = await self._get_available_balance()
        if balance <= 0:
            return {"error": "No available balance", "agent_id": agent.agent_id}

        # Position sizing: Kelly fraction capped by max_position_pct
        kelly_fraction = (agent.traits or {}).get("kelly_fraction", 0.1)
        max_pct = agent_info["max_position_pct"]
        position_pct = min(kelly_fraction, max_pct)
        position_size_usd = balance * position_pct
        size = position_size_usd / price if price > 0 else 0

        if size <= 0:
            return {"error": "Position size too small", "agent_id": agent.agent_id}

        # Calculate limit price with buffer
        if side == "long":
            limit_price = price * (1 + self.LIMIT_BUFFER_PCT)
            exchange_side = "buy"
        else:
            limit_price = price * (1 - self.LIMIT_BUFFER_PCT)
            exchange_side = "sell"

        # Pre-order safety gate. EXEC-9: pass the per-symbol min_notional
        # from the exchange's instrument-meta cache through to the
        # validator's min-order-size check, replacing the cross-exchange
        # default. Falls back to the validator's default when the cache
        # has no entry for this symbol (cross-exchange callers, paper).
        open_count = sum(len(info["positions"]) for info in self.active_agents.values())
        per_symbol_min_usd = self._cached_min_notional_usd(symbol)

        gate_kwargs: dict = {}
        if per_symbol_min_usd is not None:
            gate_kwargs["min_order_size_usd"] = per_symbol_min_usd

        # Gate 2: time-tiered per-trade notional cap escalator (default OFF).
        # When enabled, the per-trade ceiling grows with how long live trading
        # has run (Day-1/Week-1/Month-1, validator.get_live_position_cap_usd) but
        # never exceeds the static RISK-1 cap. Off => the static cap as before.
        from ...Config.live_trading_gates import position_cap_escalator_enabled

        if position_cap_escalator_enabled():
            from ...Validation.live_trading_validator import get_live_position_cap_usd

            started = agent_info.get("started_at")
            if started is not None:
                tiered_cap = get_live_position_cap_usd(started.timestamp())
                gate_kwargs["max_notional_usd"] = min(MAX_NOTIONAL_USD_PER_TRADE, tiered_cap)

        ok, gate_errors, adjusted_size_usd = validate_pre_order(
            symbol=symbol,
            order_size_usd=position_size_usd,
            limit_price=limit_price,
            current_price=price,
            available_balance_usd=balance,
            total_balance_usd=balance,
            open_positions_count=open_count,
            session_pnl_usd=agent_info.get("total_pnl", 0.0),
            **gate_kwargs,
        )
        if not ok:
            logger.warning(
                "Pre-order gate rejected entry for agent %s: %s",
                agent.agent_id[:8],
                "; ".join(gate_errors),
            )
            # RISK-1: notional-cap breach is raised as a typed exception so
            # callers can distinguish it from other gate rejections.
            if any("max notional" in e.lower() for e in gate_errors):
                raise OrderRejectedError(
                    code=99001,
                    message=f"Order size exceeds max notional cap ${MAX_NOTIONAL_USD_PER_TRADE:.2f}",
                    raw={"cap_usd": MAX_NOTIONAL_USD_PER_TRADE, "requested_usd": position_size_usd},
                )
            return {"action": "rejected", "agent_id": agent.agent_id, "reasons": gate_errors}

        # Use adjusted size (may be capped by Kelly validator)
        size = adjusted_size_usd / price if price > 0 else 0
        if size <= 0:
            return {"error": "Position size too small after validation", "agent_id": agent.agent_id}

        # Convert symbol to exchange format
        exchange_symbol = self._convert_symbol(symbol)

        # EXEC-1: idempotency key. Generated ONCE per order intent BEFORE
        # the exchange call so a network retry inside _signed_request_with_retry
        # cannot produce a duplicate filled order. trade_id is also generated
        # here (moved up from post-call) so future crash-recovery work
        # (EXEC-11) can match a pending DB row to the in-flight client_oid.
        trade_id = str(uuid.uuid4())
        client_oid = f"{agent.agent_id[:8]}-{trade_id[:8]}-{uuid.uuid4().hex[:12]}"

        # Place limit order on exchange
        logger.info(
            "Agent %s placing LIVE %s %s: signal=%.2f, limit=%.2f, size=%.6f, oid=%s",
            agent.agent_id[:8],
            side,
            symbol,
            price,
            limit_price,
            size,
            client_oid,
        )

        try:
            order_result = await self._client.place_limit_order(
                symbol=exchange_symbol,
                side=exchange_side,
                size=size,
                price=limit_price,
                client_oid=client_oid,
                time_in_force="GTC",
            )
        except OrderRejectedError as exc:
            logger.warning(
                "Order rejected by exchange for agent %s: code=%d symbol=%s side=%s size=%.6f price=%.2f message=%s",
                agent.agent_id[:8],
                exc.code,
                symbol,
                side,
                size,
                limit_price,
                exc.message,
            )
            return {
                "action": "order_failed",
                "error": exc.message,
                "code": exc.code,
                "symbol": symbol,
                "side": side,
                "permanent": True,
            }

        if "error" in order_result:
            logger.error(
                "Order placement failed for agent %s: %s",
                agent.agent_id[:8],
                order_result.get("message"),
            )
            return {
                "action": "order_failed",
                "error": order_result.get("message", "Unknown exchange error"),
                "symbol": symbol,
                "side": side,
            }

        order_id = order_result.get("order_id")
        # trade_id and client_oid were generated above before the exchange call
        # (EXEC-1) so a network retry cannot produce a duplicate filled order.

        # Track the open order
        agent_info["open_orders"][order_id] = {
            "order_id": order_id,
            "trade_id": trade_id,
            "client_oid": client_oid,  # EXEC-8: needed to derive the stop's client_oid
            "symbol": symbol,
            "side": side,
            "signal_price": price,
            "limit_price": limit_price,
            "size": size,
            "size_usd": position_size_usd,
            "regime": regime,
            "placed_at": datetime.now(UTC),
        }

        # Record trade as "pending" in database
        trade = LiveTradeUnified(
            trade_id=trade_id,
            source="live",
            agent_id=agent.agent_id,
            exchange="crypto.com",
            venue_type="perp",
            symbol=symbol,
            side=side,
            entry_time=datetime.now(UTC),
            requested_price=Decimal(str(price)),
            size=Decimal(str(size)),
            size_usd=Decimal(str(position_size_usd)),
            status="pending",
            order_type="limit_buffer",
            order_id=order_id,
            regime=regime,
            trading_mode="mvp_live",
            created_at=datetime.now(UTC),
            # EXEC-1: idempotency key persisted for restart-time reconciliation.
            client_oid=client_oid,
            # EXEC-2: at intent time, requested_size == size; filled_size is NULL
            # until the entry fill arrives.
            requested_size=Decimal(str(size)),
        )
        session.add(trade)
        await session.commit()

        agent_info["daily_trades"] += 1

        return {
            "action": "order_placed",
            "trade_id": trade_id,
            "order_id": order_id,
            "symbol": symbol,
            "side": side,
            "signal_price": price,
            "limit_price": limit_price,
            "size": size,
            "size_usd": position_size_usd,
            "exchange": "crypto.com",
        }

    async def _place_exit_order(
        self,
        session: AsyncSession,
        agent_id: str,
        symbol: str,
        price: float,
        reason: str,
    ) -> dict:
        """
        Place a limit exit order to close a position.

        Uses limit order with buffer for normal exits.
        For urgent exits (bear protection), use _emergency_close() instead.
        """
        agent_info = self.active_agents[agent_id]
        position = agent_info["positions"].get(symbol)

        if not position:
            return {"error": "No position to close", "symbol": symbol}

        side = position["side"]
        size = position["size"]

        # Exit side is opposite of position
        if side == "long":
            limit_price = price * (1 - self.LIMIT_BUFFER_PCT)
            exchange_side = "sell"
        else:
            limit_price = price * (1 + self.LIMIT_BUFFER_PCT)
            exchange_side = "buy"

        exchange_symbol = self._convert_symbol(symbol)

        # EXEC-1: idempotency key for the exit. Same retry-safety guarantee
        # as entry orders. Prefix with "exit-" so log inspection can trivially
        # tell intent at a glance.
        client_oid = f"exit-{agent_id[:8]}-{uuid.uuid4().hex[:16]}"

        try:
            order_result = await self._client.place_limit_order(
                symbol=exchange_symbol,
                side=exchange_side,
                size=size,
                price=limit_price,
                client_oid=client_oid,
                time_in_force="GTC",
            )
        except OrderRejectedError as exc:
            # Permanent rejection on the limit-exit attempt: escalate to a
            # market close so we don't leave the position open.
            logger.warning(
                "Limit exit rejected by exchange for agent %s: code=%d symbol=%s "
                "size=%.6f price=%.2f message=%s — falling back to market close",
                agent_id[:8],
                exc.code,
                symbol,
                size,
                limit_price,
                exc.message,
            )
            return await self._emergency_close(session, agent_id, symbol, price, reason)

        if "error" in order_result:
            # If limit fails, try market order for safety
            logger.warning(
                "Limit exit failed, attempting market order for %s: %s",
                symbol,
                order_result.get("message"),
            )
            return await self._emergency_close(session, agent_id, symbol, price, reason)

        order_id = order_result.get("order_id")

        # Track exit order
        agent_info["open_orders"][order_id] = {
            "order_id": order_id,
            "trade_id": position["trade_id"],
            "symbol": symbol,
            "side": exchange_side,
            "is_exit": True,
            "limit_price": limit_price,
            "size": size,
            "placed_at": datetime.now(UTC),
        }

        logger.info(
            "Agent %s exit order placed for %s: limit=%.2f, reason=%s",
            agent_id[:8],
            symbol,
            limit_price,
            reason,
        )

        return {
            "action": "exit_order_placed",
            "trade_id": position["trade_id"],
            "order_id": order_id,
            "symbol": symbol,
            "exit_price": limit_price,
            "reason": reason,
        }

    async def _emergency_close(
        self,
        session: AsyncSession,
        agent_id: str,
        symbol: str,
        price: float,
        reason: str,
    ) -> dict:
        """
        Emergency close via market order (for bear protection / urgent exits).

        This bypasses limit orders and executes immediately at market price.
        Used when DEFENSIVE regime is detected or limit exit fails.
        """
        agent_info = self.active_agents[agent_id]
        position = agent_info["positions"].get(symbol)

        if not position:
            return {"error": "No position to close", "symbol": symbol}

        side = position["side"]
        size = position["size"]
        exchange_side = "sell" if side == "long" else "buy"
        exchange_symbol = self._convert_symbol(symbol)

        logger.warning(
            "EMERGENCY CLOSE: Agent %s %s %s via MARKET order (reason: %s)",
            agent_id[:8],
            side,
            symbol,
            reason,
        )

        # EXEC-1: idempotency key for the emergency close. Even though this
        # path runs under stress, idempotency still matters: a transient
        # network error followed by an automatic retry must not double-sell.
        client_oid = f"emerg-{agent_id[:8]}-{uuid.uuid4().hex[:16]}"

        try:
            order_result = await self._client.place_market_order(
                symbol=exchange_symbol,
                side=exchange_side,
                size=size,
                client_oid=client_oid,
            )
        except OrderRejectedError as exc:
            logger.error(
                "CRITICAL: Emergency market order REJECTED for %s: code=%d "
                "size=%.6f message=%s — position remains open",
                symbol,
                exc.code,
                size,
                exc.message,
            )
            return {
                "action": "emergency_close_failed",
                "error": exc.message,
                "code": exc.code,
                "symbol": symbol,
                "permanent": True,
            }

        if "error" in order_result:
            logger.error(
                "CRITICAL: Emergency market order FAILED for %s: %s",
                symbol,
                order_result.get("message"),
            )
            return {
                "action": "emergency_close_failed",
                "error": order_result.get("message"),
                "symbol": symbol,
            }

        # Calculate P&L
        fill_price = float(order_result.get("price", price))
        entry_price = float(position["entry_price"])
        size_usd = float(position["size_usd"])
        from ..costs import CRYPTO_COM
        fee_pct = CRYPTO_COM.assumed_round_trip_pct(symbol)
        if entry_price > 0:
            if side == "long":
                pnl_pct = (fill_price - entry_price) / entry_price - fee_pct
            else:
                pnl_pct = (entry_price - fill_price) / entry_price - fee_pct
        else:
            pnl_pct = 0.0

        pnl_usd = position["size_usd"] * pnl_pct

        # Update trade record in database
        result = await session.exec(select(LiveTradeUnified).where(LiveTradeUnified.trade_id == position["trade_id"]))
        trade = result.first()
        if trade:
            trade.exit_time = datetime.now(UTC)
            trade.exit_price = Decimal(str(fill_price))
            trade.pnl_pct = pnl_pct * 100
            trade.pnl_usd = Decimal(str(pnl_usd))
            trade.realized_pnl = Decimal(str(pnl_usd))
            trade.duration_seconds = int((datetime.now(UTC) - position["entry_time"]).total_seconds())
            trade.status = "closed"
            trade.exit_reason = reason
            trade.updated_at = datetime.now(UTC)
            session.add(trade)
            await session.commit()

        # Update local tracking
        agent_info["total_pnl"] += pnl_usd
        del agent_info["positions"][symbol]

        logger.info(
            "EMERGENCY CLOSED: Agent %s %s %s @ %.2f (P&L: %.2f%%, $%.2f)",
            agent_id[:8],
            side,
            symbol,
            fill_price,
            pnl_pct * 100,
            pnl_usd,
        )

        return {
            "action": "emergency_closed",
            "trade_id": position["trade_id"],
            "order_id": order_result.get("order_id"),
            "symbol": symbol,
            "side": side,
            "entry_price": entry_price,
            "exit_price": fill_price,
            "pnl_pct": pnl_pct * 100,
            "pnl_usd": pnl_usd,
            "reason": reason,
        }

    # =========================================================================
    # ORDER STATUS MANAGEMENT
    # =========================================================================

    async def check_order_fills(self, session: AsyncSession) -> list[dict]:
        """
        Poll exchange for order fill status.

        Called periodically to check if pending limit orders have been filled.
        On fill: records entry price, creates position tracking.
        On timeout: cancels stale orders.

        Args:
            session: Database session for updating records

        Returns:
            List of fill/cancel events
        """
        events = []

        for agent_id, agent_info in list(self.active_agents.items()):
            orders_to_remove = []

            for order_id, order_info in list(agent_info["open_orders"].items()):
                symbol = order_info["symbol"]
                exchange_symbol = self._convert_symbol(symbol)

                # Check order status on exchange
                status = await self._client.get_order_status(order_id, exchange_symbol)
                if not status or "error" in status:
                    continue

                order_status = status.get("status", "unknown")

                if order_status == "filled":
                    fill_price = status.get("avg_price", order_info["limit_price"])
                    # EXEC-2 follow-up: dedupe identical fill states. Key on
                    # (order_id, cumulative_quantity) so a re-poll of the same
                    # filled state is a no-op, while a later partial → final
                    # transition (different qty) still progresses.
                    dedupe_qty_raw = status.get("cumulative_quantity", status.get("filled_size", -1))
                    try:
                        dedupe_qty = float(dedupe_qty_raw)
                    except (TypeError, ValueError):
                        dedupe_qty = -1.0
                    fill_key = (order_id, dedupe_qty)
                    if fill_key in self._processed_fills:
                        logger.debug("Duplicate fill event for %s (qty=%s); skipping", order_id, dedupe_qty)
                        orders_to_remove.append(order_id)
                        continue
                    self._processed_fills.add(fill_key)
                    # EXEC-2: read the cumulative filled quantity from the
                    # exchange and pass it through. Crypto.com's polling
                    # response uses ``cumulative_quantity``; tests historically
                    # mocked ``filled_size``. We accept either; if neither is
                    # present we conservatively assume the requested size was
                    # filled (preserves prior behavior on legacy paths).
                    filled_size = status.get("cumulative_quantity")
                    if filled_size is None:
                        filled_size = status.get("filled_size", order_info["size"])
                    try:
                        filled_size = float(filled_size)
                    except (TypeError, ValueError):
                        filled_size = order_info["size"]
                    if filled_size < order_info["size"]:
                        logger.info(
                            "PARTIAL FILL detected: %s requested=%.6f filled=%.6f (%.1f%%)",
                            symbol,
                            order_info["size"],
                            filled_size,
                            (filled_size / order_info["size"] * 100) if order_info["size"] > 0 else 0.0,
                        )
                    # RISK-7: capture realized commission from exchange fill.
                    _raw_commission = status.get("commission", status.get("fee_amount", 0.0))
                    try:
                        _commission_usd = float(_raw_commission)
                    except (TypeError, ValueError):
                        _commission_usd = 0.0
                    event = await self._handle_order_fill(
                        session,
                        agent_id,
                        order_info,
                        fill_price,
                        filled_size,
                        commission_usd=_commission_usd,
                    )
                    if event:
                        events.append(event)
                    orders_to_remove.append(order_id)

                elif order_status in ("cancelled", "rejected", "expired"):
                    logger.info(
                        "Order %s %s for agent %s: %s",
                        order_status,
                        symbol,
                        agent_id[:8],
                        order_id,
                    )
                    orders_to_remove.append(order_id)
                    events.append(
                        {
                            "action": f"order_{order_status}",
                            "order_id": order_id,
                            "symbol": symbol,
                            "agent_id": agent_id,
                        }
                    )

                else:
                    # Check for timeout (5 min unfilled -> cancel)
                    placed_at = order_info.get("placed_at", datetime.now(UTC))
                    elapsed = (datetime.now(UTC) - placed_at).total_seconds()

                    if elapsed > self.ORDER_TIMEOUT:
                        logger.info(
                            "Order timed out (%.0fs), cancelling: %s %s",
                            elapsed,
                            symbol,
                            order_id,
                        )
                        cancelled = await self._client.cancel_order(order_id, exchange_symbol)
                        if cancelled:
                            orders_to_remove.append(order_id)
                            events.append(
                                {
                                    "action": "order_timeout_cancelled",
                                    "order_id": order_id,
                                    "symbol": symbol,
                                    "agent_id": agent_id,
                                    "elapsed_seconds": elapsed,
                                }
                            )

            # Clean up processed orders
            for oid in orders_to_remove:
                agent_info["open_orders"].pop(oid, None)

        return events

    async def _handle_order_fill(
        self,
        session: AsyncSession,
        agent_id: str,
        order_info: dict,
        fill_price: float,
        filled_size: float | None = None,
        commission_usd: float = 0.0,
    ) -> dict | None:
        """
        Handle a confirmed order fill from the exchange.

        Args:
            filled_size: Actual quantity filled by the exchange (may be less
                than ``order_info["size"]`` for partial fills). Per EXEC-2,
                the position is tracked from filled_size, not requested. If
                None (legacy callers), falls back to requested size.

        If it's an entry order: create position tracking + update DB.
        If it's an exit order: calculate P&L + close position.
        """
        # EXEC-2: filled_size is the source of truth from this point forward.
        # Position size, P&L, and exit-order sizing all derive from this.
        # If a caller didn't supply it (legacy), conservatively use requested.
        if filled_size is None:
            filled_size = float(order_info["size"])
        agent_info = self.active_agents.get(agent_id)
        if not agent_info:
            return None

        symbol = order_info["symbol"]
        trade_id = order_info["trade_id"]
        is_exit = order_info.get("is_exit", False)

        if is_exit:
            # Handle exit fill
            position = agent_info["positions"].get(symbol)
            if not position:
                return None

            # EXEC-8: cancel the resting protective stop before processing
            # the software-side exit fill, otherwise both orders could fire
            # and double-close the position. Best-effort: log on failure but
            # don't block the exit (the position is closing either way).
            stop_order_id = position.get("stop_order_id")
            if stop_order_id:
                try:
                    exchange_sym = self._convert_symbol(symbol)
                    cancelled = await self._client.cancel_order(stop_order_id, exchange_sym)
                    if cancelled:
                        logger.info(
                            "Cancelled protective stop %s on software exit for %s",
                            stop_order_id,
                            symbol,
                        )
                    else:
                        logger.warning(
                            "Stop cancel returned False for %s on exit (may have already triggered)",
                            stop_order_id,
                        )
                except Exception as e:
                    logger.warning("Stop cancel raised on exit for %s: %s", stop_order_id, e)

            entry_price = float(position["entry_price"])
            size_usd = float(position["size_usd"])
            side = position["side"]

            from ..costs import CRYPTO_COM
            fee_pct = CRYPTO_COM.assumed_round_trip_pct(symbol)
            if entry_price > 0:
                if side == "long":
                    pnl_pct = (fill_price - entry_price) / entry_price - fee_pct
                else:
                    pnl_pct = (entry_price - fill_price) / entry_price - fee_pct
            else:
                pnl_pct = 0.0

            pnl_usd = size_usd * pnl_pct

            # Update DB record
            result = await session.exec(select(LiveTradeUnified).where(LiveTradeUnified.trade_id == trade_id))
            trade = result.first()
            if trade:
                trade.exit_time = datetime.now(UTC)
                trade.exit_price = Decimal(str(fill_price))
                trade.pnl_pct = pnl_pct * 100
                trade.pnl_usd = Decimal(str(pnl_usd))
                trade.realized_pnl = Decimal(str(pnl_usd))
                trade.duration_seconds = int((datetime.now(UTC) - position["entry_time"]).total_seconds())
                trade.status = "closed"
                trade.exit_reason = "signal"
                trade.updated_at = datetime.now(UTC)
                session.add(trade)
                await session.commit()

            agent_info["total_pnl"] += pnl_usd
            del agent_info["positions"][symbol]

            logger.info(
                "LIVE EXIT FILLED: Agent %s %s %s @ %.2f (P&L: %.2f%%)",
                agent_id[:8],
                side,
                symbol,
                fill_price,
                pnl_pct * 100,
            )

            return {
                "action": "exit_filled",
                "trade_id": trade_id,
                "symbol": symbol,
                "side": side,
                "entry_price": entry_price,
                "exit_price": fill_price,
                "pnl_pct": pnl_pct * 100,
                "pnl_usd": pnl_usd,
            }

        else:
            # Handle entry fill
            slippage_pct = (
                abs(fill_price - order_info["signal_price"]) / order_info["signal_price"] * 100
                if order_info["signal_price"] > 0
                else 0.0
            )

            # Warn if slippage exceeds regime-tiered tolerance
            _regime_for_slip = order_info.get("regime", "unknown")
            slip_ok, slip_msg = validate_slippage(
                fill_price, order_info["limit_price"], regime=_regime_for_slip
            )
            if not slip_ok:
                logger.warning("High slippage on fill for %s: %s", symbol, slip_msg)
                self._check_slippage_abort(agent_id, slippage_pct, _regime_for_slip)

            # EXEC-2: position is sized from what actually filled, not what
            # was requested. Exit orders, P&L, and stop sizing all read from
            # position["size"] / position["size_usd"], so this assignment is
            # the single source of truth that protects every downstream path.
            filled_size_usd = filled_size * fill_price
            is_partial = filled_size < float(order_info["size"])
            position_status = "open_partial" if is_partial else "open"

            # Derive trailing-stop trail_pct from per-asset table at fill time.
            _asset_base = symbol.replace("-USDT", "").replace("-USD", "").upper()
            _trail_pct = self.get_trail_pct_for_asset(_asset_base)

            agent_info["positions"][symbol] = {
                "trade_id": trade_id,
                "side": order_info["side"],
                "entry_price": fill_price,
                "size": filled_size,
                "size_usd": filled_size_usd,
                "requested_size": float(order_info["size"]),
                "entry_time": datetime.now(UTC),
                # Trailing stop fields (Task 2.1)
                "peak_price": fill_price,
                "trailing_stop_price": 0.0,
                "breakeven_activated": False,
                "revision_count": 0,
                "trail_pct": _trail_pct,
            }
            agent_info["trades_count"] += 1

            # Update DB record with fill price + actual filled size.
            # The dedicated requested_size / filled_size columns from the
            # EXEC-2 spec are deferred to a follow-up migration; for now
            # the existing ``size`` field is updated to reflect the truth
            # (what we actually hold) so audit queries see the real number.
            result = await session.exec(select(LiveTradeUnified).where(LiveTradeUnified.trade_id == trade_id))
            trade = result.first()
            if trade:
                trade.entry_price = Decimal(str(fill_price))
                trade.size = Decimal(str(filled_size))
                trade.size_usd = Decimal(str(filled_size_usd))
                # EXEC-2: explicit filled_size column now exists; populate it
                # alongside the legacy `size` field. requested_size was set at
                # intent time and stays untouched here so the partial-fill
                # delta is queryable as `requested_size - filled_size`.
                trade.filled_size = Decimal(str(filled_size))
                trade.slippage_pct = slippage_pct
                trade.status = position_status
                trade.updated_at = datetime.now(UTC)
                # RISK-7: record exchange-reported fee for cost-drift analysis.
                if commission_usd > 0:
                    existing = float(trade.fees_usd or 0)
                    trade.fees_usd = Decimal(str(existing + commission_usd))
                session.add(trade)
                await session.commit()

            logger.info(
                "LIVE ENTRY FILLED: Agent %s %s %s @ %.2f filled=%.6f/%.6f (signal=%.2f, slippage=%.3f%%)",
                agent_id[:8],
                order_info["side"],
                symbol,
                fill_price,
                filled_size,
                float(order_info["size"]),
                order_info["signal_price"],
                slippage_pct,
            )

            # EXEC-8: place a protective stop on the exchange. If this fails
            # after retries, force-close the position via market order so the
            # caller never has a naked unprotected long/short. The stop's
            # order_id is tracked on the position; the software-side polling
            # loop continues running as a redundant tighten-stop monitor.
            stop_event = await self._place_protective_stop(
                session=session,
                agent_id=agent_id,
                order_info=order_info,
                fill_price=fill_price,
                filled_size=filled_size,
            )

            return {
                "action": "entry_filled",
                "trade_id": trade_id,
                "order_id": order_info["order_id"],
                "symbol": symbol,
                "side": order_info["side"],
                "fill_price": fill_price,
                "size": filled_size,
                "size_usd": filled_size_usd,
                "requested_size": float(order_info["size"]),
                "is_partial": is_partial,
                "signal_price": order_info["signal_price"],
                "slippage_pct": slippage_pct,
                "stop_order_id": stop_event.get("stop_order_id"),
                "stop_trigger_price": stop_event.get("trigger_price"),
                "stop_status": stop_event.get("status"),  # "placed" | "force_closed"
            }

    async def _mean_symbol_alpha(self, session, agent_id: str, symbol: str) -> float | None:
        """Mean backtested alpha_pct for this agent+symbol from agent_backtest_runs.

        Returns None when there are no completed runs for the symbol (the
        alpha gate treats that as a fail). Symbol is normalized to the bare base
        ('BTC-USDT' -> 'BTC') to match how agent_backtest_runs stores it.
        """
        from sqlalchemy import text

        from ...Config.asset_selection import normalize_asset

        base = normalize_asset(symbol)
        row = await session.execute(
            text(
                "SELECT avg(alpha_pct) FROM agent_backtest_runs "
                "WHERE agent_id = :a AND symbol = :s AND alpha_pct IS NOT NULL"
            ),
            {"a": agent_id, "s": base},
        )
        val = row.scalar()
        return float(val) if val is not None else None

    def _cached_min_notional_usd(self, symbol: str) -> float | None:
        """
        Look up the per-symbol min_notional_usd from the client's precision cache.

        Returns None if the client doesn't have the cache (ccxt backend) or
        the symbol isn't loaded yet — callers fall back to the validator's
        cross-exchange default in that case. Symbol may be in internal form
        (e.g. 'BTC-USDT'); _convert_symbol normalizes to exchange form.
        """
        if self._client is None:
            return None
        cache = getattr(self._client, "_instrument_meta", None)
        if not cache:
            return None
        exchange_sym = self._convert_symbol(symbol)
        meta = cache.get(exchange_sym)
        if meta is None:
            return None
        try:
            return float(meta.min_notional_usd)
        except (TypeError, ValueError, AttributeError):
            return None

    async def _place_protective_stop(
        self,
        session: AsyncSession,
        agent_id: str,
        order_info: dict,
        fill_price: float,
        filled_size: float,
    ) -> dict:
        """
        Place an exchange-side stop-loss for a freshly-filled position.

        Retries up to STOP_PLACEMENT_RETRIES times with exponential backoff.
        If every attempt fails, escalates to an emergency market close so
        the agent does not hold an unprotected position. The stop's order_id
        is recorded on agent_info["positions"][symbol]["stop_order_id"] so
        software-side exits can cancel it (preventing double-exit).

        Returns:
            ``{"status": "placed", "stop_order_id": ..., "trigger_price": ...}``
            on success, or ``{"status": "force_closed", ...}`` when fallback
            market close was triggered. Never raises — failure is operational
            information for the caller, not an exception.
        """
        symbol = order_info["symbol"]
        side = order_info["side"]
        position_side = "long" if side == "long" or side == "buy" else "short"

        # Per-agent stop_loss_pct override falls back to the service-level
        # default. Sourced from agent_info[traits] or the live agent record
        # if the trait was set there. Bounded to (0, 0.5] — anything wider
        # than 50% would defeat the protective purpose; anything <= 0 is a
        # config error and we refuse rather than placing a meaningless stop.
        agent_info = self.active_agents.get(agent_id, {})
        traits = agent_info.get("traits") or {}
        stop_pct = traits.get("stop_loss_pct", self.STOP_LOSS_PCT)
        try:
            stop_pct = float(stop_pct)
        except (TypeError, ValueError):
            stop_pct = self.STOP_LOSS_PCT
        if not (0.0 < stop_pct <= 0.5):
            logger.warning(
                "Invalid stop_loss_pct=%s for agent %s; using default %.3f",
                stop_pct,
                agent_id[:8],
                self.STOP_LOSS_PCT,
            )
            stop_pct = self.STOP_LOSS_PCT

        # Trigger price: floor for longs, ceiling for shorts. The exchange-side
        # order side is the opposite of position direction (sell to close long).
        if position_side == "long":
            trigger_price = fill_price * (1 - stop_pct)
            stop_side = "sell"
        else:
            trigger_price = fill_price * (1 + stop_pct)
            stop_side = "buy"

        entry_client_oid = order_info.get("client_oid", "")
        stop_client_oid = f"{entry_client_oid}-stop"
        exchange_symbol = self._convert_symbol(symbol)

        last_error: str | None = None
        for attempt in range(self.STOP_PLACEMENT_RETRIES):
            try:
                stop_result = await self._client.place_stop_loss_order(
                    symbol=exchange_symbol,
                    side=stop_side,
                    size=filled_size,
                    trigger_price=trigger_price,
                    client_oid=stop_client_oid,
                )
                if "error" in stop_result:
                    last_error = str(stop_result.get("message", "unknown"))
                    logger.warning(
                        "Stop placement attempt %d/%d failed for %s: %s",
                        attempt + 1,
                        self.STOP_PLACEMENT_RETRIES,
                        symbol,
                        last_error,
                    )
                    await asyncio.sleep(self.STOP_PLACEMENT_BACKOFF_SEC * (2**attempt))
                    continue

                # Success — record the stop order on the position.
                stop_order_id = stop_result.get("order_id")
                position = self.active_agents[agent_id]["positions"].get(symbol)
                if position is not None:
                    position["stop_order_id"] = stop_order_id
                    position["stop_trigger_price"] = trigger_price

                # EXEC-8: persist the stop_order_id on the trade row so a
                # process restart can reconcile resting stops to positions.
                trade_id = order_info.get("trade_id")
                if trade_id:
                    try:
                        result = await session.exec(
                            select(LiveTradeUnified).where(LiveTradeUnified.trade_id == trade_id)
                        )
                        trade = result.first()
                        if trade:
                            trade.stop_order_id = stop_order_id
                            session.add(trade)
                            await session.commit()
                    except Exception as e:
                        logger.warning("Failed to persist stop_order_id for %s: %s", trade_id, e)

                logger.info(
                    "Protective stop placed for agent %s %s %s: trigger=%.2f size=%.6f stop_id=%s",
                    agent_id[:8],
                    position_side,
                    symbol,
                    trigger_price,
                    filled_size,
                    stop_order_id,
                )
                return {
                    "status": "placed",
                    "stop_order_id": stop_order_id,
                    "trigger_price": trigger_price,
                }

            except OrderRejectedError as exc:
                last_error = f"code={exc.code}: {exc.message}"
                logger.warning(
                    "Stop placement attempt %d/%d rejected for %s: %s",
                    attempt + 1,
                    self.STOP_PLACEMENT_RETRIES,
                    symbol,
                    last_error,
                )
                await asyncio.sleep(self.STOP_PLACEMENT_BACKOFF_SEC * (2**attempt))

        # All retries exhausted. The position is currently unprotected — close
        # it immediately with a market order to cap loss at current slippage
        # rather than leaving it exposed.
        logger.critical(
            "STOP PLACEMENT FAILED after %d retries for agent %s %s — "
            "force-closing position to prevent naked exposure. last_error=%s",
            self.STOP_PLACEMENT_RETRIES,
            agent_id[:8],
            symbol,
            last_error,
        )
        await self._emergency_close(session, agent_id, symbol, fill_price, reason="stop_placement_failed")
        return {
            "status": "force_closed",
            "stop_order_id": None,
            "trigger_price": trigger_price,
            "last_error": last_error,
        }

    # =========================================================================
    # POSITION MANAGEMENT (USER OVERRIDES)
    # =========================================================================

    async def close_position(
        self,
        session: AsyncSession,
        agent_id: str,
        symbol: str,
        urgency: str = "normal",
    ) -> dict:
        """
        Close a position for an agent.

        Args:
            session: Database session
            agent_id: Agent whose position to close
            symbol: Symbol to close
            urgency: "normal" (limit order) or "urgent" (market order)

        Returns:
            Close result dict
        """
        if agent_id not in self.active_agents:
            return {"error": "Agent not actively trading"}

        agent_info = self.active_agents[agent_id]
        position = agent_info["positions"].get(symbol)

        if not position:
            return {"error": "No position for symbol", "symbol": symbol}

        # Get current price for the close
        exchange_symbol = self._convert_symbol(symbol)
        ticker = await self._client.get_ticker(exchange_symbol)
        current_price = ticker.get("price", 0)

        if current_price <= 0:
            return {"error": "Could not get current price", "symbol": symbol}

        if urgency == "urgent":
            return await self._emergency_close(session, agent_id, symbol, current_price, "manual_urgent")
        else:
            return await self._place_exit_order(session, agent_id, symbol, current_price, "manual_override")

    async def close_all_positions(
        self,
        session: AsyncSession,
        agent_id: str,
    ) -> dict:
        """
        Close all positions for an agent via market orders.

        Emergency exit mechanism. All positions closed immediately.
        """
        if agent_id not in self.active_agents:
            return {"error": "Agent not actively trading"}

        agent_info = self.active_agents[agent_id]
        positions_to_close = list(agent_info["positions"].keys())

        if not positions_to_close:
            return {"status": "no_positions", "agent_id": agent_id}

        # Cancel all open orders first
        await self._cancel_open_orders(agent_id)

        closed = []
        errors = []

        for symbol in positions_to_close:
            exchange_symbol = self._convert_symbol(symbol)
            ticker = await self._client.get_ticker(exchange_symbol)
            current_price = ticker.get("price", 0)

            if current_price <= 0:
                errors.append({"symbol": symbol, "error": "No price available"})
                continue

            result = await self._emergency_close(session, agent_id, symbol, current_price, "close_all_override")

            if "error" in result:
                errors.append({"symbol": symbol, "error": result["error"]})
            else:
                closed.append(result)

        total_pnl = sum(c.get("pnl_usd", 0) for c in closed)

        return {
            "status": "closed_all",
            "agent_id": agent_id,
            "positions_closed": len(closed),
            "total_pnl_usd": total_pnl,
            "closed": closed,
            "errors": errors if errors else None,
        }

    async def pause_trading(self, agent_id: str) -> dict:
        """Pause trading for an agent (keeps positions, stops new trades)."""
        if agent_id not in self.active_agents:
            return {"error": "Agent not actively trading"}

        agent_info = self.active_agents[agent_id]
        if agent_info.get("paused", False):
            return {"error": "Agent already paused"}

        agent_info["paused"] = True
        agent_info["paused_at"] = datetime.now(UTC)

        logger.info("Paused LIVE trading for agent %s", agent_id[:8])
        return {
            "status": "paused",
            "agent_id": agent_id,
            "open_positions": len(agent_info["positions"]),
        }

    async def resume_trading(self, agent_id: str) -> dict:
        """Resume trading for a paused agent."""
        if agent_id not in self.active_agents:
            return {"error": "Agent not actively trading"}

        agent_info = self.active_agents[agent_id]
        if not agent_info.get("paused", False):
            return {"error": "Agent not paused"}

        agent_info["paused"] = False
        paused_at = agent_info.pop("paused_at", None)
        pause_duration = 0
        if paused_at:
            pause_duration = (datetime.now(UTC) - paused_at).total_seconds()

        logger.info("Resumed LIVE trading for agent %s (paused %.0fs)", agent_id[:8], pause_duration)
        return {
            "status": "resumed",
            "agent_id": agent_id,
            "pause_duration_seconds": pause_duration,
        }

    # =========================================================================
    # ACCOUNT AND POSITION QUERIES
    # =========================================================================

    async def get_account_state(self) -> dict:
        """
        Get current exchange account state.

        Returns balances and positions directly from the exchange.
        """
        if not self.is_ready():
            return {"error": "Exchange not initialized"}

        balance = await self._client.get_account_balance()
        positions = await self._client.get_positions()

        return {
            "balances": balance,
            "positions": positions,
            "exchange": "crypto.com",
            "environment": "sandbox" if self.use_sandbox else "production",
        }

    async def get_active_agents(self) -> list[dict]:
        """Get all actively live trading agents."""
        result = []
        for agent_id, info in self.active_agents.items():
            result.append(
                {
                    "agent_id": agent_id,
                    "agent_name": info["agent_name"],
                    "symbols": info["symbols"],
                    "positions": len(info["positions"]),
                    "open_orders": len(info["open_orders"]),
                    "trades_count": info["trades_count"],
                    "total_pnl": info["total_pnl"],
                    "daily_trades": info["daily_trades"],
                    "max_daily_trades": info["max_daily_trades"],
                    "status": "paused" if info.get("paused") else "trading",
                    "started_at": info["started_at"].isoformat(),
                }
            )
        return result

    async def sync_positions(self, session: AsyncSession) -> dict:
        """
        Reconcile local position tracking with exchange positions.

        Checks exchange for actual positions and compares with local state.
        Reports discrepancies for manual resolution.

        Returns:
            Sync report with any discrepancies found
        """
        if not self.is_ready():
            return {"error": "Exchange not initialized"}

        exchange_positions = await self._client.get_positions()
        discrepancies = []

        # Check each exchange position against local tracking
        for ex_pos in exchange_positions:
            symbol = ex_pos["symbol"]
            local_symbol = self._reverse_convert_symbol(symbol)

            found_locally = False
            for agent_id, info in self.active_agents.items():
                local_pos = info["positions"].get(local_symbol)
                if local_pos:
                    found_locally = True
                    size_diff = abs(ex_pos["size"] - local_pos["size"])
                    if size_diff > 0.0001:
                        discrepancies.append(
                            {
                                "type": "size_mismatch",
                                "symbol": local_symbol,
                                "agent_id": agent_id,
                                "local_size": local_pos["size"],
                                "exchange_size": ex_pos["size"],
                            }
                        )
                    break

            if not found_locally:
                discrepancies.append(
                    {
                        "type": "untracked_position",
                        "symbol": local_symbol,
                        "exchange_side": ex_pos["side"],
                        "exchange_size": ex_pos["size"],
                    }
                )

        return {
            "exchange_positions": len(exchange_positions),
            "local_positions": sum(len(info["positions"]) for info in self.active_agents.values()),
            "discrepancies": discrepancies,
            "synced_at": datetime.now(UTC).isoformat(),
        }

    # =========================================================================
    # RISK CONTROLS (Circuit Breaker + Exchange Health)
    # =========================================================================

    async def _check_circuit_breaker(self, agent_id: str) -> bool:
        """Returns True if agent should be halted due to excessive drawdown."""
        if agent_id not in self.active_agents:
            return False

        try:
            balance_data = await self._client.get_account_balance()
            if not balance_data or (isinstance(balance_data, dict) and "error" in balance_data):
                return False

            current_equity = float(balance_data.get("total_equity", balance_data.get("USD", 0)))
            if current_equity <= 0:
                return False

            peak = self._peak_equities.get(agent_id, current_equity)
            if current_equity > peak:
                self._peak_equities[agent_id] = current_equity
                peak = current_equity

            drawdown = (peak - current_equity) / peak

            if drawdown >= self.MAX_DRAWDOWN_PCT:
                logger.warning(
                    "CIRCUIT BREAKER: Agent %s drawdown %.1f%% >= %.0f%%, halting",
                    agent_id[:8],
                    drawdown * 100,
                    self.MAX_DRAWDOWN_PCT * 100,
                )
                await self.stop_live_trading(agent_id, reason="circuit_breaker")
                return True

            return False
        except Exception as e:
            logger.error("Circuit breaker check failed for %s: %s", agent_id[:8], e)
            return False

    async def _check_exchange_health(self, agent_id: str) -> bool:
        """Returns True if exchange is healthy, False if degraded."""
        failures = self._consecutive_failures.get(agent_id, 0)
        if failures >= self.MAX_CONSECUTIVE_FAILURES:
            logger.warning(
                "Agent %s paused: %d consecutive exchange failures",
                agent_id[:8],
                failures,
            )
            return False
        return True

    def _record_exchange_result(self, agent_id: str, success: bool):
        """Track consecutive exchange failures per agent."""
        if success:
            self._consecutive_failures[agent_id] = 0
        else:
            self._consecutive_failures[agent_id] = self._consecutive_failures.get(agent_id, 0) + 1

    # =========================================================================
    # UTILITIES
    # =========================================================================

    async def _get_available_balance(self) -> float:
        """Get available USD balance from exchange."""
        if not self._client:
            return 0.0

        balances = await self._client.get_account_balance()
        return balances.get("USD", 0.0)

    async def _cancel_open_orders(self, agent_id: str, agent_info: dict | None = None) -> int:
        """Cancel all open orders for an agent on the exchange."""
        if agent_info is None:
            agent_info = self.active_agents.get(agent_id)
        if not agent_info:
            return 0

        cancelled = 0
        for order_id, order_info in list(agent_info["open_orders"].items()):
            exchange_symbol = self._convert_symbol(order_info["symbol"])
            success = await self._client.cancel_order(order_id, exchange_symbol)
            if success:
                cancelled += 1

        agent_info["open_orders"].clear()
        return cancelled

    def _convert_symbol(self, symbol: str) -> str:
        """Convert internal symbol format to Crypto.com format."""
        # BTC-USDT -> BTCUSD-PERP
        base = symbol.replace("-USDT", "").replace("-USD", "").replace("USDT", "")
        return f"{base}USD-PERP"

    def _reverse_convert_symbol(self, exchange_symbol: str) -> str:
        """Convert Crypto.com symbol back to internal format."""
        # BTCUSD-PERP -> BTC-USDT
        base = exchange_symbol.replace("USD-PERP", "").replace("USD", "")
        return f"{base}-USDT"

    # =========================================================================
    # TRAILING STOP (Task 2.1)
    # =========================================================================

    # Per-asset ATR-proxy trailing percentages and activation thresholds.
    # Values are (activation_pct, trail_pct). Floor=1.5%, cap=5.0%.
    _ASSET_TRAIL_TABLE: dict[str, tuple[float, float]] = {
        "BTC": (0.8, 0.8),
        "ETH": (1.0, 1.2),
        "SOL": (1.5, 2.0),
        "BNB": (1.0, 1.0),
        "XRP": (1.2, 1.6),
        "ADA": (1.5, 2.0),
        "AVAX": (1.8, 2.4),
        "DOGE": (2.5, 3.0),
    }
    _TRAIL_PCT_FLOOR = 1.5
    _TRAIL_PCT_CAP = 5.0

    def get_trail_pct_for_asset(self, asset: str) -> float:
        """Return the trailing-stop percentage for a given asset ticker."""
        row = self._ASSET_TRAIL_TABLE.get(asset.upper())
        if row is None:
            return self._TRAIL_PCT_FLOOR
        _, trail_pct = row
        return max(self._TRAIL_PCT_FLOOR, min(self._TRAIL_PCT_CAP, trail_pct))

    def _update_trailing_stop(self, position: dict, current_price: float) -> bool:
        """
        Ratchet the trailing stop for a live position.

        Mirrors local_agents/backtest/engine.py:430-495 (update_trailing_stop).
        LONG: stop rises monotonically as peak_price rises.
        SHORT: stop falls monotonically as peak_price falls.

        Returns True when the stop has been breached (caller should close).
        Mutates position in-place.
        """
        entry_price: float = float(position.get("entry_price", 0.0))
        if entry_price <= 0:
            return False

        side: str = position.get("side", "buy")
        is_long = side in ("buy", "long")

        trail_pct: float = float(position.get("trail_pct", self._TRAIL_PCT_FLOOR))

        # Update peak (best price in our favour).
        peak: float = float(position.get("peak_price") or entry_price)
        if is_long:
            if current_price > peak:
                position["peak_price"] = current_price
                peak = current_price
        else:
            if peak == 0.0 or current_price < peak:
                position["peak_price"] = current_price
                peak = current_price

        current_stop: float = float(position.get("trailing_stop_price") or 0.0)

        # Ratchet: for longs move stop up, for shorts move stop down; never reverse.
        if is_long:
            new_stop = peak * (1.0 - trail_pct / 100.0)
            if new_stop > current_stop:
                position["trailing_stop_price"] = new_stop
                current_stop = new_stop
            return current_stop > 0.0 and current_price <= current_stop
        else:
            new_stop = peak * (1.0 + trail_pct / 100.0)
            if current_stop == 0.0 or new_stop < current_stop:
                position["trailing_stop_price"] = new_stop
                current_stop = new_stop
            return current_stop > 0.0 and current_price >= current_stop

    # Minimum fractional price movement required before an amend is worth sending.
    _MIN_STOP_AMEND_DELTA_PCT: float = 0.2

    # Per-asset-class reprice policy for pending limit orders (Task 2.4).
    # T: seconds unfilled before reprice is considered.
    # B: adverse mid movement in bps that triggers reprice.
    # M: same-side mid movement in bps that triggers reprice.
    # max_requotes: after this many reprices, escalate to taker market order.
    _REPRICE_TIER_TABLE: dict[str, dict] = {
        "BTC":  {"T": 30,  "B": 5,  "M": 15, "max_requotes": 3},
        "ETH":  {"T": 30,  "B": 5,  "M": 15, "max_requotes": 3},
        "SOL":  {"T": 45,  "B": 10, "M": 25, "max_requotes": 3},
        "BNB":  {"T": 45,  "B": 10, "M": 25, "max_requotes": 3},
        "AVAX": {"T": 45,  "B": 10, "M": 25, "max_requotes": 3},
        "XRP":  {"T": 60,  "B": 15, "M": 40, "max_requotes": 2},
        "ADA":  {"T": 60,  "B": 15, "M": 40, "max_requotes": 2},
        "DOGE": {"T": 60,  "B": 15, "M": 40, "max_requotes": 2},
    }
    _REPRICE_TIER_DEFAULT: dict = {"T": 45, "B": 10, "M": 25, "max_requotes": 3}

    def _get_reprice_params(self, symbol: str) -> dict:
        """Return the reprice-tier params for a given symbol (e.g. 'BTCUSD-PERP')."""
        asset = symbol.replace("-USDT", "").replace("-USD", "").replace("-PERP", "").upper()
        return self._REPRICE_TIER_TABLE.get(asset, self._REPRICE_TIER_DEFAULT)

    async def _amend_protective_stop(
        self,
        position: dict,
        new_trigger_price: float,
    ) -> None:
        """
        Replace the exchange-side protective stop with a new trigger price.

        Crypto.com has no native amend, so this cancel-and-replaces.
        Rate-limited: skips when the delta vs the current stop is below
        _MIN_STOP_AMEND_DELTA_PCT (0.2%).

        Atomicity:
        - protection_state = PROTECTED_PENDING_REPLACE between cancel and place
        - On success: PROTECTED, stop_order_id updated, revision_count incremented
        - On cancel failure: old stop preserved, exception re-raised
        - On place failure: retry up to 3×; on exhaustion: DEGRADED + log ERROR
        """
        current_stop = float(position.get("trailing_stop_price") or 0.0)
        if current_stop > 0.0:
            delta_pct = abs(new_trigger_price - current_stop) / current_stop * 100.0
            if delta_pct < self._MIN_STOP_AMEND_DELTA_PCT:
                return

        old_order_id = position.get("stop_order_id", "")
        symbol = position.get("symbol", "")
        entry_client_oid = position.get("entry_client_oid", "entry")
        revision = int(position.get("revision_count", 0)) + 1

        # Cancel the old stop — if this fails, keep old stop and propagate
        await self._rest_client.cancel_order(old_order_id, symbol=symbol)

        # Mark pending — unprotected window starts here
        position["protection_state"] = "PROTECTED_PENDING_REPLACE"

        new_client_oid = f"{entry_client_oid}-stop-{revision}"
        new_order_id: str | None = None
        last_exc: Exception | None = None

        for _attempt in range(3):
            try:
                result = await self._rest_client.place_stop_loss_order(
                    symbol=symbol,
                    side=position.get("side", "buy"),
                    size=float(position.get("size", 0.0)),
                    trigger_price=new_trigger_price,
                    client_oid=new_client_oid,
                )
                new_order_id = result.get("order_id", "")
                break
            except Exception as exc:
                last_exc = exc
                await asyncio.sleep(0.5 * (2 ** _attempt))

        if new_order_id is None:
            position["protection_state"] = "DEGRADED"
            logging.getLogger(__name__).error(
                "STOP_UNPROTECTED: failed to place replacement stop for %s after 3 attempts: %s",
                symbol,
                last_exc,
            )
            return

        position["stop_order_id"] = new_order_id
        position["revision_count"] = revision
        position["protection_state"] = "PROTECTED"

    async def _reprice_pending_entries(self, session: "AsyncSession") -> None:
        """
        Chase unfilled limit entry orders by repricing when stale.

        Criteria (per-asset-class tier): order is unfilled for >= T sec AND
        market mid has moved >= B bps adverse OR >= M bps same-side.

        On max_requotes exhaustion, escalates to market order.
        ALREADY_FILLED (exchange returns FILLED while we try to cancel) is
        handled: do not place replacement, mark fill normally on next poll.
        """
        for agent_id, agent_info in list(self.active_agents.items()):
            for order_id, order_info in list(agent_info["open_orders"].items()):
                if order_info.get("order_type") != "LIMIT":
                    continue
                placed_at = order_info.get("placed_at")
                if placed_at is None:
                    continue
                elapsed = (datetime.now(UTC) - placed_at).total_seconds()
                symbol = order_info["symbol"]
                params = self._get_reprice_params(symbol)
                if elapsed < params["T"]:
                    continue

                # Check if mid has moved enough to warrant a reprice
                current_mid = order_info.get("current_mid")
                if current_mid is None or current_mid <= 0:
                    continue

                limit_price = float(order_info.get("limit_price", 0.0))
                if limit_price <= 0:
                    continue

                mid_delta_bps = abs(current_mid - limit_price) / limit_price * 10000.0
                side = order_info.get("side", "buy")
                is_long = side in ("buy", "long")
                adverse = (is_long and current_mid < limit_price) or (
                    not is_long and current_mid > limit_price
                )

                if not (
                    (adverse and mid_delta_bps >= params["B"])
                    or (not adverse and mid_delta_bps >= params["M"])
                ):
                    continue

                requote_count = int(order_info.get("requote_count", 0))
                if requote_count >= params["max_requotes"]:
                    # Escalate to taker market order
                    try:
                        await self._client.cancel_order(order_id, self._convert_symbol(symbol))
                    except Exception:
                        continue
                    try:
                        await self._place_entry_order(
                            session=session,
                            agent=agent_info.get("agent_obj"),
                            symbol=symbol,
                            direction=side,
                            current_price=current_mid,
                            candle_data=order_info.get("candle_data", {}),
                            regime=order_info.get("regime", "unknown"),
                            force_market=True,
                        )
                    except Exception:
                        pass
                    continue

                # Reprice via cancel-and-replace
                client_oid_root = order_info.get("client_oid", order_id)
                try:
                    new_result = await self._rest_client.replace_limit_order(
                        order_id=order_id,
                        symbol=self._convert_symbol(symbol),
                        new_price=current_mid,
                        new_size=float(order_info.get("size", 0.0)),
                        client_oid_root=client_oid_root,
                        revision=requote_count + 1,
                        side=side,
                    )
                    new_order_id = new_result.get("order_id")
                    if new_order_id:
                        agent_info["open_orders"].pop(order_id, None)
                        order_info["requote_count"] = requote_count + 1
                        order_info["placed_at"] = datetime.now(UTC)
                        order_info["limit_price"] = current_mid
                        agent_info["open_orders"][new_order_id] = order_info
                except Exception as exc:
                    logger.warning("Reprice failed for %s/%s: %s", symbol, order_id, exc)

    _SLIPPAGE_ABORT_COOLDOWN_SEC: float = 60.0

    def _check_slippage_abort(
        self,
        agent_id: str,
        slippage_pct: float,
        regime: str,
    ) -> None:
        """
        If slippage exceeds 2x the regime threshold, place agent in a 60s entry cooldown.
        Must not affect fitness or historical scoring — only gates new entries.
        """
        from Fast_Swarm.Validation.live_trading_validator import get_regime_slippage_threshold
        import time

        threshold = get_regime_slippage_threshold(regime)
        if slippage_pct > 2.0 * threshold:
            deadline = time.monotonic() + self._SLIPPAGE_ABORT_COOLDOWN_SEC
            self._abort_entry_until[agent_id] = deadline
            logger.warning(
                "Slippage %.3f%% exceeds 2x regime threshold %.3f%% (%s) "
                "— gating new entries for %s for %.0fs",
                slippage_pct,
                threshold,
                regime,
                agent_id,
                self._SLIPPAGE_ABORT_COOLDOWN_SEC,
            )

    def _is_entry_aborted(self, agent_id: str) -> bool:
        """Return True if agent is within its slippage-abort cooldown window."""
        import time

        deadline = self._abort_entry_until.get(agent_id)
        if deadline is None:
            return False
        if time.monotonic() >= deadline:
            del self._abort_entry_until[agent_id]
            return False
        return True

    def get_all_active_agents(self) -> dict[str, dict]:
        """Return all active agents for background loop iteration."""
        return dict(self.active_agents)


# Singleton instance
_live_trading_service: AgentLiveTradingService | None = None


def get_live_trading_service() -> AgentLiveTradingService:
    """Get or create the singleton AgentLiveTradingService."""
    global _live_trading_service
    if _live_trading_service is None:
        from Fast_Swarm.Config.trading_mode import get_use_sandbox
        _live_trading_service = AgentLiveTradingService(use_sandbox=get_use_sandbox())
    return _live_trading_service

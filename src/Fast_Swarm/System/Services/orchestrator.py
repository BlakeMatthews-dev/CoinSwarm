"""
Lightweight Orchestrator - Sequential backtest pipeline.

Priorities:
- P0: Data collection (always running, never blocked)
- P1: Live trades (not implemented yet)
- P2: Backtesting/Evolution (sequential pipeline)

Pipeline phases (run sequentially, not concurrently):
1. Grab windows ONCE from pool
2. Test batch of patterns on those windows
3. Test batch of agents on those SAME windows
4. Repeat until all patterns/agents tested on current windows
5. Run evolution cycle
6. Run pattern discovery
7. Go to step 1 with new windows

This prevents:
- Testing patterns AND agents at the same time (resource contention)
- Multiple backtest loops running concurrently
- Data loading happening multiple times
"""

import asyncio
import contextlib
from dataclasses import dataclass
from datetime import datetime
from enum import Enum

from sqlalchemy import text
from sqlmodel.ext.asyncio.session import AsyncSession


class PipelinePhase(Enum):
    """Current phase of the backtest pipeline."""

    IDLE = "idle"
    LOADING_WINDOWS = "loading_windows"
    TESTING_PATTERNS = "testing_patterns"
    TESTING_AGENTS = "testing_agents"
    EVOLUTION = "evolution"
    PATTERN_DISCOVERY = "pattern_discovery"
    COOLDOWN = "cooldown"


@dataclass
class PipelineState:
    """Current state of the orchestrator pipeline."""

    phase: PipelinePhase = PipelinePhase.IDLE
    started_at: datetime | None = None

    # Current batch tracking
    windows_loaded: int = 0
    patterns_tested: int = 0
    patterns_total: int = 0
    agents_tested: int = 0
    agents_total: int = 0

    # Cycle tracking
    cycles_completed: int = 0
    last_cycle_at: datetime | None = None

    # Error tracking
    last_error: str | None = None
    consecutive_errors: int = 0

    # Timeout tracking
    patterns_skipped_timeout: int = 0  # Patterns skipped due to timeout
    agents_skipped_timeout: int = 0  # Agents skipped due to timeout

    # Watchdog tracking
    last_progress_at: datetime | None = None  # Last time any progress was made
    watchdog_killed_phase: bool = False  # Set true if watchdog had to kill a phase


class BacktestOrchestrator:
    """
    Lightweight orchestrator for sequential backtest pipeline.

    Key design principles:
    - ONE thing at a time (no concurrent backtesting)
    - Download ONCE, test MANY (precompute-fanout)
    - Never block P0 data collection
    - Graceful degradation on errors
    """

    # Configuration
    PATTERNS_PER_BATCH = 500  # Patterns to test per window
    AGENTS_PER_BATCH = 100  # Agents to test per window
    AGENTS_COMMIT_EVERY = 5  # DR 2026-04-06: commit every N agents to bound transaction size
    WINDOWS_PER_BATCH = 1  # Windows to load per batch (1 = test one at a time)
    WINDOWS_BEFORE_EVOLUTION = 50  # Test this many windows before evolution/discovery
    PARALLEL_TESTS = 8  # Safe: test_one_pattern is pure asyncio.to_thread computation; DB session only touched in write batch after gather
    PARALLEL_AGENTS = 5  # Safe: each agent gets its own AsyncSession (DR 2026-04-06); semaphore bounds DB connection pressure
    COOLDOWN_SECONDS = 60  # Pause between cycles
    MAX_CONSECUTIVE_ERRORS = 3  # Stop after this many errors

    # Timeout settings (prevent freezing)
    PATTERN_TIMEOUT_SECONDS = 30  # Max time per pattern test before skip
    # Per-channel timeout in Phase 5. Channel #1 (LLM) typically completes in
    # 15-30s including the Ollama call; Channel #4 (ML stats) in 13-20s on
    # ~10K-trade samples. 180s gives generous headroom for either to slow
    # down without wedging the orchestrator.
    DISCOVERY_CHANNEL_TIMEOUT_SECONDS = 180
    # Hard ceiling on Phase 4 (evolution). The cycle has many sub-phases
    # (Phase 1 agent backtest, Phase 1b OOS validation, breeding, cloning,
    # culling, etc.) any of which can stall on stale candles, lock contention,
    # or session poisoning. Only Phase 0.5 was previously protected (via an
    # asyncio.wait_for inside evolution_cycle_service); the rest were bare
    # awaits and Phase 1 has been observed running without ever finishing.
    # 600s = 10 minutes is generous for the agent backtest workload (100
    # agents x ~34 windows on healthy data) and bounded enough that a hung
    # sub-phase cannot prevent Phase 5 (discovery + cull) from running on
    # the next tick.
    EVOLUTION_TIMEOUT_SECONDS = 600
    AGENT_TIMEOUT_SECONDS = 60  # Max time per agent test before skip
    PHASE_WATCHDOG_SECONDS = 600  # 10 minutes - kill phase if no progress

    def __init__(self):
        self.state = PipelineState()
        self._running = False
        self._task: asyncio.Task | None = None

        # Cached data (download once, use many times)
        self._current_windows: list = []
        self._preloaded_candles: dict = {}

    @property
    def is_running(self) -> bool:
        return self._running

    def get_status(self) -> dict:
        """Get current orchestrator status for API/dashboard."""
        return {
            "running": self._running,
            "phase": self.state.phase.value,
            "started_at": self.state.started_at.isoformat() if self.state.started_at else None,
            "windows_loaded": self.state.windows_loaded,
            "patterns_tested": self.state.patterns_tested,
            "patterns_total": self.state.patterns_total,
            "agents_tested": self.state.agents_tested,
            "agents_total": self.state.agents_total,
            "cycles_completed": self.state.cycles_completed,
            "last_cycle_at": self.state.last_cycle_at.isoformat() if self.state.last_cycle_at else None,
            "last_error": self.state.last_error,
        }

    async def start(self):
        """Start the orchestrator pipeline."""
        if self._running:
            print("[Orchestrator] Already running")
            return

        self._running = True
        self.state.started_at = datetime.utcnow()
        self.state.consecutive_errors = 0
        print("[Orchestrator] Starting sequential backtest pipeline...")

        self._task = asyncio.create_task(self._run_pipeline())

    async def stop(self):
        """Stop the orchestrator pipeline gracefully."""
        if not self._running:
            return

        print("[Orchestrator] Stopping...")
        self._running = False

        if self._task:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task

        self.state.phase = PipelinePhase.IDLE
        print("[Orchestrator] Stopped")

    async def _run_pipeline(self):
        """
        Main pipeline loop - runs phases sequentially.

        Session lifetimes are scoped per logical phase group, NOT per outer
        cycle, so a poisoned session in one phase cannot block the next:

        - Inner loop (Phases 1-3): one shared session for all 50 windows
          (~25 min). Phase 2 has its own per-pattern timeout + phase-level
          watchdog. Phase 3 already uses per-agent sub-sessions internally.
        - Phase 4 (evolution): own session, wrapped in asyncio.wait_for so
          a hung sub-phase (Phase 1 agent backtest, Phase 1b OOS, etc.)
          can never wedge the orchestrator. On timeout the session is
          rolled back and closed, then Phase 5 still runs cleanly.
        - Phase 5 (discovery + cull): own fresh session. Each channel and
          the cull have their own internal timeouts already.

        This three-session shape was added 2026-04-08 after a trace showed
        Phase 4 wedging on a long-lived shared session and starving Phase 5.
        Precedent: the DR 2026-04-06 per-agent-session refactor in
        _phase_test_agents (orchestrator.py:506-520).
        """
        from Fast_Swarm.Database import async_session_maker

        while self._running:
            try:
                # ---- Inner loop: Phases 1-3 share one session (~25 min) ----
                windows_tested = 0
                async with async_session_maker() as inner_session:
                    for _ in range(self.WINDOWS_BEFORE_EVOLUTION):
                        if not self._running:
                            break

                        # Phase 1: Load 1 window
                        await self._phase_load_windows(inner_session)

                        if not self._current_windows:
                            print("[Orchestrator] No windows loaded, skipping")
                            continue

                        # Phase 2: Test patterns on this window
                        await self._phase_test_patterns(inner_session)

                        # Phase 3: Test agents on this SAME window
                        await self._phase_test_agents(inner_session)

                        windows_tested += 1
                        print(f"[Orchestrator] Window {windows_tested}/{self.WINDOWS_BEFORE_EVOLUTION} complete")

                if not self._running:
                    break

                # ---- Phase 4: own session, hard timeout, isolated failure ----
                async with async_session_maker() as evo_session:
                    try:
                        await asyncio.wait_for(
                            self._phase_evolution(evo_session),
                            timeout=self.EVOLUTION_TIMEOUT_SECONDS,
                        )
                    except TimeoutError:
                        print(
                            f"[Orchestrator] Phase 4 TIMEOUT after "
                            f"{self.EVOLUTION_TIMEOUT_SECONDS}s — skipping to Phase 5"
                        )
                        try:
                            await evo_session.rollback()
                        except Exception:
                            pass

                if not self._running:
                    break

                # ---- Phase 5: own session, channels + cull ----
                # Channels and cull each have their own internal try/except
                # + DISCOVERY_CHANNEL_TIMEOUT_SECONDS so this outer wrapper
                # just provides a fresh session lifetime for the phase.
                async with async_session_maker() as disc_session:
                    await self._phase_pattern_discovery(disc_session)

                # Cycle complete
                self.state.cycles_completed += 1
                self.state.last_cycle_at = datetime.utcnow()
                self.state.consecutive_errors = 0

                print(f"[Orchestrator] Cycle {self.state.cycles_completed} complete ({windows_tested} windows tested)")

                # Cooldown before next cycle
                await self._phase_cooldown()

            except asyncio.CancelledError:
                raise
            except Exception as e:
                self.state.last_error = str(e)
                self.state.consecutive_errors += 1
                print(f"[Orchestrator] Error in pipeline: {e}")

                if self.state.consecutive_errors >= self.MAX_CONSECUTIVE_ERRORS:
                    print(f"[Orchestrator] Too many errors ({self.state.consecutive_errors}), stopping")
                    self._running = False
                    break

                # Brief pause before retry
                await asyncio.sleep(30)

    async def _phase_load_windows(self, session: AsyncSession):
        """Phase 1: Load windows from pool (download once)."""
        self.state.phase = PipelinePhase.LOADING_WINDOWS
        print("[Orchestrator] Phase 1: Loading windows from pool...")

        from Fast_Swarm.local_agents.backtest.data import LazyCandleCache
        from Fast_Swarm.local_agents.backtest.windows import get_windows, is_initialized

        # Check pool is initialized
        if not is_initialized():
            print("[Orchestrator] Window pool not initialized!")
            self._current_windows = []
            return

        # Get windows from pool
        pool_windows = get_windows(count=self.WINDOWS_PER_BATCH)

        # Convert to dict format
        self._current_windows = [
            {
                "asset": w.symbol,
                "timeframe": w.timeframe,
                "start_ts": w.start_ts,
                "end_ts": w.end_ts,
                "regime": f"random_{w.timeframe}",
            }
            for w in pool_windows
        ]

        self.state.windows_loaded = len(self._current_windows)

        # Load candles (triggers enrichment for unenriched data)
        if self._current_windows:
            self._preloaded_candles = LazyCandleCache(pool_windows)
            # Pre-warm the cache — this triggers enrichment if needed
            # so by the time patterns run, data is ready
            w = pool_windows[0]
            cache_key = f"{w.symbol}_{w.timeframe}"
            try:
                df = self._preloaded_candles[cache_key]
                # Check if enrichment produced usable indicators
                has_indicators = "rsi_14" in df.columns and df["rsi_14"].notna().sum() > 50
                if not has_indicators:
                    print(
                        f"[Orchestrator] Window {w.symbol}/{w.timeframe} has no enriched indicators — skipping pattern tests"
                    )
                    self._current_windows = []  # Empty = phase 2 skips
                    return
            except Exception as e:
                print(f"[Orchestrator] Cache warm failed: {e}")

        sym = f"{pool_windows[0].symbol}/{pool_windows[0].timeframe}" if pool_windows else "none"
        print(f"[Orchestrator] Loaded {len(self._current_windows)} windows: {sym}")

    async def _phase_test_patterns(self, session: AsyncSession):
        """Phase 2: Test patterns on current windows.

        Architecture: compute-then-write.
        1. Load all patterns from DB (one query)
        2. Run all pattern evaluations (pure computation, no DB writes)
        3. Collect results in memory
        4. Write everything back in one batch
        """
        self.state.phase = PipelinePhase.TESTING_PATTERNS
        self.state.watchdog_killed_phase = False
        print("[Orchestrator] Phase 2: Testing patterns...")

        from sqlmodel import select

        from Fast_Swarm.Patterns.Models.pattern_models import Pattern
        from Fast_Swarm.Patterns.Services.discovery_service import PatternDiscoveryService

        # 1. LOAD: Get patterns that need testing (one query)
        result = await session.execute(
            select(Pattern)
            .where(Pattern.is_active.is_(True))
            .where(Pattern.status != "archived")
            .order_by(Pattern.priority.desc(), Pattern.last_backtest_at.asc().nullsfirst())
            .limit(self.PATTERNS_PER_BATCH)
        )
        patterns = result.scalars().all()

        self.state.patterns_total = len(patterns)
        self.state.patterns_tested = 0
        self.state.patterns_skipped_timeout = 0
        self.state.last_progress_at = datetime.utcnow()

        if not patterns:
            print("[Orchestrator] No patterns to test")
            return

        # 2a. PRE-COMPUTE: Benchmarks for each window (one DB query per window)
        from Fast_Swarm.Patterns.Services.discovery_service import (
            PatternTestContext,
            _apply_result_to_pattern,
        )

        benchmarks = {}
        for w in self._current_windows:
            try:
                asset, tf = w.get("asset", "BTC"), w.get("timeframe", "1h")
                result = await session.execute(
                    text("""
                        SELECT close FROM enhanced_candles
                        WHERE symbol = :asset AND timeframe = :tf
                          AND EXTRACT(EPOCH FROM time) * 1000 >= :start
                          AND EXTRACT(EPOCH FROM time) * 1000 <= :end
                        ORDER BY time LIMIT 1
                    """),
                    {"asset": asset, "tf": tf, "start": w["start_ts"], "end": w["end_ts"]},
                )
                start_row = result.fetchone()
                result = await session.execute(
                    text("""
                        SELECT close FROM enhanced_candles
                        WHERE symbol = :asset AND timeframe = :tf
                          AND EXTRACT(EPOCH FROM time) * 1000 >= :start
                          AND EXTRACT(EPOCH FROM time) * 1000 <= :end
                        ORDER BY time DESC LIMIT 1
                    """),
                    {"asset": asset, "tf": tf, "start": w["start_ts"], "end": w["end_ts"]},
                )
                end_row = result.fetchone()
                if start_row and end_row and float(start_row[0]) > 0:
                    bh = ((float(end_row[0]) - float(start_row[0])) / float(start_row[0])) * 100
                    benchmarks[(asset, tf, w["start_ts"])] = bh
            except Exception:
                pass  # Benchmark defaults to 0 if query fails

        # 2b. CREATE: Shared context (one loader, one config, shared candle cache)
        ctx = PatternTestContext(
            preloaded_candles=self._preloaded_candles,
            benchmarks=benchmarks,
        )

        # 2c. COMPUTE: Run all patterns (pure computation, no DB writes)
        service = PatternDiscoveryService()
        semaphore = asyncio.Semaphore(self.PARALLEL_TESTS)
        collected_results = []  # (pattern, result_dict) pairs
        zero_trade_count = 0
        tested_count = 0
        watchdog_triggered = False

        async def test_one_pattern(pattern, idx: int):
            """Test single pattern — pure computation, no DB."""
            nonlocal zero_trade_count, tested_count, watchdog_triggered
            async with semaphore:
                if not self._running or watchdog_triggered:
                    return

                try:
                    result = await asyncio.wait_for(
                        asyncio.to_thread(
                            service.compute_pattern_results,
                            pattern,
                            self._current_windows,
                            ctx,
                        ),
                        timeout=self.PATTERN_TIMEOUT_SECONDS,
                    )

                    tested_count += 1
                    self.state.patterns_tested = tested_count
                    self.state.last_progress_at = datetime.utcnow()

                    trades = result.get("total_trades", 0) if result else 0
                    if trades == 0:
                        zero_trade_count += 1

                    collected_results.append((pattern, result))

                except TimeoutError:
                    self.state.patterns_skipped_timeout += 1
                    self.state.last_progress_at = datetime.utcnow()
                    collected_results.append((pattern, {"status": "timeout", "runs": 1}))
                    print(
                        f"[Orchestrator] TIMEOUT: Pattern {pattern.pattern_id[:8]} exceeded {self.PATTERN_TIMEOUT_SECONDS}s"
                    )
                except Exception as e:
                    self.state.last_progress_at = datetime.utcnow()
                    print(f"[Orchestrator] Error testing pattern {pattern.pattern_id[:8]}: {e}")

        async def watchdog():
            """Kill the phase if no progress for PHASE_WATCHDOG_SECONDS."""
            nonlocal watchdog_triggered
            while not watchdog_triggered and self._running:
                await asyncio.sleep(30)
                if self.state.last_progress_at:
                    elapsed = (datetime.utcnow() - self.state.last_progress_at).total_seconds()
                    if elapsed > self.PHASE_WATCHDOG_SECONDS:
                        watchdog_triggered = True
                        self.state.watchdog_killed_phase = True
                        print(f"[Orchestrator] WATCHDOG: No progress for {elapsed:.0f}s — killing phase")
                        return

        watchdog_task = asyncio.create_task(watchdog())
        try:
            await asyncio.gather(*[test_one_pattern(p, i) for i, p in enumerate(patterns)])
        finally:
            watchdog_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await watchdog_task

        # 3. WRITE: Apply all results and persist in one transaction
        if collected_results:
            total_trades_persisted = 0
            for pattern, result in collected_results:
                _apply_result_to_pattern(pattern, result)
                session.add(pattern)

            # Collect and persist all trade records from all patterns
            all_trade_records = []
            for _, result in collected_results:
                trade_records = result.get("trades", [])
                if trade_records:
                    all_trade_records.extend(trade_records)

            if all_trade_records:
                try:
                    from Fast_Swarm.Trades.Services.trade_service import persist_backtest_trades

                    total_trades_persisted = await persist_backtest_trades(
                        session, all_trade_records, source="pattern_backtest"
                    )
                except Exception as e:
                    print(f"[Orchestrator] Trade persist error: {e}")

            try:
                await session.commit()
                trades_with_results = sum(1 for _, r in collected_results if r.get("total_trades", 0) > 0)
                print(
                    f"[Orchestrator] Persisted {len(collected_results)} patterns ({trades_with_results} with trades, {total_trades_persisted} trade records)"
                )
            except Exception as e:
                print(f"[Orchestrator] Batch commit error: {e}")
                await session.rollback()

        await session.commit()

        # Summary with diagnostic warning if many patterns produced 0 trades
        timeouts = sum(1 for r in collected_results if r[1].get("status") == "timeout")
        zero_pct = (zero_trade_count / len(patterns) * 100) if patterns else 0

        summary = f"[Orchestrator] Tested {tested_count}/{self.state.patterns_total} patterns"
        if timeouts > 0:
            summary += f" (timeouts={timeouts})"
        if watchdog_triggered:
            summary += " [!] WATCHDOG KILLED"
        if zero_pct > 50:
            summary += f" [!] {zero_pct:.0f}% had 0 trades - check indicator enrichment!"
        print(summary)

    async def _phase_test_agents(self, session: AsyncSession):
        """Phase 3: Test agents on current windows (same windows as patterns!)."""
        self.state.phase = PipelinePhase.TESTING_AGENTS
        print("[Orchestrator] Phase 3: Testing agents...")

        from sqlmodel import select

        from Fast_Swarm.Agents.Models.agent_models import Agent

        # Get agents that need testing
        result = await session.execute(
            select(Agent)
            .where(Agent.is_active.is_(True))
            .order_by(Agent.last_backtest_at.asc().nullsfirst())
            .limit(self.AGENTS_PER_BATCH)
        )
        agents = result.scalars().all()

        self.state.agents_total = len(agents)
        self.state.agents_tested = 0

        if not agents:
            print("[Orchestrator] No agents to test")
            return

        # DR 2026-04-06: per-agent session isolation — each agent gets its own
        # AsyncSession so one bad write cannot poison the rest of the phase.
        # Agent IDs are pulled out before the loop to avoid lazy attribute
        # reloads against an expired session.
        # DR 2026-05-08: parallelised via asyncio.gather + Semaphore(PARALLEL_AGENTS).
        # Safe because isolation is per-session, not per-phase. AGENT_TIMEOUT_SECONDS
        # is now actually enforced (was defined but never wired up before).
        from sqlalchemy.exc import DBAPIError, OperationalError
        from sqlmodel import select as _sm_select

        from Fast_Swarm.Agents.Models.agent_models import Agent as _Agent
        from Fast_Swarm.Agents.Services.backtest_service import AgentBacktestService
        from Fast_Swarm.Database import async_session_maker

        agent_id_list = [a.agent_id for a in agents]
        service = AgentBacktestService()
        semaphore = asyncio.Semaphore(self.PARALLEL_AGENTS)

        async def test_one_agent(agent_id: str):
            async with semaphore:
                if not self._running:
                    return
                try:
                    async with async_session_maker() as agent_session:
                        fetched = (
                            (await agent_session.execute(_sm_select(_Agent).where(_Agent.agent_id == agent_id)))
                            .scalars()
                            .first()
                        )
                        if fetched is None:
                            return
                        await asyncio.wait_for(
                            service.backtest_agent_on_windows(
                                agent_session,
                                fetched,
                                self._current_windows,
                                preloaded_candles=self._preloaded_candles,
                            ),
                            timeout=self.AGENT_TIMEOUT_SECONDS,
                        )
                        await agent_session.commit()
                    self.state.agents_tested += 1
                except TimeoutError:
                    self.state.agents_skipped_timeout += 1
                    print(f"[Orchestrator] TIMEOUT: Agent {agent_id} exceeded {self.AGENT_TIMEOUT_SECONDS}s")
                except (OperationalError, DBAPIError) as e:
                    print(f"[Orchestrator] DB error testing agent {agent_id}: {type(e).__name__}: {e}")
                except Exception as e:
                    print(f"[Orchestrator] Error testing agent {agent_id}: {type(e).__name__}: {e}")

        await asyncio.gather(*[test_one_agent(aid) for aid in agent_id_list])

        print(f"[Orchestrator] Tested {self.state.agents_tested}/{self.state.agents_total} agents")

    async def _phase_evolution(self, session: AsyncSession):
        """Phase 4: Run evolution cycle."""
        self.state.phase = PipelinePhase.EVOLUTION
        print("[Orchestrator] Phase 4: Running evolution...")

        try:
            from Fast_Swarm.System.Services.evolution_cycle_service import EvolutionCycleService

            service = EvolutionCycleService()
            result = await service.run_evolution_cycle(session)

            print(f"[Orchestrator] Evolution complete: {result}")

        except Exception as e:
            print(f"[Orchestrator] Evolution error: {e}")

    async def _phase_pattern_discovery(self, session: AsyncSession):
        """
        Phase 5: Run pattern discovery across all enabled channels.

        Each channel runs in its own try/except so a failure in one cannot
        suppress the others. Channels are also independently timed-out so
        a hung provider (e.g. unreachable LLM, slow DB query) cannot wedge
        the orchestrator.

        Currently wired:
        - Channel #1 (LLM chaos discovery) — utilities.pattern_discovery
          via Patterns.Services.discovery_service.PatternDiscoveryService
        - Channel #4 (ML statistical discovery) — utilities.ml_pattern_discovery
        - Channel #3 (academic catalog) — utilities.academic_pattern_discovery
        - Channel #2 (web TA scraping) — utilities.web_pattern_discovery
        """
        self.state.phase = PipelinePhase.PATTERN_DISCOVERY
        print("[Orchestrator] Phase 5: Running pattern discovery...")

        # --- Channel #1: LLM chaos discovery -----------------------------
        try:
            from Fast_Swarm.Patterns.Services.discovery_service import PatternDiscoveryService

            service = PatternDiscoveryService()
            result = await asyncio.wait_for(
                service.run_discovery_cycle(session),
                timeout=self.DISCOVERY_CHANNEL_TIMEOUT_SECONDS,
            )
            print(f"[Orchestrator] Channel #1 (LLM chaos) complete: {result}")
        except TimeoutError:
            print(
                f"[Orchestrator] Channel #1 (LLM chaos) TIMEOUT after "
                f"{self.DISCOVERY_CHANNEL_TIMEOUT_SECONDS}s — skipping"
            )
            try:
                await session.rollback()
            except Exception:
                pass
        except Exception as e:
            print(f"[Orchestrator] Channel #1 (LLM chaos) error: {e}")
            try:
                await session.rollback()
            except Exception:
                pass

        # --- Channel #4: ML statistical discovery ------------------------
        try:
            from Fast_Swarm.utilities.ml_pattern_discovery import MLPatternDiscoveryService

            ml_service = MLPatternDiscoveryService()
            ml_result = await asyncio.wait_for(
                ml_service.run_discovery_cycle(session),
                timeout=self.DISCOVERY_CHANNEL_TIMEOUT_SECONDS,
            )
            print(f"[Orchestrator] Channel #4 (ML stats) complete: {ml_result.to_dict()}")
        except TimeoutError:
            print(
                f"[Orchestrator] Channel #4 (ML stats) TIMEOUT after "
                f"{self.DISCOVERY_CHANNEL_TIMEOUT_SECONDS}s — skipping"
            )
            try:
                await session.rollback()
            except Exception:
                pass
        except Exception as e:
            print(f"[Orchestrator] Channel #4 (ML stats) error: {e}")
            try:
                await session.rollback()
            except Exception:
                pass

        # --- Channel #3: Academic pattern catalog -----------------------
        # Deterministic catalog of ~16 base patterns × variants × 5 exit
        # modulations from peer-reviewed research (Wilder, Bollinger, Lane,
        # Brock-Lakonishok-LeBaron, Caporale-Plastun, etc.). Cycles through
        # the catalog with deterministic exit variation, so the entry_hash
        # dedup catches re-runs and we converge on a stable population of
        # ~30 academic patterns rather than re-inserting the same set
        # every cycle.
        try:
            from Fast_Swarm.utilities.academic_pattern_discovery import (
                AcademicPatternDiscoveryService,
            )

            academic_service = AcademicPatternDiscoveryService()
            academic_result = await asyncio.wait_for(
                academic_service.run_discovery_cycle(session),
                timeout=self.DISCOVERY_CHANNEL_TIMEOUT_SECONDS,
            )
            print(f"[Orchestrator] Channel #3 (academic) complete: {academic_result.to_dict()}")
        except TimeoutError:
            print(
                f"[Orchestrator] Channel #3 (academic) TIMEOUT after "
                f"{self.DISCOVERY_CHANNEL_TIMEOUT_SECONDS}s — skipping"
            )
            try:
                await session.rollback()
            except Exception:
                pass
        except Exception as e:
            print(f"[Orchestrator] Channel #3 (academic) error: {e}")
            try:
                await session.rollback()
            except Exception:
                pass

        # --- Channel #2: Web TA scraping ---------------------------------
        # Scrapes a curated list of TA-content sites (Investopedia, BabyPips,
        # StockCharts ChartSchool, TradingView ideas) and converts the prose
        # into pattern records via the same LLM chain channel #1 uses. v1
        # uses 4 hardcoded scrapers with hardcoded seed URL lists; the
        # 7-day HTML cache (scraped_ta_pages) keeps steady-state network
        # traffic near zero after the first warm-up cycle.
        try:
            from Fast_Swarm.utilities.web_pattern_discovery import (
                WebPatternDiscoveryService,
            )

            web_service = WebPatternDiscoveryService()
            web_result = await asyncio.wait_for(
                web_service.run_discovery_cycle(session),
                timeout=self.DISCOVERY_CHANNEL_TIMEOUT_SECONDS,
            )
            print(f"[Orchestrator] Channel #2 (web scrape) complete: {web_result.to_dict()}")
        except TimeoutError:
            print(
                f"[Orchestrator] Channel #2 (web scrape) TIMEOUT after "
                f"{self.DISCOVERY_CHANNEL_TIMEOUT_SECONDS}s — skipping"
            )
            try:
                await session.rollback()
            except Exception:
                pass
        except Exception as e:
            print(f"[Orchestrator] Channel #2 (web scrape) error: {e}")
            try:
                await session.rollback()
            except Exception:
                pass

        # --- Adaptive pattern cull ---------------------------------------
        # After both channels add new patterns, prune the worst. The cull
        # rate scales with population: 0% below 150, 10% at 500, 30% at
        # 1000, capped above. New patterns (< ADAPTIVE_CULL_MIN_RUNS) are
        # immune so they get a chance to be backtested first.
        try:
            from Fast_Swarm.Patterns.Services.cull_service import PatternCullService

            cull_service = PatternCullService()
            cull_result = await asyncio.wait_for(
                cull_service.cull_patterns_adaptive(session),
                timeout=self.DISCOVERY_CHANNEL_TIMEOUT_SECONDS,
            )
            print(f"[Orchestrator] Adaptive cull complete: {cull_result}")
        except TimeoutError:
            print(f"[Orchestrator] Adaptive cull TIMEOUT after {self.DISCOVERY_CHANNEL_TIMEOUT_SECONDS}s — skipping")
            try:
                await session.rollback()
            except Exception:
                pass
        except Exception as e:
            print(f"[Orchestrator] Adaptive cull error: {e}")
            try:
                await session.rollback()
            except Exception:
                pass

        # --- Decay detection (throttled) ---------------------------------
        # Run detect_decay every Nth cycle to flag patterns whose peak
        # fitness has dropped meaningfully. Demoted patterns go to Tier 3
        # but stay active — they get re-tested at low priority. Decay is
        # complementary to cull: cull catches the bottom of CURRENT
        # rankings, decay catches patterns that USED to be good and have
        # eroded.
        # Throttle: every 10 orchestrator cycles. With ~20 min/cycle that
        # works out to roughly once every 3 hours.
        cycle_num = self.state.cycles_completed + 1
        if cycle_num % 10 == 0:
            try:
                decay_result = await asyncio.wait_for(
                    cull_service.detect_decay(session),
                    timeout=self.DISCOVERY_CHANNEL_TIMEOUT_SECONDS,
                )
                print(f"[Orchestrator] Decay detection complete: {decay_result.get('decaying_count', 0)} flagged")
            except TimeoutError:
                print(
                    f"[Orchestrator] Decay detection TIMEOUT after {self.DISCOVERY_CHANNEL_TIMEOUT_SECONDS}s — skipping"
                )
                try:
                    await session.rollback()
                except Exception:
                    pass
            except Exception as e:
                print(f"[Orchestrator] Decay detection error: {e}")
                try:
                    await session.rollback()
                except Exception:
                    pass

    async def _phase_cooldown(self):
        """Cooldown phase between cycles."""
        self.state.phase = PipelinePhase.COOLDOWN
        print(f"[Orchestrator] Cooldown for {self.COOLDOWN_SECONDS}s...")

        # Sleep in chunks to allow graceful shutdown
        for _ in range(self.COOLDOWN_SECONDS // 5):
            if not self._running:
                break
            await asyncio.sleep(5)


# Global singleton
_orchestrator: BacktestOrchestrator | None = None


def get_orchestrator() -> BacktestOrchestrator:
    """Get or create the global orchestrator instance."""
    global _orchestrator
    if _orchestrator is None:
        _orchestrator = BacktestOrchestrator()
    return _orchestrator

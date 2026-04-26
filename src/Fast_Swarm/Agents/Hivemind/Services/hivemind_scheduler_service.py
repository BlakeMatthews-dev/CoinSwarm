"""
Hivemind Scheduler Service.

Background loop driving the Hivemind coopetition lifecycle.
Enabled via HIVEMIND_ENABLED=true AND PAPER_TRADING_ACTIVE=true.

Cadences (when enabled):
  First tick  : bootstrap coaches + form initial trios
  60 s / 4x15 : maintain population + clone/death processing
  300s / 20x15: regroup divergent trios
  Every tick   : coaching tick — candle poll, signal collection, ELO update,
                 motion-derivative swap trigger evaluation
"""

import asyncio
import logging
import os
from dataclasses import dataclass, field
from decimal import Decimal

from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import desc, func, select

from ....Database import async_session_maker
from ....Infrastructure.Models.market_data_models import EnhancedCandle
from ..Models.coach_models import AgentTemplate, Coach, HivemindTrader
from .coach_spawning_service import (
    bootstrap_coach_population,
    check_and_process_clones,
    check_and_process_deaths,
    maintain_population,
    seed_release_templates,
)
from .elo_transfer_service import k_factor
from .motion_derivatives import (
    DEFAULT_JERK_THRESHOLD,
    DEFAULT_MAX_REVIEW_INTERVAL,
    DEFAULT_REGIME_SHIFT_THRESHOLD,
    MarketMotionSnapshot,
    MotionDerivatives,
    evaluate_swap_triggers,
)
from .slot_provider import TraderSlotProvider, get_active_providers
from .trio_management_service import ensure_all_coaches_in_trios, regroup_all_trios

_SEED_THRESHOLD: int = 10  # bootstrap seeder runs when catalog < this

logger = logging.getLogger(__name__)

# Cadence constants (seconds and tick counts)
_TICK_SECONDS: int = 15
_MAINTENANCE_EVERY_N_TICKS: int = 4  # 4  x 15 s = 60 s
_REGROUP_EVERY_N_TICKS: int = 20  # 20 x 15 s = 300 s

# Coaching tick configuration
_COACHING_ASSET: str = "BTC/USDT"
_COACHING_EXCHANGE: str = "binance"
_COACHING_TIMEFRAME: str = "1h"
_CANDLE_HISTORY: int = 8  # fetch 8; use 4 for derivatives
_ELO_FLOOR: float = 1200.0
_ELO_CEILING: float = 1800.0


# =============================================================================
# Per-tick state (persists between loop iterations in memory)
# =============================================================================


@dataclass
class _TickState:
    """Mutable state threaded through successive coaching ticks."""

    last_close: float | None = None
    last_volume: float | None = None
    # {coach_id: {instance_id: (direction, confidence)}}
    prev_signals: dict[str, dict[str, tuple[int, float]]] = field(default_factory=dict)
    # {coach_id: candles since last swap trigger fired}
    candles_since_swap: dict[str, int] = field(default_factory=dict)


# =============================================================================
# Coaching tick helpers (pure or near-pure, tested independently)
# =============================================================================


async def _get_recent_closes(
    session: AsyncSession,
    asset: str = _COACHING_ASSET,
    exchange: str = _COACHING_EXCHANGE,
    timeframe: str = _COACHING_TIMEFRAME,
    limit: int = _CANDLE_HISTORY,
) -> list[float]:
    """Return the N most recent close prices (newest first) for the asset."""
    stmt = (
        select(EnhancedCandle.close)
        .where(
            EnhancedCandle.symbol == asset,
            EnhancedCandle.exchange == exchange,
            EnhancedCandle.timeframe == timeframe,
        )
        .order_by(desc(EnhancedCandle.time))
        .limit(limit)
    )
    result = await session.execute(stmt)
    rows = result.scalars().all()
    return [float(r) for r in rows]


async def _get_recent_volumes(
    session: AsyncSession,
    asset: str = _COACHING_ASSET,
    exchange: str = _COACHING_EXCHANGE,
    timeframe: str = _COACHING_TIMEFRAME,
    limit: int = _CANDLE_HISTORY,
) -> list[float]:
    """Return the N most recent volume values (newest first)."""
    stmt = (
        select(EnhancedCandle.volume)
        .where(
            EnhancedCandle.symbol == asset,
            EnhancedCandle.exchange == exchange,
            EnhancedCandle.timeframe == timeframe,
        )
        .order_by(desc(EnhancedCandle.time))
        .limit(limit)
    )
    result = await session.execute(stmt)
    rows = result.scalars().all()
    return [float(r) for r in rows]


async def _get_active_coaches_with_traders(
    session: AsyncSession,
) -> list[tuple[Coach, list[HivemindTrader]]]:
    """Return all active coaches paired with their active HivemindTraders."""
    coaches_result = await session.exec(select(Coach).where(Coach.status == "active"))
    coaches = coaches_result.all()

    pairs = []
    for coach in coaches:
        traders_result = await session.exec(
            select(HivemindTrader).where(
                HivemindTrader.coach_id == coach.coach_id,
                HivemindTrader.status == "active",
            )
        )
        traders = traders_result.all()
        pairs.append((coach, list(traders)))
    return pairs


def _infer_regime(closes: list[float]) -> str:
    """
    Simple regime label from recent price direction.

    Uses the 4-candle velocity:
      velocity > 1.5%  → "bull"
      velocity < -1.5% → "bear"
      otherwise         → "chop"
    """
    if len(closes) < 2:
        return "unknown"
    velocity_pct = (closes[0] - closes[1]) / closes[1] * 100 if closes[1] != 0 else 0.0
    if velocity_pct > 1.5:
        return "bull"
    if velocity_pct < -1.5:
        return "bear"
    return "chop"


def collect_coach_signals(
    coaches_traders: list[tuple[Coach, list[HivemindTrader]]],
    regime: str,
) -> dict[str, dict[str, tuple[int, float]]]:
    """
    Collect signals from each coach's active TraderSlotProviders.

    Returns {coach_id: {instance_id: (direction, confidence)}}.
    """
    all_signals: dict[str, dict[str, tuple[int, float]]] = {}
    context = {"regime": regime}

    for coach, traders in coaches_traders:
        providers = get_active_providers(coach, traders)
        coach_signals: dict[str, tuple[int, float]] = {}
        for provider in providers:
            if isinstance(provider, TraderSlotProvider):
                sig = provider.get_signal(_COACHING_ASSET, None, context)
                # Key by instance_id for ELO lookup later
                coach_signals[provider._trader.instance_id] = (
                    sig.direction,
                    sig.confidence,
                )
        all_signals[coach.coach_id] = coach_signals

    return all_signals


def score_signals(
    prev_signals: dict[str, dict[str, tuple[int, float]]],
    price_change_pct: float,
) -> dict[str, dict[str, bool]]:
    """
    Score each previous-tick signal against the realized price change.

    Returns {coach_id: {instance_id: was_correct}}.

    Scoring rules (simple directional):
      direction > 0 (long)  and price_change > 0 → correct
      direction < 0 (short) and price_change < 0 → correct
      direction == 0 (wait): correct if |price_change| < 1% (HOLD was right)
      otherwise → wrong
    """
    correctness: dict[str, dict[str, bool]] = {}
    for coach_id, trader_signals in prev_signals.items():
        coach_correctness: dict[str, bool] = {}
        for instance_id, (direction, _confidence) in trader_signals.items():
            if direction > 0:
                coach_correctness[instance_id] = price_change_pct > 0
            elif direction < 0:
                coach_correctness[instance_id] = price_change_pct < 0
            else:
                coach_correctness[instance_id] = abs(price_change_pct) < 1.0
        correctness[coach_id] = coach_correctness
    return correctness


async def apply_trader_elo_updates(
    session: AsyncSession,
    correctness: dict[str, dict[str, bool]],
) -> int:
    """
    Update HivemindTrader ELO ratings based on vote correctness.

    Simple per-vote ELO: delta = k_factor(games) × (actual - 0.5)
    where actual = 1.0 if correct, 0.0 if wrong.

    Returns the total number of traders updated.
    """
    if not correctness:
        return 0

    updated = 0
    for _coach_id, trader_correctness in correctness.items():
        for instance_id, was_correct in trader_correctness.items():
            result = await session.exec(select(HivemindTrader).where(HivemindTrader.instance_id == instance_id))
            trader = result.first()
            if not trader:
                continue

            games = trader.elo_games or 0
            K = k_factor(games)
            actual = 1.0 if was_correct else 0.0
            delta = K * (actual - 0.5)  # expected = 0.5 (no opponent model in tick ELO)

            old_elo = float(trader.elo_rating)
            new_elo = max(_ELO_FLOOR, min(_ELO_CEILING, old_elo + delta))

            trader.elo_rating = Decimal(str(new_elo))
            trader.elo_peak = Decimal(str(max(float(trader.elo_peak or new_elo), new_elo)))
            trader.elo_games = games + 1

            session.add(trader)
            updated += 1

    await session.commit()
    return updated


async def _run_coaching_tick(
    session: AsyncSession,
    tick_state: _TickState,
) -> _TickState:
    """
    One coaching tick: fetch candle data, collect signals, score prev signals,
    update ELO, evaluate swap triggers.

    The tick state (prev_signals, last_close, candles_since_swap) is returned
    updated for the next iteration.
    """
    closes = await _get_recent_closes(session)
    volumes = await _get_recent_volumes(session)

    if len(closes) < 4:
        logger.debug("[Hivemind] Coaching tick skipped — not enough candle data")
        return tick_state

    current_close = closes[0]
    current_volume = volumes[0] if volumes else None

    # --- Score previous tick's signals ---
    if tick_state.last_close is not None and tick_state.last_close > 0:
        price_change_pct = (current_close - tick_state.last_close) / tick_state.last_close * 100
        correctness = score_signals(tick_state.prev_signals, price_change_pct)
        updated = await apply_trader_elo_updates(session, correctness)
        if updated:
            logger.debug(
                "[Hivemind] Scored %d trader votes (price_chg=%.3f%%)",
                updated,
                price_change_pct,
            )

    # --- Motion derivatives + swap triggers ---
    price_md = MotionDerivatives.from_candles(closes[:4])
    indicators: dict[str, MotionDerivatives] = {"price": price_md}
    if len(volumes) >= 4:
        indicators["volume"] = MotionDerivatives.from_candles(volumes[:4])

    snapshot = MarketMotionSnapshot(indicators=indicators)

    # --- Collect signals from coaches ---
    coaches_traders = await _get_active_coaches_with_traders(session)
    regime = _infer_regime(closes)
    new_signals = collect_coach_signals(coaches_traders, regime)

    # --- Evaluate swap triggers per coach ---
    for coach, _traders in coaches_traders:
        cid = coach.coach_id
        since_swap = tick_state.candles_since_swap.get(cid, 0)
        trigger = evaluate_swap_triggers(
            snapshot,
            candles_since_last_swap=since_swap,
            jerk_threshold=DEFAULT_JERK_THRESHOLD,
            regime_shift_threshold=DEFAULT_REGIME_SHIFT_THRESHOLD,
            max_review_interval=DEFAULT_MAX_REVIEW_INTERVAL,
        )
        if trigger.triggered:
            logger.info(
                "[Hivemind] Swap trigger for coach %s: %s (rec=%s, score=%.3f)",
                cid[:8],
                trigger.reasons,
                trigger.recommendation,
                trigger.regime_shift_score,
            )
            tick_state.candles_since_swap[cid] = 0
        else:
            tick_state.candles_since_swap[cid] = since_swap + 1

    total_signals = sum(len(v) for v in new_signals.values())
    logger.debug(
        "[Hivemind] Coaching tick: %d coaches, %d signals, regime=%s",
        len(coaches_traders),
        total_signals,
        regime,
    )

    tick_state.last_close = current_close
    tick_state.last_volume = current_volume
    tick_state.prev_signals = new_signals
    return tick_state


# =============================================================================
# Tick helpers (each owns a single logical operation, tested independently)
# =============================================================================


async def _count_templates(session: AsyncSession) -> int:
    """Return the current number of rows in agent_templates."""
    result = await session.execute(select(func.count()).select_from(AgentTemplate))
    return result.scalar() or 0


async def _run_bootstrap(session: AsyncSession) -> None:
    """First-tick only: seed template catalog if thin, spawn coaches, form trios."""
    seeded: list[AgentTemplate] = []
    if (await _count_templates(session)) < _SEED_THRESHOLD:
        seeded = await seed_release_templates(session, count=_SEED_THRESHOLD)

    coaches = await bootstrap_coach_population(session)
    trios = await ensure_all_coaches_in_trios(session)
    logger.info(
        "[Hivemind] Bootstrap: %d templates seeded, %d coaches spawned, %d trios formed",
        len(seeded),
        len(coaches),
        len(trios),
    )


async def _run_maintenance(session: AsyncSession) -> None:
    """Every 60 s: maintain coach count, process ELO clone/death thresholds."""
    new_coaches = await maintain_population(session)
    clones = await check_and_process_clones(session)
    deaths = await check_and_process_deaths(session)
    logger.info(
        "[Hivemind] Maintenance: +%d coaches, %d clones, %d deaths",
        len(new_coaches),
        len(clones),
        len(deaths),
    )


async def _run_regroup(session: AsyncSession) -> None:
    """Every 300 s: disband ELO-diverged trios and re-form from unassigned coaches."""
    disbanded, formed = await regroup_all_trios(session)
    logger.info(
        "[Hivemind] Regroup: %d disbanded, %d formed",
        len(disbanded),
        len(formed),
    )


# =============================================================================
# Outer loop
# =============================================================================


async def hivemind_scheduler_loop() -> None:
    """
    Background loop for the Hivemind coopetition system.

    Returns immediately when HIVEMIND_ENABLED != "true".
    Runs indefinitely when enabled; launch via asyncio.create_task().

    Tick cadence:
      Tick 0           : bootstrap (once only)
      tick % 4 == 0   : _run_maintenance  (every 60 s)
      tick % 20 == 0  : _run_regroup      (every 300 s)
      Every tick       : lifecycle tick (no voting — see HivemindOrchestrator)

    The tick counter wraps at _REGROUP_EVERY_N_TICKS so tick % expressions
    stay bounded and maintenance/regroup firing aligns at tick 0.
    """
    if os.getenv("HIVEMIND_ENABLED", "false").lower() != "true":
        logger.info("[Hivemind] Disabled. Set HIVEMIND_ENABLED=true to activate.")
        return

    # Coaches operate in paper trading, not backtesting.
    # Require PAPER_TRADING_ACTIVE=true to allow coach bootstrap and lifecycle.
    if os.getenv("PAPER_TRADING_ACTIVE", "false").lower() != "true":
        logger.info(
            "[Hivemind] PAPER_TRADING_ACTIVE is not set — coach lifecycle will not start. "
            "Set PAPER_TRADING_ACTIVE=true when the system is in paper-trading mode."
        )
        return

    logger.info("[Hivemind] Enabled. Starting scheduler (tick=%ds).", _TICK_SECONDS)

    tick: int = 0
    bootstrapped: bool = False
    tick_state = _TickState()

    while True:
        session = async_session_maker()
        try:
            if not bootstrapped:
                await _run_bootstrap(session)
                bootstrapped = True
            else:
                if tick % _MAINTENANCE_EVERY_N_TICKS == 0:
                    await _run_maintenance(session)

                if tick % _REGROUP_EVERY_N_TICKS == 0:
                    await _run_regroup(session)

                # Coaching tick: candle poll → regime detection → signal collection
                # → retrospective ELO scoring → motion-derivative swap triggers
                tick_state = await _run_coaching_tick(session, tick_state)

        except asyncio.CancelledError:
            raise
        except Exception:
            logger.error("[Hivemind] Tick %d failed", tick, exc_info=True)
        finally:
            await session.close()

        tick = (tick + 1) % _REGROUP_EVERY_N_TICKS
        await asyncio.sleep(_TICK_SECONDS)

"""
Hivemind Scheduler Service.

Background loop driving the Hivemind coopetition lifecycle.
Enabled via HIVEMIND_ENABLED=true environment variable.

Cadences (when enabled):
  First tick  : bootstrap coaches + form initial trios
  60 s / 4x15 : maintain population + clone/death processing
  300s / 20x15: regroup divergent trios
  15 s        : trio voting round (stub -- M5 wires in the real call)
"""

import asyncio
import logging
import os

from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import func, select

from ....Database import async_session_maker
from ..Models.coach_models import AgentTemplate
from .coach_spawning_service import (
    bootstrap_coach_population,
    check_and_process_clones,
    check_and_process_deaths,
    maintain_population,
    seed_release_templates,
)
from .trio_management_service import ensure_all_coaches_in_trios, regroup_all_trios

_SEED_THRESHOLD: int = 10  # bootstrap seeder runs when catalog < this

logger = logging.getLogger(__name__)

# Cadence constants (seconds and tick counts)
_TICK_SECONDS: int = 15
_MAINTENANCE_EVERY_N_TICKS: int = 4  # 4  x 15 s = 60 s
_REGROUP_EVERY_N_TICKS: int = 20  # 20 x 15 s = 300 s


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
      Every tick       : voting stub (replaced in M5)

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

                # M5: replace with trio_voting_service.execute_trio_voting_round
                logger.debug("[Hivemind] tick %d: voting stub (M5)", tick)

        except asyncio.CancelledError:
            raise
        except Exception:
            logger.error("[Hivemind] Tick %d failed", tick, exc_info=True)
        finally:
            await session.close()

        tick = (tick + 1) % _REGROUP_EVERY_N_TICKS
        await asyncio.sleep(_TICK_SECONDS)

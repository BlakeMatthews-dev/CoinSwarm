"""
HivemindTrader lifecycle service.

Manages the third stage of the agent lifecycle:
  BacktestAgent -> CrucibleTemplate -> HivemindTrader (this service)

Responsibilities:
  - Instantiate HivemindTrader from an AgentTemplate
  - Apply trait drift via pluggable TraitDriftStrategy
  - Retire traders; snapshot back to template catalog if traits drifted
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from ..Models.coach_models import AgentTemplate, HivemindTrader

logger = logging.getLogger(__name__)

# Relative drift threshold: traits that move more than this fraction
# from original are considered "drifted" and trigger a snapshot on retire.
DRIFT_EPSILON = 0.01  # 1 %


# =============================================================================
# Trait drift strategy (coach-system-design.md:209-223)
# =============================================================================


class TraitDriftStrategy(ABC):
    """
    Interface for computing trait drift multipliers for a HivemindTrader.

    Each call to calculate_drift() returns a dict of multipliers to apply
    to the trader's current_traits.  Traits not present in the returned
    dict keep their current value (implied multiplier 1.0).

    Real strategies (LLM-guided, ML-regression, gradient-free search) will
    replace the placeholder in a later milestone.  This interface pins the
    contract so service code can depend on it today.
    """

    @abstractmethod
    def calculate_drift(
        self,
        trader: HivemindTrader,
        context: dict[str, Any],
    ) -> dict[str, float]:
        """Return multipliers {trait_name: multiplier} for the next drift step."""
        ...


class PlaceholderDriftStrategy(TraitDriftStrategy):
    """
    No-op stub — applies the caller-supplied multipliers literally.

    Useful for tests and for running the system before a real drift
    strategy is available.  All traits not in `multipliers` are returned
    with a multiplier of 1.0 (no change).
    """

    def __init__(self, multipliers: dict[str, float] | None = None) -> None:
        self.multipliers: dict[str, float] = multipliers or {}

    def calculate_drift(
        self,
        trader: HivemindTrader,
        context: dict[str, Any],
    ) -> dict[str, float]:
        return {trait: self.multipliers.get(trait, 1.0) for trait in (trader.current_traits or {})}


# =============================================================================
# Drift comparison helper (pure — no DB)
# =============================================================================


def is_duplicate_of_origin(trader: HivemindTrader) -> bool:
    """
    True when current_traits has NOT meaningfully diverged from original_traits.

    Numeric traits are compared with DRIFT_EPSILON relative tolerance.
    Non-numeric (string, bool, None) values must match exactly.
    A missing or different key set is treated as changed.
    """
    orig: dict[str, Any] = trader.original_traits or {}
    curr: dict[str, Any] = trader.current_traits or {}

    if set(orig.keys()) != set(curr.keys()):
        return False

    for key in orig:
        ov, cv = orig[key], curr[key]
        if isinstance(ov, (int, float)) and isinstance(cv, (int, float)):
            if ov == 0:
                if cv != 0:
                    return False
            elif abs((cv - ov) / ov) > DRIFT_EPSILON:
                return False
        else:
            if ov != cv:
                return False

    return True


# =============================================================================
# Lifecycle operations
# =============================================================================


async def instantiate_from_template(
    session: AsyncSession,
    template_id: str,
    coach_id: str,
) -> HivemindTrader:
    """
    Instantiate a HivemindTrader from an AgentTemplate.

    The trader's original_traits is a frozen snapshot of the template's
    traits at this moment; current_traits starts as an identical copy.

    Args:
        session: DB session.
        template_id: AgentTemplate to copy.
        coach_id: Owning Coach.

    Returns:
        Persisted HivemindTrader in status="active".

    Raises:
        ValueError: template not found.
    """
    result = await session.exec(select(AgentTemplate).where(AgentTemplate.template_id == template_id))
    template = result.first()
    if not template:
        raise ValueError(f"AgentTemplate not found: {template_id}")

    traits_snapshot = dict(template.traits or {})
    patterns_snapshot = list(template.assigned_patterns or [])

    trader = HivemindTrader(
        template_id=template_id,
        coach_id=coach_id,
        original_traits=traits_snapshot,
        original_patterns=patterns_snapshot,
        current_traits=dict(traits_snapshot),  # mutable copy
        acquired_at=datetime.now(UTC),
    )

    session.add(trader)

    # Increment template popularity counter
    template.times_copied = (template.times_copied or 0) + 1
    session.add(template)

    await session.commit()
    await session.refresh(trader)

    logger.info(
        "[HivemindTrader] Instantiated %s from template %s for coach %s",
        trader.instance_id[:8],
        template_id[:8],
        coach_id[:8],
    )
    return trader


def apply_drift(
    trader: HivemindTrader,
    strategy: TraitDriftStrategy,
    context: dict[str, Any],
) -> None:
    """
    Apply one drift step to trader.current_traits in place.

    Multipliers returned by strategy.calculate_drift() are applied
    multiplicatively.  The trader object is mutated but NOT committed —
    the caller is responsible for session.add(trader) + commit.

    Args:
        trader: Trader whose current_traits will be mutated.
        strategy: Drift strategy to consult.
        context: Arbitrary context dict passed through to the strategy.
    """
    multipliers = strategy.calculate_drift(trader, context)
    for trait, mult in multipliers.items():
        val = trader.current_traits.get(trait)
        if isinstance(val, (int, float)):
            trader.current_traits[trait] = val * mult


async def retire_trader(
    session: AsyncSession,
    trader: HivemindTrader,
    reason: str = "manual",
) -> AgentTemplate | None:
    """
    Retire a HivemindTrader and optionally snapshot it back to the template catalog.

    If current_traits has NOT drifted from original_traits (per is_duplicate_of_origin),
    the trader is simply retired with no new template — the original template already
    captures this agent's character.

    If traits HAVE drifted, a new "release" AgentTemplate is created so future
    coaches can benefit from the trader's lived experience.

    Args:
        session: DB session.
        trader: Trader to retire.
        reason: Short description stored in status_reason.

    Returns:
        New AgentTemplate if a snapshot was taken, else None.
    """
    trader.status = "retired"
    trader.status_reason = reason
    trader.retired_at = datetime.now(UTC)
    session.add(trader)

    if is_duplicate_of_origin(trader):
        await session.commit()
        logger.info(
            "[HivemindTrader] Retired %s (no drift — no new template)",
            trader.instance_id[:8],
        )
        return None

    new_template = await _snapshot_to_template(session, trader)
    await session.commit()

    logger.info(
        "[HivemindTrader] Retired %s → new release template %s",
        trader.instance_id[:8],
        new_template.template_id[:8],
    )
    return new_template


async def _snapshot_to_template(
    session: AsyncSession,
    trader: HivemindTrader,
) -> AgentTemplate:
    """Create a 'release' AgentTemplate from a drifted trader's current state."""
    template = AgentTemplate(
        origin_type="release",
        source_agent_id=trader.instance_id,
        parent_template_id=trader.template_id,
        name=f"Released-{trader.instance_id[:8]}",
        traits=dict(trader.current_traits or {}),
        assigned_patterns=list(trader.original_patterns or []),
        pattern_weights={},
        overall_fitness=Decimal(str(float(trader.elo_rating))),
        regime_scores=dict(trader.live_regime_scores or {}),
        times_copied=0,
        created_at=datetime.now(UTC),
    )
    session.add(template)
    return template

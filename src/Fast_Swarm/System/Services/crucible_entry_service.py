"""
Crucible Entry Service - Handle agent entry into Crucible.

Graduation gate (docs/CRUCIBLE.md:91-106) — ALL conditions must be met:
  1. Top quintile in overall ranking AND >= 2 regimes (promotion_validator)
  2. fitness_score >= 60
  3. sortino_ratio >= 0.5  (alpha proxy: proven risk-adjusted outperformance)
  4. backtest_count >= 30

Dynamic threshold scaling (MEMORY_WISDOM.md:136-143):
  0-9 entries → level 5, 10-49 → 10, 50-99 → 15, 100-149 → 20,
  150-199 → 25, 200+ → 30 (max).

On graduation:
  - Frozen CrucibleEntry snapshot + AgentTemplate created.
  - Original BacktestAgent is soft-retired (status="retired").
  - 2 children spawned from the retiring agent with 5% trait mutation
    so the evolutionary line continues.
"""

import random
import uuid
from datetime import UTC, datetime
from decimal import Decimal

from sqlalchemy import func
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from ...Agents.Hivemind.Models.coach_models import AgentTemplate
from ...Agents.Models.agent_models import Agent
from ...Validation.promotion_validator import (
    validate_agent_template,
)
from ..Models.crucible_models import CrucibleEntry

# =============================================================================
# Pure-function helpers (no DB — testable without session)
# =============================================================================

GRADUATION_FITNESS_FLOOR = 60.0
GRADUATION_SORTINO_FLOOR = 0.5
GRADUATION_BACKTEST_FLOOR = 30

GRADUATION_CHILD_COUNT = 2
GRADUATION_MUTATION_RATE = 0.05


def meets_graduation_gate(agent: "Agent") -> tuple[bool, str]:
    """
    Check the 4-condition graduation gate (docs/CRUCIBLE.md:91-106).

    Returns (ok, reason_if_not_ok).
    """
    fitness = float(agent.fitness_score or 0)
    if fitness < GRADUATION_FITNESS_FLOOR:
        return False, f"fitness {fitness:.1f} < {GRADUATION_FITNESS_FLOOR}"

    sortino = agent.sortino_ratio
    if sortino is None or sortino < GRADUATION_SORTINO_FLOOR:
        return False, f"sortino {sortino} < {GRADUATION_SORTINO_FLOOR} (alpha proxy)"

    bc = agent.backtest_count or 0
    if bc < GRADUATION_BACKTEST_FLOOR:
        return False, f"backtest_count {bc} < {GRADUATION_BACKTEST_FLOOR}"

    return True, ""


def apply_trait_mutation(traits: dict, rate: float = GRADUATION_MUTATION_RATE) -> dict:
    """
    Apply Gaussian mutation to numeric trait values.

    Non-numeric values are copied unchanged.
    """
    mutated = {}
    for key, val in traits.items():
        if isinstance(val, (int, float)) and val != 0:
            noise = val * rate * random.gauss(0, 1)
            mutated[key] = val + noise
        else:
            mutated[key] = val
    return mutated


class CrucibleEntryService:
    """Service for managing entry into the Crucible."""

    async def _get_dynamic_threshold(self, session: AsyncSession) -> int:
        """
        Calculate dynamic first-entry threshold based on total Crucible entries.

        Scaling:
        - 0-9 entries: level 5
        - 10-49 entries: level 10
        - 50-99 entries: level 15
        - 100-149 entries: level 20
        - 150-199 entries: level 25
        - 200+ entries: level 30 (max)
        """
        count_result = await session.execute(select(func.count()).select_from(CrucibleEntry))
        total_entries = count_result.scalar() or 0

        if total_entries < 10:
            return 5
        elif total_entries < 50:
            return 10
        elif total_entries < 100:
            return 15
        elif total_entries < 150:
            return 20
        elif total_entries < 200:
            return 25
        else:
            return 30

    async def check_and_enter_crucible(
        self,
        session: AsyncSession,
        agent_id: str,
    ) -> CrucibleEntry | None:
        """
        Check if an agent is eligible for Crucible and create an entry if so.

        First entry eligibility (EITHER condition satisfies):
        - generation >= 3 (established evolutionary lineage), OR
        - level >= dynamic_threshold (earned progression; threshold starts at 5)

        Subsequent entries: Every 5 levels after last entry.
        """
        result = await session.exec(select(Agent).where(Agent.agent_id == agent_id))
        agent = result.first()

        if not agent:
            return None

        level = agent.level or 1
        generation = agent.generation or 1

        # Check if already in queue (subsequent entries)
        entry_result = await session.exec(
            select(CrucibleEntry)
            .where(CrucibleEntry.agent_id == agent_id)
            .order_by(CrucibleEntry.level_at_entry.desc())
        )
        existing_entries = entry_result.all()

        if existing_entries:
            # Subsequent entries: Every 5 levels after last entry
            last_entry_level = existing_entries[0].level_at_entry
            if level < last_entry_level + 5:
                print(f"[Crucible] Agent {agent_id[:8]} needs level {last_entry_level + 5}, current {level}")
                return None
        else:
            # First entry: generation >= 3 OR level >= dynamic threshold
            dynamic_threshold = await self._get_dynamic_threshold(session)
            if generation < 3 and level < dynamic_threshold:
                print(
                    f"[Crucible] Agent {agent_id[:8]} not eligible: "
                    f"gen {generation} < 3 and level {level} < {dynamic_threshold}"
                )
                return None

        # Extract full pattern dicts from assigned_patterns["base"] for frozen snapshot.
        # CrucibleEntry.assigned_patterns stores the complete pattern objects so the
        # test can run without any DB lookup (patterns may be modified/deleted later).
        raw_patterns = agent.assigned_patterns or {}
        if isinstance(raw_patterns, dict):
            base_patterns: list = raw_patterns.get("base", [])
        else:
            base_patterns = list(raw_patterns)

        # Create Crucible Entry (Frozen Snapshot)
        entry = CrucibleEntry(
            agent_id=agent.agent_id,
            snapshot_id=str(uuid.uuid4()),
            level_at_entry=level,
            traits=agent.traits,
            assigned_patterns=base_patterns,
            pattern_weights=agent.pattern_weights or {},
            starting_balance=50000.0,
            current_balance=50000.0,
            status="pending",
            created_at=datetime.now(UTC),
        )

        # Agent stays in BACKTEST -- it keeps evolving.
        # The TEMPLATE enters crucible testing, not the agent.
        # AgentLiveStatus.IN_CRUCIBLE is NOT set on the agent.

        session.add(entry)
        await session.flush()  # Get entry ID before creating template

        # Create AgentTemplate for coach system (agents spin off templates, keep evolving)
        template = AgentTemplate(
            template_id=str(uuid.uuid4()),
            origin_type="crucible",
            source_agent_id=agent.agent_id,
            source_crucible_entry_id=entry.id,
            name=f"{agent.name or agent.agent_id[:8]} (Crucible L{level})",
            traits=agent.traits.copy() if agent.traits else {},
            assigned_patterns=base_patterns,
            pattern_weights=agent.pattern_weights.copy() if agent.pattern_weights else {},
            overall_fitness=Decimal(str(agent.fitness_score or 0)),
            regime_scores=agent.fitness_by_regime.copy() if agent.fitness_by_regime else {},
            status="testing",
            times_copied=0,
            created_at=datetime.now(UTC),
        )

        # Validate template
        is_valid, error_msg = validate_agent_template(
            template=template.model_dump(),
            original=agent.model_dump(),
        )

        if not is_valid:
            print(f"[Crucible] WARN template validation failed for agent {agent_id[:8]}: {error_msg}")
            # template was never added to session -- only commit the entry
            await session.commit()
            return None

        session.add(template)
        await session.commit()
        await session.refresh(entry)

        # The agent stays in BACKTEST and keeps evolving.
        # The template goes through crucible testing.
        # On success: template.status = "graduated" (coaches can select it).
        # On failure: template.status = "failed" (coaches skip it).
        # Children are spawned regardless for continued evolution.

        print(
            f"[Crucible] Agent {agent_id[:8]} entered Crucible (gen {generation}) "
            f"-> Template {template.template_id[:8]}, "
            f"awaiting test (agent still active)"
        )
        return entry

    async def get_pending_entries(self, session: AsyncSession) -> list[CrucibleEntry]:
        """Get all entries waiting to be tested."""
        result = await session.exec(select(CrucibleEntry).where(CrucibleEntry.status == "pending"))
        return result.all()

    async def check_agents_batch(
        self,
        session: AsyncSession,
        agent_ids: list[str],
    ) -> list[CrucibleEntry]:
        """
        Check multiple agents for Crucible eligibility.

        Used by evolution cycle to batch-check agents that just leveled up.

        Args:
            session: Database session
            agent_ids: List of agent IDs to check

        Returns:
            List of CrucibleEntry objects created (agents that qualified)
        """
        entries_created = []

        for agent_id in agent_ids:
            try:
                entry = await self.check_and_enter_crucible(session, agent_id)
                if entry:
                    entries_created.append(entry)
            except Exception as err:
                print(f"[Crucible] Error checking agent {agent_id[:8]}: {err}")
                continue

        return entries_created

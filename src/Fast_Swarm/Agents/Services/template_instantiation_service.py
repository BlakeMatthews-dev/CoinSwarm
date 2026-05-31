"""Template Instantiation Service.

Templates in `agent_templates` are frozen agent snapshots — the same
underlying agent at different points in its evolution can produce multiple
templates (e.g. Gamma_G9_13f0 L21, L27, L33 are three frozen moments).

For live deployment, each template must be cloned into a fresh row in
the `agents` table with a unique agent_id. The clone gets:
  - traits / assigned_patterns / pattern_weights from the template snapshot
  - a deterministic agent_id derived from the template_id (so the clone
    can be looked up reliably by template_id later)
  - generation/level metadata that records its origin
  - status='active', live_status='backtest' (will be promoted by paper trading)
  - parent_a_id = the source agent_id (audit trail)
  - times_copied bumped on the source template

Clones are NOT culled during normal evolution — they're disposable; deletion
is the responsibility of the live-roster sync when their paper trading
session has fully closed.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from Fast_Swarm.Agents.Models.agent_models import Agent, AgentLiveStatus


# Prefix all clone agent_ids so they're easy to spot and to filter out of
# evolution / culling / general queries.
CLONE_AGENT_PREFIX = "live-"


def make_clone_agent_id(template_id: str) -> str:
    """Deterministic agent_id for a template clone.

    Same template_id -> same clone_agent_id. Allows idempotent instantiation
    and reliable cleanup.
    """
    return f"{CLONE_AGENT_PREFIX}{template_id}"


class TemplateInstantiationService:
    """Clone templates into Agent rows for live deployment."""

    async def instantiate(self, session: AsyncSession, template_id: str) -> str:
        """Clone the template into a new Agent row, return the clone's agent_id.

        Idempotent: if a clone for this template already exists, returns its
        existing agent_id without modification.

        Raises ValueError if the template doesn't exist.
        """
        clone_agent_id = make_clone_agent_id(template_id)

        # Idempotency check
        existing = await session.execute(
            select(Agent).where(Agent.agent_id == clone_agent_id)
        )
        if existing.scalars().first() is not None:
            return clone_agent_id

        # Load the template
        tpl_row = await session.execute(
            text(
                "SELECT template_id, source_agent_id, name, traits, "
                "assigned_patterns, pattern_weights "
                "FROM agent_templates WHERE template_id = :tid"
            ),
            {"tid": template_id},
        )
        tpl = tpl_row.first()
        if tpl is None:
            raise ValueError(f"Template not found: {template_id}")

        # Build the clone. Note: traits/assigned_patterns/pattern_weights are
        # JSONB and may be None — coerce to safe defaults.
        traits = tpl.traits if tpl.traits is not None else {}
        assigned_patterns: Any = tpl.assigned_patterns if tpl.assigned_patterns is not None else {}
        pattern_weights = tpl.pattern_weights if tpl.pattern_weights is not None else {}

        # The Agent model declares assigned_patterns as dict, but templates
        # store it as either dict (with base/situational keys) or list. Keep
        # whatever shape the template uses; downstream code already handles both.
        now = datetime.now(UTC)
        clone = Agent(
            agent_id=clone_agent_id,
            name=f"{tpl.name or 'clone'}".strip(),
            level=1,
            generation=1,
            spawn_count_since_level=0,
            is_active=True,
            status="active",
            live_status=AgentLiveStatus.BACKTEST,  # paper trading start will promote
            traits=traits,
            assigned_patterns=assigned_patterns,
            pattern_weights=pattern_weights,
            parent_a_id=tpl.source_agent_id,  # audit: which source agent
            created_at=now,
            updated_at=now,
        )
        session.add(clone)

        # Bump times_copied on the template (audit; doesn't affect behavior)
        await session.execute(
            text("UPDATE agent_templates SET times_copied = COALESCE(times_copied, 0) + 1 "
                 "WHERE template_id = :tid"),
            {"tid": template_id},
        )

        await session.flush()
        return clone_agent_id

    async def deinstantiate(self, session: AsyncSession, clone_agent_id: str) -> bool:
        """Permanently delete a clone Agent row.

        Returns True if a row was deleted, False if no clone existed.

        Safety: refuses to delete if agent_id doesn't start with CLONE_AGENT_PREFIX
        (i.e. won't ever accidentally delete a real evolved agent).
        """
        if not clone_agent_id.startswith(CLONE_AGENT_PREFIX):
            raise ValueError(
                f"Refusing to deinstantiate non-clone agent_id: {clone_agent_id}"
            )

        result = await session.execute(
            text("DELETE FROM agents WHERE agent_id = :aid RETURNING agent_id"),
            {"aid": clone_agent_id},
        )
        deleted = result.first()
        await session.flush()
        return deleted is not None


# Singleton
_template_instantiation: TemplateInstantiationService | None = None


def get_template_instantiation() -> TemplateInstantiationService:
    global _template_instantiation
    if _template_instantiation is None:
        _template_instantiation = TemplateInstantiationService()
    return _template_instantiation

"""Roster Sync Service.

Reconciles the picked roster (from RosterSelectionService) against the
current live roster state (in `live_roster_current` and
`paper_trading_sessions`).

Per-template instantiation:
  - Each picked template is cloned into its own Agent row via
    TemplateInstantiationService (so 3 frozen-moment templates from the
    same source agent become 3 distinct paper-trading agents).
  - The clone's agent_id is stored in live_roster_current.clone_agent_id
    so we can find it later for wind-down / deletion.

Safety-critical wind-down semantics:
  - When a template is swapped OUT of the roster, this service NEVER
    force-closes its open positions. It sets paper_trading_sessions.state =
    'winding_down', which the paper-trading loop honors by blocking new
    entries while still allowing exits (TP/SL/trailing/pattern exit) to
    run normally.
  - Only after all positions close naturally does the service fully stop
    the agent and delete the clone Agent row.

State transitions per template:
    NEW (in picks, not in current)         -> instantiate clone, start trading
    KEEP (in picks and in current=active)  -> no-op (refresh metadata)
    REVIVE (in picks, current=winding)     -> flip back to 'active'
    EXIT (not in picks, current=active)    -> set state='winding_down'
    EXITING (not in picks, winding, open)  -> no-op (still managing exits)
    CLOSE (not in picks, winding, no open) -> stop trading, delete clone,
                                              delete live_roster_current row
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from Fast_Swarm.Agents.Services.roster_selection_service import RosterPick
from Fast_Swarm.Agents.Services.template_instantiation_service import (
    TemplateInstantiationService,
)
from Fast_Swarm.Trading.Models.live_roster_models import LiveRosterCurrent
from Fast_Swarm.Trading.Services.agent_paper_trading_service import AgentPaperTradingService


@dataclass
class RosterSyncReport:
    """Summary of changes made in one sync cycle. Keyed by template_id."""

    started: list[str] = field(default_factory=list)
    revived: list[str] = field(default_factory=list)
    kept: list[str] = field(default_factory=list)
    winding_down: list[str] = field(default_factory=list)
    still_winding: list[str] = field(default_factory=list)
    stopped: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    def __str__(self) -> str:
        return (
            f"started={len(self.started)} revived={len(self.revived)} "
            f"kept={len(self.kept)} winding_down={len(self.winding_down)} "
            f"still_winding={len(self.still_winding)} stopped={len(self.stopped)} "
            f"errors={len(self.errors)}"
        )


class RosterSyncService:
    """Reconciles picked roster against live paper-trading state."""

    def __init__(
        self,
        paper_trading: AgentPaperTradingService,
        instantiation: TemplateInstantiationService,
    ) -> None:
        self._paper_trading = paper_trading
        self._instantiation = instantiation

    async def _has_open_positions(self, session: AsyncSession, clone_agent_id: str) -> bool:
        """Check live_trades_unified for any 'open' positions for the clone."""
        result = await session.execute(
            text(
                "SELECT 1 FROM live_trades_unified "
                "WHERE agent_id = :aid AND status = 'open' LIMIT 1"
            ),
            {"aid": clone_agent_id},
        )
        return result.first() is not None

    async def _upsert_roster_row(
        self,
        session: AsyncSession,
        pick: RosterPick,
        clone_agent_id: str,
        state: str,
        now: datetime,
    ) -> None:
        """Insert or update a live_roster_current row keyed by template_id."""
        await session.execute(
            text("""
                INSERT INTO live_roster_current
                  (template_id, source_agent_id, clone_agent_id, state,
                   picked_reason, picked_at, ea_score, ea_x_fitness, updated_at)
                VALUES
                  (:template_id, :source_agent_id, :clone_agent_id, :state,
                   :picked_reason, :picked_at, :ea_score, :ea_x_fitness, :updated_at)
                ON CONFLICT (template_id) DO UPDATE SET
                  source_agent_id = EXCLUDED.source_agent_id,
                  clone_agent_id  = EXCLUDED.clone_agent_id,
                  state           = EXCLUDED.state,
                  picked_reason   = EXCLUDED.picked_reason,
                  ea_score        = EXCLUDED.ea_score,
                  ea_x_fitness    = EXCLUDED.ea_x_fitness,
                  updated_at      = EXCLUDED.updated_at
            """),
            {
                "template_id": pick.template_id,
                "source_agent_id": pick.agent_id,
                "clone_agent_id": clone_agent_id,
                "state": state,
                "picked_reason": pick.picked_reason,
                "picked_at": now,
                "ea_score": pick.ea,
                "ea_x_fitness": pick.composite,
                "updated_at": now,
            },
        )

    async def _set_session_state(
        self, session: AsyncSession, clone_agent_id: str, new_state: str
    ) -> None:
        """Update paper_trading_sessions.state for one clone."""
        await session.execute(
            text(
                "UPDATE paper_trading_sessions SET state = :state, "
                "updated_at = NOW() WHERE agent_id = :aid"
            ),
            {"state": new_state, "aid": clone_agent_id},
        )

    async def apply(
        self, session: AsyncSession, picks: list[RosterPick]
    ) -> RosterSyncReport:
        """Reconcile picks against live state. Returns a report of changes."""
        report = RosterSyncReport()
        now = datetime.now(UTC)

        picked_by_template: dict[str, RosterPick] = {p.template_id: p for p in picks}
        picked_template_ids = set(picked_by_template.keys())

        current_roster_result = await session.execute(select(LiveRosterCurrent))
        current_rows: list[LiveRosterCurrent] = list(
            current_roster_result.scalars().all()
        )
        current_by_template: dict[str, LiveRosterCurrent] = {
            row.template_id: row for row in current_rows
        }
        current_template_ids = set(current_by_template.keys())

        # Step 1: process picked templates (NEW, KEEP, REVIVE)
        for template_id in picked_template_ids:
            pick = picked_by_template[template_id]
            current = current_by_template.get(template_id)

            try:
                if current is None:
                    # NEW: clone the template, start paper trading on the clone
                    clone_agent_id = await self._instantiation.instantiate(
                        session, template_id
                    )
                    start_result = await self._paper_trading.start_paper_trading(
                        session, clone_agent_id, bypass_crucible_check=True
                    )
                    if "error" in start_result:
                        report.errors.append(
                            f"start {template_id} ({clone_agent_id}): {start_result['error']}"
                        )
                        continue
                    await self._upsert_roster_row(
                        session, pick, clone_agent_id, "active", now
                    )
                    report.started.append(template_id)

                elif current.state == "winding_down":
                    # REVIVE: was winding down, re-picked → reactivate
                    await self._set_session_state(session, current.clone_agent_id, "active")
                    await self._upsert_roster_row(
                        session, pick, current.clone_agent_id, "active", now
                    )
                    report.revived.append(template_id)

                else:
                    # KEEP: already active and still picked → refresh metadata
                    await self._upsert_roster_row(
                        session, pick, current.clone_agent_id, "active", now
                    )
                    report.kept.append(template_id)

            except Exception as exc:
                report.errors.append(f"add/keep {template_id}: {exc}")

        # Step 2: process current templates that are NOT in picks (EXIT, CLOSE)
        for template_id in current_template_ids - picked_template_ids:
            current = current_by_template[template_id]
            clone_agent_id = current.clone_agent_id
            try:
                if current.state == "active":
                    # EXIT: was active, no longer picked → start wind-down
                    await self._set_session_state(session, clone_agent_id, "winding_down")
                    await session.execute(
                        text(
                            "UPDATE live_roster_current SET state = 'winding_down', "
                            "updated_at = :now WHERE template_id = :tid"
                        ),
                        {"now": now, "tid": template_id},
                    )
                    report.winding_down.append(template_id)

                else:
                    # Already winding_down → check if positions cleared
                    if await self._has_open_positions(session, clone_agent_id):
                        report.still_winding.append(template_id)
                    else:
                        # CLOSE: all positions closed → fully stop + clean up clone
                        try:
                            await self._paper_trading.stop_paper_trading(
                                session, clone_agent_id
                            )
                        except Exception as exc:
                            report.errors.append(
                                f"stop {template_id} ({clone_agent_id}): {exc}"
                            )
                        await session.execute(
                            text(
                                "DELETE FROM live_roster_current WHERE template_id = :tid"
                            ),
                            {"tid": template_id},
                        )
                        try:
                            await self._instantiation.deinstantiate(session, clone_agent_id)
                        except Exception as exc:
                            report.errors.append(
                                f"deinstantiate {template_id} ({clone_agent_id}): {exc}"
                            )
                        report.stopped.append(template_id)

            except Exception as exc:
                report.errors.append(f"wind/stop {template_id}: {exc}")

        await session.commit()
        return report


def make_roster_sync_service(
    paper_trading: AgentPaperTradingService,
    instantiation: TemplateInstantiationService,
) -> RosterSyncService:
    return RosterSyncService(paper_trading, instantiation)

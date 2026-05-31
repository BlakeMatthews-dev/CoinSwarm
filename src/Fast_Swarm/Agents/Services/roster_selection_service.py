"""Roster Selection Service.

Takes the ranked-by-EA output of AlphaRankingService and applies
the hybrid kneedle algorithm with static-pick augmentation to produce
the final live roster:

    1. Autopick top N (default 1) — always include the highest EA agents
    2. Run Kneedle on the remainder at sensitivity S (default 0.5)
    3. Force-include every graduated template whose source_agent_id is in
       STATIC_AGENT_IDS, but only if EA > 0 (regime-robust agents that are
       still beating the benchmark under the current regime)
    4. Cap total roster size at max_size (default 25)

Writes the selection to `live_rosters_history` for time-series analysis.
Does NOT touch `live_roster_current` — that's RosterSyncService's job
(separation of concerns: selection vs. side-effecting reconciliation).
"""

from __future__ import annotations

from dataclasses import dataclass

from sqlalchemy.ext.asyncio import AsyncSession

from Fast_Swarm.Agents.Services.alpha_ranking_service import AgentScore
from Fast_Swarm.Agents.Services.roster_sizing_service import find_roster_size
from Fast_Swarm.Infrastructure.Services.regime_detection_service import RegimeObservation
from Fast_Swarm.Trading.Models.live_roster_models import LiveRosterHistory


# Source-agent IDs eligible for static force-include, subject to EA > 0.
# When EA <= 0 (expected to underperform B&H under the current regime), the
# agent self-excludes even if listed here — re-qualifies when regime shifts.
#   agent-20dbf712bf27 = Greedy_Reversion_Gamma_G9_13f0  (templates L21, L27, L33)
#   agent-bc407030e443 = Aggressive_RiskTaker_Vex_G7_f059 (template L14)
STATIC_AGENT_IDS: frozenset[str] = frozenset({
    "agent-20dbf712bf27",
    "agent-bc407030e443",
})


@dataclass(frozen=True)
class RosterPick:
    """One row in the final roster."""

    template_id: str
    agent_id: str
    template_name: str
    rank: int  # 1-indexed
    picked_reason: str  # 'autopick' | 'kneedle' | 'static'
    ea: float
    fitness: float
    composite: float


class RosterSelectionService:
    """Hybrid kneedle + static-pick roster selector."""

    def __init__(
        self,
        autopick: int = 1,
        sensitivity: float = 0.5,
        max_size: int = 25,
    ) -> None:
        if autopick < 0:
            raise ValueError(f"autopick must be >= 0, got {autopick}")
        if max_size < autopick + 1:
            raise ValueError(f"max_size ({max_size}) must be > autopick ({autopick})")
        self.autopick = autopick
        self.sensitivity = sensitivity
        self.max_size = max_size

    def _select_from_ranked(self, ranked: list[AgentScore]) -> list[RosterPick]:
        """Apply hybrid kneedle + static picks to the ranked list.

        Pure function — no DB writes. Returns picks in rank order
        (autopick → kneedle results → static additions).
        """
        if not ranked:
            return []

        # Step 1: autopick top N
        autopicked = ranked[: self.autopick]

        # Step 2: kneedle on the remainder
        knee_picks: list[AgentScore] = []
        if len(ranked) > self.autopick:
            remainder = ranked[self.autopick:]
            remainder_composites = [s.composite for s in remainder]
            remaining_cap = self.max_size - self.autopick
            knee_result = find_roster_size(
                remainder_composites,
                sensitivity=self.sensitivity,
                max_size=remaining_cap,
            )
            knee_picks = remainder[: knee_result.size]

        # Track which template_ids we've already picked so static additions don't dupe
        primary_picks = autopicked + knee_picks
        picked_template_ids: set[str] = {s.template_id for s in primary_picks}

        # Step 3: force-include static picks only when EA > 0 (still beating benchmark).
        # A negative EA means the agent is expected to underperform B&H under the
        # current regime — don't burn a roster slot on it.
        statics_to_add: list[AgentScore] = []
        for score in ranked:
            if (
                score.agent_id in STATIC_AGENT_IDS
                and score.template_id not in picked_template_ids
                and score.ea > 0
            ):
                statics_to_add.append(score)
                picked_template_ids.add(score.template_id)

        # Build the final ordered list with picked_reason tagging
        final: list[RosterPick] = []
        rank = 1
        for score in autopicked:
            reason = "autopick"
            # Even if a static is in the autopick slot, label it autopick
            # (the rank-1 position takes priority over the static tag)
            final.append(self._make_pick(score, rank, reason))
            rank += 1
        for score in knee_picks:
            reason = "kneedle"
            final.append(self._make_pick(score, rank, reason))
            rank += 1
        for score in statics_to_add:
            final.append(self._make_pick(score, rank, "static"))
            rank += 1

        return final

    @staticmethod
    def _make_pick(score: AgentScore, rank: int, reason: str) -> RosterPick:
        return RosterPick(
            template_id=score.template_id,
            agent_id=score.agent_id,
            template_name=score.template_name,
            rank=rank,
            picked_reason=reason,
            ea=score.ea,
            fitness=score.fitness,
            composite=score.composite,
        )

    async def select(
        self,
        session: AsyncSession,
        ranked: list[AgentScore],
        observation: RegimeObservation,
    ) -> list[RosterPick]:
        """Compute the roster, persist to live_rosters_history, return the picks."""
        picks = self._select_from_ranked(ranked)

        # Persist snapshot to history table
        snapshot_at = observation.observed_at
        regime_snapshot = dict(observation.probabilities)
        for pick in picks:
            session.add(
                LiveRosterHistory(
                    snapshot_at=snapshot_at,
                    template_id=pick.template_id,
                    agent_id=pick.agent_id,
                    rank=pick.rank,
                    picked_reason=pick.picked_reason,
                    ea_score=pick.ea,
                    ea_x_fitness=pick.composite,
                    regime_snapshot=regime_snapshot,
                )
            )
        await session.commit()

        return picks


# Singleton
_roster_selection: RosterSelectionService | None = None


def get_roster_selection() -> RosterSelectionService:
    global _roster_selection
    if _roster_selection is None:
        _roster_selection = RosterSelectionService()
    return _roster_selection

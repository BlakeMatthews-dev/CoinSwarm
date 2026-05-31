"""Alpha Ranking Service.

Computes Expected Alpha (EA) per crucible-completed agent under a regime
probability vector, multiplies by `agents.fitness_score`, returns a sorted
list ready for the kneedle roster sizer.

EA formula:
    EA_agent = sum_over_regime( P(regime) * (regime_roi - BAH_baseline_regime) )

Composite formula (used for ranking):
    composite = EA  (fitness multiplier removed; rank purely by expected alpha)

The BAH baselines come from the canonical buy-and-hold crucible run
(agent_id 'bah-benchmark-agent-v1', entry id 682, run 2026-05-24).
Re-running the BAH crucible after major engine changes invalidates these
constants — track this dependency in COINSWARM-BACKLOG.md.
"""

from __future__ import annotations

from dataclasses import dataclass

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession


# Canonical BAH per-regime ROI. Sourced from the BAH crucible run.
# To re-derive: see Fast_Swarm/scripts/run_bah_crucible.py.
BAH_BASELINE: dict[str, float] = {
    "crash": -77.57,
    "bull": 313.39,
    "bear": -39.22,
    "recovery": 208.41,
    "sideways": -154.91,
}


@dataclass(frozen=True)
class AgentScore:
    """One row in the alpha-ranked list."""

    template_id: str
    agent_id: str
    template_name: str
    template_status: str  # 'graduated' | 'testing' | 'failed' | 'archived'
    ea: float  # regime-weighted expected alpha
    fitness: float  # agents.fitness_score (0-100)
    composite: float  # ea * fitness / 100


class AlphaRankingService:
    """Ranks crucible-completed templates by EA × fitness under a regime
    probability vector."""

    BAH_BASELINE = BAH_BASELINE  # exposed for tests / external readers

    async def rank(
        self,
        session: AsyncSession,
        probabilities: dict[str, float],
        graduated_only: bool = True,
    ) -> list[AgentScore]:
        """Compute and return descending-sorted ranking.

        Args:
            session: Async DB session.
            probabilities: dict mapping regime -> probability (should sum to 1.0).
                Missing regimes are treated as zero weight.
            graduated_only: when True, restrict to templates with status='graduated'.
                When False, include any template with regime_scores populated.

        Returns:
            List of AgentScore, sorted descending by composite (EA × fitness / 100).
            Filters out templates without fitness or without regime_scores.
        """
        p_crash = float(probabilities.get("crash", 0.0))
        p_bull = float(probabilities.get("bull", 0.0))
        p_bear = float(probabilities.get("bear", 0.0))
        p_rec = float(probabilities.get("recovery", 0.0))
        p_side = float(probabilities.get("sideways", 0.0))

        status_clause = "AND at.status = 'graduated'" if graduated_only else ""

        # Compute EA in SQL: sum of P(regime) * (regime_roi - BAH_baseline)
        # then multiply by fitness/100 for the composite. Returns one row
        # per template that has both a regime_scores blob and a fitness score
        # on its source agent.
        # NOTE: a.status filter excludes culled/retired agents even when their
        # templates still carry graduated status — culled agents must never re-enter
        # the roster via a positive crucible EA score.
        query = text(f"""
            SELECT
                at.template_id,
                at.source_agent_id AS agent_id,
                at.name AS template_name,
                at.status AS template_status,
                a.fitness_score AS fitness,
                (
                    :p_crash * (CAST(ce.regime_scores->>'crash' AS NUMERIC) - :bah_crash)
                    + :p_bull  * (CAST(ce.regime_scores->>'bull' AS NUMERIC) - :bah_bull)
                    + :p_bear  * (CAST(ce.regime_scores->>'bear' AS NUMERIC) - :bah_bear)
                    + :p_rec   * (CAST(ce.regime_scores->>'recovery' AS NUMERIC) - :bah_rec)
                    + :p_side  * (CAST(ce.regime_scores->>'sideways' AS NUMERIC) - :bah_side)
                ) AS ea
            FROM agent_templates at
            JOIN crucible_entries ce ON ce.id = at.source_crucible_entry_id
            JOIN agents a ON a.agent_id = at.source_agent_id
            WHERE ce.regime_scores IS NOT NULL
              AND ce.regime_scores != '{{}}'::jsonb
              AND a.fitness_score IS NOT NULL
              AND a.status NOT IN ('culled', 'retired', 'dead')
              {status_clause}
        """)

        result = await session.execute(
            query,
            {
                "p_crash": p_crash,
                "p_bull": p_bull,
                "p_bear": p_bear,
                "p_rec": p_rec,
                "p_side": p_side,
                "bah_crash": BAH_BASELINE["crash"],
                "bah_bull": BAH_BASELINE["bull"],
                "bah_bear": BAH_BASELINE["bear"],
                "bah_rec": BAH_BASELINE["recovery"],
                "bah_side": BAH_BASELINE["sideways"],
            },
        )
        rows = result.fetchall()

        scores: list[AgentScore] = []
        for row in rows:
            ea = float(row.ea)
            fitness = float(row.fitness)
            composite = ea  # rank purely by expected alpha
            scores.append(
                AgentScore(
                    template_id=row.template_id,
                    agent_id=row.agent_id,
                    template_name=row.template_name or "",
                    template_status=row.template_status or "",
                    ea=round(ea, 4),
                    fitness=round(fitness, 4),
                    composite=round(composite, 4),
                )
            )

        scores.sort(key=lambda s: s.composite, reverse=True)
        return scores


# Singleton
_alpha_ranking: AlphaRankingService | None = None


def get_alpha_ranking() -> AlphaRankingService:
    global _alpha_ranking
    if _alpha_ranking is None:
        _alpha_ranking = AlphaRankingService()
    return _alpha_ranking

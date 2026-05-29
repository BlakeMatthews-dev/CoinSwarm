"""
M4 -- Read-only inspection routes for the Hivemind coopetition system.

Endpoints:
  GET /hivemind/coaches    -- ELO histogram and coach counts
  GET /hivemind/trios      -- active trios (status != completed)
  GET /hivemind/trios/{id} -- trio detail with member coaches and recent votes
  GET /hivemind/templates  -- template catalog summary by origin and fitness
"""

from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from ....Database import get_session
from ..Models.coach_models import AgentTemplate, Coach, HivemindVote, Trio

router = APIRouter(prefix="/hivemind", tags=["Hivemind"])
logger = logging.getLogger(__name__)

# ELO bucket thresholds in ascending order; anything >= 1800 is "gte_1800"
_BUCKET_THRESHOLDS: list[tuple[float, str]] = [
    (1200.0, "lt_1200"),
    (1400.0, "1200_1400"),
    (1600.0, "1400_1600"),
    (1800.0, "1600_1800"),
]


def _elo_bucket(elo: float) -> str:
    for threshold, label in _BUCKET_THRESHOLDS:
        if elo < threshold:
            return label
    return "gte_1800"


# =============================================================================
# Query helpers (module-level so they can be tested and patched independently)
# =============================================================================


async def get_coach_summary(session: AsyncSession) -> dict[str, Any]:
    result = await session.exec(select(Coach))
    coaches = result.all()

    histogram: dict[str, int] = {
        "lt_1200": 0,
        "1200_1400": 0,
        "1400_1600": 0,
        "1600_1800": 0,
        "gte_1800": 0,
    }
    active = 0
    dead = 0

    for coach in coaches:
        histogram[_elo_bucket(float(coach.elo_rating))] += 1
        if coach.status == "active":
            active += 1
        elif coach.status == "dead":
            dead += 1

    return {
        "total": len(coaches),
        "active": active,
        "dead": dead,
        "histogram": histogram,
    }


async def _last_vote_ts_for_trios(
    session: AsyncSession,
    trio_ids: list[str],
) -> dict[str, str | None]:
    """Return the most recent vote timestamp per trio_id, as ISO-8601 strings."""
    if not trio_ids:
        return {}
    result = await session.exec(
        select(HivemindVote).where(HivemindVote.trio_id.in_(trio_ids))  # type: ignore[attr-defined]
    )
    votes = result.all()
    ts_map: dict[str, str | None] = dict.fromkeys(trio_ids, None)
    for v in votes:
        ts_str = v.voted_at.isoformat()
        current = ts_map.get(v.trio_id)
        if current is None or ts_str > current:
            ts_map[v.trio_id] = ts_str
    return ts_map


async def get_active_trios(session: AsyncSession) -> list[dict[str, Any]]:
    result = await session.exec(select(Trio).where(Trio.status != "completed"))
    trios = result.all()

    trio_ids = [t.trio_id for t in trios]
    ts_map = await _last_vote_ts_for_trios(session, trio_ids)

    return [
        {
            "trio_id": t.trio_id,
            "coach_ids": [t.coach_id_1, t.coach_id_2, t.coach_id_3],
            "status": t.status,
            "elo_spread": float(t.elo_spread),
            "last_vote_ts": ts_map.get(t.trio_id),
        }
        for t in trios
    ]


async def get_trio_detail(
    session: AsyncSession,
    trio_id: str,
) -> dict[str, Any] | None:
    trio_result = await session.exec(select(Trio).where(Trio.trio_id == trio_id))
    trio = trio_result.first()
    if trio is None:
        return None

    coach_ids = [trio.coach_id_1, trio.coach_id_2, trio.coach_id_3]
    coach_result = await session.exec(
        select(Coach).where(Coach.coach_id.in_(coach_ids))  # type: ignore[attr-defined]
    )
    coaches = {c.coach_id: c for c in coach_result.all()}

    vote_result = await session.exec(
        select(HivemindVote)
        .where(HivemindVote.trio_id == trio_id)
        .order_by(HivemindVote.voted_at.desc())  # type: ignore[attr-defined]
        .limit(20)
    )
    votes = vote_result.all()

    members = [
        {
            "coach_id": cid,
            "name": coaches[cid].name if cid in coaches else "",
            "elo_rating": float(coaches[cid].elo_rating) if cid in coaches else 0.0,
            "status": coaches[cid].status if cid in coaches else "unknown",
        }
        for cid in coach_ids
    ]

    return {
        "trio_id": trio.trio_id,
        "status": trio.status,
        "elo_spread": float(trio.elo_spread),
        "trades_evaluated": trio.trades_evaluated,
        "members": members,
        "recent_votes": [
            {
                "vote_id": v.vote_id,
                "coach_id": v.coach_id,
                "vote_direction": v.vote_direction,
                "voted_at": v.voted_at.isoformat(),
            }
            for v in votes
        ],
    }


async def get_template_summary(session: AsyncSession) -> dict[str, Any]:
    result = await session.exec(select(AgentTemplate))
    templates = result.all()

    total = len(templates)
    by_origin: dict[str, int] = {"crucible": 0, "release": 0, "clone": 0}
    for t in templates:
        if t.origin_type in by_origin:
            by_origin[t.origin_type] += 1

    fitness_stats = None
    if total > 0:
        fitness_values = [float(t.overall_fitness) for t in templates]
        fitness_stats = {
            "min": min(fitness_values),
            "max": max(fitness_values),
            "mean": sum(fitness_values) / total,
        }

    return {"total": total, "by_origin": by_origin, "fitness_stats": fitness_stats}


# =============================================================================
# Endpoints
# =============================================================================


@router.get("/coaches")
async def coaches_endpoint(
    session: AsyncSession = Depends(get_session),
) -> dict[str, Any]:
    return await get_coach_summary(session)


@router.get("/trios")
async def trios_endpoint(
    session: AsyncSession = Depends(get_session),
) -> list[dict[str, Any]]:
    return await get_active_trios(session)


@router.get("/trios/{trio_id}")
async def trio_detail_endpoint(
    trio_id: str,
    session: AsyncSession = Depends(get_session),
) -> dict[str, Any]:
    detail = await get_trio_detail(session, trio_id)
    if detail is None:
        raise HTTPException(status_code=404, detail="Trio not found")
    return detail


@router.get("/templates")
async def templates_endpoint(
    session: AsyncSession = Depends(get_session),
) -> dict[str, Any]:
    return await get_template_summary(session)

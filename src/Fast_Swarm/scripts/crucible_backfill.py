"""
One-time crucible backfill: enroll currently-eligible ACTIVE agents into the
Crucible and run their tests.

Why: crucible entry normally only checks agents that leveled up in a *completed*
evolution cycle (evolution_cycle_service Phase 6). Agents that became eligible
in interrupted/older cycles never get enrolled, so the active roster had 47
eligible (gen>=3) agents but only 1 with a crucible entry. This clears that
backlog so the eligible set is tested against the current graduation bar
(positive BTC alpha across 2+ regimes; graduation also requires agent_backtest_
runs BTC-regime data to have accrued).

Usage (run in a sidecar against the live DB):
    python -m Fast_Swarm.scripts.crucible_backfill            # full run
    python -m Fast_Swarm.scripts.crucible_backfill --limit 3  # small validation batch
    python -m Fast_Swarm.scripts.crucible_backfill --enroll-only  # enroll, skip tests

Idempotent: check_agents_batch skips agents that already have a current entry.
"""

import argparse
import asyncio

from sqlmodel import select

from Fast_Swarm.Agents.Models.agent_models import Agent
from Fast_Swarm.Database import async_session_maker
from Fast_Swarm.System.Services.crucible_entry_service import CrucibleEntryService
from Fast_Swarm.System.Services.crucible_test_service import CrucibleTestService


async def retest(limit: int | None) -> None:
    """Re-run crucible tests on EXISTING entries of eligible active agents.

    Used after the pattern-resolution fix (commit 092529d): the existing entries
    were scored 0 by the buggy 0-trade replay; re-running run_crucible_test on
    them re-evaluates against the fixed engine + the BTC-2-regime graduation bar.
    """
    from sqlalchemy import text

    from Fast_Swarm.System.Models.crucible_models import CrucibleEntry

    async with async_session_maker() as session:
        rows = await session.execute(
            select(CrucibleEntry.id, CrucibleEntry.agent_id)
            .join(Agent, Agent.agent_id == CrucibleEntry.agent_id)
            .where(Agent.status == "active", Agent.generation >= 3)
            .order_by(CrucibleEntry.id.desc())
        )
        entries = rows.all()
        if limit:
            entries = entries[:limit]
        print(f"[retest] {len(entries)} existing crucible entries for eligible active agents")
        test_svc = CrucibleTestService()
        grad = 0
        for i, (eid, aid) in enumerate(entries, 1):
            try:
                # run_crucible_test no-ops unless status=='pending'; reset so the
                # fixed engine actually re-runs (these entries were scored 0 by
                # the pre-092529d 0-trade replay).
                await session.execute(
                    text("UPDATE crucible_entries SET status='pending' WHERE id=:i"), {"i": eid}
                )
                await session.commit()
                r = await test_svc.run_crucible_test(session, eid)
                g = r.get("graduated_to_paper", False)
                grad += 1 if g else 0
                print(f"[retest] {i}/{len(entries)} {aid[:8]}: {r.get('status')} fit={r.get('overall_fitness')} graduated={g}")
            except Exception as e:
                print(f"[retest] {i}/{len(entries)} {aid[:8]} ERROR: {type(e).__name__}: {e}")
        print(f"[retest] DONE: {len(entries)} re-tested, {grad} graduated to paper")


async def run(limit: int | None, enroll_only: bool) -> None:
    async with async_session_maker() as session:
        result = await session.execute(
            select(Agent.agent_id)
            .where(Agent.status == "active", Agent.generation >= 3)
            .order_by(Agent.level.desc())
        )
        ids = [r[0] for r in result.all()]
        if limit:
            ids = ids[:limit]
        print(f"[backfill] {len(ids)} eligible active agents (gen>=3)")

        entries = await CrucibleEntryService().check_agents_batch(session, ids)
        await session.commit()
        print(f"[backfill] {len(entries)} newly entered the Crucible")

        if enroll_only or not entries:
            return

        test_svc = CrucibleTestService()
        grad = 0
        for i, entry in enumerate(entries, 1):
            try:
                r = await test_svc.run_crucible_test(session, entry.id)
                g = r.get("graduated_to_paper", False)
                grad += 1 if g else 0
                print(f"[backfill] {i}/{len(entries)} {entry.agent_id[:8]}: {r.get('status')} graduated={g}")
            except Exception as e:
                print(f"[backfill] {i}/{len(entries)} {entry.agent_id[:8]} ERROR: {type(e).__name__}: {e}")
        print(f"[backfill] DONE: {len(entries)} tested, {grad} graduated to paper")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--enroll-only", action="store_true")
    ap.add_argument("--retest", action="store_true", help="re-run tests on existing entries (post-fix)")
    args = ap.parse_args()
    asyncio.run(retest(args.limit) if args.retest else run(args.limit, args.enroll_only))


if __name__ == "__main__":
    main()

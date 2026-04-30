"""
Promote eligible agents into paper trading via the full validation gate.

USAGE
-----
    python scripts/promote_agents_via_gate.py --confirm-real-money [--limit N] [--dry-run]

FLAGS
-----
  --confirm-real-money   Required. Acknowledges that this script starts live-paper
                         sessions that consume real market data and track P&L.
  --limit N              Max agents to promote in this run (default: 50).
  --dry-run              Print candidates but do not start any sessions.

POLICY
------
This is the ONLY approved entrypoint for bulk paper-trading promotion.
Do NOT call agent_paper_trading_service.start_paper_trading() directly from
other scripts - see Tests/Soundness/Policy/test_promotion_policy.py.

Every agent passes through validate_promotion_eligibility() before starting.
"""

import argparse
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from sqlalchemy import text


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Bulk-promote eligible agents to paper trading via the full validation gate."
    )
    parser.add_argument(
        "--confirm-real-money",
        action="store_true",
        required=True,
        help="Acknowledge that this starts live-paper sessions (required).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=50,
        metavar="N",
        help="Maximum number of agents to promote (default: 50).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print candidates only; do not start any sessions.",
    )
    return parser.parse_args()


async def _promote(limit: int, dry_run: bool) -> None:
    from Fast_Swarm.Database import async_session_maker
    from Fast_Swarm.Trading.Services.agent_paper_trading_service import paper_trading_service

    async with async_session_maker() as session:
        result = await session.execute(
            text("""
            SELECT agent_id, name, generation, total_trades, sortino_ratio
            FROM agents
            WHERE status     = 'active'
              AND live_status = 'backtest'
              AND total_trades > 0
            ORDER BY sortino_ratio DESC NULLS LAST
            LIMIT :limit
            """),
            {"limit": limit},
        )
        candidates = result.fetchall()

    if not candidates:
        print("No eligible agents found (status=active, live_status=backtest, total_trades>0).")
        return

    print(f"Found {len(candidates)} candidate(s).")
    if dry_run:
        print("[DRY RUN] Would promote:")
        for row in candidates:
            agent_id, name, gen, trades, sortino = row
            label = name or agent_id[:8]
            print(f"  {label}  gen={gen}  trades={trades}  sortino={sortino:.3f}")
        return

    started = 0
    failed = 0
    async with async_session_maker() as session:
        for i, row in enumerate(candidates, 1):
            agent_id, name, *_ = row
            label = name or agent_id[:8]
            try:
                res = await paper_trading_service.start_paper_trading(
                    session=session,
                    agent_id=agent_id,
                    symbols=["BTC-USDT"],
                    initial_balance=10000.0,
                    bypass_crucible_check=False,
                )
                if "error" in res:
                    failed += 1
                    print(f"[{i}/{len(candidates)}] GATE REJECTED  {label}: {res['error']}")
                else:
                    started += 1
                    print(f"[{i}/{len(candidates)}] STARTED        {label}")
            except Exception as exc:
                failed += 1
                print(f"[{i}/{len(candidates)}] EXCEPTION      {label}: {type(exc).__name__}: {exc}")
            await asyncio.sleep(0.3)

    print(f"\nDone: {started} started, {failed} rejected/failed out of {len(candidates)} candidates.")


def main() -> None:
    args = _parse_args()
    asyncio.run(_promote(limit=args.limit, dry_run=args.dry_run))


if __name__ == "__main__":
    main()

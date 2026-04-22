"""
DR 2026-04-06: Replay paper trading over the orchestrator-stall window.

Constructs a single backtest window per (symbol, timeframe) covering
2026-04-02 12:53 UTC -> 2026-04-06 22:00 UTC, runs every active agent
through it via AgentBacktestService.backtest_agent_on_windows, and
ROLLS BACK the session at the end so the live agents' fitness scores
are NOT polluted by a 4-day slice. Reports per-agent fitness as a
"what would have happened" snapshot only.

Run:
    docker cp /tmp/replay_gap_backtest.py coinswarm-app-1:/tmp/
    docker exec -e PYTHONPATH=/app/src:/app coinswarm-app-1 \
        python /tmp/replay_gap_backtest.py
"""

from __future__ import annotations

import asyncio
import sys
from datetime import UTC, datetime

GAP_START = datetime(2026, 4, 2, 12, 53, tzinfo=UTC)
GAP_END = datetime(2026, 4, 6, 22, 0, tzinfo=UTC)
SYMBOLS = ["BTC", "ETH", "SOL"]
TIMEFRAMES = ["5m", "15m", "1h"]  # skip 1m (noise) and 4h/1d (too few candles)


def make_windows() -> list[dict]:
    start_ms = int(GAP_START.timestamp() * 1000)
    end_ms = int(GAP_END.timestamp() * 1000)
    out = []
    for sym in SYMBOLS:
        for tf in TIMEFRAMES:
            out.append(
                {
                    "asset": sym,
                    "timeframe": tf,
                    "start_ts": start_ms,
                    "end_ts": end_ms,
                    "regime": "replay_gap",
                }
            )
    return out


async def main():
    sys.path.insert(0, "/app/src")
    from sqlmodel import select

    from Fast_Swarm.Agents.Models.agent_models import Agent
    from Fast_Swarm.Agents.Services.backtest_service import AgentBacktestService
    from Fast_Swarm.Database import async_session_maker

    windows = make_windows()
    print(f"Replay window: {GAP_START} -> {GAP_END}")
    print(f"Constructed {len(windows)} (symbol,timeframe) windows: {SYMBOLS} x {TIMEFRAMES}")

    # Load active agent IDs
    async with async_session_maker() as session:
        result = await session.execute(
            select(Agent).where(Agent.is_active.is_(True)).order_by(Agent.fitness_score.desc())
        )
        agents = result.scalars().all()
        agent_ids = [
            (a.agent_id, a.name or a.agent_id[:8], float(a.fitness_score) if a.fitness_score is not None else 0.0)
            for a in agents
        ]

    print(f"Active agents to replay: {len(agent_ids)}")

    service = AgentBacktestService()
    results = []
    errors = 0

    for i, (aid, aname, prior_fitness) in enumerate(agent_ids, 1):
        try:
            # Fresh session per agent — same pattern as the orchestrator DR patch.
            async with async_session_maker() as session:
                fetched = (await session.execute(select(Agent).where(Agent.agent_id == aid))).scalars().first()
                if fetched is None:
                    continue

                metrics = await service.backtest_agent_on_windows(
                    session,
                    fetched,
                    windows,
                    preloaded_candles=None,
                )

                # Capture the post-backtest fitness BEFORE we rollback
                replay_fit = float(fetched.fitness_score) if fetched.fitness_score is not None else 0.0
                replay_trades = int(fetched.total_trades or 0)
                replay_winrate = float(fetched.win_rate) if fetched.win_rate is not None else 0.0
                replay_sortino = float(fetched.sortino_ratio) if fetched.sortino_ratio is not None else 0.0

                # CRITICAL: rollback so we do not persist this 4-day-slice fitness
                # over the agent's actual lifetime fitness.
                await session.rollback()

            results.append(
                {
                    "agent": aname,
                    "id": aid[:8],
                    "prior_fitness": prior_fitness,
                    "replay_fitness": replay_fit,
                    "delta": replay_fit - prior_fitness,
                    "trades": replay_trades,
                    "win_rate": replay_winrate,
                    "sortino": replay_sortino,
                }
            )
            if i % 10 == 0:
                print(f"  ... {i}/{len(agent_ids)} agents replayed")
        except Exception as e:
            errors += 1
            print(f"  [{i}/{len(agent_ids)}] {aname}: ERROR {type(e).__name__}: {e}")

    print(f"\n=== REPLAY COMPLETE: {len(results)} agents, {errors} errors ===\n")

    # Top 15 by replay fitness
    results.sort(key=lambda r: r["replay_fitness"], reverse=True)
    print(f"{'agent':>14} {'id':>10} {'prior':>8} {'replay':>8} {'delta':>8} {'trades':>8} {'win%':>7} {'sortino':>9}")
    print("-" * 90)
    for r in results[:15]:
        print(
            f"{r['agent']:>14} {r['id']:>10} {r['prior_fitness']:>8.2f} "
            f"{r['replay_fitness']:>8.2f} {r['delta']:>+8.2f} "
            f"{r['trades']:>8d} {r['win_rate'] * 100:>6.1f}% "
            f"{r['sortino']:>9.3f}"
        )

    # Aggregate stats
    if results:
        replay_fits = [r["replay_fitness"] for r in results]
        trades = sum(r["trades"] for r in results)
        with_trades = sum(1 for r in results if r["trades"] > 0)
        print()
        print(f"Aggregate over {len(results)} agents:")
        print(f"  agents with >0 trades : {with_trades}")
        print(f"  total trades simulated: {trades}")
        print(f"  replay fitness mean   : {sum(replay_fits) / len(replay_fits):.2f}")
        print(f"  replay fitness max    : {max(replay_fits):.2f}")
        print(f"  agents w/ replay >= 50: {sum(1 for f in replay_fits if f >= 50)}")


if __name__ == "__main__":
    asyncio.run(main())

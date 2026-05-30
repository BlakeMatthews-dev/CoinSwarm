"""
Crucible Sweep - run EVERY active agent through the BEAR-PROTECTED crucible and
score on ALPHA (vs buy-and-hold), not raw ROI.

Population-wide, side-effect-free re-evaluation used after a system fix. It uses
the SAME backtest engine as CrucibleTestService, with two crucial corrections
over the first (flawed) version:

  1. BEAR PROTECTION IS ON (engine.apply_bear_protection = True) so agents are
     judged WITH the macro defensive overlay they are meant to trade with
     (engine derives the regime from the close series itself).
  2. ALPHA, not raw additive ROI. The old version summed per-trade % across all
     30 asset/timeframe streams (5-20x inflated, not an account return) and
     ignored the market. Here:
       - per-asset return = multiplicative compounding of that asset's trades,
       - alpha (option 2) = mean over traded assets of (agent_asset_return - asset_B&H),
       - fitness (option 1) = the real fitness_service (Sortino + Alpha) with
         benchmark_pct = basket B&H, for cross-checking that option 1 agrees.

Window default 365d, all majors, [1h,4h,1d]. Writes only crucible_sweep_results;
never mutates agents. The wipe decision is a separate, explicit step.
"""

import argparse
import asyncio
import time
from datetime import UTC, datetime, timedelta

from sqlalchemy import text
from sqlmodel import select

from Fast_Swarm.Database import async_session_maker

SWEEP_ASSETS = ["BTC", "ETH", "SOL", "XRP", "DOGE", "ADA", "AVAX", "DOT", "LINK", "LTC"]
# 1m excluded (~875k candles/asset/yr for ~1074 of 6.7M historical trades). 5m/15m
# dropped for cost; agents trade/score almost entirely on 1h. Continuous full year.
SWEEP_TIMEFRAMES = ["1h", "4h", "1d"]


async def ensure_results_table(session) -> None:
    await session.execute(
        text("""
        CREATE TABLE IF NOT EXISTS crucible_sweep_results (
            agent_id      TEXT PRIMARY KEY,
            roi_pct       DOUBLE PRECISION,
            fitness       DOUBLE PRECISION,
            n_trades      INTEGER,
            win_rate      DOUBLE PRECISION,
            max_dd_pct    DOUBLE PRECISION,
            sharpe        DOUBLE PRECISION,
            error         TEXT,
            evaluated_at  TIMESTAMPTZ DEFAULT now()
        )
    """)
    )
    # New alpha columns (idempotent) for the bear-protected re-eval.
    await session.execute(
        text("ALTER TABLE crucible_sweep_results ADD COLUMN IF NOT EXISTS alpha_pct DOUBLE PRECISION")
    )
    await session.execute(text("ALTER TABLE crucible_sweep_results ADD COLUMN IF NOT EXISTS bah_pct DOUBLE PRECISION"))
    await session.execute(text("ALTER TABLE crucible_sweep_results ADD COLUMN IF NOT EXISTS n_assets INTEGER"))
    await session.commit()


async def already_done(session) -> set[str]:
    res = await session.execute(text("SELECT agent_id FROM crucible_sweep_results WHERE alpha_pct IS NOT NULL"))
    return {r[0] for r in res.fetchall()}


async def get_active_agents(session):
    from Fast_Swarm.Agents.Models.agent_models import Agent

    res = await session.exec(select(Agent).where(Agent.status == "active"))
    return res.all()


def _hydrate_patterns(agent, fetched_by_id: dict) -> dict:
    pattern_defs: dict = {}
    assigned = agent.assigned_patterns or {}
    items = []
    if isinstance(assigned, dict):
        items = assigned.get("base", []) or []
    elif isinstance(assigned, list):
        items = assigned
    for p in items:
        if isinstance(p, str):
            pat = fetched_by_id.get(p)
            if pat is not None:
                pattern_defs[p] = {
                    "entry_conditions": pat.entry_conditions,
                    "exit_conditions": pat.exit_conditions,
                    "fitness_score": pat.fitness_score,
                }
        elif isinstance(p, dict):
            pid = p.get("pattern_id") or p.get("id")
            if pid and p.get("entry_conditions") and p.get("exit_conditions"):
                pattern_defs[pid] = {
                    "entry_conditions": p.get("entry_conditions"),
                    "exit_conditions": p.get("exit_conditions"),
                    "fitness_score": p.get("fitness_score", 0),
                }
            elif pid:
                pat = fetched_by_id.get(pid)
                if pat is not None:
                    pattern_defs[pid] = {
                        "entry_conditions": pat.entry_conditions,
                        "exit_conditions": pat.exit_conditions,
                        "fitness_score": pat.fitness_score,
                    }
    return pattern_defs


def _collect_reference_ids(agent) -> list[str]:
    assigned = agent.assigned_patterns or {}
    items = []
    if isinstance(assigned, dict):
        items = assigned.get("base", []) or []
    elif isinstance(assigned, list):
        items = assigned
    ids = []
    for p in items:
        if isinstance(p, str):
            ids.append(p)
        elif isinstance(p, dict):
            pid = p.get("pattern_id") or p.get("id")
            if pid and not (p.get("entry_conditions") and p.get("exit_conditions")):
                ids.append(pid)
    return ids


async def compute_bah(session, assets, start_ts_ms: int) -> dict:
    """Buy-and-hold % return per asset over the window (1d closes)."""
    start_dt = datetime.fromtimestamp(start_ts_ms / 1000, tz=UTC)
    bah: dict = {}
    for a in assets:
        res = await session.execute(
            text(
                "SELECT (array_agg(close ORDER BY time ASC))[1], "
                "(array_agg(close ORDER BY time DESC))[1] "
                "FROM enhanced_candles WHERE symbol=:a AND timeframe='1d' AND time>=:start"
            ),
            {"a": a, "start": start_dt},
        )
        row = res.fetchone()
        if row and row[0] is not None and float(row[0]) > 0:
            bah[a] = (float(row[1]) - float(row[0])) / float(row[0]) * 100.0
    return bah


async def evaluate_agent(session, agent, start_ts_ms: int, bah: dict) -> dict:
    """Bear-protected crucible for one agent, scored on ALPHA. Read-only w.r.t. agents."""
    from Fast_Swarm.Agents.Services.fitness_service import TradeData, calculate_fitness
    from Fast_Swarm.local_agents.backtest.engine import create_backtest_engine
    from Fast_Swarm.local_agents.core.state import AgentRecord
    from Fast_Swarm.Patterns.Models.pattern_models import Pattern

    ref_ids = _collect_reference_ids(agent)
    fetched_by_id: dict = {}
    if ref_ids:
        pres = await session.exec(select(Pattern).where(Pattern.pattern_id.in_(ref_ids)))
        for pat in pres.all():
            fetched_by_id[pat.pattern_id] = pat

    pattern_defs = _hydrate_patterns(agent, fetched_by_id)
    if not pattern_defs:
        return {"agent_id": agent.agent_id, "error": "no valid patterns", "n_trades": 0}

    engine = create_backtest_engine(patterns=pattern_defs)
    engine.apply_bear_protection = True  # judge agents WITH the defensive overlay
    agent_record = AgentRecord(
        agent_id=agent.agent_id,
        agent_name=agent.name or agent.agent_id[:8],
        traits=agent.traits or {},
        pattern_ids=list(pattern_defs.keys()),
        pattern_weights=agent.pattern_weights or {},
        generation=agent.generation or 1,
    )

    all_trades = []
    for tf in SWEEP_TIMEFRAMES:
        try:
            all_trades.extend(
                engine.run(
                    agent=agent_record,
                    dataset={"assets": SWEEP_ASSETS, "timeframe": tf, "start_ts": start_ts_ms},
                )
            )
        except Exception as e:  # one timeframe failing should not abort the agent
            print(f"[Sweep] {agent.agent_id[:8]} tf={tf} failed: {e}")

    if not all_trades:
        return {
            "agent_id": agent.agent_id,
            "roi_pct": 0.0,
            "alpha_pct": 0.0,
            "bah_pct": 0.0,
            "fitness": 0.0,
            "n_trades": 0,
            "n_assets": 0,
        }

    # Option 2: per-asset multiplicative return vs that asset's buy-and-hold.
    by_asset: dict = {}
    for t in all_trades:
        by_asset.setdefault(t.asset, []).append(t.pnl_pct or 0.0)
    per_asset_ret: dict = {}
    for a, pnls in by_asset.items():
        eq = 1.0
        for p in pnls:
            eq *= 1.0 + p / 100.0
        per_asset_ret[a] = (eq - 1.0) * 100.0
    traded = list(per_asset_ret.keys())
    agent_return = sum(per_asset_ret.values()) / len(traded)
    basket_bah = sum(bah.get(a, 0.0) for a in traded) / len(traded)
    alpha = sum(per_asset_ret[a] - bah.get(a, 0.0) for a in traded) / len(traded)

    # Option 1: real system fitness (Sortino + Alpha) with the basket B&H benchmark.
    fitness_sys = 0.0
    try:
        td = [
            TradeData(pnl=(t.pnl_pct or 0.0), pnl_pct=(t.pnl_pct or 0.0), is_win=(t.pnl_pct or 0.0) > 0)
            for t in all_trades
        ]
        fitness_sys = float(calculate_fitness(td, benchmark_pct=basket_bah).fitness_score)
    except Exception as e:
        print(f"[Sweep] {agent.agent_id[:8]} fitness_sys failed: {e}")

    n_win = sum(1 for t in all_trades if (t.pnl_pct or 0.0) > 0)
    return {
        "agent_id": agent.agent_id,
        "roi_pct": float(agent_return),  # per-account mean compounded return
        "alpha_pct": float(alpha),  # option 2: vs per-asset B&H
        "bah_pct": float(basket_bah),
        "fitness": float(fitness_sys),  # option 1: system Sortino+Alpha fitness
        "n_trades": len(all_trades),
        "win_rate": float(n_win / len(all_trades)),
        "n_assets": len(traded),
    }


async def upsert_result(session, r: dict) -> None:
    await session.execute(
        text("""
        INSERT INTO crucible_sweep_results
            (agent_id, roi_pct, alpha_pct, bah_pct, fitness, n_trades, win_rate, n_assets, error, evaluated_at)
        VALUES (:agent_id, :roi_pct, :alpha_pct, :bah_pct, :fitness, :n_trades, :win_rate, :n_assets, :error, now())
        ON CONFLICT (agent_id) DO UPDATE SET
            roi_pct=EXCLUDED.roi_pct, alpha_pct=EXCLUDED.alpha_pct, bah_pct=EXCLUDED.bah_pct,
            fitness=EXCLUDED.fitness, n_trades=EXCLUDED.n_trades, win_rate=EXCLUDED.win_rate,
            n_assets=EXCLUDED.n_assets, error=EXCLUDED.error, evaluated_at=now()
    """),
        {
            "agent_id": r["agent_id"],
            "roi_pct": r.get("roi_pct"),
            "alpha_pct": r.get("alpha_pct"),
            "bah_pct": r.get("bah_pct"),
            "fitness": r.get("fitness"),
            "n_trades": r.get("n_trades", 0),
            "win_rate": r.get("win_rate"),
            "n_assets": r.get("n_assets"),
            "error": r.get("error"),
        },
    )
    await session.commit()


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=365)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    start_ts_ms = int((datetime.now(UTC) - timedelta(days=args.days)).timestamp() * 1000)

    async with async_session_maker() as session:
        await ensure_results_table(session)
        done = set() if args.force else await already_done(session)
        agents = await get_active_agents(session)
        bah = await compute_bah(session, SWEEP_ASSETS, start_ts_ms)

    todo = [a for a in agents if a.agent_id not in done]
    if args.limit:
        todo = todo[: args.limit]

    print(f"[Sweep] {len(agents)} active agents, {len(done)} done, {len(todo)} to do (BEAR PROTECTION ON)")
    print(f"[Sweep] window={args.days}d assets={len(SWEEP_ASSETS)} tf={SWEEP_TIMEFRAMES}")
    print("[Sweep] basket B&H over window: " + ", ".join(f"{a}={bah.get(a, 0):+.0f}%" for a in SWEEP_ASSETS))

    t0 = time.time()
    for i, agent in enumerate(todo, 1):
        a_t0 = time.time()
        async with async_session_maker() as session:
            try:
                r = await evaluate_agent(session, agent, start_ts_ms, bah)
            except Exception as e:
                r = {"agent_id": agent.agent_id, "error": str(e), "n_trades": 0}
            await upsert_result(session, r)
        dt = time.time() - a_t0
        alpha = r.get("alpha_pct")
        alpha_s = f"{alpha:+.1f}%" if alpha is not None else "n/a"
        print(
            f"[Sweep] {i}/{len(todo)} {agent.agent_id[:14]:<14} "
            f"alpha={alpha_s:<9} roi={r.get('roi_pct', 0):+.1f}% "
            f"fit={r.get('fitness', 0):.1f} trades={r.get('n_trades', 0):<5} "
            f"err={r.get('error')} ({dt:.1f}s)",
            flush=True,
        )

    print(f"[Sweep] DONE {len(todo)} agents in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    asyncio.run(main())

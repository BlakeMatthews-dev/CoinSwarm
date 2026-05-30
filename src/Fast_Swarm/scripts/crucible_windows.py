"""
Multi-regime crucible sweep: evaluate every active agent on ALPHA across THREE
bounded regime windows, not just the recent bear. Judging agents on one bear
year is unfair to bear-protected strategies; a multi-regime alpha profile shows
whether an agent is bad everywhere or just in one regime.

Windows (BTC 1d data spans 2021-03..2026-05):
  blowoff  : 2021-04-01 -> 2022-04-01  (parabola to ~$69k Nov 2021, then collapse)
  chopbull : 2023-01-01 -> 2024-01-01  (+154% choppy recovery from the $16k bottom)
  bear     : 2025-05-01 -> 2026-05-01  (the recent ~-42% basket drawdown)

Bear protection ON. Scores per window: alpha (per-asset compounded vs that
asset's windowed B&H) + system fitness. Writes crucible_sweep_windows keyed by
(agent_id, window). Read-only w.r.t. agents.

Run inside the app container / sidecar:
    python -m Fast_Swarm.scripts.crucible_windows --label all
    python -m Fast_Swarm.scripts.crucible_windows --label chopbull --limit 2
"""

import argparse
import asyncio
import json
import time
from datetime import UTC, datetime

from sqlalchemy import text
from sqlmodel import select

from Fast_Swarm.Database import async_session_maker
from Fast_Swarm.scripts.crucible_sweep import (
    SWEEP_ASSETS,
    SWEEP_TIMEFRAMES,
    _collect_reference_ids,
    _hydrate_patterns,
)


def _ms(y: int, m: int, d: int) -> int:
    return int(datetime(y, m, d, tzinfo=UTC).timestamp() * 1000)


WINDOWS = {
    "blowoff": (_ms(2021, 4, 1), _ms(2022, 4, 1)),
    "chopbull": (_ms(2023, 1, 1), _ms(2024, 1, 1)),
    "bear": (_ms(2025, 5, 1), _ms(2026, 5, 1)),
}


async def ensure_table(session) -> None:
    await session.execute(
        text("""
        CREATE TABLE IF NOT EXISTS crucible_sweep_windows (
            agent_id      TEXT,
            regime_window TEXT,
            alpha_pct     DOUBLE PRECISION,
            roi_pct       DOUBLE PRECISION,
            bah_pct       DOUBLE PRECISION,
            fitness       DOUBLE PRECISION,
            n_trades      INTEGER,
            win_rate      DOUBLE PRECISION,
            n_assets      INTEGER,
            per_asset_alpha JSONB,
            error         TEXT,
            evaluated_at  TIMESTAMPTZ DEFAULT now(),
            PRIMARY KEY (agent_id, regime_window)
        )
    """)
    )
    await session.execute(
        text("ALTER TABLE crucible_sweep_windows ADD COLUMN IF NOT EXISTS per_asset_alpha JSONB")
    )
    await session.commit()


async def already_done(session, window: str) -> set[str]:
    res = await session.execute(
        text("SELECT agent_id FROM crucible_sweep_windows WHERE regime_window = :w AND alpha_pct IS NOT NULL"),
        {"w": window},
    )
    return {r[0] for r in res.fetchall()}


async def get_active_agents(session):
    from Fast_Swarm.Agents.Models.agent_models import Agent

    res = await session.exec(select(Agent).where(Agent.status == "active"))
    return res.all()


async def compute_bah(session, assets, start_ms: int, end_ms: int) -> dict:
    start_dt = datetime.fromtimestamp(start_ms / 1000, tz=UTC)
    end_dt = datetime.fromtimestamp(end_ms / 1000, tz=UTC)
    bah: dict = {}
    for a in assets:
        res = await session.execute(
            text(
                "SELECT (array_agg(close ORDER BY time ASC))[1], (array_agg(close ORDER BY time DESC))[1] "
                "FROM enhanced_candles WHERE symbol=:a AND timeframe='1d' AND time>=:s AND time<:e"
            ),
            {"a": a, "s": start_dt, "e": end_dt},
        )
        row = res.fetchone()
        if row and row[0] is not None and float(row[0]) > 0:
            bah[a] = (float(row[1]) - float(row[0])) / float(row[0]) * 100.0
    return bah


async def evaluate_agent(session, agent, start_ms: int, end_ms: int, bah: dict) -> dict:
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
    engine.apply_bear_protection = True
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
                    dataset={"assets": SWEEP_ASSETS, "timeframe": tf, "start_ts": start_ms, "end_ts": end_ms},
                )
            )
        except Exception as e:  # noqa: BLE001
            print(f"[Win] {agent.agent_id[:8]} tf={tf} failed: {e}")

    if not all_trades:
        return {"agent_id": agent.agent_id, "roi_pct": 0.0, "alpha_pct": 0.0, "bah_pct": 0.0,
                "fitness": 0.0, "n_trades": 0, "n_assets": 0}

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
    per_asset_alpha = {a: round(per_asset_ret[a] - bah.get(a, 0.0), 1) for a in traded}
    alpha = sum(per_asset_alpha.values()) / len(traded)

    fitness_sys = 0.0
    try:
        td = [TradeData(pnl=(t.pnl_pct or 0.0), pnl_pct=(t.pnl_pct or 0.0), is_win=(t.pnl_pct or 0.0) > 0) for t in all_trades]
        fitness_sys = float(calculate_fitness(td, benchmark_pct=basket_bah).fitness_score)
    except Exception as e:  # noqa: BLE001
        print(f"[Win] {agent.agent_id[:8]} fitness_sys failed: {e}")

    n_win = sum(1 for t in all_trades if (t.pnl_pct or 0.0) > 0)
    return {
        "agent_id": agent.agent_id,
        "roi_pct": float(agent_return),
        "alpha_pct": float(alpha),
        "bah_pct": float(basket_bah),
        "fitness": float(fitness_sys),
        "n_trades": len(all_trades),
        "win_rate": float(n_win / len(all_trades)),
        "n_assets": len(traded),
        "per_asset_alpha": per_asset_alpha,
    }


async def upsert(session, window: str, r: dict) -> None:
    await session.execute(
        text("""
        INSERT INTO crucible_sweep_windows
            (agent_id, regime_window, alpha_pct, roi_pct, bah_pct, fitness, n_trades, win_rate, n_assets, per_asset_alpha, error, evaluated_at)
        VALUES (:agent_id, :window, :alpha_pct, :roi_pct, :bah_pct, :fitness, :n_trades, :win_rate, :n_assets, :paa, :error, now())
        ON CONFLICT (agent_id, regime_window) DO UPDATE SET
            alpha_pct=EXCLUDED.alpha_pct, roi_pct=EXCLUDED.roi_pct, bah_pct=EXCLUDED.bah_pct,
            fitness=EXCLUDED.fitness, n_trades=EXCLUDED.n_trades, win_rate=EXCLUDED.win_rate,
            n_assets=EXCLUDED.n_assets, per_asset_alpha=EXCLUDED.per_asset_alpha, error=EXCLUDED.error, evaluated_at=now()
    """),
        {"window": window, "agent_id": r["agent_id"], "alpha_pct": r.get("alpha_pct"),
         "roi_pct": r.get("roi_pct"), "bah_pct": r.get("bah_pct"), "fitness": r.get("fitness"),
         "n_trades": r.get("n_trades", 0), "win_rate": r.get("win_rate"), "n_assets": r.get("n_assets"),
         "paa": json.dumps(r.get("per_asset_alpha")) if r.get("per_asset_alpha") is not None else None,
         "error": r.get("error")},
    )
    await session.commit()


async def run_window(label: str, limit: int, force: bool) -> None:
    start_ms, end_ms = WINDOWS[label]
    async with async_session_maker() as session:
        await ensure_table(session)
        done = set() if force else await already_done(session, label)
        agents = await get_active_agents(session)
        bah = await compute_bah(session, SWEEP_ASSETS, start_ms, end_ms)

    todo = [a for a in agents if a.agent_id not in done]
    if limit:
        todo = todo[:limit]
    print(f"[Win:{label}] {len(agents)} agents, {len(done)} done, {len(todo)} to do")
    print(f"[Win:{label}] basket B&H: " + ", ".join(f"{a}={bah.get(a, 0):+.0f}%" for a in SWEEP_ASSETS))

    t0 = time.time()
    for i, agent in enumerate(todo, 1):
        async with async_session_maker() as session:
            try:
                r = await evaluate_agent(session, agent, start_ms, end_ms, bah)
            except Exception as e:  # noqa: BLE001
                r = {"agent_id": agent.agent_id, "error": str(e), "n_trades": 0}
            await upsert(session, label, r)
        a = r.get("alpha_pct")
        print(f"[Win:{label}] {i}/{len(todo)} {agent.agent_id[:14]:<14} alpha={(f'{a:+.1f}%' if a is not None else 'n/a'):<9} "
              f"trades={r.get('n_trades', 0):<5} err={r.get('error')}", flush=True)
    print(f"[Win:{label}] DONE in {(time.time() - t0) / 60:.1f} min")


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="all", help="blowoff | chopbull | bear | all")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    labels = list(WINDOWS.keys()) if args.label == "all" else [args.label]
    for lab in labels:
        await run_window(lab, args.limit, args.force)


if __name__ == "__main__":
    asyncio.run(main())

"""
Analysis Service - first-class, persisted, callable population analysis.

Productionizes the ad-hoc crucible sweep / multi-regime windows / kneedle scripts
into one service so the multi-regime per-asset alpha analysis (which drove the
asset-selection verdict) can be invoked from the API and feed wisdom extraction.

Core capabilities:
  - population_sweep:  bear-protected, ALPHA-scored re-eval of every active agent
    over one trailing window  -> crucible_sweep_results
  - regime_windows:    same, across the three bounded regime windows
    (blowoff / chopbull / bear)  -> crucible_sweep_windows (per-asset alpha JSONB)
  - kneedle:           data-driven knee of any sweep metric distribution
  - recommend_asset_restrictions:  reads the per-regime per-asset alpha profile
    and emits per-agent asset-restriction wisdom (closes the loop with the
    asset-selection gate in Config/asset_selection.py).

All evaluation is bear-protected (engine.apply_bear_protection = True) and scored
on ALPHA vs per-asset buy-and-hold, never raw additive ROI. Read-only w.r.t.
agents; only the crucible_sweep_* tables are written.

The CLI scripts in scripts/crucible_sweep.py / crucible_windows.py / sweep_knees.py
are thin wrappers over this service.
"""

import json
import logging
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import text
from sqlmodel import select

logger = logging.getLogger(__name__)

# Default evaluation universe. Broader than the live-trading core because the
# sweep judges agents across the whole major-cap set. Overridable via
# system_config key analysis.sweep_assets.
DEFAULT_SWEEP_ASSETS = ["BTC", "ETH", "SOL", "XRP", "DOGE", "ADA", "AVAX", "DOT", "LINK", "LTC"]
SWEEP_TIMEFRAMES = ["1h", "4h", "1d"]


def _ms(y: int, m: int, d: int) -> int:
    return int(datetime(y, m, d, tzinfo=UTC).timestamp() * 1000)


# Bounded regime windows (BTC 1d data spans 2021-03..2026-05).
REGIME_WINDOWS: dict[str, tuple[int, int]] = {
    "blowoff": (_ms(2021, 4, 1), _ms(2022, 4, 1)),  # parabola to ~$69k then collapse
    "chopbull": (_ms(2023, 1, 1), _ms(2024, 1, 1)),  # +154% choppy recovery
    "bear": (_ms(2025, 5, 1), _ms(2026, 5, 1)),  # recent ~-42% basket drawdown
}

# Allowlisted numeric columns for kneedle (interpolated into SQL -> must be
# validated against this set; never user-controlled free text).
_KNEE_METRICS = {"roi_pct", "alpha_pct", "bah_pct", "fitness", "n_trades", "win_rate", "max_dd_pct", "sharpe"}


# ---------------------------------------------------------------- pattern hydration
def hydrate_patterns(agent: Any, fetched_by_id: dict) -> dict:
    """Build {pattern_id: {entry_conditions, exit_conditions, fitness_score}} for an agent."""
    pattern_defs: dict = {}
    assigned = agent.assigned_patterns or {}
    items: list = []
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


def collect_reference_ids(agent: Any) -> list[str]:
    """Pattern-ids referenced by id-only (need a DB fetch to hydrate conditions)."""
    assigned = agent.assigned_patterns or {}
    items: list = []
    if isinstance(assigned, dict):
        items = assigned.get("base", []) or []
    elif isinstance(assigned, list):
        items = assigned
    ids: list[str] = []
    for p in items:
        if isinstance(p, str):
            ids.append(p)
        elif isinstance(p, dict):
            pid = p.get("pattern_id") or p.get("id")
            if pid and not (p.get("entry_conditions") and p.get("exit_conditions")):
                ids.append(pid)
    return ids


class AnalysisService:
    """Callable, persisted population-analysis capability."""

    def __init__(self, assets: list[str] | None = None, timeframes: list[str] | None = None):
        self.assets = assets or list(DEFAULT_SWEEP_ASSETS)
        self.timeframes = timeframes or list(SWEEP_TIMEFRAMES)

    # ------------------------------------------------------------------ config
    async def resolve_assets(self, session) -> list[str]:
        """Effective sweep asset set (system_config override on the default)."""
        try:
            from Fast_Swarm.Config.config_service import get_config_service

            cfg = get_config_service()
            return await cfg.get("analysis.sweep_assets", self.assets, session)
        except Exception:
            return self.assets

    # ------------------------------------------------------------------ DDL
    async def ensure_results_table(self, session) -> None:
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
        for col in ("alpha_pct DOUBLE PRECISION", "bah_pct DOUBLE PRECISION", "n_assets INTEGER"):
            await session.execute(text(f"ALTER TABLE crucible_sweep_results ADD COLUMN IF NOT EXISTS {col}"))
        await session.commit()

    async def ensure_windows_table(self, session) -> None:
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

    # ------------------------------------------------------------------ queries
    async def get_active_agents(self, session) -> list:
        from Fast_Swarm.Agents.Models.agent_models import Agent

        res = await session.exec(select(Agent).where(Agent.status == "active"))
        return res.all()

    async def already_done(self, session, window: str | None = None) -> set[str]:
        if window is None:
            res = await session.execute(
                text("SELECT agent_id FROM crucible_sweep_results WHERE alpha_pct IS NOT NULL")
            )
        else:
            res = await session.execute(
                text(
                    "SELECT agent_id FROM crucible_sweep_windows "
                    "WHERE regime_window = :w AND alpha_pct IS NOT NULL"
                ),
                {"w": window},
            )
        return {r[0] for r in res.fetchall()}

    async def compute_bah(self, session, assets, start_ms: int, end_ms: int | None = None) -> dict:
        """Buy-and-hold % return per asset over [start, end) using 1d closes."""
        start_dt = datetime.fromtimestamp(start_ms / 1000, tz=UTC)
        bah: dict = {}
        for a in assets:
            if end_ms is None:
                res = await session.execute(
                    text(
                        "SELECT (array_agg(close ORDER BY time ASC))[1], "
                        "(array_agg(close ORDER BY time DESC))[1] "
                        "FROM enhanced_candles WHERE symbol=:a AND timeframe='1d' AND time>=:s"
                    ),
                    {"a": a, "s": start_dt},
                )
            else:
                end_dt = datetime.fromtimestamp(end_ms / 1000, tz=UTC)
                res = await session.execute(
                    text(
                        "SELECT (array_agg(close ORDER BY time ASC))[1], "
                        "(array_agg(close ORDER BY time DESC))[1] "
                        "FROM enhanced_candles WHERE symbol=:a AND timeframe='1d' AND time>=:s AND time<:e"
                    ),
                    {"a": a, "s": start_dt, "e": end_dt},
                )
            row = res.fetchone()
            if row and row[0] is not None and float(row[0]) > 0:
                bah[a] = (float(row[1]) - float(row[0])) / float(row[0]) * 100.0
        return bah

    # ------------------------------------------------------------------ evaluation
    async def evaluate_agent(
        self, session, agent, start_ms: int, bah: dict, end_ms: int | None = None
    ) -> dict:
        """Bear-protected crucible for one agent, scored on ALPHA. Read-only w.r.t. agents."""
        from Fast_Swarm.Agents.Services.fitness_service import TradeData, calculate_fitness
        from Fast_Swarm.local_agents.backtest.engine import create_backtest_engine
        from Fast_Swarm.local_agents.core.state import AgentRecord
        from Fast_Swarm.Patterns.Models.pattern_models import Pattern

        ref_ids = collect_reference_ids(agent)
        fetched_by_id: dict = {}
        if ref_ids:
            pres = await session.exec(select(Pattern).where(Pattern.pattern_id.in_(ref_ids)))
            for pat in pres.all():
                fetched_by_id[pat.pattern_id] = pat

        pattern_defs = hydrate_patterns(agent, fetched_by_id)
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

        all_trades: list = []
        for tf in self.timeframes:
            dataset: dict[str, Any] = {"assets": self.assets, "timeframe": tf, "start_ts": start_ms}
            if end_ms is not None:
                dataset["end_ts"] = end_ms
            try:
                all_trades.extend(engine.run(agent=agent_record, dataset=dataset))
            except Exception as e:  # one timeframe failing should not abort the agent
                logger.warning("[analysis] %s tf=%s failed: %s", agent.agent_id[:8], tf, e)

        if not all_trades:
            return {
                "agent_id": agent.agent_id, "roi_pct": 0.0, "alpha_pct": 0.0,
                "bah_pct": 0.0, "fitness": 0.0, "n_trades": 0, "n_assets": 0,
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
        per_asset_alpha = {a: round(per_asset_ret[a] - bah.get(a, 0.0), 1) for a in traded}
        alpha = sum(per_asset_alpha.values()) / len(traded)

        # Option 1: real system fitness (Sortino + Alpha) with the basket B&H benchmark.
        fitness_sys = 0.0
        try:
            td = [
                TradeData(pnl=(t.pnl_pct or 0.0), pnl_pct=(t.pnl_pct or 0.0), is_win=(t.pnl_pct or 0.0) > 0)
                for t in all_trades
            ]
            fitness_sys = float(calculate_fitness(td, benchmark_pct=basket_bah).fitness_score)
        except Exception as e:
            logger.warning("[analysis] %s fitness_sys failed: %s", agent.agent_id[:8], e)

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

    # ------------------------------------------------------------------ upserts
    async def upsert_result(self, session, r: dict) -> None:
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
                "agent_id": r["agent_id"], "roi_pct": r.get("roi_pct"), "alpha_pct": r.get("alpha_pct"),
                "bah_pct": r.get("bah_pct"), "fitness": r.get("fitness"), "n_trades": r.get("n_trades", 0),
                "win_rate": r.get("win_rate"), "n_assets": r.get("n_assets"), "error": r.get("error"),
            },
        )
        await session.commit()

    async def upsert_window_result(self, session, window: str, r: dict) -> None:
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
            {
                "window": window, "agent_id": r["agent_id"], "alpha_pct": r.get("alpha_pct"),
                "roi_pct": r.get("roi_pct"), "bah_pct": r.get("bah_pct"), "fitness": r.get("fitness"),
                "n_trades": r.get("n_trades", 0), "win_rate": r.get("win_rate"), "n_assets": r.get("n_assets"),
                "paa": json.dumps(r.get("per_asset_alpha")) if r.get("per_asset_alpha") is not None else None,
                "error": r.get("error"),
            },
        )
        await session.commit()

    # ------------------------------------------------------------------ high-level runs
    async def run_population_sweep(self, session_maker, days: int = 365, limit: int = 0, force: bool = False) -> dict:
        start_ms = int((datetime.now(UTC) - timedelta(days=days)).timestamp() * 1000)
        async with session_maker() as session:
            await self.ensure_results_table(session)
            assets = await self.resolve_assets(session)
            self.assets = assets
            done = set() if force else await self.already_done(session)
            agents = await self.get_active_agents(session)
            bah = await self.compute_bah(session, assets, start_ms)

        todo = [a for a in agents if a.agent_id not in done]
        if limit:
            todo = todo[:limit]
        logger.info("[analysis] population sweep: %d agents, %d todo, window=%dd", len(agents), len(todo), days)

        evaluated = 0
        for agent in todo:
            async with session_maker() as session:
                try:
                    r = await self.evaluate_agent(session, agent, start_ms, bah)
                except Exception as e:
                    r = {"agent_id": agent.agent_id, "error": str(e), "n_trades": 0}
                await self.upsert_result(session, r)
            evaluated += 1
        return {"agents": len(agents), "evaluated": evaluated, "window_days": days, "assets": assets}

    async def run_regime_windows(
        self, session_maker, labels: list[str] | None = None, limit: int = 0, force: bool = False
    ) -> dict:
        labels = labels or list(REGIME_WINDOWS.keys())
        out: dict = {}
        for label in labels:
            if label not in REGIME_WINDOWS:
                out[label] = {"error": "unknown window"}
                continue
            start_ms, end_ms = REGIME_WINDOWS[label]
            async with session_maker() as session:
                await self.ensure_windows_table(session)
                assets = await self.resolve_assets(session)
                self.assets = assets
                done = set() if force else await self.already_done(session, label)
                agents = await self.get_active_agents(session)
                bah = await self.compute_bah(session, assets, start_ms, end_ms)

            todo = [a for a in agents if a.agent_id not in done]
            if limit:
                todo = todo[:limit]
            logger.info("[analysis] regime window %s: %d todo", label, len(todo))

            evaluated = 0
            for agent in todo:
                async with session_maker() as session:
                    try:
                        r = await self.evaluate_agent(session, agent, start_ms, bah, end_ms=end_ms)
                    except Exception as e:
                        r = {"agent_id": agent.agent_id, "error": str(e), "n_trades": 0}
                    await self.upsert_window_result(session, label, r)
                evaluated += 1
            out[label] = {"agents": len(agents), "evaluated": evaluated}
        return out

    # ------------------------------------------------------------------ result reads
    async def get_sweep_results(self, session, limit: int = 200) -> list[dict]:
        res = await session.execute(
            text(
                "SELECT agent_id, roi_pct, alpha_pct, bah_pct, fitness, n_trades, win_rate, n_assets "
                "FROM crucible_sweep_results WHERE alpha_pct IS NOT NULL ORDER BY alpha_pct DESC LIMIT :lim"
            ),
            {"lim": limit},
        )
        cols = ["agent_id", "roi_pct", "alpha_pct", "bah_pct", "fitness", "n_trades", "win_rate", "n_assets"]
        return [dict(zip(cols, row, strict=False)) for row in res.fetchall()]

    async def get_window_results(self, session, agent_id: str | None = None) -> list[dict]:
        if agent_id:
            res = await session.execute(
                text(
                    "SELECT agent_id, regime_window, alpha_pct, fitness, n_trades, per_asset_alpha "
                    "FROM crucible_sweep_windows WHERE agent_id = :aid ORDER BY regime_window"
                ),
                {"aid": agent_id},
            )
        else:
            res = await session.execute(
                text(
                    "SELECT agent_id, regime_window, alpha_pct, fitness, n_trades, per_asset_alpha "
                    "FROM crucible_sweep_windows WHERE alpha_pct IS NOT NULL ORDER BY agent_id, regime_window"
                )
            )
        cols = ["agent_id", "regime_window", "alpha_pct", "fitness", "n_trades", "per_asset_alpha"]
        return [dict(zip(cols, row, strict=False)) for row in res.fetchall()]

    # ------------------------------------------------------------------ kneedle
    async def kneedle(self, session, metric: str = "roi_pct", sensitivities: list[float] | None = None) -> dict:
        if metric not in _KNEE_METRICS:
            raise ValueError(f"metric must be one of {sorted(_KNEE_METRICS)}")
        sensitivities = sensitivities or [0.5, 1, 2, 3, 5, 10]
        res = await session.execute(
            text(  # nosec B608 - metric allowlisted above
                f"SELECT {metric} FROM crucible_sweep_results "
                f"WHERE {metric} IS NOT NULL ORDER BY {metric} ASC"
            )
        )
        vals = [float(r[0]) for r in res.fetchall()]
        return kneedle_analysis(vals, sensitivities)

    # ------------------------------------------------------------------ wisdom
    async def recommend_asset_restrictions(self, session, agent_id: str | None = None) -> list[dict]:
        """
        Consume the per-regime per-asset alpha profile and emit asset-restriction
        recommendations. Closes the loop with Config/asset_selection.py: an agent
        with positive alpha only on a subset of assets is recommended to restrict
        its traded set to that subset.
        """
        rows = await self.get_window_results(session, agent_id=agent_id)
        # Aggregate per-asset alpha across regimes, per agent.
        by_agent: dict[str, dict[str, list[float]]] = {}
        for row in rows:
            paa = row.get("per_asset_alpha")
            if isinstance(paa, str):
                try:
                    paa = json.loads(paa)
                except Exception:
                    paa = None
            if not isinstance(paa, dict):
                continue
            agent_map = by_agent.setdefault(row["agent_id"], {})
            for asset, a in paa.items():
                agent_map.setdefault(asset, []).append(float(a))
        return [
            rec
            for aid, asset_alphas in by_agent.items()
            if (rec := build_asset_recommendation(aid, asset_alphas)) is not None
        ]


# ---------------------------------------------------------------- pure helpers
def kneedle_analysis(vals: list[float], sensitivities: list[float]) -> dict:
    """Find the knee of the sorted-ascending value curve at each sensitivity. Pure."""
    n = len(vals)
    summary = {
        "n": n,
        "min": vals[0] if vals else None,
        "median": vals[n // 2] if vals else None,
        "max": vals[-1] if vals else None,
        "worst_10": [round(v, 1) for v in vals[:10]],
        "knees": [],
    }
    if n < 5:
        summary["note"] = f"only {n} rows; need >=5 before a knee is meaningful"
        return summary
    try:
        from kneed import KneeLocator
    except Exception:
        summary["note"] = "kneed not installed"
        return summary
    x = list(range(n))
    for s in sensitivities:
        try:
            kl = KneeLocator(x, vals, S=float(s), curve="concave", direction="increasing", interp_method="interp1d")
            knee = kl.knee
        except Exception as e:
            summary["knees"].append({"S": s, "error": str(e)})
            continue
        if knee is None:
            summary["knees"].append({"S": s, "knee": None})
        else:
            cut = knee + 1
            summary["knees"].append(
                {"S": s, "knee_rank": int(knee), "value_at_knee": round(vals[knee], 2),
                 "n_at_or_below": cut, "pct_pop": round(100.0 * cut / n, 1)}
            )
    return summary


def build_asset_recommendation(
    agent_id: str, asset_alphas: dict[str, list[float]], min_observations: int = 1
) -> dict | None:
    """
    Pure: given an agent's per-asset alpha samples across regimes, recommend the
    asset subset to keep. An asset is kept if its MEAN alpha across observed
    regimes is positive. Returns None if the agent should keep all assets (no
    restriction adds value) or if there is nothing to recommend.
    """
    if not asset_alphas:
        return None
    means = {
        a: sum(samples) / len(samples)
        for a, samples in asset_alphas.items()
        if len(samples) >= min_observations
    }
    if not means:
        return None
    keep = sorted([a for a, m in means.items() if m > 0])
    drop = sorted([a for a, m in means.items() if m <= 0])
    if not drop:
        # Agent earns alpha everywhere it trades -> no restriction.
        return None
    if not keep:
        # Negative everywhere -> flag, but do not recommend an empty set.
        return {
            "agent_id": agent_id,
            "recommendation": "review",
            "keep_assets": [],
            "drop_assets": drop,
            "reason": "negative mean alpha on all observed assets",
            "mean_alpha": {a: round(m, 1) for a, m in means.items()},
        }
    return {
        "agent_id": agent_id,
        "recommendation": "restrict_assets",
        "keep_assets": keep,
        "drop_assets": drop,
        "reason": f"positive mean alpha on {keep}; non-positive on {drop}",
        "mean_alpha": {a: round(m, 1) for a, m in means.items()},
    }

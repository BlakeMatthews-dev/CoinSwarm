#!/usr/bin/env python3
"""
seed_pivot_agents.py -- Hand-seed 50 pivot-regime agents into Fast_Swarm.

Combines 3-state regime machine discovery with existing top patterns:
  Entry proxy : RSI/stoch oversold + velocity inflection + defensive_trigger clear
  Exit proxy  : defensive_trigger fires (DEFENSIVE) OR RSI overbought (profit take)
  ATR proxy   : stop_loss_tightness trait (0.15=3x loose, 0.80=1.5x tight)

5 groups x 10 agents -- each varies on secondary traits within the group:
  A: Loose ATR   -- stop_loss_tightness=0.15, patience=0.85 (let winners run)
  B: Medium ATR  -- stop_loss_tightness=0.40, patience=0.55 (balanced)
  C: Tight ATR   -- stop_loss_tightness=0.80, patience=0.30 (protect gains)
  D: Velocity    -- entry_aggression=0.25, patience=0.70 (wait for momentum flip)
  E: Multi-sig   -- win_rate_preference=0.85, entry_aggression=0.15 (high conviction)

All agents set to generation=3 (immediate crucible eligibility).
Each agent is submitted to both backtest_agents() and check_and_enter_crucible().

Usage:
    cd /home/user/CoinSwarm
    python scripts/seed_pivot_agents.py
"""

from __future__ import annotations

import asyncio
import sys
from datetime import datetime
from decimal import Decimal
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = REPO_ROOT / "src"
sys.path.insert(0, str(SRC_ROOT))

from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from Fast_Swarm.Database import get_async_engine, get_async_session_maker
from Fast_Swarm.Agents.Models.agent_models import Agent
from Fast_Swarm.Agents.Services.backtest_service import AgentBacktestService
from Fast_Swarm.Agents.Services.spawn_service import (
    generate_agent_id,
    generate_agent_name,
    generate_trading_philosophy,
)
from Fast_Swarm.Patterns.Models.pattern_models import Pattern
from Fast_Swarm.System.Services.crucible_entry_service import CrucibleEntryService


# ---------------------------------------------------------------------------
# 10 pivot entry patterns (embedded -- no Pattern table insert needed)
# All use defensive_trigger == 0 as a regime gate (NEUTRAL/AGGRESSIVE only).
# ---------------------------------------------------------------------------

def _def_exit(rsi_take: int = 70) -> list[dict]:
    return [
        {"indicator": "defensive_trigger", "operator": "==", "threshold": 1,
         "description": "Bear protection signal fires -- exit immediately"},
        {"indicator": "rsi_14", "operator": ">", "threshold": rsi_take,
         "description": f"RSI > {rsi_take} profit take"},
    ]


PIVOT_PATTERNS: list[dict] = [
    # A -- wide stop group
    {
        "pattern_id": "pivot_bounce_wide",
        "name": "Pivot Bounce Wide",
        "type": "reversion",
        "fitness_score": 0.0, "win_rate": 0.0, "volatility": 0.7,
        "entry_conditions": [
            {"indicator": "rsi_14", "operator": "<", "threshold": 40},
            {"indicator": "defensive_trigger", "operator": "==", "threshold": 0},
        ],
        "exit_conditions": _def_exit(rsi_take=78),
    },
    {
        "pattern_id": "pivot_bb_lower",
        "name": "Pivot BB Lower Touch",
        "type": "reversion",
        "fitness_score": 0.0, "win_rate": 0.0, "volatility": 0.65,
        "entry_conditions": [
            {"indicator": "bb_pct", "operator": "<", "threshold": 0.15},
            {"indicator": "rsi_14", "operator": "<", "threshold": 42},
            {"indicator": "defensive_trigger", "operator": "==", "threshold": 0},
        ],
        "exit_conditions": _def_exit(rsi_take=75),
    },
    # B -- medium stop group
    {
        "pattern_id": "pivot_bounce_medium",
        "name": "Pivot Bounce Medium",
        "type": "reversion",
        "fitness_score": 0.0, "win_rate": 0.0, "volatility": 0.6,
        "entry_conditions": [
            {"indicator": "rsi_14", "operator": "<", "threshold": 35},
            {"indicator": "stoch_k", "operator": "<", "threshold": 35},
            {"indicator": "defensive_trigger", "operator": "==", "threshold": 0},
        ],
        "exit_conditions": _def_exit(),
    },
    {
        "pattern_id": "pivot_volume_confirm",
        "name": "Pivot Volume Confirmed",
        "type": "reversion",
        "fitness_score": 0.0, "win_rate": 0.0, "volatility": 0.55,
        "entry_conditions": [
            {"indicator": "rsi_14", "operator": "<", "threshold": 35},
            {"indicator": "cmf_20", "operator": ">", "threshold": -0.15},
            {"indicator": "defensive_trigger", "operator": "==", "threshold": 0},
        ],
        "exit_conditions": _def_exit(),
    },
    # C -- tight stop group
    {
        "pattern_id": "pivot_bounce_tight",
        "name": "Pivot Bounce Tight",
        "type": "reversion",
        "fitness_score": 0.0, "win_rate": 0.0, "volatility": 0.5,
        "entry_conditions": [
            {"indicator": "rsi_14", "operator": "<", "threshold": 30},
            {"indicator": "stoch_k", "operator": "<", "threshold": 20},
            {"indicator": "defensive_trigger", "operator": "==", "threshold": 0},
        ],
        "exit_conditions": _def_exit(rsi_take=65),
    },
    {
        "pattern_id": "pivot_stoch_rsi",
        "name": "Pivot Stoch+RSI Dual Oversold",
        "type": "reversion",
        "fitness_score": 0.0, "win_rate": 0.0, "volatility": 0.5,
        "entry_conditions": [
            {"indicator": "stoch_k", "operator": "<", "threshold": 25},
            {"indicator": "rsi_14", "operator": "<", "threshold": 38},
            {"indicator": "close_acceleration_zscore", "operator": ">", "threshold": 0.2},
            {"indicator": "defensive_trigger", "operator": "==", "threshold": 0},
        ],
        "exit_conditions": _def_exit(rsi_take=65),
    },
    # D -- velocity confirmation group
    {
        "pattern_id": "pivot_velocity_confirm",
        "name": "Pivot Velocity Recovery",
        "type": "reversion",
        "fitness_score": 0.0, "win_rate": 0.0, "volatility": 0.6,
        "entry_conditions": [
            {"indicator": "rsi_14", "operator": "<", "threshold": 40},
            {"indicator": "close_velocity_zscore", "operator": ">", "threshold": -1.0},
            {"indicator": "close_acceleration_zscore", "operator": ">", "threshold": 0.0},
            {"indicator": "defensive_trigger", "operator": "==", "threshold": 0},
        ],
        "exit_conditions": _def_exit(),
    },
    {
        "pattern_id": "pivot_adx_weak",
        "name": "Pivot ADX Weak Trend Bounce",
        "type": "reversion",
        "fitness_score": 0.0, "win_rate": 0.0, "volatility": 0.55,
        "entry_conditions": [
            {"indicator": "rsi_14", "operator": "<", "threshold": 40},
            {"indicator": "adx_14", "operator": "<", "threshold": 25},
            {"indicator": "close_velocity_zscore", "operator": ">", "threshold": -0.5},
            {"indicator": "defensive_trigger", "operator": "==", "threshold": 0},
        ],
        "exit_conditions": _def_exit(),
    },
    # E -- multi-signal high conviction group
    {
        "pattern_id": "pivot_triple_confirm",
        "name": "Pivot Triple Confirmation",
        "type": "reversion",
        "fitness_score": 0.0, "win_rate": 0.0, "volatility": 0.45,
        "entry_conditions": [
            {"indicator": "rsi_14", "operator": "<", "threshold": 32},
            {"indicator": "stoch_k", "operator": "<", "threshold": 25},
            {"indicator": "close_velocity_zscore", "operator": ">", "threshold": -1.5},
            {"indicator": "close_acceleration_zscore", "operator": ">", "threshold": 0.0},
            {"indicator": "cmf_20", "operator": ">", "threshold": -0.20},
            {"indicator": "defensive_trigger", "operator": "==", "threshold": 0},
        ],
        "exit_conditions": _def_exit(rsi_take=65),
    },
    {
        "pattern_id": "pivot_acceleration",
        "name": "Pivot Acceleration Inflection",
        "type": "reversion",
        "fitness_score": 0.0, "win_rate": 0.0, "volatility": 0.5,
        "entry_conditions": [
            {"indicator": "rsi_14", "operator": "<", "threshold": 40},
            {"indicator": "close_acceleration_zscore", "operator": ">", "threshold": 0.3},
            {"indicator": "bb_pct", "operator": "<", "threshold": 0.25},
            {"indicator": "defensive_trigger", "operator": "==", "threshold": 0},
        ],
        "exit_conditions": _def_exit(rsi_take=68),
    },
]

PIVOT_BY_ID: dict[str, dict] = {p["pattern_id"]: p for p in PIVOT_PATTERNS}


# ---------------------------------------------------------------------------
# Trait templates
# ---------------------------------------------------------------------------

BASE_TRAITS: dict[str, float] = {
    "risk_tolerance": 0.50,
    "hold_duration_bias": 0.55,
    "volatility_seeking": 0.45,
    "profit_target_greed": 0.50,
    "win_rate_preference": 0.55,
    "momentum_vs_reversion": 0.20,  # strong reversion bias
    "entry_aggression": 0.45,
    "lookback_preference": 0.60,
    "sentiment_weight": 0.30,
    "news_reactivity": 0.20,
    "sentiment_contrarian": 0.65,
    "funding_rate_sensitivity": 0.35,
    "correlation_awareness": 0.50,
    "drawdown_sensitivity": 0.60,
    "stop_loss_tightness": 0.45,
    "exit_aggression": 0.40,
    "patience": 0.60,
    "adaptability": 0.55,
    "trend_following": 0.20,
    "mean_reversion": 0.80,
    "breakout_preference": 0.20,
    "volume_sensitivity": 0.50,
}

GROUP_OVERRIDES: dict[str, dict[str, float]] = {
    "A": {"stop_loss_tightness": 0.15, "patience": 0.85, "hold_duration_bias": 0.80,
          "risk_tolerance": 0.60, "exit_aggression": 0.25},
    "B": {"stop_loss_tightness": 0.40, "patience": 0.55, "hold_duration_bias": 0.50,
          "risk_tolerance": 0.50, "exit_aggression": 0.40},
    "C": {"stop_loss_tightness": 0.80, "patience": 0.30, "hold_duration_bias": 0.30,
          "risk_tolerance": 0.40, "drawdown_sensitivity": 0.85, "exit_aggression": 0.75},
    "D": {"entry_aggression": 0.25, "patience": 0.70, "stop_loss_tightness": 0.45,
          "win_rate_preference": 0.65, "hold_duration_bias": 0.65},
    "E": {"win_rate_preference": 0.85, "entry_aggression": 0.15, "patience": 0.85,
          "stop_loss_tightness": 0.55, "hold_duration_bias": 0.70},
}

# 10 secondary-trait variants applied within each group
INTRA_VARIANTS: list[dict[str, float]] = [
    {"risk_tolerance": 0.70, "volume_sensitivity": 0.40},                          # 1 high-risk
    {"risk_tolerance": 0.30, "volume_sensitivity": 0.75},                          # 2 low-risk / vol confirm
    {"drawdown_sensitivity": 0.85, "exit_aggression": 0.80},                       # 3 cut losses fast
    {"drawdown_sensitivity": 0.30, "exit_aggression": 0.20},                       # 4 let it breathe
    {"sentiment_contrarian": 0.90, "news_reactivity": 0.10},                       # 5 pure contrarian
    {"adaptability": 0.90, "momentum_vs_reversion": 0.15},                         # 6 adaptive reverter
    {"volatility_seeking": 0.80, "profit_target_greed": 0.75},                     # 7 vol/greed
    {"volatility_seeking": 0.25, "profit_target_greed": 0.30},                     # 8 stable/conservative
    {"funding_rate_sensitivity": 0.75, "correlation_awareness": 0.80},             # 9 macro-aware
    {"lookback_preference": 0.90, "patience": 0.92, "hold_duration_bias": 0.90},   # 10 long memory
]

# Which two pivot patterns each group uses as its primary signals
GROUP_PATTERN_IDS: dict[str, list[str]] = {
    "A": ["pivot_bounce_wide", "pivot_bb_lower"],
    "B": ["pivot_bounce_medium", "pivot_volume_confirm"],
    "C": ["pivot_bounce_tight", "pivot_stoch_rsi"],
    "D": ["pivot_velocity_confirm", "pivot_adx_weak"],
    "E": ["pivot_triple_confirm", "pivot_acceleration"],
}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

async def main() -> None:
    print("=" * 72)
    print("SEED PIVOT AGENTS -- 50 hand-built 3-state regime agents")
    print("=" * 72)

    engine = get_async_engine()
    session_maker = get_async_session_maker(engine)

    async with session_maker() as session:

        # 1. Pull top patterns from DB to round out each agent's portfolio
        print("\n[1] Loading top patterns from DB...")
        result = await session.exec(
            select(Pattern)
            .where(Pattern.entry_conditions.isnot(None))
            .order_by(Pattern.fitness_score.desc())
            .limit(20)
        )
        top_db_patterns = result.all()
        top_db_embedded = [
            {
                "pattern_id": p.pattern_id,
                "name": p.name or p.pattern_id,
                "type": getattr(p, "pattern_type", "unknown"),
                "fitness_score": float(p.fitness_score or 0),
                "win_rate": float(p.win_rate or 0),
                "volatility": float(getattr(p, "volatility", 0.5) or 0.5),
                "entry_conditions": p.entry_conditions,
                "exit_conditions": p.exit_conditions or [],
            }
            for p in top_db_patterns
            if p.entry_conditions and p.exit_conditions
        ]
        print(f"    {len(top_db_embedded)} usable top patterns loaded")

        # 2. Create 50 agents
        print("\n[2] Building agents...")
        agent_ids: list[str] = []

        for group_letter in ["A", "B", "C", "D", "E"]:
            pivot_patterns = [PIVOT_BY_ID[pid] for pid in GROUP_PATTERN_IDS[group_letter]]

            for v_idx, variant in enumerate(INTRA_VARIANTS):
                # Build trait dict: base -> group overrides -> variant
                traits: dict[str, float] = {**BASE_TRAITS}
                traits.update(GROUP_OVERRIDES[group_letter])
                traits.update(variant)
                # Clamp all to [0, 1]
                traits = {k: max(0.0, min(1.0, v)) for k, v in traits.items()}

                # Combine: 2 pivot patterns + 1 rotating top-DB pattern
                db_pat = top_db_embedded[(v_idx * 3) % len(top_db_embedded)] if top_db_embedded else None
                all_patterns = list(pivot_patterns)
                if db_pat:
                    all_patterns.append(db_pat)

                agent_id = generate_agent_id()
                seed = abs(hash(f"{group_letter}-{v_idx}")) % 99999
                raw_name = generate_agent_name(traits, generation=3, seed=seed)
                name = f"Pvt{group_letter}{v_idx+1:02d}_{raw_name}"
                philosophy = generate_trading_philosophy(traits)

                agent = Agent(
                    agent_id=agent_id,
                    name=name,
                    level=1,
                    generation=3,
                    spawn_count_since_level=0,
                    is_active=True,
                    status="active",
                    parent_a_id=None,
                    parent_b_id=None,
                    trading_philosophy=f"[PivotRegime-{group_letter}] {philosophy}",
                    traits=traits,
                    assigned_patterns={"base": all_patterns},
                    pattern_weights={},
                    fitness_score=Decimal("0.0"),
                    elo_rating=Decimal("1500.0"),
                    fitness_by_regime={},
                    fitness_matrix={},
                    total_trades=0,
                    winning_trades=0,
                    total_pnl=Decimal("0.0"),
                    win_rate=None,
                    sharpe_ratio=None,
                    sortino_ratio=None,
                    calmar_ratio=None,
                    max_drawdown_pct=0.0,
                    annualized_roi_pct=0.0,
                    backtest_count=0,
                    last_backtest_at=None,
                )
                session.add(agent)
                agent_ids.append(agent_id)
                print(f"    [{group_letter}{v_idx+1:02d}] {name}")

        await session.commit()
        print(f"\n    Inserted {len(agent_ids)} agents.")

        # 3. Backtest all 50
        print("\n[3] Running backtests on all 50 agents...")
        backtest_svc = AgentBacktestService()
        results = await backtest_svc.backtest_agents(
            session,
            agent_ids,
            assets=["BTC/USDT", "ETH/USDT", "SOL/USDT"],
        )
        print(f"    Backtest complete -- {len(results)} results returned.")

        # 4. Submit all to crucible (gen=3 qualifies immediately)
        print("\n[4] Submitting all 50 to Crucible...")
        crucible_svc = CrucibleEntryService()
        entries = await crucible_svc.check_agents_batch(session, agent_ids)
        print(f"    {len(entries)} crucible entries created.")

        # 5. Print results table
        print("\n" + "=" * 72)
        print(f"  {'Agent':<38} {'Grp':>4} {'Fitness':>8} {'Sortino':>8} {'Trades':>6}")
        print("-" * 72)

        groups = ["A"] * 10 + ["B"] * 10 + ["C"] * 10 + ["D"] * 10 + ["E"] * 10
        for i, agent_id in enumerate(agent_ids):
            r = results.get(agent_id, {})
            fitness = r.get("fitness_score") or 0
            sortino = r.get("sortino_ratio") or 0
            trades = r.get("total_trades") or 0
            grp = groups[i]
            print(f"  {agent_id:<38} {grp:>4} {float(fitness):>8.1f} {float(sortino):>8.2f} {trades:>6}")

        print("=" * 72)
        print(f"\nDone. {len(agent_ids)} agents seeded, {len(entries)} in crucible.")


if __name__ == "__main__":
    asyncio.run(main())

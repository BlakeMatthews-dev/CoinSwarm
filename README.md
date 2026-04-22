# CoinSwarm

Personal evolutionary crypto-trading research system. Discovers trading
patterns via chaos analysis and evolves agents via natural selection.

Backtest only — no live trading.

## Quick Start

```bash
# Postgres (TimescaleDB)
cd instance1 && docker compose up -d postgres

# App
docker compose up -d app
curl http://127.0.0.1:8080/system/health
```

Python package lives under `src/Fast_Swarm/` (canonical src-layout).
Imports always use the `Fast_Swarm.*` prefix.

## Architecture

FastAPI control plane wrapping a sequential `BacktestOrchestrator`.
Each outer cycle runs three independent database session lifetimes
(inner loop × 50 windows → Phase 4 evolution → Phase 5 discovery +
cull), so a poisoned session in one phase cannot wedge the next.

Four pattern-discovery channels dispatch from Phase 5:

| # | Source           | Module                                    |
|---|------------------|-------------------------------------------|
| 1 | LLM chaos        | `utilities/pattern_discovery.py`          |
| 2 | Web TA scraping  | `utilities/web_pattern_discovery.py`      |
| 3 | Academic catalog | `utilities/academic_pattern_discovery.py` |
| 4 | ML heatmap       | `utilities/ml_pattern_discovery.py`       |

Agents evolve via the `EvolutionCycleService` — Phase 0 cache load →
Phase 0.5 quick batch test → Phase 1 per-agent backtest (30-agent
rotating batch) → Phases 2 / 3 / 3b / 3c cull / breed / clone /
level-up.

## Fitness

Primary metrics are **Sortino** and **Alpha** (NOT Sharpe or raw win
rate). Fitness is scored on a 100-point V2 scale:

| Component       | Weight |
|-----------------|-------:|
| alpha (annual)  |  ± 35  |
| sortino         |  ± 14  |
| calmar          |  ± 11  |
| expectancy      |   25   |
| drawdown        |  ± 5   |
| exit_efficiency |   10   |

An EV hard gate (V4) forces fitness to 0 for non-positive EV.
`MIN_TRADE_COUNT = 10` rejects samples too small to score meaningfully.

## Further reading

- `CLAUDE.md` — project-specific Claude Code guidance (domain rules,
  migrations, orchestrator design).
- `COINSWARM-BACKLOG.md` — issue tracker (~130 tickets).
- `Documentation/` — per-subsystem deep dives.
- `CHANGELOG.md` — recent user-facing changes.

## License

TBD (not yet published).

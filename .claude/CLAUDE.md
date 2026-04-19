# .claude/CLAUDE.md

> **See `/CLAUDE.md` at project root for main guidance.**
> This file contains supplementary technical details.

---

## Quick Reference

### Start Development

```bash
# 1. Start PostgreSQL (auto-starts via Docker.py if needed)
cd ../local-utilities && docker-compose up -d

# 2. Run server
uvicorn Fast_Swarm.Main:app --reload

# 3. Open docs
http://localhost:8000/docs
```

### Run Tests

```bash
pytest Fast_Swarm/Tests/                    # All tests
pytest Fast_Swarm/Tests/Soundness/          # EDD tests
pytest Fast_Swarm/Tests/Triage/             # Behavioral tests
pytest Fast_Swarm/Tests/test_sanity.py -k test_name  # Specific
```

---

## Current System Status

| Component | Status | Notes |
|-----------|--------|-------|
| Evolution Loop | ✅ Partial | Runs but some components need fixes |
| Pattern Discovery | ✅ Active | Chaos analysis fully wired |
| AI Consultation | ✅ Active | Used during backtests |
| Exchange Streams | ✅ Active | 4 exchanges connected |
| LLM Integration | 🔄 WIP | Getting prod ready |
| Hivemind Committee | 🔄 Partial | Scaffolded, not complete |
| Dashboard | 🔄 WIP | Intended to be primary UI |
| Live Trading | ⏸️ None | Backtest only |

---

## Key Metrics (Correct Info)

**Primary Fitness Metrics:**
- **Sortino Ratio** - NOT Sharpe (we want upside volatility)
- **Alpha** - Agent CAGR minus Buy&Hold CAGR

**Ranking:**
- **5-Tier Quintile** system (0-4), not 3-tier
- **Regime-based** fitness (bull, bear, chop, flat)
- **Time-based** regime detection (known historical periods)

**ELO** is ONLY for Hivemind committee voting, not general evolution.

---

## Database Tables

### Core Tables

| Table | Purpose |
|-------|---------|
| `agents` | Trading agents with traits, fitness |
| `patterns` | Trading patterns with conditions |
| `backtest_trades_unified` | All backtest trade records |
| `enhanced_candles` | OHLCV + pre-computed indicators |
| `evolution_cycles` | Evolution run tracking |
| `system_config` | Runtime configuration (JSONB) |

### Key Indexes

```sql
idx_agents_status_fitness    -- Fast agent queries
idx_patterns_origin          -- Filter by discovery method
idx_backtest_trades_agent    -- Trades by agent
```

---

## Sequential BacktestOrchestrator (Main.py lifespan)

The legacy concurrent loops were replaced by a single sequential
`BacktestOrchestrator` in `System/Services/orchestrator.py`. Each outer
cycle uses three independent session lifetimes (DR 2026-04-08) so a
poisoned session in one phase cannot wedge the next:

| Phase | What runs | Session |
|---|---|---|
| Inner loop × 50 windows | Phase 1 load → Phase 2 test 500 patterns → Phase 3 test 100 agents | shared `inner_session` |
| 4. Evolution | `EvolutionCycleService.run_evolution_cycle` | own `evo_session` + `wait_for(600s)` |
| 5. Discovery + cull | LLM chaos (#1) + ML stats (#4) + adaptive cull + decay every 10 | own `disc_session` |

Standalone background tasks still spawned from lifespan:

| Task | Interval | Purpose |
|------|----------|---------|
| `window_pool_refresh_loop()` | Daily 3am | Maintain backtest window pool |
| `paper_trading_loop()` | 60s | Evaluate active agents |
| `sentiment_collector_loop()` | 4h | Fear & Greed refresh |

---

## Domain Directories

```
Agents/
├── Models/          # SQLModel + Pydantic
├── Services/        # Business logic
├── Routers/         # FastAPI endpoints
├── Hivemind/        # Committee (partial)
└── Coaches/         # Roster management

Patterns/
├── Models/
├── Services/
└── Routers/

Infrastructure/
├── Services/        # Streams, collection, backfill
└── Routers/

System/
├── Services/        # Robustness, wisdom, crucible
└── Routers/
```

---

## What NOT to Do

Based on project requirements:

1. **NO train/test split** - Pure backtesting, no ML training phases
2. **NO deterministic window pools** - Randomness is the point (signal from noise)
3. **NO Sharpe as primary** - Use Sortino (allows upside volatility)
4. **NO Cloudflare references** - FastAPI is the system now
5. **NO Redis** - PostgreSQL only

---

## Legacy/Deprecated

See `docs/DEPRECATED.md` for historical reference:

- ❌ Cloudflare Workers architecture
- ❌ D1 database shards
- ❌ Redis memory system
- ❌ `local_agents/` directory (legacy code)

---

## File Locations

| What | Where |
|------|-------|
| Main app | `Main.py` |
| Database | `Database.py` |
| Singletons | `Dependencies.py` |
| Docker setup | `Docker.py` |
| Exchange clients | `exchanges/*.py` |
| Tests | `Tests/` |
| Documentation | `docs/` |

---

*Last Updated: 2026-01-13*

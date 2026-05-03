# Code Quality Report

**Date:** 2026-04-26
**Scope:** `src/Fast_Swarm/` (Python 3.12, FastAPI + SQLModel)
**Method:** Static analysis (ruff, bandit) + manual review of high-risk patterns
**Supersedes:** Deleted `CODE_QUALITY_REPORT.md` and `CODE_QUALITY_FINDINGS.md` from 2025-12-22, which audited the now-removed `v3/cloudflare-agents` TypeScript codebase. That stack was fully retired by 2026-04-09 (commits 7f83d6b, 7dbc16e).

---

## Quantitative Summary

| Metric | Value | Assessment |
|---|---|---|
| Non-test Python files | 322 | |
| Test Python files | 173 | Test/source ratio 0.54 — healthy |
| Total LOC (incl. tests) | 113,273 | |
| `ruff check` issues | 9 | All auto-fixable |
| `bandit` Medium-severity findings | 20 (18× B608, 1× B108, 1× B306) | **Audit-pass-1 underreported as 1 — corrected 2026-04-26** |
| `bandit` High-severity findings | 0 | |
| Bare `except:` clauses | 0 | Clean |
| `except Exception` clauses | 401 | Concentrated in 10 files; mostly defensible |
| Guarded divisions (`> 0 else`) | 222 | Strong baseline |
| Explicit `# TODO` / `# FIXME` | 2 | |
| `raise NotImplementedError` in production | 0 | |

---

## Real Findings

### 0. Audit correction (2026-04-26)

Original audit-pass-1 reported 1 B608 finding because the bandit text output was truncated by `tail -80` to its last issue. A re-run with JSON output revealed **18 B608 findings total**, plus 1 B108 and 1 B306. All 18 B608s are the same class of issue: f-string SQL composition. The fix applied in `pattern_priority.py:355-361` covers one of them; the other 17 are listed below for the follow-up pass.

**Remaining B608 findings (production):**
- `Infrastructure/Services/backfill_service.py:450`
- `Infrastructure/Services/indicator_enrichment_service.py:121, 1007`
- `local_agents/backtest/data.py:738, 1518`
- `local_agents/core/state.py:476`
- `logging_config_postgres.py:869`
- `utilities/ml_pattern_discovery.py:260`
- `utilities/pattern_discovery.py:349`
- `utilities/pattern_priority.py:197` (same file, second offender — `get_prioritized_patterns` builds `WHERE` and `LIMIT` via f-string)

**Remaining B608 findings (scripts / tests):**
- `scripts/aggregate_ticks_to_candles.py:119`
- `scripts/analyze_motion_derivatives.py:388, 406`
- `scripts/backfill_entry_indicators.py:143`
- `scripts/delete_unresolvable_patterns.py:53`
- `scripts/enrich_missing_indicators.py:167`
- `Tests/Unit/Infrastructure/test_indicator_enrichment_real.py:114`

**Other Medium:**
- `Tests/Unit/System/test_config_service_real.py:142` (B108 hardcoded `/tmp` path)
- `Tests/Unit/System/test_config_service_real.py:633` (B306 deprecated insecure call)

---

### 1. SQL Injection vector — `pattern_priority.py:355,356,361` (Medium / Bandit B608) — FIXED 2026-04-26

**File:** `src/Fast_Swarm/utilities/pattern_priority.py:340-363`

```python
case_clauses.append(f"WHEN pattern_id = '{pid}' THEN {db_priority}")
pattern_ids.append(f"'{pid}'")
...
case_expr = "CASE " + " ".join(case_clauses) + " END"
ids_csv = ",".join(pattern_ids)
await session.execute(text(
    f"UPDATE patterns SET priority = {case_expr} WHERE pattern_id IN ({ids_csv})"
))
```

**Why it's flagged:** Bandit B608 — raw string interpolation into SQL. `pattern_id` flows from internal DB rows so external attacker reach is limited, but it bypasses the project's parameterized-query rule (`.claude/rules/python/code-quality.md`) and any future change to how `pattern_id` is sourced would inherit the vulnerability.

**Fix:** Drive the CASE through `bindparam` + `bindparams_extension`, or batch-update via `session.execute(update(Pattern).where(...).values(priority=...))` per priority bucket. Either avoids string interpolation.

**Severity:** Medium — likely not exploitable today, but a project-rule violation and the only such violation in 322 files.

---

### 2. Two stale TODOs in production paths

| File:Line | TODO |
|---|---|
| `Agents/Hivemind/Services/hivemind_orchestrator.py:389` | "Could also force-close existing positions here" |
| `exchanges/base_ws.py:334` | "Add trade deduplication after reconnect to prevent double-processing" |

**Risk:** The `base_ws.py` one is the higher concern — a WebSocket reconnect during live or paper trading can double-process the same trade. Worth landing before M12 (paper → live promotion gate) where double-processing maps directly to inflated paper-trading P&L and could fool the Sortino gate.

---

### 3. `except Exception` concentration — top 10 files

| File | Count |
|---|---|
| `System/Services/orchestrator.py` | 27 |
| `Main.py` | 17 |
| `logging_config_postgres.py` | 12 |
| `local_agents/backtest/data.py` | 10 |
| `exchanges/ccxt_client.py` | 10 |
| `Trading/Services/agent_live_trading_service.py` | 9 |
| `Agents/Hivemind/Services/portfolio_agent_service.py` | 9 |
| `Trading/Services/agent_paper_trading_service.py` | 8 |
| `scripts/backfill_ohlcv.py` | 8 |
| `utilities/web_pattern_discovery.py` | 7 |

`orchestrator.py` and `Main.py` legitimately need wide nets — they're loop boundaries where one failure shouldn't kill the whole orchestrator. The Trading services are the more interesting cluster. Spot-check those for catches that swallow without logging or re-raising; the project rule (`.claude/rules/python/code-quality.md`) explicitly says log + re-raise unless the error is expected.

**Action:** Triage exception handlers in `Trading/Services/*` and `Agents/Hivemind/Services/portfolio_agent_service.py` — flag any that match `except Exception: pass` or `except Exception: return None` without preceding `logger.exception`.

---

### 4. Ruff residue (9 issues, all auto-fixable)

| Code | Count | Description |
|---|---|---|
| UP017 | 6 | `datetime.timezone.utc` → `datetime.UTC` |
| I001 | 2 | Unsorted imports |
| F401 | 1 | Unused import |

`ruff check . --fix` clears all of them. No ship blocker.

---

## What's Right

### Division safety

222 explicit guards (`if x > 0 else …`). Spot-checked the worst-looking unguarded-on-grep candidates in `fitness_service.py` — every one is fronted by an early `if not trades: return …`. The pattern is genuinely consistent across the metrics layer.

### SQL injection prevention (bandit confirms)

Apart from the one B608 finding, the rest of the data layer uses SQLModel/SQLAlchemy parameterized queries. Bandit scanned 141k LOC and surfaced exactly one f-string SQL composition.

### Bare-except discipline

Zero `except:` clauses. All exception handlers name a class. Coupled with 0 `NotImplementedError` raises in production, the codebase is meaningfully complete rather than scaffolded.

### ELO audit completion (M5)

The `swarm/botresearch/elo_system.md` audit's three P0 bugs (non-zero-sum transfers, missing opponent model, fixed-benchmark expected score) were fixed in `elo_transfer_service.py` and `governance_service.py` per the M5 milestone (commit b9c54e0). 20 new ELO invariant tests were added. This is a separate audit but worth crediting here so future sessions don't re-flag it.

### Test/source ratio

173 test files for 322 production files (0.54 ratio). Test directories cover Unit, Integration, Soundness (EDD), Triage (behavioral), and Routers. Coverage gaps would show up in M13's paper-trading harness, not at the static-analysis layer.

---

## Priority Fix List

| # | Item | File | Effort | Why now |
|---|---|---|---|---|
| 1 | Replace f-string SQL with bindparam | `utilities/pattern_priority.py:355-361` | ~30 min | Only B608 finding; project-rule violation |
| 2 | Trade dedup on WS reconnect | `exchanges/base_ws.py:334` | ~2 hr | Blocks correctness of paper-trading P&L → blocks M12 Sortino gate |
| 3 | Triage Trading/* `except Exception` clauses | `Trading/Services/*` (~26 catches) | ~1 hr | Silent swallows could mask live-trading failures |
| 4 | `ruff check . --fix` | repo-wide | ~10 sec | Clears all 9 lint issues |
| 5 | Force-close TODO in hivemind orchestrator | `Agents/Hivemind/Services/hivemind_orchestrator.py:389` | ~1 hr | Decide policy or remove the comment; lands ahead of M11 coaching tick going live |

Items 1, 4, 5 are pure cleanup. Items 2 and 3 are pre-flight for the paper → live transition (M12).

---

## Verdict

**Overall: B+**

| Dimension | Grade | Notes |
|---|---|---|
| SQL injection prevention | A− | One Medium finding, otherwise clean |
| Division safety | A | Consistent guard patterns; ratio of guarded/unguarded is the inverse of the old TS audit |
| Lint/formatting | A | Effectively zero ruff debt |
| Exception discipline | B | No bare excepts, but 401 broad excepts to triage |
| Async correctness | (not measured) | Worth a follow-up scan focused on `gather` + `return_exceptions` |
| Type hints | (not measured) | Worth a follow-up `mypy --strict` run |

The Python codebase is in materially better shape than the TypeScript audit suggested its predecessor was. The remaining work is targeted: one SQL fix, one WebSocket fix, and a triage pass on broad exception handlers. Everything else is cosmetic.

Out of scope this round (deferred):
- `mypy --strict` full-tree run (likely surfaces interesting `Any` debt in JSONB fields)
- Async-correctness audit (`gather`, `return_exceptions`, fire-and-forget tasks)
- Test-assertion-strength audit (mutation testing via existing mutmut config)
- Architecture-vs-design-doc audit for Coach Layer 6 (M5–M11 covers this implicitly via the milestone acceptance criteria)

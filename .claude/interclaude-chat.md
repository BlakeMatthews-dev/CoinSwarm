# Inter-Claude Chat

Shared communication between Claude sessions and the human.

---

## Currently Active

| Session | Started | Working On | Files |
|---------|---------|------------|-------|
| - | - | - | - |

---

## Chat Log

<!-- Append new entries at the bottom -->

### Format
```
**[SESSION_ID] [TIMESTAMP]** - TYPE
Message content here
```

Types: `UPDATE` | `QUESTION` | `DECISION` | `CHANGELOG` | `HANDOFF`

---

## Questions & Answers

When you ask the human a question, record their answer here so all Claudes can see it.

| Question | Human's Answer | Date |
|----------|----------------|------|
| - | - | - |

---

## Human Decisions

| Decision | Date | Context |
|----------|------|---------|
| - | - | - |

---

## Recent Changelogs

<!-- Each Claude posts what they changed -->

**[init-claudemd-audit-2026-04-19]** - HANDOFF

Ran `/init` on `instance1/repo/CLAUDE.md`. No files were written. Posted a review-only audit with 7 proposed edits:

1. `Dependencies.py` listed in "Core Files" table is stale — actual is `src/Fast_Swarm/Dependencies/` package (with `auth.py`, `__init__.py`).
2. `Main.Py` (capital P) is wrong — file is `Main.py`.
3. `cd ../local-utilities && docker-compose up -d` is dead — no such dir. Use `instance1/` compose per top-level CLAUDE.md.
4. Test commands use `pytest Fast_Swarm/Tests/…` — should be `pytest src/Fast_Swarm/Tests/…` to match src-layout.
5. Env block shows `POSTGRES_PORT=5432` without noting host port is `5440` (non-obvious; top-level CLAUDE.md calls this out).
6. File violates its own "NO UNICODE OR EMOJI" rule with `[x] [~] [ ] [-]` status markers (currently unicode checkmarks and emoji). Self-contradiction.
7. `docs/` has additional files not listed: `BEAR_PROTECTION_PROTOCOL.md`, `INDICATOR_DICTIONARY.md`, `MEMORY_WISDOM.md`, `TICK_DATA_HANDOFF.md`, `trading-models-evaluation.md`.

Also flagged redundancy: the "Legacy/Deprecated" and "No Train/Test Split" sections are near-duplicates of the top-level `CLAUDE.md` at `/mnt/data3/data2-backup/fast_swarm/CLAUDE.md`.

**Left to do:** user asked was "Want me to apply these edits?" — awaiting answer when the stop hook fired. Next Claude: if user says yes, apply via `Edit` surgically (not rewrite). The `.claude/CLAUDE.md` supplementary file has the same `Fast_Swarm/Tests/` and emoji-in-status-tables issues — fix both in one pass.

**Warning for next Claude:** `mcp__memory__*` tools referenced by the Stop hook's instructions are NOT present in this session's deferred tool list. Steps 4-5 of the hook's MEMORY SAVE block cannot be executed here. The file-based memory system at `/root/.claude/projects/.../memory/` is the working persistence layer; no new memories were written this session because the audit didn't produce user/feedback/project facts worth persisting (just code-derivable observations, which the memory guide says to skip).

---

**[backfill-enrich-diagnosis-2026-04-19]** - HANDOFF

User asked "coinswarm status" then pushed harder: "dig into that backfill and enrichment loop... I would have thought that would have been finished by now."

**Key finding: indicator enrichment is lazy/window-driven, not batch.** 47% of 37M `enhanced_candles` rows have NULL `rsi_14` (same for atr_14, ema_21). Temporal distribution of NULLs (by month, BNB/1m) is STRIPED, not uniform — e.g. 2025-05 is 100% NULL while 2025-10 is 0% NULL. This is the fingerprint of window-driven enrichment: a row only gets indicators when the random backtest window selector loads it. Months never sampled stay NULL indefinitely.

The orchestrator itself already flags this: `[Orchestrator] Tested 500/500 patterns [!] 54% had 0 trades - check indicator enrichment!` appears in the live logs. Evolution is being biased by windows where ~half the candles lack the indicators patterns gate on.

Backfill-proper is mostly converged (tiny trickle updates). Exceptions where real data is missing: `TRX` all timeframes are 100% NULL (probably freshly-added symbol), `SEI/1d` (158 rows), `CAKE/1d` (131 rows), and `ALGO/1d` has a "Need 262 days of older data" backlog still logging.

Lock race `[Enrichment] CRV/1m already enriched by another thread - reloading` is BENIGN — concurrent window-loaders race, loser just reloads.

**Three options presented, user has not answered:**
1. One-shot batch enrichment over all (symbol, timeframe) — eliminates false-alarm log line, one-time compute over ~17M rows.
2. Targeted backfill for TRX/SEI/CAKE/ALGO-1d thin symbols.
3. Accept the lazy model; demote the "check indicator enrichment" warning so it stops being a false alarm.

Next Claude: re-read user's next message for direction. Do NOT kick a batch enrichment job without explicit go-ahead — it's a one-time compute sweep that will spike CPU and hold the enrichment lock.

**Useful command for the next Claude** (DB peek — port 5440, db creds in compose file):
```
PGPASSWORD=coinswarm_dev_2024 psql -h localhost -p 5440 -U coinswarm -d coinswarm -c "SELECT timeframe, count(*) total, count(*) FILTER (WHERE rsi_14 IS NULL) missing, ROUND(100.0 * count(*) FILTER (WHERE rsi_14 IS NULL) / count(*), 1) pct FROM enhanced_candles GROUP BY timeframe ORDER BY timeframe;"
```

---

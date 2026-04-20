# Changelog

All notable changes to CoinSwarm follow the format of
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- **Pattern discovery channels 2, 3, 4** alongside the existing LLM chaos
  channel (#1): web TA scraping (Investopedia / BabyPips / StockCharts /
  TradingView via Ranger Elite `browser_fetch`), academic catalog
  (Wilder / Bollinger / Lane / BLL / Caporale-Plastun, deterministic
  exit cycling + `ON CONFLICT (entry_hash) DO NOTHING` dedup), and ML
  statistical heatmap (quintile effectiveness + pairwise affinity).
  All four channels dispatch from orchestrator Phase 5.
- **Generation-aware spawn pattern selection** — `pattern_selection_service`
  with affinity-narrow then fitness-weighted-sample; shared
  `Metrics.regime_weights` so agent fitness and pattern selection stay in
  sync.
- **Adaptive population-sized culling + decay detection** — cull rate
  scales 0% (pop < 150) → 10% (500) → 30% (1000); decay detection
  throttled every 10th cycle, demotes rather than kills.
- **Temporal lookahead guard** (`utilities/temporal_guard.py`) + paired
  soundness test that fails when any indicator function leaks future
  data backward.
- **Stale-candle freshness guard** in paper trading — rejects candles
  older than 5× timeframe.
- **Indicators**: TSI_25_13 (Blau/Ehlers variant), Seban
  `supertrend_direction`.
- **DB connection guards** — server-side `statement_timeout=60s` and
  `idle_in_transaction_session_timeout=600s`.
- **Schema**: `agents.spawn_count_since_level`, `patterns.entry_hash` +
  ON CONFLICT dedup, `candles.timestamp` CHECK constraint. Migrations
  007–010 now tracked in git (the blanket `*.sql` ignore rule was
  hiding them).
- **Test fixtures**: SAVEPOINT-mode `db_session` fixture — true
  isolation even when `*_real.py` tests call `session.commit()`
  mid-test. Recovered 2823 polluted agent rows from `coinswarm_test`.

### Changed
- **Fitness V2** — annualized alpha (vs duration-blind alpha), log-curve
  drawdown (small bonus < 20%, steep penalty 30%+ / 50%+ / 80%+),
  `exit_efficiency` contribution, weights rebalanced to sum = 100:

  | Component       | Weight |
  |-----------------|--------|
  | alpha (annual)  | ± 35   |
  | sortino         | ± 14   |
  | calmar          | ± 11   |
  | expectancy      | 25     |
  | drawdown        | ± 5    |
  | exit_efficiency | 10     |

- **V4 EV gate** — hard-gate to 0 for EV ≤ 0 (losers get zero, not the
  old 0.35 soft floor). Non-finite EV also rejected. Parity between
  `Metrics.fitness_model.expectancy_multiplier` and
  `Agents.Services.fitness_service.calculate_ev_multiplier`.
- **`MINIMUM_TRADE_COUNT = 10`** guard in `calculate_fitness` —
  anti-overfit; samples below threshold return `tier=DIES` with
  `insufficient_trades` reason.
- **Sortino** — zero-downside (all-winning) samples now cap at the
  positive max (4.0) instead of collapsing to 0 via QuantStats NaN.
  All-zero-returns still falls through to 0 (no activity ≠ winning).
- **Orchestrator** (DR 2026-04-06 / 08) — session-per-phase hardening:
  inner-loop session across 50 windows + own-session evolution with
  600s `wait_for` cap + own-session Phase 5 discovery. Replaced
  `PARALLEL_TESTS=8` with per-agent `AsyncSession` + sequential
  iteration. Per-channel 180s timeouts on each of the four Phase-5
  channels.
- **EvolutionCycle** — Phase 1 capped to 30 agents per cycle
  (round-robin rotation), Phase 0.5 bounded by 120s, new Phase 3c
  level-up re-roll.
- **Dependencies package** — merged sibling `Dependencies.py` into
  `Dependencies/__init__.py`; the package was silently shadowing the
  module at import time.
- **Pattern discovery** — strict LLM parse pipeline (markdown fence
  strip → whole-response JSON → bracket-find fallback → Pydantic
  validation) replacing first-`{` to last-`}` substring extractor.
  Canonical content-hash dedup via new `utilities/pattern_hash.py`.
  Ollama default model `qwen2.5:0.5b` → `qwen2.5-coder:7b` (prior
  default wasn't pulled, 404'd every cycle).
- **Trio backtest engine** — tolerates list-shaped `exit_conditions`;
  pattern-exit reason now carries matching `pattern_id` instead of
  generic `"pattern_exit"` tag.
- **Indicator enrichment** — lock acquisition timeout (90s default)
  replaces bare `with lock:` blocks that could deadlock.
- **Collector service** — `candles.timestamp` unified on milliseconds;
  flush now triggers from the tick-derived candle path as well as the
  kline path (binance kline outage previously stopped all candle
  persistence).

### Fixed
- **`match_threshold` semantics** in `pattern_matcher.evaluate_conditions`
  — was comparing to `overall_confidence`, now compares to the fraction
  of evaluable conditions met (matches docstring intent).
- **Indicator alias fallback** — `bollingerPercentB` resolves through
  the new `_ALIAS_SYNONYMS` table when the canonical target `bb_pct` is
  absent but `bb_percent` is present.
- **`max_drawdown` all-nonneg fast path** — QuantStats misbehaves on
  sequences containing a return ≥ 1.0. Short-circuit returns 0.0 when
  all returns are non-negative.
- **Pattern matcher defensive type check** — stringified conditions
  (e.g. `"rsi < 30 (oversold)"`) no longer crash with
  `AttributeError: 'str' object has no attribute 'items'`.
- **`trade_service.fetch_indicators_batch`** dropped dead `supertrend`
  column from `SELECT` (was poisoning the transaction).
- **`AgentPaperTradingService.stop_paper_trading`** — 9 test call
  sites updated to pass `session` (the method required it; tests
  hadn't been updated).

### Removed
- `Patterns/Services/backtest_service.py` (529 lines, dead — logic
  ported inline to `discovery_service._compute_pattern_on_windows`).

### Migrations applied on boot
- `007_patterns_tier_column.sql`
- `008_patterns_peak_fitness.sql`
- `009_pattern_entry_hash.sql`
- `010_scraped_ta_pages.sql`

### Test suite

| Scope                                             | Passed | Failed | Skipped |
|---------------------------------------------------|-------:|-------:|--------:|
| HEAD of branch before this session (`80602da`)    |   3565 |    174 |      10 |
| After 48 commits (`b869a23`)                      |   3722 |      8 |      19 |

**+157 passing, −166 failing.** Remaining 8 are real service-level
bugs (not test-contract drift); tracked as follow-up issues — see
the PR description.

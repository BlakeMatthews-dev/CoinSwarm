# Production-Audit Fix Specs (P0)

**Pairs with:** `PRODUCTION_AUDIT_REAL_MONEY.md` (12 P0 / 22 P1 / 6 P2 risk register).
**Audience:** implementer + reviewer.
**Workflow:** these are step-2 specs; step-3 happy-path tests must be written *from* this document, not from the implementation. Each spec is self-contained — read the linked code at the cited `file:line` before writing tests.

Each spec includes:
- **Goal:** one-sentence outcome.
- **Acceptance criteria:** numbered, individually testable.
- **Edge cases:** failure modes the tests must enumerate.
- **Files to touch:** scoped to keep PRs small.
- **Out of scope:** what this spec deliberately does not address.
- **Depends on / blocks:** sequencing.

Sequencing (suites from the audit recommendation):

```
order-correctness:    EXEC-10 -> EXEC-9 -> EXEC-1 -> EXEC-2 -> EXEC-8
capital-correctness:  RISK-7 -> RISK-1 -> RISK-2
promotion-gate:       PROMO-1 + PROMO-2 -> PROMO-3
data-freshness:       DATA-1
```

EXEC-10 ships first because EXEC-9's failures are otherwise indistinguishable from network noise. EXEC-8 ships last because it depends on the order primitives the earlier specs harden.

---

## Order-correctness suite

### Spec EXEC-10: Typed exchange rejection errors
**Goal:** Crypto.com permanent-rejection codes are surfaced as typed exceptions distinguishable from transient errors at the call site.

**Scenarios** (Gherkin; pytest tests reference these by name):

```gherkin
Feature: EXEC-10 — Typed exchange rejection errors

  Background:
    Given a CryptoComRESTClient configured against the sandbox

  Scenario: A new OrderRejectedError exception type exists
    Then importing OrderRejectedError from Fast_Swarm.exchanges.cryptocom_rest succeeds
    And it is a subclass of Exception
    And it carries fields: code (int), message (str), raw (dict)

  Scenario Outline: Enumerated permanent codes raise OrderRejectedError
    Given the exchange responds with API code <code> message "<msg>"
    When _signed_request_with_retry is called for "private/create-order"
    Then OrderRejectedError is raised
    And the exception's code is <code>
    And the exception's message contains "<msg>"
    And the exception's raw is the original response dict

    Examples:
      | code  | msg                   |
      | 10001 | INVALID_QUANTITY      |
      | 10002 | MIN_NOTIONAL_NOT_MET  |
      | 10003 | INVALID_PRICE         |
      | 10005 | INSUFFICIENT_BALANCE  |
      | 10006 | ACCOUNT_SUSPENDED     |
      | 10007 | INSTRUMENT_SUSPENDED  |

  Scenario: Unknown numeric codes are treated as permanent
    Given the exchange responds with API code 10099 message "Some new error"
    When _signed_request_with_retry is called for "private/create-order"
    Then OrderRejectedError is raised with code 10099
    And exactly 1 request was sent

  Scenario: Permanent rejection does not trigger retries
    Given the exchange responds with API code 10001 on every call
    And max_retries is 5
    When _signed_request_with_retry is called for "private/create-order"
    Then exactly 1 request was sent
    And OrderRejectedError is raised

  Scenario: Transient classifier _TRANSIENT_ERRORS is unchanged
    Given the exchange responds with error "http_error" on every call
    And max_retries is 3
    When _signed_request_with_retry is called for "private/create-order"
    Then exactly 3 requests were sent
    And no OrderRejectedError is raised
    And a result dict containing error "http_error" is returned

  Scenario: Non-numeric, non-transient errors fall through to dict-return
    Given the exchange responds with error "weird_string"
    When _signed_request_with_retry is called for "private/create-order"
    Then no OrderRejectedError is raised
    And a result dict containing error "weird_string" is returned

  Scenario: Successful responses are returned unchanged
    Given the exchange responds with order_id "o1" status "FILLED"
    When _signed_request_with_retry is called for "private/create-order"
    Then no exception is raised
    And the result contains order_id "o1"

  Scenario: Caller logs and surfaces typed rejection
    Given _place_entry_order is invoked with symbol BTC_USDT size 0.1 price 50000
    And the underlying exchange call raises OrderRejectedError with code 10005 message "INSUFFICIENT_BALANCE"
    When the live trading service handles the exception
    Then a WARNING log is emitted including code 10005 symbol BTC_USDT size 0.1 price 50000
    And notify_warning is called once (no-op if alerting disabled)
    And evaluate_and_trade returns cleanly
    And no further orders are submitted for this attempt
```

**Edge cases not yet covered by scenarios:**
- Multi-error responses (some Crypto.com endpoints return error arrays): out of scope this spec; separate ticket if observed in production.
- Retry classifier and OrderRejectedError must not double-emit on the same response: enforced by the "exactly 1 request was sent" assertion in the permanent-rejection scenarios.

**Files to touch:** `src/Fast_Swarm/exchanges/cryptocom_rest.py`, `src/Fast_Swarm/Trading/Services/agent_live_trading_service.py` (caller), `src/Fast_Swarm/exchanges/__init__.py` (export new type), `src/Fast_Swarm/Tests/Unit/Exchanges/test_cryptocom_rest.py`.

**Out of scope:** changing retry counts, changing transient codes, changing log format, building dashboards.

**Depends on:** nothing.
**Blocks:** EXEC-9 (without typed errors, EXEC-9 failures are invisible).

---

### Spec EXEC-9: Per-symbol precision quantization
**Goal:** Every order submitted to Crypto.com has size and price quantized to that symbol's exchange-declared precision.

**Acceptance criteria:**
1. At app startup, `cryptocom_rest.py:get_instruments()` is called once and the result cached on `CryptoComRESTClient` as `self._instrument_meta: Dict[str, InstrumentMeta]` where `InstrumentMeta` has `quantity_decimals`, `price_decimals`, `min_quantity`, `min_notional_usd`.
2. Cache is refreshed every 24h via the existing scheduled-task pattern (`window_pool_refresh_loop` is the prior art).
3. A new helper `quantize_order(symbol, size, price) -> (Decimal, Decimal)` lives in `cryptocom_rest.py`, uses `Decimal.quantize(..., ROUND_DOWN)`, and is called from `place_market_order` and `place_limit_order` before the request.
4. `place_*_order` raises `OrderRejectedError(code=10001, ...)` if quantized `size < min_quantity` OR quantized `size * price < min_notional_usd`. (Pre-flight reject, not exchange round-trip.)
5. The hardcoded `MIN_ORDER_SIZE_USD = 10.0` in `live_trading_validator.py:27` is removed; per-symbol `min_notional_usd` from cache is used instead.
6. If `_instrument_meta` is not yet populated when an order is placed (race at startup), the order is rejected with a clear `"instrument metadata not loaded"` reason, not silently submitted.
7. Existing tests for `place_market_order` updated to expect quantized values.

**Edge cases:**
- Symbol not in the instrument cache (delisted mid-session, or new symbol not yet refreshed): refuse the order; do not silently fall back to no-quantization.
- `min_notional_usd` returned as zero or null by the exchange: use `MIN_ORDER_SIZE_USD = 10.0` as a floor only here.
- `quantity_decimals = 0` (whole-coin instruments): test that fractional sizes round to zero correctly and trigger min-quantity rejection.
- Float precision drift: ensure all internal math uses `Decimal`, not float, from the moment size enters the order pipeline.
- Concurrent first-order race during startup: cache load must complete before the trading loop is allowed to submit (use an `asyncio.Event`).

**Files to touch:** `src/Fast_Swarm/exchanges/cryptocom_rest.py` (cache + quantize helper), `src/Fast_Swarm/Validation/live_trading_validator.py` (remove hardcoded floor), `src/Fast_Swarm/Trading/Services/agent_live_trading_service.py` (await cache ready), `src/Fast_Swarm/Tests/Unit/exchanges/test_cryptocom_rest.py`.

**Out of scope:** quantizing in backtest, adding tier-aware logic, building a UI to view instrument metadata.

**Depends on:** EXEC-10 (typed rejections).
**Blocks:** EXEC-8 (stops also need quantization).

---

### Spec EXEC-1: Idempotent order submission via client_oid
**Goal:** A network retry of an order submission cannot result in two filled orders.

**Acceptance criteria:**
1. `place_market_order` and `place_limit_order` accept a required `client_oid: str` parameter and forward it on the request (Crypto.com's `client_oid` field).
2. Caller `_place_entry_order` in `agent_live_trading_service.py` generates `client_oid = f"{agent_id}-{trade_id}-{uuid4().hex[:12]}"` ONCE per intent, BEFORE the request. Retries inside `_signed_request_with_retry` reuse the same `client_oid`.
3. The exchange's response `client_oid` is asserted to equal the sent `client_oid`; mismatch raises `OrderRejectedError(code=99999, message="client_oid mismatch")`.
4. The trade-record creation flow stores `client_oid` on `LiveTradeUnified` (new column).
5. On startup, `restore_live_sessions()` scans for trades with `status="pending_order"` (added in EXEC-11 spec, but the column is added here) and calls `get_open_orders()` filtered by `client_oid` to reconcile.

**Edge cases:**
- Exchange dedupes the second submission and returns success: client must treat this as idempotent success, not a new order.
- Exchange rejects the second submission with a duplicate-client-oid code: client must treat as success.
- Process crashes between client_oid generation and exchange call: on restart, the `pending_order` row is found, `get_open_orders()` is checked, and either the order is found and reconciled or the row is marked `abandoned`.
- `client_oid` collision (uuid4 collision is astronomically unlikely; covered by including agent_id + trade_id prefix).
- Existing tests for retry logic must be updated to assert client_oid stability across retries.

**Files to touch:** `src/Fast_Swarm/exchanges/cryptocom_rest.py`, `src/Fast_Swarm/Trading/Services/agent_live_trading_service.py`, `src/Fast_Swarm/Trading/Models/trading_models.py` (add `client_oid` column), `migrations/` (alembic migration), `Tests/Unit/exchanges/`.

**Out of scope:** dedupe across agents, exchange-side reconciliation tooling, backfilling client_oid for legacy paper trades.

**Depends on:** EXEC-10.
**Blocks:** EXEC-8 (stops also need idempotent submission).

---

### Spec EXEC-2: Honest partial-fill handling
**Goal:** Position sizing, P&L, and exit orders use actual filled quantity, not requested quantity.

**Acceptance criteria:**
1. `LiveTradeUnified` has separate columns `requested_size: Decimal` and `filled_size: Decimal` (filled_size starts at 0 and updates per fill event).
2. `_handle_order_fill` (`agent_live_trading_service.py:958-1091`) reads exchange `filled_size` per fill and accumulates into the trade row, NOT into `position_size`.
3. After a fill event, `position.size` is set from `filled_size` and `position.avg_entry_price` is the volume-weighted average across all fills for that order.
4. Exit-order sizing uses `filled_size`, never `requested_size`. Test: a 0.4-of-1.0 fill must produce a 0.4-size exit order, not a 1.0-size one.
5. If `filled_size < requested_size` AND the order is final (not partial-and-still-resting), the trade is recorded as a partial fill with status `"open_partial"` and the alerting hook fires (info-level).
6. P&L computation reads `filled_size`; backtest fitness recomputation does not depend on this change (backtest does not have partials).

**Edge cases:**
- Multiple fill events for one order: VWAP across all fills.
- Fill event with `filled_size == 0` and `status == "rejected"`: treat as no-fill, not as zero-position.
- Re-fill after a network glitch (same fill event arriving twice): dedupe by `fill_id` from exchange.
- Float drift in VWAP: use Decimal throughout.
- Existing positions in DB with no `filled_size` column: migration backfills `filled_size = requested_size` (preserves prior behavior for closed historical trades).

**Files to touch:** `src/Fast_Swarm/Trading/Models/trading_models.py`, `src/Fast_Swarm/Trading/Services/agent_live_trading_service.py`, migration, `Tests/Unit/Trading/test_partial_fills.py` (new).

**Out of scope:** scaling-in / scaling-out at multiple price levels, partial-fill-aware Kelly recompute, paper-trading simulation of partials.

**Depends on:** EXEC-1 (client_oid links the request to all the fills for it).
**Blocks:** EXEC-8 (stops sized off filled, not requested).

---

### Spec EXEC-8: Exchange-side stop-loss and take-profit orders
**Goal:** Every open live position has a stop-loss order resting on the exchange, set within 1s of entry-order fill, so process death does not equal naked exposure.

**Acceptance criteria:**
1. `cryptocom_rest.py` gains a `place_stop_loss_order(symbol, side, size, trigger_price, client_oid) -> dict` method using Crypto.com's `STOP_LOSS` order type. (Confirm exact Crypto.com order-type name in the PR description; use the spot-trading STOP variant.)
2. If Crypto.com supports OCO (one-cancels-other) for spot, prefer OCO so SL and TP are paired. If not, place SL only at entry; TP remains software-side OR a separate `LIMIT` exit order. Document the choice in the PR.
3. After `_handle_order_fill` confirms entry, within the same async task: place an exchange-side stop at `trigger_price = entry_price * (1 - stop_loss_pct)` for long, mirrored for short. Use a separate `client_oid` derived from the entry's: `f"{entry_client_oid}-stop"`.
4. The stop's `order_id` is stored on `LiveTradeUnified.stop_order_id`. On exit (whether software-triggered or stop-triggered), the OTHER order is cancelled to prevent double-exit.
5. The Python software-side polling loop in `executor.py:_check_exit_conditions` and `portfolio_agent_service.py:_check_exit_conditions` continues to run as a *redundant* tighten-stop monitor (e.g., trail to break-even after +1R), NOT as the primary stop.
6. On startup, `restore_live_sessions()` calls `get_open_orders()` per symbol; any open position without an associated `stop_order_id` triggers an immediate stop-placement attempt and an alert.
7. Integration test in sandbox: open position, kill the process, observe that the stop fires on the exchange and the position closes WITHOUT any Python process running.

**Edge cases:**
- Stop placement fails after entry succeeds: alert, attempt 3 retries with 1s backoff, then close the position with a market order if all retries fail.
- Stop trigger price below current bid (already breached at placement): exchange rejects; close the position immediately.
- Stop fills during a software-side exit-decision window: cancel the resting exit order; consume the stop fill as the close.
- Symbol does not support stop orders (rare, but possible): refuse to trade that symbol live; whitelist must be filtered against `instrument_meta.supports_stops`.
- Trailing stop: out of scope for this spec — the redundant monitor handles trailing in software.
- Exchange-side stop and software-side trigger fire near-simultaneously: `client_oid` linkage and a per-trade `closing` status (EXEC-11) prevents double-close.

**Files to touch:** `src/Fast_Swarm/exchanges/cryptocom_rest.py`, `src/Fast_Swarm/Trading/Services/agent_live_trading_service.py`, `src/Fast_Swarm/Trading/Models/trading_models.py` (add `stop_order_id`), migration, `Tests/Integration/Trading/test_stop_loss_exchange_side.py` (new, sandbox-tagged).

**Out of scope:** trailing stops on the exchange, OCO if Crypto.com spot doesn't support it cleanly, replicating across other exchanges (Binance/Coinbase/dYdX) — this spec is Crypto.com only.

**Depends on:** EXEC-9 (precision), EXEC-1 (client_oid), EXEC-2 (filled_size for stop sizing).
**Blocks:** Week C of the ramp (first attended live).

---

## Capital-correctness suite

### Spec RISK-7: Unified cost model across backtest / paper / live
**Goal:** Backtest, paper trading, and live trading all read the same fee/slippage model, defaulting to live-realistic Crypto.com values, with realized fees recorded per live trade for drift detection.

**Acceptance criteria:**
1. New `src/Fast_Swarm/Trading/costs.py` module defines `class CostModel` with `taker_fee_pct: Decimal`, `maker_fee_pct: Decimal`, `slippage_bps_per_tier: Dict[int, int]`, and a class method `from_crypto_com()` returning the current Crypto.com schedule.
2. `local_agents/backtest/engine.py:170-206` is refactored to read from `CostModel` instead of hardcoded tier dict. Default in backtest = `CostModel.from_crypto_com()`.
3. `agent_paper_trading_service.py:806-809` `FEE_PCT` / `SLIPPAGE_PCT` constants removed; the same `CostModel` is consumed.
4. `agent_live_trading_service.py:817-819` `pnl_pct` computation subtracts `cost_model.taker_fee_pct` per side from realized P&L. (Effective: live P&L now matches paper/backtest semantics.)
5. `LiveTradeUnified` gains a `realized_fee_usd: Decimal` column populated from each fill's exchange `fee_amount` field.
6. New endpoint `GET /trading/costs/drift` returns `(assumed_fee_pct, realized_fee_pct, drift_pct)` aggregated over the last 30 days; alerts if drift > 10%.
7. Pre-merge: re-run a representative rolling backtest under the new `CostModel`; compare top-quintile agent IDs vs. previous backtest. Document the delta in the PR. (Expected: substantial change; that's the point.)

**Edge cases:**
- Crypto.com fee tier varies by 30-day volume: `CostModel.from_crypto_com()` should accept a tier hint, default to the conservative (high-fee) end.
- Maker vs taker: if a limit order fills as maker, fee is lower; if it fills as taker, higher. The `realized_fee_usd` from the exchange is authoritative; the assumed model uses the worse-case (taker).
- Paper trading does not have realized fees: `realized_fee_usd` is the assumed-fee, marked synthetic.
- Backtest fitness re-ranking: agents previously promoted under the old cost model are NOT auto-demoted; flag them for re-evaluation. Removing previously-promoted agents is a manual decision (see PROMO-1).
- Migration backfill: historical `LiveTradeUnified` rows get `realized_fee_usd = NULL` (unknown).

**Files to touch:** `src/Fast_Swarm/Trading/costs.py` (new), `src/Fast_Swarm/local_agents/backtest/engine.py`, `src/Fast_Swarm/Trading/Services/agent_paper_trading_service.py`, `src/Fast_Swarm/Trading/Services/agent_live_trading_service.py`, `src/Fast_Swarm/Trading/Models/trading_models.py`, `src/Fast_Swarm/Trading/Routers/trading_router.py` (drift endpoint), migration, `Tests/Unit/Trading/test_cost_model.py` (new).

**Out of scope:** cross-exchange cost models (Binance/Coinbase fees), funding-rate accounting (perp not currently traded), tax-cost-basis tracking.

**Depends on:** EXEC-2 (need fill-level granularity to record realized fees).
**Blocks:** any future promotion of new agents (we should not promote under biased rankings).

---

### Spec RISK-1: Absolute per-trade max-notional cap
**Goal:** A single trade's USD notional cannot exceed an absolute ceiling regardless of bankroll size or Kelly fraction.

**Acceptance criteria:**
1. New env var `MAX_NOTIONAL_USD_PER_TRADE` (default `500`); `live_trading_validator.py` reads it at startup.
2. `validate_order_size()` in `live_trading_validator.py` rejects pre-flight if `requested_notional_usd > MAX_NOTIONAL_USD_PER_TRADE`. Rejection raises `OrderRejectedError(code=99001, message="exceeds max notional")` (typed via EXEC-10).
3. The cap is checked AFTER Kelly clamp (so Kelly-truncated sizes that still exceed the absolute cap are still rejected).
4. The cap is logged at INFO on each order-place call so operations can confirm it's in effect.
5. Cap value cannot be raised at runtime via API; only via env var + restart. (No web-UI lever for the cap.)
6. Test: with balance=$1M, Kelly=25% (i.e., requested $250k), cap=$500: order must reject pre-flight.

**Edge cases:**
- Cap of zero: refuse to start the live trading service.
- Cap less than `MIN_ORDER_SIZE_USD`: refuse to start.
- Multiple agents racing on the same symbol: this spec covers per-trade only; portfolio-level cap is RISK-5 (P1).
- Cap raised to a new value: must require process restart, not hot-reload.

**Files to touch:** `src/Fast_Swarm/Validation/live_trading_validator.py`, `src/Fast_Swarm/Trading/Services/agent_live_trading_service.py` (call validator), `src/Fast_Swarm/Tests/Unit/Validation/test_live_trading_validator.py`.

**Out of scope:** dynamic caps based on volatility, per-symbol caps, portfolio caps.

**Depends on:** EXEC-10.
**Blocks:** Week A of the ramp.

---

### Spec RISK-2: Synchronous panic flag, async cleanup
**Goal:** From the moment the panic switch is invoked, no NEW orders are submitted; existing in-flight cleanup proceeds asynchronously.

**Acceptance criteria:**
1. New module `src/Fast_Swarm/Trading/halt_state.py` exports `is_halted() -> bool` and `set_halted(reason: str) -> None`. Backed by a `threading.Event` (synchronous, no awaits).
2. `agent_live_trading_service.evaluate_and_trade()` checks `if is_halted(): return` at the very top, before any async work.
3. `agent_paper_trading_service.evaluate_and_trade()` likewise.
4. Both `Main.py:741` (SIGTERM) and `trading_router.py:1113-1162` (`/trading/panic`) call `set_halted(reason)` SYNCHRONOUSLY *before* scheduling any cleanup `asyncio.create_task`.
5. Cleanup task closes positions via market orders; this part stays async.
6. Once halted, the only way to resume is via a separate `set_resumed()` call (not exposed via HTTP); requires process restart for now.
7. Test: simulate panic during a `evaluate_and_trade()` call (use an asyncio.Event synchronization point); assert no order is submitted after panic.

**Edge cases:**
- Panic fires while an order is already in `_signed_request_with_retry`: that one order completes; subsequent orders are blocked.
- Panic during startup (before `evaluate_and_trade` has been entered): blocks all future entry.
- Repeated panic calls: idempotent; second call updates the reason but doesn't re-trigger cleanup.
- Lifespan shutdown vs panic: same path; SIGTERM = panic with reason="sigterm".

**Files to touch:** `src/Fast_Swarm/Trading/halt_state.py` (new), `src/Fast_Swarm/Trading/Services/agent_live_trading_service.py`, `src/Fast_Swarm/Trading/Services/agent_paper_trading_service.py`, `src/Fast_Swarm/Trading/Routers/trading_router.py`, `src/Fast_Swarm/Main.py`, `Tests/Unit/Trading/test_halt_state.py` (new).

**Out of scope:** distributed halt across multiple processes, halt-with-position-flatten policy choices (handled in cleanup task).

**Depends on:** nothing.
**Blocks:** RISK-1 / EXEC-8 are independent but all three should ship together for Week A.

---

## Promotion-gate suite

### Spec PROMO-1 + PROMO-2 (combined): Persistent live_status field
**Goal:** Promotion to live trading is gated by a persistent agent flag that requires explicit admin action to set, survives restarts, and is set to `halted` (not removable without admin reset) on circuit-breaker fire.

**Acceptance criteria:**
1. `Agent` model gains `live_status: str` enum column with values `{paper, eligible, live, halted}`. Default = `paper`. Migration backfills existing agents to `paper`.
2. New admin-scoped endpoint `POST /agents/{id}/promote-to-eligible` sets `live_status` from `paper` -> `eligible` ONLY IF `validate_promotion_eligibility()` (already exists in `crucible_entry_service.py`) returns success.
3. `agent_live_trading_service.start_live_trading()` (currently at `:156`) requires `agent.live_status == "eligible"` AND additionally checks paper-trading P&L > 0 over ≥30 days and ≥100 paper trades. On success, transitions to `live`.
4. Circuit-breaker fire (`agent_live_trading_service.py:1335-1363`) sets `live_status = halted` AND persists. `start_live_trading()` refuses any agent in `halted` regardless of other state.
5. New admin endpoint `POST /agents/{id}/reset-halt` transitions `halted -> paper` (NOT directly to `eligible`); the agent must re-pass eligibility from scratch.
6. The `/trading/live/start/{agent_id}` endpoint is updated to consult the new gate.
7. The `evaluate_and_trade()` path checks `agent.live_status == "live"` and skips agents that have drifted out of that state (e.g., admin manually demoted).

**Edge cases:**
- Race: two admins promote-then-halt the same agent: last write wins, transitions logged.
- Agent in `live` status with no in-memory `active_agents` entry (post-restart): `restore_live_sessions()` re-enters `active_agents` IF `live_status == "live"` AND there are open positions; otherwise the agent transitions to `paper` (lost session, re-earn promotion).
- Manual DB edits to live_status: detect on `evaluate_and_trade()` and refuse to trade if the in-memory state disagrees with DB; force a reload.
- Admin endpoints: must require auth (already in place via `verify_api_key`), and additionally log the action with the API-key fingerprint.

**Files to touch:** `src/Fast_Swarm/Agents/Models/agent_models.py`, `src/Fast_Swarm/Agents/Routers/agents_router.py` (admin endpoints), `src/Fast_Swarm/Trading/Services/agent_live_trading_service.py`, `src/Fast_Swarm/System/Services/crucible_entry_service.py` (no changes to validator, just call it from the new endpoint), migration, `Tests/Unit/Agents/test_live_status_gate.py` (new), `Tests/Integration/test_promotion_flow.py` (new).

**Out of scope:** ELO-based auto-promotion (separate workstream), web UI for promotion, notification on promotion (covered by OBS-1 P1).

**Depends on:** RISK-7 (don't gate on biased rankings).
**Blocks:** Week C of the ramp.

---

### Spec PROMO-3: Bulk-promotion script removal/guard
**Goal:** No script in the repo can promote an agent without going through the gate from PROMO-1.

**Acceptance criteria:**
1. `scripts/start_50_agents_on_paper_trading.py` is deleted OR is rewritten to call the same path as `POST /agents/{id}/promote-to-eligible`. Choose one in the PR.
2. If kept: rename to `scripts/promote_agents_via_gate.py`, require `--confirm-real-money` CLI flag, refuse to run if the env var `ENVIRONMENT != "production"` is unset.
3. CI lint check (or pre-commit hook) refuses commit of any new script under `scripts/` that calls `start_paper_trading()` or `start_live_trading()` directly.
4. README under `scripts/` documents the policy.

**Edge cases:**
- Existing local copies: documented in the PR; not in scope to enforce.
- Git history: the file exists historically; that's fine, just ensure HEAD doesn't have it.

**Files to touch:** `scripts/start_50_agents_on_paper_trading.py` (delete or rewrite), `scripts/README.md` (new or updated), `.pre-commit-config.yaml` or similar for the lint check.

**Out of scope:** auditing past usage of the script.

**Depends on:** PROMO-1 (the gate must exist first).
**Blocks:** Week C of the ramp.

---

## Data-freshness suite

### Spec DATA-1: Quote-age gate, reconnect warmup, cross-exchange sanity
**Goal:** A live order is never submitted using a quote older than `MAX_QUOTE_AGE_SECONDS`, never within 10s of a WS reconnect, and never when cross-exchange divergence exceeds 1%.

**Acceptance criteria:**
1. New constants in `src/Fast_Swarm/Trading/data_freshness.py`: `MAX_QUOTE_AGE_SECONDS = 5`, `RECONNECT_WARMUP_SECONDS = 10`, `MAX_CROSS_EXCHANGE_SPREAD_PCT = 0.01`.
2. New per-symbol `last_quote_at: Dict[str, float]` dict on `StreamManager`, updated on every quote. Exposed via `get_quote_freshness(symbol) -> float` (seconds since last quote).
3. Per-stream `freshness_blocked_until: float` set to `time.time() + RECONNECT_WARMUP_SECONDS` on every successful reconnect (`base_ws.py:467-505`).
4. `agent_live_trading_service.evaluate_and_execute()` calls a new `validate_quote_freshness(symbol)` at the top; raises `OrderRejectedError(code=99002, ...)` if any of: (a) `last_quote_at` is missing or older than 5s, (b) freshness_blocked_until is in the future, (c) cross-exchange spread between two configured-as-redundant exchanges exceeds 1%.
5. `Main.py:193-211` candle-staleness gate is tightened from `5x timeframe` to `1x timeframe + 30s`.
6. WS heartbeat alarm: a periodic task pages if any subscribed symbol's `last_quote_at` is > 60s old.

**Edge cases:**
- Single-exchange symbols (no cross-exchange comparison possible): skip rule (c) but enforce (a) and (b).
- Reconnect during a live order: the order in flight completes; the next order is blocked for the warmup window.
- WS connection alive but exchange feed broken: caught by per-symbol heartbeat (rule a).
- Time skew (clock jumps): if `time.time() - last_quote_at` is negative, treat as "fresh" but log a warning. Clock-skew detection is EXEC-4 (P1), not in this spec.
- Cross-exchange divergence on illiquid alts: this rule will fire often on alts; document and consider per-symbol disable.

**Files to touch:** `src/Fast_Swarm/Trading/data_freshness.py` (new), `src/Fast_Swarm/Trading/Services/agent_live_trading_service.py`, `src/Fast_Swarm/exchanges/base_ws.py` (reconnect warmup hook), `src/Fast_Swarm/Main.py` (tightened candle gate), `Tests/Unit/Trading/test_data_freshness.py` (new).

**Out of scope:** clock-skew detection (EXEC-4), full liveness orchestration (OBS-3 watchdog), per-tier MAX_QUOTE_AGE values, snapshot-vs-live distinction in WS replay.

**Depends on:** EXEC-10 (typed reject for OrderRejectedError code 99002).
**Blocks:** Week C of the ramp.

---

## Sequencing summary

```
Week A (order correctness):
  EXEC-10  ── typed rejections
     │
     ├─→ EXEC-9   ── precision quantization
     │
     ├─→ EXEC-1   ── client_oid idempotency
     │      │
     │      └─→ EXEC-2  ── partial-fill honesty
     │             │
     │             └─→ EXEC-8  ── exchange-side stops
     │
     ├─→ RISK-1   ── absolute notional cap
     └─→ DATA-1   ── quote freshness

Week B (capital correctness):
  EXEC-2 ──→ RISK-7  ── unified cost model + realized fees
  RISK-2 (independent) ── synchronous panic flag

Week C (promotion gate):
  RISK-7 ──→ PROMO-1+2  ── persistent live_status
  PROMO-1+2 ──→ PROMO-3  ── script guard

Then: P1 work for Weeks D–F (alerting, reconciliation, watchdog,
trade-state machine, persistent halts, validators-actually-halt).
```

---

## What this specs document deliberately does not include

- **Implementation details.** Specs say "what passes acceptance"; tests then enforce it; implementation is whatever makes tests pass. Code structure is the implementer's call.
- **Non-blocking P1/P2 specs.** Those are deferred until P0s ship. Drafting them earlier risks them rotting before they're needed.
- **Backtest re-ranking decisions.** RISK-7 mandates the re-ranking *measurement*; what to do with the results (auto-demote? flag? re-test?) is a follow-up policy decision.
- **Cross-exchange parity for stops/precision.** Crypto.com only. Other exchanges are vNext; they currently are not the live-trading target.
- **UI / dashboard.** None of the specs require dashboard changes. Operations is via API + alerts.

---

## Review checklist (use this on each PR)

For every spec implemented:
- [ ] Step 2 — spec is referenced in PR description by ID.
- [ ] Step 3 — happy-path test exists and was failing before implementation.
- [ ] Step 4 — edge cases enumerated in PR description (copy from spec).
- [ ] Step 5 — failing tests for each edge case.
- [ ] Step 6 — implementation.
- [ ] Step 7 — full suite green.
- [ ] Step 8 — coverage check: new prod path has been exercised.
- [ ] Step 9 — assertion strength: each test pins a meaningful invariant, not just "doesn't crash".
- [ ] Step 10 — code smells: no half-finished abstractions, no dead code, no obvious duplication.
- [ ] Step 11 — `ruff check`, `pyright` (or equivalent), `bandit -ll` clean.
- [ ] Step 12 — PR targets `integration` (NOT `main`).

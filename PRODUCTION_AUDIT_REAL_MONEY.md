# Production Audit — Autonomous Real-Money Readiness

**Author:** independent re-audit, 2026-04-27
**Scope:** verify the prior `PRODUCTION_AUDIT_*.md` claims against running code AND find what they missed.
**Trigger:** user is preparing to give the system real money to invest autonomously via Crypto.com.
**Verdict:** **NOT READY.** 12 P0 blockers, 22 P1 risks, 6 P2. The prior "86% complete" claim is materially false.

**Revision:** 2026-04-27 second pass added 5 P0s (EXEC-8 software-only stop-loss, EXEC-9 no precision quantization, EXEC-10 silent rejection classification, RISK-7 three-way fee model mismatch, DATA-1 no quote-age gate) and confirmed auth IS wired (positive find).

---

## How to read this

Each finding has:
- **ID** (category-NN), **Severity** (P0/P1/P2), **Likelihood** (high/med/low under autonomous unattended operation).
- **Prior claim** — what the existing audit said.
- **Ground truth** — what the code actually does, with `file:line`.
- **Fix** — minimum change required.
- **Blocker?** — must this be resolved before any real-money capital is deployed.

P0 = real-money blocker. P1 = ship-blocker for *autonomous* operation but tolerable with hourly human review. P2 = quality / hygiene.

Categories: `PROMO` (paper→live gate), `EXEC` (order execution), `RISK` (capital caps / kill switch), `OBS` (observability), `RECON` (reconciliation), `VALID` (validator integration), `SECRET` (key handling).

---

## P0 — Real-money blockers

### PROMO-1: No promotion gate on `start_live_trading()`
- **Likelihood:** high (one HTTP call away).
- **Prior claim:** `PROMOTION_VALIDATOR_INTEGRATION_COMPLETE.md`: "Crucible auto-promotion integrated, gen%5, top quintile in 2 regimes, ≥3 backtest windows, fitness ≥60."
- **Ground truth:** `agent_live_trading_service.py:156` only checks `if agent.status != "active"`. `trading_router.py:409` (`POST /trading/live/start/{agent_id}`) gates only on exchange initialization. The promotion validator is invoked at `crucible_entry_service.py:103-110` — that gate guards entry into Crucible *testing*, not entry into trading. A freshly-spawned `status="active"` agent with zero backtest history can go live in a single POST.
- **Fix:** in `start_live_trading()`, require (a) presence in `LiveTradingSession` history with paper P&L > 0 over ≥30 days, (b) call `validate_promotion_eligibility()` against current rankings, (c) explicit `agent.is_live_eligible=True` flag set only by an admin-scoped endpoint.
- **Blocker:** YES.

### PROMO-2: Live eligibility is in-memory only
- **Likelihood:** high (any restart).
- **Prior claim:** none — this gap is not mentioned in the audit docs at all.
- **Ground truth:** there is no persistent `is_live` / `trading_mode` field on `Agent`. Live status is membership in `AgentLiveTradingService.active_agents: dict` (in-memory). `restore_live_sessions()` (`agent_live_trading_service.py:247-274`) reads `LiveTradingSession` rows but the *eligibility* itself is recomputed only against `agent.status == "active"`. Consequence: circuit-breaker halt → `stop_live_trading()` → no agent-level mark → next call to `start_live_trading()` accepts it again with zero memory of the halt.
- **Fix:** add `agent.live_status enum {paper, live, halted}` persisted in DB. `halted` requires explicit admin reset.
- **Blocker:** YES.

### PROMO-3: Bulk-promotion script with zero gating
- **Likelihood:** med (sitting in the working tree, easy to re-run).
- **Prior claim:** none.
- **Ground truth:** untracked `scripts/start_50_agents_on_paper_trading.py` selects 50 active agents and calls `start_paper_trading()` directly. No validator import, no fitness check. If the same shape of script is repurposed for `start_live_trading()` it bypasses every paper-trading filter.
- **Fix:** delete or guard with admin-only env var; require `--confirm-real-money` flag; route the script through the same gate as the API endpoint.
- **Blocker:** YES.

### EXEC-1: No idempotency on order placement (double-fill risk)
- **Likelihood:** high under autonomous operation (network blips happen).
- **Prior claim:** none.
- **Ground truth:** `cryptocom_rest.py:416` — `place_market_order` does not pass a `client_oid` to the exchange. The response *contains* a `client_oid` (extracted at `agent_live_trading_service.py:625`) but the request never sent one. If `_signed_request_with_retry()` (`cryptocom_rest.py:174-224`) retries after the exchange already accepted the request, the second attempt is a fresh order. Net effect: 1 intended position, 2 actual positions, double exposure.
- **Fix:** generate a UUID `client_oid` per intent (NOT per HTTP attempt), pass through `place_market_order`, dedupe on retry.
- **Blocker:** YES.

### EXEC-2: Partial fills recorded as full fills
- **Likelihood:** high (every market with any depth issue).
- **Prior claim:** none.
- **Ground truth:** `agent_live_trading_service.py:1039-1059` branches on `order_status == "filled"` and creates the position record assuming the requested size was filled. The exchange's `filled_size` field is read into the response object but never compared to the requested size. A 0.4-of-1.0 fill is indistinguishable from a 1.0-of-1.0 fill in the position model. Subsequent exit orders will size off the wrong number; P&L calculation diverges from real balance from the first partial.
- **Fix:** persist `requested_size` AND `filled_size` separately; on partial, either retry-fill remainder or accept partial and update position to actual `filled_size`.
- **Blocker:** YES.

### RISK-1: No absolute per-trade max-notional cap
- **Likelihood:** med-high (one bug in Kelly calc → bankroll-sized order).
- **Prior claim:** "Kelly capped at 25%" is presented as the cap. It is *not* an absolute cap.
- **Ground truth:** `live_trading_validator.py:22` defines `MAX_POSITION_PCT = 0.25` (25% of balance). With $1M balance, $250k single-shot is permitted. There is no `MAX_NOTIONAL_USD = $X` ceiling that's invariant to balance. Combined with the partial-fill bug (EXEC-2), an oversized order with weird fill behavior lacks a backstop.
- **Fix:** add `MAX_NOTIONAL_USD_PER_TRADE` (start small — e.g., $500 — and raise after observed clean operation). Reject pre-flight, not post-fill.
- **Blocker:** YES.

### RISK-2: Global panic switch is fire-and-forget async
- **Likelihood:** med (only matters when used, but that's exactly when correctness matters).
- **Prior claim:** none — this audit was the first to look.
- **Ground truth:** `Main.py:741` SIGTERM handler and `trading_router.py:1113-1162` `/trading/panic` use `asyncio.create_task()` without awaiting. Between signal receipt and task scheduling, `evaluate_and_trade()` cycles can complete and submit orders. Worst case observed reasoning: 5–10 orders during the gap.
- **Fix:** halt-flag must be a synchronous module-level `bool` checked at the top of `evaluate_and_trade()`, set by the panic handler before scheduling the cleanup task. Cleanup itself can be async.
- **Blocker:** YES.

---

## P1 — Autonomous-operation blockers

### PROMO-4: No first-live-trade size ramp
- **Likelihood:** high.
- **Ground truth:** `agent_live_trading_service.py:548` uses the agent's trained `kelly_fraction` directly on first live trade. No "first 10 trades at 1% size" / "first $1k of capital deployed" ramp.
- **Fix:** graduated ladder: live_trades_count<10 → cap at 1% balance; <30 → cap at 5%; thereafter normal Kelly cap.

### PROMO-5: Auto-demote on loss is non-persistent
- **Ground truth:** `agent_live_trading_service.py:1335-1363` fires circuit breaker, calls `stop_live_trading(agent_id, reason="circuit_breaker")` — removes from in-memory `active_agents`, does NOT mark agent in DB. After restart, gone. Pairs with PROMO-2 to allow re-promotion of a previously-blown-up agent.

### EXEC-3: Restart doesn't reconcile open orders with exchange
- **Ground truth:** `restore_live_sessions()` rebuilds local state from DB but never calls `get_open_orders()` against the exchange. Orphan orders placed before crash live on. Pairs with EXEC-1 (double fills) — an orphan from a crash plus a retry-double-fill compounds.
- **Fix:** on startup, fetch exchange-side open orders for each tracked symbol; cancel any not in DB; warn on any DB intent missing from exchange.

### EXEC-4: Clock skew → silent retry exhaustion
- **Ground truth:** `cryptocom_rest.py:135` uses `int(time.time() * 1000)` as nonce. No NTP probe. Crypto.com rejects skewed timestamps as auth errors. Retry classifier treats them as transient → 3 retries → silent failure → no alert. Open positions stuck.
- **Fix:** startup probe: signed request to a noop endpoint (e.g., `get_account_balance`); refuse to start if it fails or if `time.time()` differs from a public time source by >5s.

### EXEC-5: No max-attempt circuit when exchange is down
- **Ground truth:** `cryptocom_rest.py:174-224` retries 3× per call but does not stop the agent loop after sustained failures. `_consecutive_failures[agent_id] >= 5` (`agent_live_trading_service.py:1374`) eventually pauses the agent, but only on a per-agent counter that needs 5 separate calls; in the meantime each cycle hits the dead exchange.
- **Fix:** global "exchange-degraded" flag set after N exchange errors in M seconds; pauses all agents until manually reset or healthcheck recovers.

### EXEC-6: Trade DB write happens after exchange ACK
- **Ground truth:** `agent_live_trading_service.py:643-663` — order placed at line 604, `LiveTradeUnified` row created at line 643. Crash between these = exchange has order, DB doesn't. Pairs with EXEC-1 and EXEC-3 catastrophically.
- **Fix:** write "intent" row (status=pending) BEFORE exchange call with a generated `client_oid`; update on response.

### VALID-1: Pattern validator is theater
- **Ground truth:** `pattern_discovery.py:200` calls `validate_llm_response()`. On failure, line 203 sets `patterns = validated_patterns` (which is `[]` per `pattern_validator.py:251`). Line 212 then calls `_insert_patterns(session, patterns)` with the empty list and the cycle reports success. Net effect: bad LLM output → silently dropped, run continues "green."
- **Fix:** raise on validation failure or at minimum mark the cycle as failed and surface in metrics.

### VALID-2: Backtesting validators are theater
- **Ground truth:** `backtest_service.py:972, 1078, 1093` invoke `validate_data_integrity_before_backtest`, `validate_lookahead_bias_before_query`, `validate_trade_persistence_after_backtest`. Each failure path is `logger.warn(...); continue` (lines 974-978, 1084-1088, 1097-1101). A lookahead-bias violation does not halt the backtest — the offending window is skipped, results compile from the survivors, fitness is computed, agent ranks. The validator can't actually stop a compromised backtest from producing a "green" agent ready to promote.
- **Fix:** raise `BacktestingValidationError` on critical (lookahead, persistence) violations; treat data-integrity as fatal-per-window.

### VALID-3: Paper-trading Kelly validator silently truncates
- **Ground truth:** `validate_kelly_fraction()` returns `(is_valid, error_msg, adjusted_kelly)` with `is_valid=True` even when Kelly exceeds 25% (because the validator auto-corrects). Caller at `agent_paper_trading_service.py:708-713` reassigns `adjusted_kelly = kelly_validated` and proceeds. There is no condition under which the trade halts due to Kelly.
- **Fix:** separate validation (returns bool only) from clamping; let the caller decide whether to clamp or refuse.

### VALID-4: Bear-VETO bypass via override endpoints
- **Ground truth:** four override endpoints in `trading_router.py` invoke close/pause/resume paths in `agent_paper_trading_service.py:923, 1032, 943, 973` without consulting `defensive_trigger`. While "force close in bear" is *probably* fine semantically, "force resume in bear" is not.
- **Fix:** in `resume`, refuse if any monitored symbol has an active defensive_trigger.

### VALID-5: Defensive trigger is stale per-trade
- **Ground truth:** `defensive_trigger` is computed at candle finalization (`motion_derivative_service.py:142-154`) and cached. Trades fire on patterns that may evaluate sub-candle. The trigger value used at trade time is the value from the most-recently-finalized candle, which can be N minutes old in fast moves.
- **Fix:** recompute z-scores against latest tick at trade time before consulting the trigger; OR document that the trigger is candle-frequency only and tighten thresholds (-1.5 → -1.0) to compensate.

### RISK-3: Daily-loss-cap state is in-memory
- **Ground truth:** `live_trading_validator.py:24` `MAX_DAILY_LOSS_PCT = 0.05`. The accumulator is in-memory, reset on restart. Crash-loop or scheduled restart bypasses the daily ceiling. A pathological scenario: lose 4.9% → restart → lose another 4.9% → repeat.
- **Fix:** persist daily-loss accumulator in DB keyed by date; restart loads the day's running total.

### RISK-4: Daily-loss-cap doesn't close existing positions
- **Ground truth:** the cap blocks new entries only. If the cap fires with 5 positions open, those positions continue and can lose more than the cap.
- **Fix:** cap fire = (a) no new entries, (b) tighten exit stops on existing positions (move to break-even or trail).

### RISK-5: No total-bankroll or per-symbol concentration cap
- **Ground truth:** with N agents at 25% Kelly each, all on the same hot symbol, you can be 100%+ concentrated in BTC alone. No code prevents it.
- **Fix:** portfolio-level pre-flight: refuse new entry if total deployed % balance > X or any single-symbol concentration > Y.

### RISK-6: `paused` flag never consulted in trade evaluator
- **Ground truth:** `evaluate_and_trade()` (`agent_paper_trading_service.py`) checks circuit breaker at line 370 but does NOT read any `paused` flag. The `/override/pause` endpoint sets a flag (line 925) that nothing reads. Pausing an agent is currently cosmetic — it stops nothing.
- **Fix:** check `agent.paused` (or runtime flag) at the top of `evaluate_and_trade()`.

### OBS-1: Alerting defaults to off
- **Ground truth:** `notification_service.py` requires `NOTIFICATIONS_ENABLED=1` and a webhook URL. Defaults: not set. Critical events fire `notify_critical()` which silently no-ops. The user finds out tomorrow morning.
- **Fix:** make alerting required for live mode (refuse to start `start_live_trading()` if no notification target configured).

### OBS-2: No reconciliation auto-correct or auto-halt
- **Ground truth:** `sync_positions()` (`agent_live_trading_service.py:290-320`) compares local to exchange and logs divergence. Does not halt, does not pause, does not page. Drift compounds.
- **Fix:** on detected divergence > 0 — halt the affected agent, page, refuse to resume without manual reconciliation.

### OBS-3: No external liveness watchdog
- **Ground truth:** silent process death (OOM, deadlock) is undetectable. No systemd auto-restart configured per the deployment compose, no external healthcheck poller.
- **Fix:** systemd unit with `Restart=always`; healthcheck endpoint polled by external uptime monitor; startup-on-restart re-enters the orchestrator.

### OBS-4: No immutable order event ledger
- **Ground truth:** `LiveTradeUnified` stores the *outcome* (entry/exit/pnl). There is no `order_events` table tracking intent → request → ack → fill → partial → cancel as a sequence. Forensic reconstruction requires raw application logs.
- **Fix:** small `order_events` table, append-only, one row per state transition. Cheap, high value.

---

## P2 — Hygiene / quality

### SECRET-1: API key withdraw-permission not probed at startup
- **Ground truth:** code checks keys exist (`live_execution_service.py:60-64`); no probe verifies they're scoped to trading-only.
- **Fix:** at startup, attempt a known-failing withdraw call; refuse to start if it succeeds.

### SECRET-2: Exchange response body not persisted
- **Ground truth:** order creation extracts fields but doesn't save the raw response. Disputes lack proof of what the exchange said.
- **Fix:** add a `raw_response: Json` column on the order ledger.

### OBS-5: Live-trading-specific Prometheus metrics missing
- **Ground truth:** `system_router.py:prometheus_metrics()` exposes orchestrator/agent/pattern counters but no `orders_placed_total`, `orders_rejected_total`, `fill_rate`, `kill_switch_activations`, `reconciliation_drifts`.
- **Fix:** add live-trading counters; alert on rejection rate > X%.

### OBS-6: No runbook
- **Ground truth:** no `RUNBOOK.md` or `INCIDENT.md`. "What to do at 3am when X" is undocumented.
- **Fix:** one-page runbook covering kill-switch, key rotation, position-stuck, exchange-down, full-account-drift.

### EXEC-7: No race protection on cancel-and-replace
- **Ground truth:** limit exit orders (line 713) and emergency closes (line 794) can fire concurrently with no mutex. Theoretical race window allows two fills on opposite sides.
- **Fix:** per-agent-per-symbol asyncio.Lock around order-placement.

---

## Second-pass additions (2026-04-27)

This pass extended the audit into stop-loss physics, order-parameter precision, fee/slippage parity, endpoint authentication, quote freshness, and DB transaction integrity. Five new P0s and three additional P1/P2 items below; the auth probe came back clean.

### P0 — additional real-money blockers

#### EXEC-8: Software-only stop-loss; process death = naked positions
- **Likelihood:** med (any OOM/deploy/host-reboot triggers it; that's a guaranteed daily-frequency event).
- **Prior claim:** none — first time this gap was probed.
- **Ground truth:** the Crypto.com REST client (`cryptocom_rest.py:329-423`) exposes only `place_market_order()` and `place_limit_order()`. There is no `place_stop_order()`, no OCO, no conditional-order capability whatsoever. SL/TP enforcement lives entirely in Python polling loops: `executor.py:732-777` (`_check_exit_conditions`) and `portfolio_agent_service.py:1266-1336` (mirror logic). When the trigger fires, a market exit is submitted; until then, **no order exists on the exchange**. Process death between entry and exit-trigger leaves the position completely unprotected for as long as the process is down.
- **Compounding factor:** `restore_live_sessions()` (`agent_live_trading_service.py:247-279`) does not query the exchange for open positions on startup, so even after recovery, the system trusts its DB record over reality.
- **Fix:** add `place_stop_order()` and `place_oco_order()` to `cryptocom_rest.py`; place an exchange-side stop concurrent with every entry in `_place_entry_order`; the software-side polling loop becomes a redundant tighten-stop monitor, not the sole protection.
- **Blocker:** YES — for autonomous unattended operation, this is *the* fundamental safety primitive.

#### EXEC-9: No precision quantization on order size or price
- **Likelihood:** high (every single live order will exhibit this).
- **Prior claim:** none.
- **Ground truth:** `agent_live_trading_service.py:552, 586` compute `size = position_size_usd / price` as raw float. `cryptocom_rest.py:404-405` then converts via `str(price)` and `str(size)` with no decimal truncation. Result: orders like `0.0123456789 BTC` are submitted to an exchange that requires 4-decimal precision.
- **Worse:** `cryptocom_rest.py:640-652` defines `get_instruments()` (which returns per-symbol `quantity_decimals`, `price_decimals`, `min_quantity`) — but it is **never called**. Tick/lot metadata is never cached, never consulted.
- **Hardcoded floor mismatch:** `live_trading_validator.py:27` `MIN_ORDER_SIZE_USD = 10.0` is symbol-agnostic; Crypto.com's actual minimums are per-symbol and not all are $10.
- **Fix:** at startup, call `get_instruments()`, build a `{symbol: (qty_decimals, price_decimals, min_qty, min_notional)}` map, and route all order submissions through a `quantize(size, qty_decimals, ROUND_DOWN)` helper. Reject pre-flight if quantized size < `min_qty`.
- **Blocker:** YES.

#### EXEC-10: Precision/balance rejections silently disappear via retry classifier
- **Likelihood:** high (compounds with EXEC-9 — every precision rejection is a silent loss of trading intent).
- **Prior claim:** none.
- **Ground truth:** `cryptocom_rest.py:174-184` defines `_TRANSIENT_ERRORS = {"http_error", "request_error", "429", "502", "503", "timeout", "rate_limit"}`. Crypto.com's permanent-rejection codes (`10001` invalid quantity, `10002` min notional, `10005` insufficient balance) are NOT in this set. Per the classifier comment at line 201-203, non-transient errors are returned to caller — but the caller's failure path frequently logs and continues without surfacing the root cause. End effect: a precision rejection is indistinguishable from a network blip in the logs, and the trade simply doesn't happen with no actionable signal.
- **Fix:** explicit error-code map: `_PERMANENT_REJECT = {10001: "invalid_quantity", 10002: "min_notional", 10005: "insufficient_balance"}` raising a typed `OrderRejectedError(code, message)`; caller distinguishes "fix the order" from "exchange transient" and surfaces to alerting.
- **Blocker:** YES — without it, EXEC-9's failures look identical to network problems, defeating troubleshooting.

#### RISK-7: Live P&L doesn't subtract fees; backtest/paper/live cost models all differ
- **Likelihood:** high (every trade exhibits the bias).
- **Prior claim:** none.
- **Ground truth:**
  - **Backtest** (`local_agents/backtest/engine.py:170-206`): tiered model — Tier 1 (BTC, ETH) = 1bps slip + 2bps spread + 10bps fee = 13bps/side ≈ **0.26% round-trip**.
  - **Paper** (`agent_paper_trading_service.py:806-809`): `FEE_PCT = 0.075/100`, `SLIPPAGE_PCT = 0.02/100`, `TOTAL_COST_PCT` = **0.19% round-trip**.
  - **Live** (`agent_live_trading_service.py:817-819`): `pnl_pct = (fill_price - entry_price) / entry_price` — fees are NOT subtracted, slippage is NOT modeled. The reported `pnl` differs from realized USD by exactly the unaccounted exchange fee.
  - Crypto.com taker fee is roughly **0.10–0.12%** depending on volume tier — different from BOTH backtest and paper.
- **Why this is a P0 (not just hygiene):** the entire evolutionary fitness ranking is computed from backtest results. An agent whose edge is "scalp 0.30% over fees" survives a 0.26%-cost backtest. Under 0.12% live cost, that same agent appears more profitable than expected — but agents whose edge was 0.5% on real costs may rank LOWER in backtest than 0.4%-on-inflated-cost agents. **The wrong agents get promoted.** The "winning" backtest agents are not the actual top performers under live conditions.
- **Compounding:** the trade ledger has no `realized_fee_usd` column, so even after the fact you cannot measure the drift.
- **Fix:** centralize fee/slippage in a single `costs.py` module that backtest, paper, and live all import — defaulting to live-realistic values. Add `realized_fee_usd` column to `LiveTradeUnified` populated from each fill's exchange response. Re-run rolling backtests under the unified cost model and observe whether the top quintile changes (it will).
- **Blocker:** YES — promoting biased rankings to real money is exactly the failure mode we're guarding against.

#### DATA-1: No quote-age gate before order placement
- **Likelihood:** med (silent WS stalls are intermittent but they *will* happen during multi-week unattended operation).
- **Prior claim:** none.
- **Ground truth:**
  - `agent_live_trading_service.py:349-357, 542-552` accept `current_price` and use it for sizing without any freshness check. There is no `MAX_QUOTE_AGE_SECONDS` constant anywhere.
  - The candle-staleness gate at `Main.py:193-211` allows up to 5x the timeframe duration (e.g., 5 hours for 1h candles) — unsafe for live order placement.
  - WebSocket reconnect (`base_ws.py:227-228, 467-505`) immediately resumes message callbacks with no warmup; the first re-connected tick may be a snapshot replay treated as live.
  - No symbol-level WS heartbeat — connection-alive but quotes-silent for one symbol is undetected.
  - No cross-exchange divergence check — Binance flash crash to $50k while Coinbase shows $100k would trigger trades.
- **Fix:** `MAX_QUOTE_AGE_SECONDS = 5` enforced at the top of `evaluate_and_execute()`, raise/abort if breached. WS reconnect must set a `freshness_blocked` flag for ≥10s post-reconnect. Per-symbol `last_quote_at` heartbeat with alarm at >60s. Cross-exchange spread sanity check: refuse trade if mid-price disagrees with second exchange by >1%.
- **Blocker:** YES for autonomous unattended operation.

### P1 — additional autonomous-operation blockers

#### EXEC-11: DB-write-after-exchange race confirmed across 4 flows
This deepens EXEC-6 from the first pass with a complete table of the windows. Every entry/exit flow writes to DB *after* the exchange call:

| Flow | Exchange call | DB commit | Status on crash | Recovery |
|---|---|---|---|---|
| Entry order | `:604` | `:663` | exch: order pending; DB: missing | LOST |
| Entry fill | exchange (async) | `:1070` | exch: filled; DB: pending | ABANDONED |
| Exit order | `:713` | `:1012` | exch: order pending; DB: open | LOST |
| Exit fill (mkt) | `:794` | `:839` | exch: closed; DB: open | ABANDONED |

`restore_live_sessions()` queries `LiveTradingSession` (the agent-level session table), **never** `LiveTradeUnified`. There is no `status="pending_order"` or `status="pending_fill"` value to mark mid-flight operations. Recovery is *abandonment*, not reconciliation.

- **Fix:** extend `LiveTradeUnified.status` to `{pending_order, pending_fill, open, pending_close, closing, closed, abandoned}`. On startup, scan for non-terminal states, fetch exchange `get_open_orders` and `get_recent_fills`, reconcile or mark abandoned + page.

#### OBS-7: No realized-fee column on trade ledger
- **Ground truth:** `LiveTradeUnified` has no `realized_fee_usd` field. The Crypto.com fill response includes `fee_amount` and `fee_currency` — both are discarded.
- **Fix:** trivial schema migration; populate from `fill_response["fee_amount"]` per fill. Required for measuring/alerting on RISK-7's drift.

#### OBS-8: No symbol-level WS heartbeat / quote-staleness alarm
- **Ground truth:** `base_ws.py:519-520` exposes `seconds_since_last_message` for the connection, but there's no per-symbol tracker. A connection that's alive at the TCP level but silent on a single symbol triggers no alarm.
- **Fix:** per-symbol `last_quote_at: Dict[str, float]` map updated on every quote; periodic check pages if any subscribed symbol > 60s silent.

### P2 — additional hygiene

#### EXEC-12: Stale balance check before order placement
- **Ground truth:** balance fetched at `agent_live_trading_service.py:543-545`, order submitted at `:604`. Race window allows balance to shrink (concurrent agents, manual withdrawal) below requested notional.
- **Fix:** balance re-check immediately before submission, OR rely on Crypto.com's pre-trade-balance check (code 10005) once EXEC-10 maps it to a typed exception.

---

## What the prior audit got right (don't re-do)

- **`spawning_validator`** is genuinely integrated and halts on failure (`spawn_service.py:734, 966` raise `SpawningValidationError`). Generation tracking, crossover merge, and trait validation work.
- **Bear-protection VETO is wired into BOTH paper AND live entry paths** (`agent_paper_trading_service.py:388-401`, `agent_live_trading_service.py:410-420`). Subject to staleness (VALID-5) and override bypass (VALID-4) caveats.
- **`defensive_trigger` calculation matches spec** (`motion_derivative_service.py:142`).
- **API keys are not logged** anywhere I could find.
- **Retry classifier correctly distinguishes transient (429/5xx) from non-transient (4xx)** — but doesn't enumerate Crypto.com permanent-rejection codes (see EXEC-10).
- **Auth is fully wired.** `Main.py:800-820` wraps every router (agents, trading, evolution, actions, patterns, trades, hivemind) in `Depends(verify_api_key)` against an `X-API-Key` header. `/trading/panic`, `/trading/live/start`, `/trading/override/*`, `/trading/live/stop`, `/actions/spawn`, `/actions/cull`, `/evolution/start` all gated. `Dependencies/auth.py:6-9` checks `os.environ["COINSWARM_API_KEY"]`. Combined with the 127.0.0.1:8080 bind, this is layered defense. **Caveat:** no RBAC — the API key is all-or-nothing.
- **Order placement does NOT swallow exceptions** — uses explicit error-dict checking (`if "error" in order_result`) rather than bare `except`. Defensive at the boundary.

---

## Severity rollup (post-second-pass)

| Category | P0 | P1 | P2 |
|---|---|---|---|
| PROMO (paper→live gate) | 3 | 2 | 0 |
| EXEC (order execution) | 5 | 5 | 2 |
| RISK (kill-switch / caps / cost model) | 3 | 4 | 0 |
| OBS (observability) | 0 | 6 | 2 |
| VALID (validator integration) | 0 | 5 | 0 |
| DATA (market-data freshness) | 1 | 0 | 0 |
| SECRET | 0 | 0 | 2 |
| **TOTAL** | **12** | **22** | **6** |

Deltas vs first pass: +5 P0 (EXEC-8/9/10, RISK-7, DATA-1), +3 P1 (EXEC-11 deepening, OBS-7, OBS-8), +1 P2 (EXEC-12).

---

## Recommendation (revised after second pass)

**Do not deploy real-money capital** until at minimum the 12 P0s are resolved. The second-pass additions are not piecemeal hygiene — they are load-bearing architectural gaps:

**Order-correctness suite (must come first):**
1. EXEC-8 — implement `place_stop_order` / `place_oco_order` in the Crypto.com REST client; place exchange-side stops at entry. *Without this, autonomous operation is mathematically unsafe regardless of code-level fixes elsewhere.*
2. EXEC-9 — call `get_instruments()` at startup; quantize size/price to per-symbol precision; reject sub-min-notional pre-flight.
3. EXEC-10 — typed `OrderRejectedError` with explicit Crypto.com error-code map (10001/10002/10005) so EXEC-9's failures are diagnosable.
4. EXEC-1 — `client_oid` on every order request (idempotency).
5. EXEC-2 — read `filled_size` separately from requested size; handle partials.

**Capital-correctness suite (must come second):**
6. RISK-7 — single `costs.py` module imported by backtest, paper, and live; add `realized_fee_usd` column; re-rank top quintile under live-realistic costs and confirm the promotion candidates change.
7. RISK-1 — `MAX_NOTIONAL_USD_PER_TRADE` hard cap (start small).
8. RISK-2 — synchronous panic flag with async cleanup.

**Promotion-gate suite:**
9. PROMO-1 + PROMO-2 — persistent `agent.live_status` enum, gate `start_live_trading()` on it.
10. PROMO-3 — guard or remove `scripts/start_50_agents_on_paper_trading.py`.

**Data-freshness suite:**
11. DATA-1 — `MAX_QUOTE_AGE_SECONDS = 5` gate; reconnect warmup; per-symbol heartbeat (OBS-8); cross-exchange sanity.

Then for autonomous unattended operation, the P1s on alerting (OBS-1), reconciliation auto-halt (OBS-2), watchdog (OBS-3), trade-state-machine reconciliation (EXEC-11), persistent daily-loss-cap (RISK-3), bankroll/concentration caps (RISK-5), and the validator-actually-halt fixes (VALID-1, VALID-2, VALID-3) become required too.

### Revised ramp

- **Week A:** Order-correctness suite (EXEC-8/9/10/1/2). All trading offline until a sandbox burn-in places ≥1000 sandbox orders cleanly with stops on the exchange. EXEC-8 alone is likely 1-2 days because the REST client wrapper needs a new method.
- **Week B:** Capital-correctness suite (RISK-7/1/2). Re-run rolling backtests under unified cost model; expect the top-ranked agents to change. Note: this may invalidate previously "promoted" agents — that's the point.
- **Week C:** Promotion gate (PROMO-1/2/3) + DATA-1 freshness suite. First $500 attended live trading. Watch for fill price vs. expected price drift, realized fee vs. assumed fee, stop-order placement success.
- **Week D:** P1 alerting (OBS-1) + reconciliation auto-halt (OBS-2) + persistent halts (PROMO-5, RISK-3). Raise cap to $5k attended. Validate kill-switch from cold by simulating circuit-breaker fire.
- **Week E:** Watchdog (OBS-3) + trade-state machine (EXEC-11). First unattended overnight runs at $5k cap.
- **Week F+:** Scale capital only after a clean two-week incident window with zero unexplained reconciliation drift events.

### Meta-observation

The prior audit (Weeks 1-3) produced useful validators and demonstrated coverage discipline. It missed the load-bearing question of the first pass — *does failing the validator actually stop the action?* — for 4 of 7 stages.

The second pass surfaces a different failure pattern: **capabilities exist in the code but are never wired up.** `get_instruments()` is defined but never called. `defensive_trigger` is computed but stale at trade time. The `client_oid` field is parsed from responses but never sent on requests. `paused` flag is set but never read. The codebase is paved with single-side connections — the destination is implemented but the source isn't, or vice versa.

This is consistent with feature-by-feature implementation without an end-to-end "real-money cycle" smoke test. Recommended discipline going forward: every new safety primitive ships with a test that *exercises the production code path it's supposed to gate* — not a unit test of the validator, but an integration test that confirms the validator is consulted, that failure halts, and that the halt is observable.

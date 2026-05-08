# Profitability Gap: Specs, AC, Gherkin, Contracts, Code Smells, Scalability

Seven items identified from the profitability gap analysis. Each section covers:
functional spec, acceptance criteria, Gherkin scenarios, function contracts,
and cross-cutting concerns at the end.

---

## Item 1 — Pattern Culling Trade-Count Gate

### Spec

`PatternCullService.cull_patterns()` currently gates eligibility on `total_runs >= 5`
only. A pattern with 5 runs but zero trades can accumulate 40 fitness points from
crash sit-out windows and survive culling indefinitely despite never generating a
signal. Add a second eligibility gate: `total_trades >= PATTERN_CULL_MIN_TRADES`
(default 20). Patterns below this threshold are immune from culling the same way
patterns below `min_total_runs` are immune.

**Files:**
- `Patterns/Services/cull_service.py:42` — add constant
- `Patterns/Services/cull_service.py:114` — extend eligibility filter

**Change:**
```python
PATTERN_CULL_MIN_TRADES = int(os.getenv("PATTERN_CULL_MIN_TRADES", "20"))

# line 114
eligible = [
    p for p in all_active
    if (p.total_runs or 0) >= min_total_runs
    and (p.total_trades or 0) >= min_total_trades
]
```

`cull_patterns_adaptive()` passes `min_total_runs=ADAPTIVE_CULL_MIN_RUNS` already;
add `min_total_trades=PATTERN_CULL_MIN_TRADES`.

### Acceptance Criteria

- AC-1.1: A pattern with `total_trades=0` and `total_runs=10` is NOT eligible for culling
- AC-1.2: A pattern with `total_trades=19` and `total_runs=10` is NOT eligible for culling
- AC-1.3: A pattern with `total_trades=20` and `total_runs=10` IS eligible for culling
- AC-1.4: Immune patterns are still counted in `total_active` for the cull percentage calculation
- AC-1.5: `cull_patterns()` return dict includes `min_total_trades` key
- AC-1.6: Threshold is overridable via `PATTERN_CULL_MIN_TRADES` env var
- AC-1.7: A zero-trade pattern with high sit-out fitness does not block culling of other low-fitness patterns
- AC-1.8: Decay detection (`detect_decay`) is unaffected by this change

### Gherkin

```gherkin
Feature: Pattern culling trade-count gate

  Background:
    Given the pattern pool has 600 active patterns
    And the adaptive cull rate is 10% at 500 patterns (60 to be culled)

  Scenario: Zero-trade sit-out pattern survives despite low fitness rank
    Given a pattern "crash-sitter" with total_runs=8, total_trades=0, fitness=45
    And 60 patterns have lower fitness than "crash-sitter" and total_trades >= 20
    When adaptive cull runs
    Then "crash-sitter" is NOT deactivated
    And exactly 60 other patterns are deactivated

  Scenario: Pattern with enough trades is eligible for culling
    Given a pattern "weak-trader" with total_runs=8, total_trades=25, fitness=12
    When adaptive cull runs
    Then "weak-trader" is eligible for culling
    And if it ranks in the bottom 10% of eligible patterns it IS deactivated

  Scenario: All patterns below trade threshold makes culling a no-op
    Given all 600 active patterns have total_trades < 20
    When adaptive cull runs
    Then 0 patterns are deactivated
    And the result message includes "eligible_for_cull: 0"

  Scenario: Env var override changes the trade threshold
    Given PATTERN_CULL_MIN_TRADES=50 is set in environment
    And a pattern has total_trades=40 and total_runs=10
    When adaptive cull runs
    Then that pattern is NOT eligible for culling
```

### Contract

```python
async def cull_patterns(
    self,
    session: AsyncSession,
    cull_percentile: float = 0.3,
    min_population: int = 20,
    min_total_runs: int = 0,
    min_total_trades: int = 0,          # NEW parameter
) -> dict:
    """
    Preconditions:
      - 0.0 <= cull_percentile <= 1.0
      - min_population >= 0
      - min_total_runs >= 0
      - min_total_trades >= 0

    Postconditions:
      - return["culled_count"] >= 0
      - return["remaining_count"] >= min_population
      - All culled patterns have is_active=False in DB
      - No pattern with total_runs < min_total_runs is culled
      - No pattern with total_trades < min_total_trades is culled
      - return["min_total_trades"] == min_total_trades

    Invariants:
      - Total active patterns never drops below min_population
      - Culled patterns are always the lowest-fitness eligible subset
    """
```

---

## Item 2 — Adaptive EV Gate

### Spec

`ev_gate(ev: float) -> bool` returns `ev > 0.0` with no sample-size awareness.
With 10 trades, a genuine +0.5% edge has ~95% confidence interval of [-1.1%, +2.1%]
assuming 2% trade volatility (std). The gate passes lucky noise and kills real edge
on variance. Replace with a sample-aware gate that requires higher point estimates
on small samples.

**Files:**
- `Agents/Services/fitness_service.py:87-96` — replace `ev_gate()`
- All callers that pass `ev` must also pass `n_trades`

**Change:**
```python
def ev_gate(ev: float, n_trades: int) -> bool:
    """Sample-size-aware EV gate. Higher bar on small samples."""
    if n_trades < 20:
        return ev >= 2.0
    if n_trades < 50:
        return ev >= 1.0
    if n_trades < 100:
        return ev >= 0.5
    return ev > 0.0
```

### Acceptance Criteria

- AC-2.1: 15 trades, EV=1.8% → gate FAILS (below 2.0% requirement for N<20)
- AC-2.2: 15 trades, EV=2.1% → gate PASSES
- AC-2.3: 45 trades, EV=0.9% → gate FAILS (below 1.0% for N<50)
- AC-2.4: 45 trades, EV=1.1% → gate PASSES
- AC-2.5: 80 trades, EV=0.4% → gate FAILS (below 0.5% for N<100)
- AC-2.6: 80 trades, EV=0.6% → gate PASSES
- AC-2.7: 200 trades, EV=0.001% → gate PASSES (original gate at scale)
- AC-2.8: 200 trades, EV=0.0% → gate FAILS
- AC-2.9: Non-finite EV (NaN, inf) → gate FAILS regardless of N
- AC-2.10: The existing EV_BREAKPOINTS multiplier table is unaffected
- AC-2.11: Agents with < 10 trades still get automatic DIES tier (existing rule unchanged)

### Gherkin

```gherkin
Feature: Adaptive EV gate protects against small-sample false positives

  Scenario Outline: Gate threshold varies by sample size
    Given an agent completed <n_trades> backtest trades
    And the observed EV is <ev_pct>%
    When the EV gate is evaluated
    Then the gate result is <result>

    Examples:
      | n_trades | ev_pct | result |
      | 15       | 1.8    | FAIL   |
      | 15       | 2.0    | FAIL   |
      | 15       | 2.1    | PASS   |
      | 45       | 0.9    | FAIL   |
      | 45       | 1.0    | FAIL   |
      | 45       | 1.05   | PASS   |
      | 80       | 0.4    | FAIL   |
      | 80       | 0.5    | FAIL   |
      | 80       | 0.55   | PASS   |
      | 200      | 0.001  | PASS   |
      | 200      | 0.0    | FAIL   |

  Scenario: Lucky short run survives under old gate but fails new gate
    Given an agent has 12 trades
    And 8 were winners at +3% each
    And 4 were losers at -2% each
    And EV = (8*3 + 4*(-2)) / 12 = 1.33%
    When the adaptive EV gate is evaluated
    Then the gate FAILS because 1.33% < 2.0% required at N=12

  Scenario: Same agent with more data passes correctly
    Given the same agent now has 120 trades
    And EV remains 1.33%
    When the adaptive EV gate is evaluated
    Then the gate PASSES because 1.33% > 0.5% required at N=120
```

### Contract

```python
def ev_gate(ev: float, n_trades: int) -> bool:
    """
    Preconditions:
      - n_trades >= 0
      - ev is any float (NaN/inf handled)

    Postconditions:
      - Returns False if math.isnan(ev) or math.isinf(ev)
      - Returns False if n_trades < 20 and ev < 2.0
      - Returns False if 20 <= n_trades < 50 and ev < 1.0
      - Returns False if 50 <= n_trades < 100 and ev < 0.5
      - Returns False if n_trades >= 100 and ev <= 0.0
      - Returns True otherwise

    Note: n_trades=0 → n_trades < 20 → requires ev >= 2.0.
    The existing 10-trade minimum (automatic DIES) fires before this gate.
    """
```

---

## Item 3 — Wire record_ai_outcome() After Trade Close

### Spec

`TradeDecisionTracker.record_ai_outcome(trade_id, was_correct)` is defined at
`decision.py:468` but never called anywhere. The AI accuracy fitness component
(5 points) defaults to neutral 2.5 for every agent. Wire the call into
`_close_position()` in `agent_paper_trading_service.py` after P&L is calculated.

**Files:**
- `Trading/Services/agent_paper_trading_service.py` — after line 800 (pnl_pct computed)

**Change:**
```python
# In _close_position(), after pnl_pct is calculated:
if hasattr(self, '_decision_tracker') and self._decision_tracker:
    trade_id_str = position.get("trade_id", "")
    self._decision_tracker.record_ai_outcome(
        trade_id=trade_id_str,
        was_correct=pnl_pct > 0,
    )
```

The `_decision_tracker` must be instantiated in `__init__` and passed to the
pattern evaluation path when AI is consulted.

### Acceptance Criteria

- AC-3.1: When a profitable paper trade closes, `record_ai_outcome(trade_id, True)` is called
- AC-3.2: When a losing paper trade closes, `record_ai_outcome(trade_id, False)` is called
- AC-3.3: If no AI was consulted for a trade (ai_consulted=False), the outcome call is a no-op
- AC-3.4: After 10+ AI-consulted trades, `_decision_tracker.ai_accuracy` returns a real value (not proxy)
- AC-3.5: Fitness scoring uses real `ai_decisions` / `ai_correct` counts when available
- AC-3.6: The tracker is thread-safe (paper trading loop is single async task)

### Gherkin

```gherkin
Feature: AI outcome tracking after paper trade close

  Scenario: Profitable trade records correct AI outcome
    Given agent "alpha" consulted AI for trade "trade-001" during entry
    And AI recommended TAKE
    And the trade closed with PnL = +2.3%
    When _close_position runs for "trade-001"
    Then record_ai_outcome("trade-001", was_correct=True) is called
    And the tracker's correct_count increments by 1

  Scenario: Losing trade records incorrect AI outcome
    Given agent "beta" consulted AI for trade "trade-002"
    And AI recommended TAKE
    And the trade closed with PnL = -1.5%
    When _close_position runs for "trade-002"
    Then record_ai_outcome("trade-002", was_correct=False) is called

  Scenario: No AI consultation means no outcome tracking
    Given trade "trade-003" was executed without AI consultation
    When _close_position runs for "trade-003"
    Then record_ai_outcome is NOT called
    And tracker state is unchanged

  Scenario: AI accuracy feeds into fitness after sufficient data
    Given an agent has 20 AI-consulted trades
    And 14 were correct (70% accuracy)
    When fitness is calculated
    Then ai_accuracy component = 4.0 out of 5 (not the default 2.5 proxy)
```

### Contract

```python
def record_ai_outcome(self, trade_id: str, was_correct: bool) -> None:
    """
    Preconditions:
      - trade_id must be a non-empty string
      - was_correct is True iff pnl > 0

    Postconditions:
      - If trade_id in self._consultations:
          self._consultations[trade_id] = was_correct
          if was_correct: self._correct_count += 1
      - If trade_id NOT in self._consultations: no-op (no error)

    Side effects: None (pure in-memory state update)
    """
```

---

## Item 4 — LLM in Paper Trading AI_REFLECT Zone

### Spec

In backtests, `AIZoneMode.HEURISTIC` (0.001ms rule-based) is correct for speed.
In the live paper trading loop, the AI_REFLECT zone should use `AIZoneMode.LLM`
and call Ollama when available, falling back to heuristic when unavailable.

**Files:**
- `Trading/Services/agent_paper_trading_service.py` — `_evaluate_patterns()` method

**Change:** After a pattern matches and confidence falls in `[min_threshold, ai_threshold)`,
call `FastDecisionEngine` in LLM mode (or fall back to heuristic):

```python
from Fast_Swarm.local_agents.core.decision import determine_zone, DecisionZone
from Fast_Swarm.local_agents.shared.fast_inference import FastDecisionEngine

# In _evaluate_patterns, after computing confidence:
zone = determine_zone(confidence, traits)
if zone == DecisionZone.AI_REFLECT:
    engine = FastDecisionEngine.get_instance()
    result = engine.batch_decide_with_fallback([req])[0]
    if not result.should_trade:
        continue   # AI said skip
```

### Acceptance Criteria

- AC-4.1: Confidence below `min_threshold` → SKIP (no AI call)
- AC-4.2: Confidence above `ai_threshold` → EXECUTE (no AI call)
- AC-4.3: Confidence in `[min_threshold, ai_threshold)` → AI consulted
- AC-4.4: When Ollama is unavailable, heuristic fallback is used silently
- AC-4.5: AI consultation is recorded via `_decision_tracker.record_ai_consulted()`
- AC-4.6: AI SKIP decision suppresses the trade signal (buy_votes not incremented)
- AC-4.7: AI TAKE decision allows the trade signal to proceed

### Gherkin

```gherkin
Feature: LLM consultation in paper trading AI_REFLECT zone

  Scenario: High confidence executes without AI
    Given agent has min_threshold=0.3 and ai_threshold=0.7
    And pattern evaluates to confidence=0.85
    When _evaluate_patterns runs
    Then the trade signal is generated WITHOUT consulting AI
    And ai_consulted = False

  Scenario: Low confidence skips without AI
    Given confidence=0.20 (below min_threshold=0.3)
    When _evaluate_patterns runs
    Then the pattern is skipped
    And no AI call is made

  Scenario: Mid confidence triggers AI consultation
    Given confidence=0.50 (in AI_REFLECT zone [0.3, 0.7))
    And Ollama server is available
    When _evaluate_patterns runs
    Then OllamaClient.generate() is called
    And ai_consulted = True
    And the trade proceeds only if AI returns TAKE

  Scenario: Ollama unavailable falls back to heuristic
    Given confidence=0.50 (in AI_REFLECT zone)
    And Ollama server is NOT available (connection refused)
    When _evaluate_patterns runs
    Then decide_heuristic() is called instead
    And no exception is raised
    And a signal is generated based on heuristic rules
```

### Contract

```python
# FastDecisionEngine.batch_decide_with_fallback
def batch_decide_with_fallback(
    self,
    requests: list[DecisionRequest],
) -> list[DecisionResult]:
    """
    Preconditions:
      - requests is non-empty list of DecisionRequest

    Postconditions:
      - len(result) == len(requests)
      - If self.is_available(): uses LLM path
      - If not self.is_available(): uses decide_heuristic() for each
      - Never raises (all errors → heuristic fallback)
      - result[i].should_trade is bool for each request

    Latency contract:
      - Heuristic path: < 1ms per request
      - LLM path: < 3000ms per request (Ollama timeout)
    """
```

---

## Item 5 — Hivemind Orchestrator Wiring

### Spec

`hivemind_orchestrator.py` calls `execute_trio_voting_round()` with wrong parameters:
it passes `symbol=` and `data_snapshot=` but the function signature requires
`candle_data: dict`, `patterns: list[dict]`, `asset: str`, `candle_idx: int`.
Fix by decomposing the `HivemindDataSnapshot` before the call and loading patterns.

**Files:**
- `Agents/Hivemind/hivemind_orchestrator.py` — voting round trigger block

**Change:**
```python
snapshot: HivemindDataSnapshot = await data_feed.get_snapshot(symbol)

# Load active patterns for this asset
from Fast_Swarm.Patterns.Services.discovery_service import PatternDiscoveryService
pattern_svc = PatternDiscoveryService()
patterns = await pattern_svc.get_active_patterns_for_asset(session, snapshot.symbol)

decision, leg = await execute_trio_voting_round(
    session=session,
    trio=trio,
    candle_data=snapshot.candle,
    patterns=[p.__dict__ for p in patterns],
    asset=snapshot.symbol,
    candle_idx=snapshot.candle_index,
    current_price=snapshot.candle["close"],
    leg_type="entry",
)
```

### Acceptance Criteria

- AC-5.1: Voting round receives `candle_data` dict with at least `close`, `rsi_14`, `macd_histogram`
- AC-5.2: `patterns` list is non-empty when active patterns exist for the asset
- AC-5.3: `asset` matches the symbol being traded (no mismatch)
- AC-5.4: `candle_idx` is the integer index of the current candle in the window
- AC-5.5: If no patterns available for asset, voting round is skipped (no empty-list call)
- AC-5.6: Pattern loading failure does not crash the orchestrator (try/except wraps the load)
- AC-5.7: ELO transfers fire after leg closes with correct P&L

### Gherkin

```gherkin
Feature: Hivemind orchestrator passes correct parameters to trio voting

  Scenario: Candle close triggers correct voting round
    Given trio "trio-001" is active with 3 coaches
    And asset "BTC-USDT" has 15 active patterns
    And a new candle closes at price 45000
    When the orchestrator processes the candle close event
    Then execute_trio_voting_round is called with:
      | param       | value                    |
      | asset       | "BTC-USDT"              |
      | current_price | 45000                  |
      | candle_data | dict containing "close" |
      | patterns    | list of 15 pattern dicts|
      | candle_idx  | integer >= 0            |

  Scenario: No patterns for asset skips voting
    Given asset "RARE-USDT" has 0 active patterns
    When orchestrator processes candle close for "RARE-USDT"
    Then execute_trio_voting_round is NOT called
    And no error is logged

  Scenario: Pattern load failure is isolated
    Given pattern service raises DatabaseError
    When orchestrator processes candle close
    Then the exception is caught
    And voting round is skipped for this tick
    And next candle close processes normally
```

### Contract

```python
async def execute_trio_voting_round(
    session: AsyncSession,
    trio: Trio,
    candle_data: dict[str, Any],
    patterns: list[dict],
    asset: str,
    candle_idx: int,
    current_price: float,
    leg_type: str = "entry",
) -> tuple[TrioDecision, TradeLeg | None]:
    """
    Preconditions:
      - trio.status == "active"
      - candle_data contains "close" key with float value
      - patterns is list of dicts (may be empty)
      - asset is non-empty string
      - candle_idx >= 0
      - current_price > 0

    Postconditions:
      - Returns (TrioDecision, TradeLeg | None)
      - TradeLeg is None if avg_confidence < min_confidence
      - TradeLeg is non-None if a trade was decided
      - All votes recorded to DB via HivemindVote records

    Invariants:
      - ELO transfers only happen when TradeLeg closes (not here)
      - Empty patterns list → direction=HOLD, no TradeLeg
    """
```

---

## Item 6 — Live Trading Wiring

### Spec

`paper_trading_loop()` in `Main.py` always calls the paper service. `LiveExecutionService`
and `ApprovalQueueService` exist but are never called. Add routing based on agent's
`trading_mode` trait: `"PAPER_ONLY"` (default), `"APPROVAL"`, or `"FULL_AUTO"`.

**Files:**
- `Main.py:448` — add routing after `evaluate_and_trade()`
- `Main.py:560` — initialize `LiveExecutionService` at startup

**Change — startup:**
```python
from Fast_Swarm.Trading.Services.live_execution_service import LiveExecutionService

live_exec = LiveExecutionService(
    api_key=os.getenv("CRYPTOCOM_API_KEY", ""),
    api_secret=os.getenv("CRYPTOCOM_API_SECRET", ""),
    use_sandbox=os.getenv("TRADING_SANDBOX", "true").lower() == "true",
)
await live_exec.initialize()
```

**Change — routing:**
```python
result = await paper_trading_service.evaluate_and_trade(...)

trading_mode = (agent.traits or {}).get("trading_mode", "PAPER_ONLY")

if result and trading_mode == "APPROVAL":
    await approval_queue_service.submit_trade(
        session=session, agent_id=agent.agent_id,
        symbol=symbol, side=result["side"],
        size=result["size"], suggested_price=current_price,
    )
elif result and trading_mode == "FULL_AUTO":
    action = result.get("action")
    if action == "open":
        buffer = 1.001 if result["side"] == "buy" else 0.999
        await live_exec.execute_limit_order(
            session=session, agent_id=agent.agent_id,
            symbol=symbol, side=result["side"], size=result["size"],
            limit_price=current_price * buffer,
        )
    elif action == "close":
        await live_exec.execute_market_order(
            session=session, agent_id=agent.agent_id,
            symbol=symbol, side=result["side"], size=result["size"],
        )
```

### Acceptance Criteria

- AC-6.1: Agent with `trading_mode="PAPER_ONLY"` (default) → paper service only, no exchange call
- AC-6.2: Agent with `trading_mode="APPROVAL"` → signal queued in `ApprovalQueueService`, no exchange call
- AC-6.3: Agent with `trading_mode="FULL_AUTO"` + open signal → `execute_limit_order()` called with 0.1% buffer
- AC-6.4: Agent with `trading_mode="FULL_AUTO"` + close signal → `execute_market_order()` called
- AC-6.5: `LiveExecutionService` not initialized (no API key) → FULL_AUTO degrades to PAPER_ONLY with warning
- AC-6.6: Exchange error during FULL_AUTO → exception caught, trade logged as failed, loop continues
- AC-6.7: Circuit breaker fires for FULL_AUTO agent → market order placed to close all positions before agent deactivation
- AC-6.8: `trading_mode` missing from traits → defaults to `"PAPER_ONLY"` (safe default)
- AC-6.9: `TRADING_SANDBOX=true` → orders routed to sandbox endpoint, never to production

### Gherkin

```gherkin
Feature: Live trading mode routing

  Background:
    Given the paper trading loop runs every 60 seconds
    And LiveExecutionService is initialized with sandbox credentials

  Scenario: Default paper-only agent is unaffected
    Given agent "paper-agent" has no trading_mode trait
    And a BUY signal fires
    When the trading loop processes the signal
    Then paper_trading_service._open_position() is called
    And live_execution_service.execute_limit_order() is NOT called

  Scenario: Full-auto agent places real limit order on BUY signal
    Given agent "live-agent" has trading_mode="FULL_AUTO"
    And BTC is priced at 45000
    And a BUY signal fires
    When the trading loop processes the signal
    Then live_execution_service.execute_limit_order() is called
    And limit_price = 45000 * 1.001 = 45045

  Scenario: Full-auto agent places market order on CLOSE signal
    Given agent "live-agent" has trading_mode="FULL_AUTO"
    And agent holds a long BTC position
    And a CLOSE signal fires
    When the trading loop processes the signal
    Then live_execution_service.execute_market_order() is called

  Scenario: Exchange failure does not crash the loop
    Given agent "live-agent" has trading_mode="FULL_AUTO"
    And exchange API returns 503 Service Unavailable
    When a BUY signal fires
    Then the exception is caught
    And the trading loop continues processing other agents

  Scenario: Approval-mode agent queues rather than executes
    Given agent "cautious-agent" has trading_mode="APPROVAL"
    And a SELL signal fires
    When the trading loop processes the signal
    Then approval_queue_service.submit_trade() is called
    And no exchange order is placed
```

### Contract

```python
async def execute_limit_order(
    self,
    session: AsyncSession,
    agent_id: str,
    symbol: str,
    side: Literal["buy", "sell"],
    size: float,
    limit_price: float,
    pattern_id: str | None = None,
    regime: str | None = None,
) -> dict:
    """
    Preconditions:
      - self._initialized == True
      - size > 0
      - limit_price > 0
      - side in ("buy", "sell")

    Postconditions:
      - Returns {"success": True, "order_id": str, "filled_price": float}
        OR {"success": False, "error": str}
      - On success: record created in live_trades_unified with source="live"
      - On success: order polled until FILLED or timeout (5 min)
      - On timeout: order cancelled, returns {"success": False, "error": "timeout"}
      - Never raises — all exceptions → {"success": False, "error": str}

    Idempotency: NOT idempotent (each call may create a new order)
    """
```

---

## Item 7 — Evolution Convergence Monitoring

### Spec

`EvolutionCycleService` logs `avg_fitness` once per cycle with no history. Add a
rolling 10-cycle window to detect stagnation (std < 0.5 over 10 cycles) and log
a structured warning that can be acted on (e.g., increase mutation rate, inject
new discovery patterns).

**Files:**
- `System/Services/evolution_cycle_service.py` — `__init__` and Phase 2 section (~line 293)

**Change:**
```python
from collections import deque
import numpy as np

class EvolutionCycleService:
    def __init__(self):
        self._fitness_history: deque[float] = deque(maxlen=10)

    # In Phase 2 after avg_fitness computed:
    self._fitness_history.append(float(avg_fitness))
    if len(self._fitness_history) == 10:
        convergence_std = float(np.std(list(self._fitness_history)))
        trend = float(self._fitness_history[-1]) - float(self._fitness_history[0])
        print(
            f"[Evolution] 10-cycle fitness: avg={avg_fitness:.2f}, "
            f"std={convergence_std:.3f}, trend={trend:+.2f}"
        )
        if convergence_std < 0.5:
            print(
                "[Evolution] WARNING: Population converged "
                f"(std={convergence_std:.3f}) — consider pattern injection"
            )
```

### Acceptance Criteria

- AC-7.1: After fewer than 10 cycles, no convergence check runs
- AC-7.2: After exactly 10 cycles, convergence_std is computed and logged
- AC-7.3: If std < 0.5 over 10 cycles, warning line is printed containing "converged"
- AC-7.4: If std >= 0.5, no warning (normal evolution)
- AC-7.5: `_fitness_history` is a `deque(maxlen=10)` — cycle 11 drops cycle 1
- AC-7.6: Trend (last - first in window) is logged alongside std
- AC-7.7: Error during fitness calculation does not corrupt the history (skip append on error)

### Gherkin

```gherkin
Feature: Evolution convergence detection

  Scenario: Active evolution shows improving trend
    Given 10 consecutive evolution cycles
    And average fitness improves from 42.0 to 58.0
    When convergence check runs
    Then convergence_std > 0.5 (trend = +16.0)
    And no warning is emitted

  Scenario: Stagnant population triggers warning
    Given 10 consecutive evolution cycles
    And average fitness is 50.1, 49.9, 50.0, 50.1, 49.8, 50.2, 50.0, 49.9, 50.1, 50.0
    When convergence check runs
    Then convergence_std < 0.5
    And warning log contains "converged"
    And trend value is near 0

  Scenario: History window rolls correctly
    Given 15 cycles have completed
    When convergence check runs on cycle 15
    Then only cycles 6-15 are in the window (maxlen=10)
    And cycle 1-5 data is discarded

  Scenario: First 9 cycles produce no convergence check
    Given 9 cycles have completed
    When cycle 9 finishes
    Then no convergence std is computed
    And no warning is possible
```

### Contract

```python
# EvolutionCycleService properties (after change)
@property
def fitness_history(self) -> list[float]:
    """Returns copy of rolling fitness window (0-10 elements)."""

@property
def convergence_std(self) -> float | None:
    """
    Returns std of rolling window if len >= 10, else None.
    Postconditions:
      - Returns None if len(self._fitness_history) < 10
      - Returns float >= 0.0 if len == 10
    """
```

---

## Cross-Cutting: Code Smells

### CS-1: `record_ai_outcome()` Never Called (Dead Code)
**Location:** `local_agents/core/decision.py:468`
**Smell:** Method defined, documented, but no callers exist anywhere in the codebase.
The AI accuracy fitness component is a dead metric measured by a proxy (win rate).
**Fix:** Wire in `_close_position()` per Item 3.

### CS-2: Hardcoded `match_threshold=0.6` (Magic Number × 2)
**Location:** `local_agents/backtest/engine.py:781,968` (now fixed)
**Smell:** Same magic number in two places, not derived from agent traits, creating
silent backtest/live divergence. Fixed in this branch.

### CS-3: `PARALLEL_TESTS = 1` Comment Misleads
**Location:** `System/Services/orchestrator.py:94` (now fixed to 8)
**Smell:** The original comment said "serialized — sharing one AsyncSession was
the cause of the stall" but the root cause was session sharing, not parallelism.
The fix (per-pattern compute-only, batch write after gather) was always safe.

### CS-4: `_PAPER_MATCH_THRESHOLD = 0.6` Module-Level Constant (Now Fixed)
**Location:** `Trading/Services/agent_paper_trading_service.py:624` (fixed)
**Smell:** Constant defined in function scope masking its per-agent nature.

### CS-5: Hivemind Orchestrator Dead Call
**Location:** `Agents/Hivemind/hivemind_orchestrator.py`
**Smell:** Call to `execute_trio_voting_round()` with wrong parameter names (`symbol=`,
`data_snapshot=`) that don't match the function signature. This silently passes
wrong data or raises TypeError at runtime. Two parallel governance systems
(Coach/Trio vs. Governance Committee) with no explicit documentation of the split.

### CS-6: `FEE_PCT` / `SLIPPAGE_PCT` Defined Inside `_close_position()`
**Location:** `Trading/Services/agent_paper_trading_service.py:777-779`
**Smell:** Cost constants buried inside a method body. Change requires finding
the right method, not a config constant. Should be module-level or env-var-driven
like the backtest engine constants.

### CS-7: `ev_gate()` Without Sample Size (Now Specced for Fix)
**Location:** `Agents/Services/fitness_service.py:87`
**Smell:** Hard statistical gate with no acknowledgment that the sample is small.
EV_BREAKPOINTS multiplier table (metrics_constants.py) includes an
`INTERACTION_PENALTIES.low_trades` penalty at 15 trades (0.6x multiplier) but
`ev_gate()` itself doesn't use sample size. Inconsistency in the model.

### CS-8: Regime Labels Are Always `random_{timeframe}` in Window Pool
**Location:** `System/Services/orchestrator.py:305`
**Smell:** `"regime": f"random_{w.timeframe}"` — all windows labeled as random
regardless of actual market conditions. The `REGIME_WEIGHTS` in metrics_constants.py
has weights for `bull`, `bear`, `crash` etc. but these are never assigned to pool
windows. The weighted fitness aggregation using these regimes is therefore
meaningless for pool windows — only canonical windows (separately loaded) use
real regime labels.

### CS-9: `agent_paper_trading_service.py` God Service
**Location:** `Trading/Services/agent_paper_trading_service.py`
**Smell:** Single service handles: pattern evaluation, position management, P&L
calculation, session management, circuit breaking, bear protection, multi-timeframe
signals, and logging. ~900 lines. Changes to any concern require understanding all.
Candidate split: `PatternSignalService`, `PositionManager`, `RiskManager`.

### CS-10: Fallback Exit Logic Overrides Pattern Signals
**Location:** `Trading/Services/agent_paper_trading_service.py:437-474`
**Smell:** Hardcoded TP at +5%, SL at -3%, 24h time exit applied even when patterns
have explicit exit conditions. This creates two competing exit systems. The fallback
should only fire when the pattern has NO exit conditions defined.

---

## Cross-Cutting: Scalability

### SC-1: Pattern Testing (Phase 2) — Now 8 Parallel
**Current:** `PARALLEL_TESTS=8`, `asyncio.to_thread()` per pattern, 500 patterns/window.
**Bottleneck:** `asyncio.to_thread` uses `ThreadPoolExecutor(min(32, cpu+4))`.
At 8 concurrent, compute-bound on ~4-8 cores. On a 2-core machine, 8 threads
contend for CPU and may be slower than 4.
**Recommendation:** Set `PARALLEL_TESTS = min(8, os.cpu_count() or 4)`.

### SC-2: Agent Testing (Phase 3) — Now 5 Parallel
**Current:** `PARALLEL_AGENTS=5`, per-agent sessions, 100 agents/window.
**Bottleneck:** DB connection pool. `asyncio_engine` with default pool size of 5.
At 5 concurrent agents each holding a session, pool is at capacity. One slow
agent blocks the next batch.
**Recommendation:** Set pool size to at least `PARALLEL_AGENTS + 2` as buffer.
SQLAlchemy config: `pool_size=8, max_overflow=4`.

### SC-3: Paper Trading Loop — Linear in Agent × Symbol Count
**Current:** Serial loop over active agents × symbols, 60s interval.
**Bottleneck:** At 100 agents × 10 symbols = 1000 evaluations. Each evaluation
hits DB for candle fetch. At 5ms/query → 5s per tick; at 100ms/query (cold) → 100s,
exceeding the 60s interval.
**Recommendation:** Batch candle fetch by symbol (10 queries for 100 agents), then
fan out pattern evaluation in parallel per agent using `asyncio.gather`.

### SC-4: Hivemind Voting — O(Trios × Coaches × Agents × Patterns)
**Current:** For each candle close: N trios × 3 coaches × M agents × P patterns.
At 33 trios × 3 coaches × 5 agents × 500 patterns = 247,500 evaluations per tick.
**Bottleneck:** Pattern evaluation in `evaluate_conditions()` is synchronous.
**Recommendation:** Pre-filter patterns per asset (reduce P from 500 to ~50).
Cache pattern evaluation results within a tick (same candle data = same result).

### SC-5: LLM Consultation — 300-2000ms Latency per AI_REFLECT Decision
**Current:** Sequential Ollama calls when confidence is in AI_REFLECT zone.
**Bottleneck:** Paper trading loop is 60s interval. At 10 AI decisions/tick × 1s
each = 10s overhead. Acceptable. But if signals cluster (volatile market), 50
decisions × 1s = 50s, eating into the 60s window.
**Recommendation:** Batch AI decisions per tick using `FastDecisionEngine.batch_decide()`.
Already supports parallel thread pool execution.

### SC-6: Evolution Cycle Fitness History — O(1)
`deque(maxlen=10)` + `np.std(list_of_10)` is O(1). No scalability concern.

### SC-7: `detect_decay()` — O(N Active Patterns)
**Current:** Loads ALL active patterns into memory, iterates once.
**Bottleneck:** At 10,000 patterns, loads ~50MB into memory. Already throttled
to every 10 cycles.
**Recommendation:** Push filter into SQL: `WHERE total_runs > 20 AND fitness_score < 15`
or `WHERE peak_fitness - fitness_score >= 20 AND total_runs > 10`. Reduces memory
to only decaying candidates.

### SC-8: Window Pool — Fixed Size, No Pressure Relief
**Current:** Pre-built pool of ~15K windows, refreshed daily at 3am.
**Bottleneck:** If population grows to 10K agents × 50 windows = 500K agent-window
evaluations per outer cycle. At 1s/agent-window → 139 hours per cycle.
**Recommendation:** Dynamically reduce `WINDOWS_BEFORE_EVOLUTION` as population grows,
or introduce tiered testing (newly born agents get 10 windows; elite agents get 50).

---

## Test File Index

| File | Tests | Item |
|------|-------|------|
| `Tests/Soundness/Patterns/test_pattern_cull_trade_gate.py` | 12 unit + 3 integration | Item 1 |
| `Tests/Soundness/Metrics/test_adaptive_ev_gate.py` | 15 unit + 2 property-based | Item 2 |
| `Tests/Triage/test_ai_outcome_tracking.py` | 8 unit + 3 integration | Items 3-4 |
| `Tests/Triage/test_hivemind_orchestrator_wiring.py` | 6 unit + 4 integration | Item 5 |
| `Tests/Triage/test_live_trading_routing.py` | 10 unit + 3 E2E | Item 6 |
| `Tests/Soundness/Evolution/test_convergence_monitoring.py` | 8 unit | Item 7 |
| `Tests/E2E/test_paper_to_live_pipeline.py` | 3 E2E scenarios | Items 4+6 |

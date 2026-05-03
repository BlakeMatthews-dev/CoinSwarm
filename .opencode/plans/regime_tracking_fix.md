# REGIME TRACKING FIX - SPECIFICATION

## Background

The system has **3 disconnected regime systems**:

1. **Canonical Periods** (canonical_periods.py)
   - Historical labeled periods: `crash`, `blowoff`, `bull`, `bear`, `recovery`, `sideways`
   - Used for robust backtesting across different market conditions
   - Example: "crash_2020_covid": COVID black swan -50% in 1 week

2. **Window Pool** (windows.py)
   - Generated backtest windows: symbol, timeframe, start_ts, end_ts
   - NO regime field - just temporal windows
   - 25,151 windows in database (pool_seed=42)

3. **Live Trading Classification** (pattern_matching.py)
   - Real-time regime detection: `bull`, `bear`, `chop`, `lowvol`, `neutral`
   - Used during paper trading for regime-based decisions

## Current Problem

### Symptom 1: Missing Regime Specialists
- Agents only have fitness data for 2 regimes: `bear`, `mild_bull`
- NO specialists for: `chop`, `sideways`, `bull`, `crash`, `recovery`, `blowoff`
- `fitness_by_regime` JSONB has 157/253 agents (62% coverage)
- Can't identify best agents for chop/sideways/random markets

### Symptom 2: Backtest Trades Unregimed
- `backtest_trades_unified.regime` column: EXISTS but EMPTY (0 rows)
- Trade records have no regime classification
- Can't analyze performance by regime from trade history

### Symptom 3: Live Trading Mismatch
- `classify_regime()` returns `chop`, `lowvol`, `neutral` during paper trading
- But agents have NO fitness data for these regimes
- Evolution can't select regime-appropriate agents

### Root Cause
1. Window Pool (`windows.py`) generates windows without regime field
2. Backtest Service (`backtest_service.py` expects `window.get("regime")` but Window is dataclass, not dict
3. Trade Persistence (`backtest_trades_unified`) doesn't write regime
4. Fitness Aggregation only sees 2 regimes (hardcoded or from missing data)

## Specification

### Feature: Regime Tracking Architecture

**Goal:** Enable regime-aware backtesting, agent evaluation, and specialist identification

**User Story:** As a system operator, I want agents to be tested across all market regimes so that I can identify specialists for each condition (chop, sideways, bull, bear, crash) and evolve regime-appropriate trading strategies.

### Acceptance Criteria

#### AC1: Canonical Periods Classification
```gherkin
GIVEN historical market data
WHEN a backtest window is created
THEN it should be classified as one of: crash, blowoff, bull, bear, recovery, sideways
AND the classification should be stored in the window
```

#### AC2: Window Pool with Regime
```gherkin
GIVEN canonical periods defined
WHEN backtest window pool is generated
THEN each window should include regime field
AND the pool should contain windows from all regime types
AND the distribution should include at least 4 windows per regime type
```

#### AC3: Regime Persistence to Trades
```gherkin
GIVEN a backtest is executed with a regime-labeled window
WHEN trades are persisted to backtest_trades_unified
THEN each trade record should include the regime from its source window
AND the regime column should be populated (not NULL)
AND querying by regime should return all trades from that regime
```

#### AC4: Per-Regime Fitness Calculation
```gherkin
GIVEN an agent with trades across multiple regimes
WHEN fitness metrics are aggregated
THEN fitness_by_regime should contain entries for all regimes tested
AND each entry should include: fitness, trades, sortino, sharpe, calmar, win_rate, max_drawdown, roi
AND the regime names should match canonical period names (crash, blowoff, bull, bear, recovery, sideways)
```

#### AC5: Regime Specialist Identification
```gherkin
GIVEN 100+ agents with per-regime fitness
WHEN querying for top agents by regime
THEN I should be able to get top 10 agents for EACH regime type
AND each agent should have at least 5 trades in that regime
AND the results should be sorted by regime fitness (descending)
```

#### AC6: Live Trading Regime Alignment
```gherkin
GIVEN live trading regime classification (classify_regime())
WHEN the market is in a choppy regime
THEN the system should use agents that tested well in sideways/chop regimes
AND when market transitions to bull regime, it should switch to bull specialists
```

### Technical Requirements

#### TR1: Window Data Model Update
```python
@dataclass(frozen=True)
class Window:
    symbol: str
    timeframe: str
    start_ts: int  # milliseconds
    end_ts: int  # milliseconds
    regime: str  # NEW: crash, blowoff, bull, bear, recovery, sideways, random
```

#### TR2: Regime Classification Function
```python
def classify_window_regime(
    symbol: str,
    start_ts: int,
    end_ts: int
) -> str:
    """
    Classify a temporal window by regime type.

    Returns:
        "crash" - If window overlaps with crash period (COVID, Luna, FTX)
        "blowoff" - If window overlaps with ATH euphoria period
        "bull" - If window is within parabolic bull run
        "bear" - If window is within extended bear market
        "recovery" - If window is post-crash bounce
        "sideways" - If window is range-bound consolidation
        "random" - If no canonical period overlap
    """
```

#### TR3: Backtest Trade Persistence
```python
async def persist_trades(
    session: AsyncSession,
    trades: list[dict],
    regime: str,  # NEW: Pass through regime from window
    ...
):
    """
    Persist trades to backtest_trades_unified table.
    Each trade should include regime field.
    """
```

#### TR4: Database Migration
```sql
-- Ensure regime column exists and is indexed
CREATE INDEX IF NOT EXISTS idx_backtest_trades_regime
ON backtest_trades_unified(regime);

-- Ensure agents.fitness_by_regime can store all regime types
-- (Already JSONB, no migration needed)
```

#### TR5: Backtest Service Integration
```python
# In backtest_service.py, line 507-546

# Change from:
regime = window.get("regime", "unknown")  # Fails: Window is dataclass

# To:
regime = window.regime  # Access regime field directly

# Pass regime to trade persistence
trades_persisted = await persist_trades(
    session,
    all_trades,
    regime=regime,  # NEW: Include regime
    source="evolution_backtest",
    timeframe=timeframe,
    fetch_indicators=True,
)
```

### Edge Cases

#### EC1: Overlapping Windows
**Scenario:** Window overlaps multiple canonical periods (e.g., crash into recovery)

**Behavior:** Classify by dominant overlap (>50% of window duration)
**Test:** Window spanning 2020-03-10 to 2020-04-10 → Should be "recovery" (not crash)

#### EC2: No Canonical Overlap
**Scenario:** Window doesn't overlap any canonical period

**Behavior:** Classify as "random" with timestamp info for debugging
**Test:** Window in 2017 Q1 (no labeled periods) → Should be "random"

#### EC3: Window Outside Data Range
**Scenario:** Canonical period start/end outside available data

**Behavior:** Use available portion, still classify by regime
**Test:** Window 2024-04-01 to 2024-05-01 (partial) → Still "bull" if overlaps

#### EC4: Minimal Trades in Regime
**Scenario:** Agent has < 5 trades in a regime

**Behavior:** Don't calculate fitness for that regime (statistical significance threshold)
**Test:** Agent with 3 trades in crash regime → fitness_by_regime.crash should be NULL

#### EC5: Missing Regime in Fitness
**Scenario:** Old agents with fitness_by_regime missing a new regime

**Behavior:** Treat missing regime as untested (NULL), don't penalize
**Test:** Query for "chop" specialists → Should return only agents tested in chop

### Implementation Plan

1. **Add regime field to Window dataclass**
2. **Implement classify_window_regime() function**
3. **Update generate_pool() to classify each window**
4. **Modify persist_trades() to accept and store regime**
5. **Update backtest_service.py to pass regime from window to trades**
6. **Add database migration for regime index**
7. **Write unit tests for regime classification**
8. **Write integration test for end-to-end flow**
9. **Run migration on production database**
10. **Verify backtest results populate regime field**

### Tests

#### UT1: Regime Classification Accuracy
```python
def test_classify_crash_period():
    """Window during COVID crash should classify as crash."""
    window = Window(
        symbol="BTC",
        timeframe="1h",
        start_ts=int(datetime(2020, 3, 10).timestamp() * 1000),
        end_ts=int(datetime(2020, 3, 15).timestamp() * 1000),
    )
    assert classify_window_regime(window) == "crash"
```

#### UT2: Overlapping Windows
```python
def test_overlapping_windows():
    """Window spanning two periods should use dominant."""
    # Spans crash (3/8-3/15) and recovery (3/16-7/31)
    window = Window(
        symbol="BTC",
        timeframe="1h",
        start_ts=int(datetime(2020, 3, 10).timestamp() * 1000),
        end_ts=int(datetime(2020, 3, 25).timestamp() * 1000),  # 15 days: 7 crash, 8 recovery
    )
    # 7/15 = 47% crash, 8/15 = 53% recovery
    assert classify_window_regime(window) == "recovery"
```

#### UT3: Random Windows
```python
def test_random_window_classification():
    """Window with no canonical overlap should be random."""
    window = Window(
        symbol="BTC",
        timeframe="1h",
        start_ts=int(datetime(2017, 6, 1).timestamp() * 1000),
        end_ts=int(datetime(2017, 6, 15).timestamp() * 1000),
    )
    assert classify_window_regime(window) == "random"
```

#### UT4: Trade Regime Persistence
```python
@pytest.mark.asyncio
async def test_trade_regime_persistence(session):
    """Trades persisted should include regime from source window."""
    window = Window(..., regime="crash")
    trades = [create_test_trade(), ...]

    await persist_trades(session, trades, regime="crash", ...)

    result = await session.exec(
        select(BacktestTrade).where(BacktestTrade.regime == "crash")
    )
    assert len(result.all()) == len(trades)
```

#### IT1: End-to-End Regime Tracking
```python
async def test_backtest_regime_flow():
    """Full backtest flow should propagate regime to trades and fitness."""
    # Setup
    window = generate_test_window(regime="bull")
    agent = create_test_agent()

    # Execute
    results = await backtest_service.run_backtest([agent], [window])

    # Verify
    assert "fitness_by_regime" in results[agent.agent_id]
    assert "bull" in results[agent.agent_id]["fitness_by_regime"]
    assert results[agent.agent_id]["fitness_by_regime"]["bull"]["trades"] > 0

    # Verify trades in DB
    trades = await session.exec(
        select(BacktestTrade).where(
            and_(
                BacktestTrade.agent_id == agent.agent_id,
                BacktestTrade.regime == "bull"
            )
        )
    )
    assert len(trades.all()) > 0
```

### Code Smells to Avoid

1. **Hardcoded regime lists** - Use canonical_periods.CANONICAL_PERIODS keys instead
2. **Regime mismatch** - Ensure canonical periods, window pool, and live trading use same regime names
3. **Silent default to "unknown"** - Log when regime can't be classified for debugging
4. **Window dict vs dataclass confusion** - Fix backtest_service.py line 507 to access Window.regime field
5. **Missing regime coverage checks** - Verify pool has windows from all regime types after generation
6. **Statistical significance ignored** - Don't aggregate fitness for <5 trades per regime (already implemented at line 663)

### Security & Validation (Bandit)

1. **Validate regime strings** - Only allow whitelist: crash, blowoff, bull, bear, recovery, sideways, random
2. **Sanitize timestamps** - Ensure start_ts < end_ts to prevent negative durations
3. **Prevent SQL injection** - Use parameterized queries for regime filtering (SQLAlchemy handles this)
4. **Window duration limits** - Reject windows <1 day or >365 days to prevent abuse
5. **Regime distribution limits** - Don't allow >50% of pool to be one regime (ensures diversity)

### Type Checking (MyPy)

1. **Window.regime: str** - Ensure regime field is typed
2. **classify_window_regime() -> str** - Return type annotation
3. **persist_trades(regime: str)** - Parameter type
4. **backtest_service.py line 507** - Fix typing: window.get() → window.regime
5. **fitness_by_regime: dict[str, dict]** - JSONB typing

### Success Metrics

1. All 25,151 windows in pool have regime field populated
2. backtest_trades_unified.regime column has >1,000,000 rows populated
3. fitness_by_regime contains 6-7 regime types (not just 2)
4. Can identify top 10 agents for each regime type
5. Paper trading can match live regime to specialist agents
6. No code smells detected (bandit, mypy clean)
7. Tests: 15+ new tests, 100% passing

### Rollout Plan

1. Implement Window.regime field + classify_window_regime()
2. Update window pool generation
3. Modify backtest service integration
4. Add persist_trades regime parameter
5. Write tests (15 tests)
6. Run: pytest tests -v
7. Run: mypy src/Fast_Swarm --strict
8. Run: bandit -r src/Fast_Swarm/
9. Test migration on staging database
10. Deploy to production with database backup

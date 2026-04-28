# LIVE TRADING SPECIFICATION - REGIME TRACKING INTEGRATION

## Background

Regime tracking is now implemented in the backtesting pipeline (100% complete):
- Windows classify regime (crash, blowoff, bull, bear, recovery, sideways, random)
- Backtest trades store regime
- Agents calculate `fitness_by_regime` per regime

**Gap:** Live trading doesn't use regime fitness data or match regime to specialists.

## Specification

### Feature: Regime-Aware Live Trading

**Goal:** Enable live trading to identify current market regime and select regime-specialist agents for maximum performance.

### Acceptance Criteria

#### AC1: Regime Detection During Live Trading
```gherkin
GIVEN the market is in a live trading session
WHEN a new candle arrives for a monitored symbol
THEN the system should classify the current market regime
AND the regime should be one of: crash, blowoff, bull, bear, recovery, sideways, random
```

#### AC2: Regime Specialist Selection
```gherkin
GIVEN the current regime is detected as "bull"
WHEN selecting agents for live trading
THEN the system should prioritize agents with high `fitness_by_regime->bull->fitness`
AND only agents with >5 trades in the bull regime should be considered
```

#### AC3: Regime Fitness from Backtesting is Live
```gherkin
GIVEN an agent has backtest results
WHEN the backtest completes
THEN the agent's `fitness_by_regime` should be persisted to the database
AND all 6 regime types should be present (not just bear/mild_bull)
AND the fitness values should be queryable by API
```

#### AC4: Backtesting Records Every Regime
```gherkin
GIVEN an agent runs backtest on the window pool
WHEN the backtest windows include regimes: crash, blowoff, bull, bear, recovery, sideways
THEN each window should test the agent in that regime
AND the trades should be persisted with the regime field populated
```

#### AC5: Regime-Based Entry Signals
```gherkin
GIVEN an agent is selected for a regime
WHEN the agent's assigned patterns trigger an entry signal
THEN the system should validate the regime match
AND log the regime being used: "Using bull specialist for BULL regime"
```

#### AC6: Regime Transition Detection
```gherkin
GIVEN the market transitions from "bull" to "bear"
WHEN the regime classification changes
THEN the system should log the regime transition
AND consider replacing current agents with bear specialists
```

### Technical Requirements

#### TR1: Real-Time Regime Classification
```python
def classify_live_regime(
    symbol: str,
    timeframe: str,
    lookback_periods: int = 100  # Number of candles to analyze
) -> str:
    """
    Classify current market regime using live candle data.

    Same classification logic as backtest:
    - Crash: -50% drop within 1 week
    - Blowoff: +50%+ ATH within 1 week
    - Bull: Parabolic up, RSI > 55
    - Bear: Sustained down, RSI < 45
    - Recovery: Post-crash bounce
    - Sideways: Ranging, ADX < 25
    - Random: No clear signal

    Returns:
        "crash" | "blowoff" | "bull" | "bear" | "recovery" | "sideways" | "random"
    """
```

#### TR2: Regime Fitness Persistence
```python
# Backtest service already stores regime in backtest_trades_unified
# Fitness aggregation calculates fitness_by_regime from trade data
# Need to ensure fitness_by_regime is accessible during live trading

async def get_regime_fitness(
    session: AsyncSession,
    agent_id: str,
    regime: str
) -> dict:
    """
    Query agent's fitness for a specific regime.

    Returns:
        {
            "fitness": float,
            "sortino": float,
            "sharpe": float,
            "trades": int,
            "win_rate": float,
            "max_drawdown": float,
            "roi": float,
        }
    """
```

#### TR3: Regime-Aware Agent Selection
```python
async def select_regime_specialist(
    session: AsyncSession,
    current_regime: str,
    min_trades: int = 5,
    top_n: int = 10
) -> list[Agent]:
    """
    Select top agents for the current regime.

    Returns:
        List of agents sorted by fitness_by_regime[regime]->fitness DESC
        Only agents with >= min_trades in that regime
        Returns up to top_n agents
    """
```

#### TR4: Paper Trading Regime Integration
```python
async def paper_trading_with_regime(
    session: AsyncSession,
    agent: Agent,
    symbol: str,
    timeframe: str,
) -> dict:
    """
    Execute paper trading with regime awareness.

    1. Classify current regime
    2. Get agent's regime fitness
    3. Validate regime match (warn if mismatch)
    4. Execute trade if regime-compatible
    5. Log regime used: "Trading with bear specialist in BULL regime: RISKY"
    """
```

#### TR5: Live Trading Regime Integration
```python
async def live_trading_with_regime(
    session: AsyncSession,
    agent: Agent,
    symbol: str,
    timeframe: str,
) -> dict:
    """
    Execute live trading with regime awareness.

    1. Classify current regime every N candles
    2. If regime changes, re-evaluate agent fitness
    3. Use regime-based risk limits (more risk in bull, less in crash)
    4. Record regime with each trade
    5. Maintain regime statistics dashboard
    """
```

#### TR6: Database Schema
```sql
-- Agents table already has fitness_by_regime JSONB
-- Backtest trades already have regime field
-- Need to ensure live trades also have regime field

ALTER TABLE live_trades_unified
ADD COLUMN IF NOT EXISTS regime VARCHAR(20);

CREATE INDEX IF NOT EXISTS idx_live_trades_regime
ON live_trades_unified(regime, agent_id);

CREATE INDEX IF NOT EXISTS idx_live_trades_regime_fitness
ON live_trades_unified(regime, agent_id)
WHERE regime IS NOT NULL
AND exit_time IS NOT NULL;
```

### Edge Cases

#### EC1: No Regime Fitness for Current Regime
**Scenario:** Current regime is "bull" but agent has no bull fitness data
**Behavior:** Fall back to overall fitness, log warning
**Test:** Agent with 0 bull trades in a bull market

#### EC2: Regime Transitions Mid-Trade
**Scenario:** Regime changes while position is open
**Behavior:** Keep existing position, flag for re-evaluation on next cycle
**Test:** Bull → Bear transition with open LONG position

#### EC3: Multiple Regimes Match
**Scenario:** Market is both trending up (bull signals) AND ranging (sideways signals)
**Behavior:** Use dominant signal (>60% confidence), log ambiguity
**Test:** RSI=60 (bull) but ADX=20 (sideways)

#### EC4: New Agent Without Regime Fitness
**Scenario:** New agent spawns, hasn't run backtests yet
**Behavior:** Use overall fitness only, not regime-specific
**Test:** Newly spawned agent in any regime

#### EC5: Regime Detection Failure
**Scenario:** Insufficient data or conflicting signals
**Behavior:** Default to "random", use overall fitness, log for debugging
**Test:** First 100 candles after system restart

### Implementation Plan

1. **Real-time regime classifier** (classify_live_regime)
2. **Update backtest fitness** (ensure all 6 regimes in fitness_by_regime)
3. **Regime-aware agent selection** (select_regime_specialist)
4. **Paper trading regime integration** (paper_trading_with_regime)
5. **Live trading regime integration** (live_trading_with_regime)
6. **Database migration** (regime column/index for live trades)
7. **Regime statistics dashboard** (show regime performance by agent)
8. **Unit tests** (live regime classification, specialist selection)
9. **Integration tests** (regime-aware paper/live trading)
10. **Documentation** (regime trading strategy)

### Tests

#### UT1: Regime Classification Accuracy
```python
@pytest.mark.asyncio
async def test_classify_bull_market():
    """Bull market should classify as bull."""
    candles = generate_bull_candles(100)
    regime = classify_live_regime("BTC", "1h", candles)
    assert regime == "bull"
```

#### UT2: Regime Specialist Selection
```python
@pytest.mark.asyncio
async def test_select_bull_specialists(session, agents_with_bull_fitness):
    """Should return top bull specialists."""
    specialists = await select_regime_specialist(session, "bull")
    assert len(specialists) <= 10
    assert all(a.fitness_by_regime["bull"]["trades"] >= 5 for a in specialists)
    assert specialists[0].fitness_by_regime["bull"]["fitness"] > specialists[-1].fitness_by_regime["bull"]["fitness"]
```

#### IT1: Regime-Aware Paper Trading
```python
@pytest.mark.asyncio
async def test_paper_trading_regime_match(session, bull_agent, bull_market):
    """Should use agent and log regime match."""
    # Mock bull market classification
    result = await paper_trading_with_regime(session, bull_agent, "BTC", "1h")
    assert result["regime"] == "bull"
    assert "bull specialist" in result["logs"]
```

#### IT2: Regime Transition Handling
```python
@pytest.mark.asyncio
async def test_regime_transition_during_trade(session, agent):
    """Should keep position through regime change."""
    # Start in bull, agent enters LONG
    await paper_trading_with_regime(session, agent, "BTC", "1h")

    # Regime transitions to bear mid-trade
    # Agent should hold existing position
    # Next cycle re-evaluates for bear specialist
    pass
```

### Code Smells to Avoid

1. **Hardcoded regime lists** - Use `REGIMES` constant from canonical_periods.py
2. **Duplicate classification logic** - Share `classify_window_regime()` with live trading
3. **Silent fallback** - Log when regime fitness not found, don't silently use overall fitness
4. **Missing regime validation** - Validate regime values before database queries
5. **Race conditions** - Regime changes mid-cycle should not cause double trades

### Security & Validation (Bandit)

1. **Regime string whitelist** - Only allow: crash, blowoff, bull, bear, recovery, sideways, random
2. **Trade regime validation** - Ensure regime field is one of whitelisted values before persisting
3. **Fitness bounds checking** - Validate fitness values are reasonable (0-100 range)
4. **SQL injection prevention** - Use SQLAlchemy ORM, not raw f-strings
5. **Regime transition limits** - Rate-limit re-evaluations (max 1 per 10 seconds)

### Type Checking (MyPy)

1. `classify_live_regime() -> str` - Return type annotation
2. `select_regime_specialist() -> list[Agent]` - List type
3. `paper_trading_with_regime() -> dict` - Dict return type
4. `live_trading_with_regime() -> dict` - Dict return type
5. `get_regime_fitness() -> dict` - Dict return type

### Success Metrics

1. Regime classification accuracy >= 80% (against labeled historical data)
2. All 6 regimes have backtest fitness data for top agents
3. Paper trading uses regime-aware agent selection
4. Live trading uses regime-aware agent selection
5. Regime transitions logged and tracked
6. All trades (paper + live) have regime field populated
7. Regime statistics dashboard shows performance by regime
8. 15+ tests covering classification, selection, trading
9. No code smells detected (bandit, mypy clean)
10. Documentation complete

### Rollout Plan

1. Implement `classify_live_regime()` function
2. Update backtest fitness to ensure all 6 regimes populated
3. Implement `select_regime_specialist()` function
4. Integrate regime awareness into paper trading
5. Add live trading regime integration
6. Database migration: Add regime column/index to live_trades_unified
7. Write unit tests (15 tests)
8. Write integration tests (regime-aware trading)
9. Run: pytest tests -v
10. Run: mypy --strict && bandit -r
11. Test regime classification against historical data
12. Deploy to staging environment
13. Monitor regime accuracy in production
14. Create dashboard for regime performance
15. Enable regime-aware live trading

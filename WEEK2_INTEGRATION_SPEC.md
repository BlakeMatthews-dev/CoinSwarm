# Week 2 Integration - Backtesting & Bear Protection

**Date:** 2026-04-21
**Status:** READY FOR SPECS

---

## Backtesting Validator Integration

### File to Modify: `src/Fast_Swarm/Agents/Services/backtest_service.py`

### Validation Module: `src/Fast_Swarm/Validation/backtesting_validator.py` (229 lines, 22 tests)

### Integration Points

Based on code analysis, backtesting validator should be integrated at:

1. **Before running backtest** - Validate data integrity before simulation
2. **Before querying data** - Validate no lookahead bias
3. **Before calculating positions** - Validate position sizing consistency
4. **After backtest completes** - Validate trade persistence

---

### 1. Expected Behavior (Spec)

#### When Backtest Starts

**Given:** An agent is queued for backtesting

**When:** Backtest service initializes the backtest

**Then:**
- No lookahead bias check runs before any data queries
- All queried time ranges are strictly in the past relative to test window
- Trade window boundaries (in-sample, out-of-sample) are verified

#### When Backtest Runs

**Given:** Backtest is executing trades

**When:** Backtest service queries historical data

**Then:**
- Data integrity validation ensures continuous time series
- No gaps in price/indicator data
- No duplicate candles
- All indicators within physical bounds

#### When Backtest Calculates Positions

**Given:** Agent patterns trigger buy/sell signals

**When:** Backtest calculates position size using Kelly fraction

**Then:**
- Kelly fraction is capped at 25%
- Position sizing matches paper trading logic
- Leverage is within safe limits

#### When Backtest Completes

**Given:** Backtest simulation finishes

**When:** Backtest service persists trade results

**Then:**
- Trade persistence validation ensures no duplicate entries
- Trade order is preserved (chronological)
- All trades have required fields (entry, exit, P&L, etc.)

---

### 2. Acceptance Criteria

**AC1: Lookahead Bias Prevention**
- [ ] All data queries verify end_time < start_time_of_next_query
- [ ] No future data is accessed during backtest simulation
- [ ] Lookahead bias detection returns False for clean backtests

**AC2: Data Integrity**
- [ ] Time series continuity is verified (no gaps > expected)
- [ ] Missing data detection works (returns list of gaps)
- [ ] Duplicate candle detection prevents corruption

**AC3: Position Sizing Consistency**
- [ ] Kelly fraction is capped at 25% before position sizing
- [ ] Position sizing uses same formula as paper trading
- [ ] Leverage calculation is verified safe

**AC4: Trade Persistence**
- [ ] No duplicate trade entries in results
- [ ] Trade chronological order is preserved
- [ ] All required fields are present in persisted trades

**AC5: Backtest Window Boundaries**
- [ ] In-sample data does not leak into out-of-sample
- [ ] Window start/end times are strictly enforced
- [ ] Out-of-sample data is not used for training

---

### 3. Contracts

#### `validate_lookahead_bias_before_query(time_range: dict, window_start: datetime, window_end: datetime) -> Tuple[bool, str]`

**Contract:**
- Returns `(True, "")` if no lookahead bias detected
- Returns `(False, "reason")` if time_range extends into future

**Spec:**
- `time_range["start"]` < `window_end`
- `time_range["end"]` <= `window_end`
- No future timestamps relative to current simulation time

#### `validate_data_integrity_before_backtest(candles: list[dict]) -> Tuple[bool, str]`

**Contract:**
- Returns `(True, "")` if data is continuous and valid
- Returns `(False, "reason")` if gaps, duplicates, or missing data

**Spec:**
- Candle timestamps are sequential (within expected timeframe interval)
- No gaps > 2x expected interval
- No duplicate timestamps
- All required fields present (close, open, high, low, indicators)

#### `validate_position_sizing_before_trade(kelly_fraction: float, capital: float, price: float) -> Tuple[bool, float, str]`

**Contract:**
- Returns `(True, adjusted_kelly, "")` if validation passes
- Returns `(False, 0.0, "reason")` if validation fails

**Spec:**
- Kelly fraction is capped at 25%
- Adjusted Kelly = min(kelly_fraction, 0.25)
- Position size = capital * adjusted_kelly
- Position size is reasonable (not exceeding capital)

#### `validate_trade_persistence_after_backtest(trades: list[dict]) -> Tuple[bool, str]`

**Contract:**
- Returns `(True, "")` if trades are valid and can be persisted
- Returns `(False, "reason")` if trades have issues

**Spec:**
- No duplicate trade entries (same entry_time, same symbol)
- Trade order is chronological (sorted by entry_time)
- All required fields present (entry_time, exit_time, entry_price, exit_price, position_size, pnl)
- P&L calculation is consistent (exit_price - entry_price) * position_size

---

### 4. Edge Cases

#### Lookahead Bias Edge Cases

1. **Exact window boundary:** Query end_time == window_end
   - Expected: Valid (not lookahead, query at boundary)
   - Test: `test_query_at_window_end_valid`

2. **Query extends 1 second past window:** end_time = window_end + 1s
   - Expected: Invalid (lookahead detected)
   - Test: `test_query_1_second_past_window_lookahead_detected`

3. **Query extends 1 hour past window:** end_time = window_end + 1h
   - Expected: Invalid (significant lookahead detected)
   - Test: `test_query_1_hour_past_window_lookahead_detected`

4. **Empty time range:** No time range provided
   - Expected: Invalid (cannot verify without time range)
   - Test: `test_empty_time_range_invalid`

#### Data Integrity Edge Cases

5. **Single gap in candles:** One 1-hour gap in 4h timeframe
   - Expected: Valid (gaps within tolerance)
   - Test: `test_single_gap_within_tolerance_valid`

6. **Multiple gaps:** 3 gaps in candle series
   - Expected: Valid (gaps detected and reported)
   - Test: `test_multiple_gaps_detected_and_reported`

7. **Large gap:** 24-hour gap in 4h timeframe
   - Expected: Invalid (gap too large)
   - Test: `test_large_gap_invalid`

8. **Duplicate candles:** Two candles with same timestamp
   - Expected: Invalid (duplicate data)
   - Test: `test_duplicate_candles_invalid`

9. **Missing indicator values:** Some candles missing RSI/MACD/ADX
   - Expected: Invalid (incomplete data)
   - Test: `test_missing_indicator_values_invalid`

10. **Empty candle list:** No candles provided
   - Expected: Invalid (cannot backtest without data)
   - Test: `test_empty_candles_invalid`

#### Position Sizing Edge Cases

11. **Kelly exactly at 25%:** kelly_fraction = 0.25
   - Expected: Valid (cap not exceeded)
   - Test: `test_kelly_exactly_25_percent_valid`

12. **Kelly just over 25%:** kelly_fraction = 0.25001
   - Expected: Adjusted to 0.25, Valid
   - Test: `test_kelly_just_over_25_percent_adjusted`

13. **Kelly zero:** kelly_fraction = 0.0
   - Expected: Valid (no position)
   - Test: `test_kelly_zero_valid`

14. **Kelly negative:** kelly_fraction = -0.1
   - Expected: Invalid (negative fraction)
   - Test: `test_kelly_negative_invalid`

15. **Capital zero:** capital = 0.0
   - Expected: Invalid (cannot size position)
   - Test: `test_capital_zero_invalid`

16. **Price zero:** price = 0.0
   - Expected: Invalid (cannot calculate size)
   - Test: `test_price_zero_invalid`

#### Trade Persistence Edge Cases

17. **Duplicate trades:** Two trades with same entry_time and symbol
   - Expected: Invalid (duplicate detected)
   - Test: `test_duplicate_trades_invalid`

18. **Out-of-order trades:** Trades not sorted by entry_time
   - Expected: Valid (validation checks order, may fail if needed)
   - Test: `test_out_of_order_trades_checked`

19. **Missing entry_time:** Trade missing entry_time field
   - Expected: Invalid (required field)
   - Test: `test_missing_entry_time_invalid`

20. **Missing P&L calculation:** Trade missing P&L or has inconsistent calculation
   - Expected: Invalid (required for fitness)
   - Test: `test_missing_pnl_invalid`

21. **Zero position size:** Trade with position_size = 0
   - Expected: Invalid (no trade executed)
   - Test: `test_zero_position_size_invalid`

22. **Negative P&L:** Trade with negative absolute P&L (not from losing trade)
   - Expected: Invalid (data corruption)
   - Test: `test_negative_pnl_invalid`

#### Backtest Window Edge Cases

23. **In-sample leakage:** In-sample data used for out-of-sample validation
   - Expected: Invalid (data leakage)
   - Test: `test_in_sample_leakage_invalid`

24. **Window boundary overlap:** Overlap between in-sample and out-of-sample
   - Expected: Invalid (no overlap allowed)
   - Test: `test_window_overlap_invalid`

25. **Empty out-of-sample:** No out-of-sample data provided
   - Expected: Invalid (need validation data)
   - Test: `test_empty_out_of_sample_invalid`

---

### 5. Test Plan (Happy Path + Edge Cases)

#### Happy Path Tests (5 tests)

```python
# 1. Valid backtest with no lookahead bias
def test_backtest_no_lookahead_bias_valid()

# 2. Valid data with continuous candles
def test_backtest_data_continuous_valid()

# 3. Valid Kelly fraction (under 25%)
def test_backtest_kelly_fraction_valid()

# 4. Valid trade persistence (no duplicates)
def test_backtest_trades_persisted_valid()

# 5. Full backtest flow (all validations pass)
def test_full_backtest_flow_valid()
```

#### Lookahead Bias Tests (4 tests)

```python
def test_query_at_window_end_valid()
def test_query_1_second_past_window_lookahead_detected()
def test_query_1_hour_past_window_lookahead_detected()
def test_empty_time_range_invalid()
```

#### Data Integrity Tests (6 tests)

```python
def test_single_gap_within_tolerance_valid()
def test_multiple_gaps_detected_and_reported()
def test_large_gap_invalid()
def test_duplicate_candles_invalid()
def test_missing_indicator_values_invalid()
def test_empty_candles_invalid()
```

#### Position Sizing Tests (6 tests)

```python
def test_kelly_exactly_25_percent_valid()
def test_kelly_just_over_25_percent_adjusted()
def test_kelly_zero_valid()
def test_kelly_negative_invalid()
def test_capital_zero_invalid()
def test_price_zero_invalid()
```

#### Trade Persistence Tests (5 tests)

```python
def test_duplicate_trades_invalid()
def test_out_of_order_trades_checked()
def test_missing_entry_time_invalid()
def test_missing_pnl_invalid()
def test_zero_position_size_invalid()
```

#### Backtest Window Tests (2 tests)

```python
def test_in_sample_leakage_invalid()
def test_window_overlap_invalid()
def test_empty_out_of_sample_invalid()
```

**Total Tests:** 5 (happy path) + 4 (lookahead) + 6 (data integrity) + 6 (position sizing) + 5 (trade persistence) + 2 (window) = **28 tests**

---

## Bear Protection (Motion Derivatives) Integration

### File to Modify: `src/Fast_Swarm/Infrastructure/Services/motion_derivative_service.py`

### Validation Module: `src/Fast_Swarm/Validation/bear_protection_validator.py` (203 lines, 32 tests)

### Integration Point

After `compute_derivatives()` returns result (lines 133-139 in motion_derivative_service.py), validate before returning.

---

### 1. Expected Behavior (Spec)

#### When Motion Derivatives Computed

**Given:** Historical candle data is available

**When:** Derivatives are computed (velocity, acceleration, jerk)

**Then:**
- All z-scores are within reasonable bounds [-5, 5]
- No NaN or Infinity values in results
- Defensive trigger calculation is correct

#### When Defensive Trigger Calculated

**Given:** Acceleration and ADX jerk z-scores are computed

**When:** `defensive_trigger` is calculated

**Then:**
- Trigger is 1 if `acc_z < -1.5 AND adx_jerk_z < -0.5`
- Trigger is 0 otherwise (any condition fails)
- Logic matches `bear_protection_service.py` expectations

---

### 2. Acceptance Criteria

**AC1: Z-Score Bounds**
- [ ] All z-scores are within [-5, 5] range
- [ ] NaN values are rejected
- [ ] Infinity values are rejected

**AC2: Defensive Trigger Calculation**
- [ ] Trigger is 1 when both conditions met
- [ ] Trigger is 0 when any condition fails
- [ ] Logic matches thresholds exactly

**AC3: Derivative Calculation Correctness**
- [ ] Velocity is computed correctly (price difference)
- [ ] Acceleration is computed correctly (velocity difference)
- [ ] Jerk is computed correctly (acceleration difference)
- [ ] Z-scores are computed correctly (mean/std)

**AC4: Edge Case Handling**
- [ ] Insufficient data ( < 21 candles) returns empty result
- [ ] None values in history are handled gracefully
- [ ] Empty history returns empty result

---

### 3. Contracts

#### `validate_derivatives_before_return(result: dict) -> Tuple[bool, dict, str]`

**Contract:**
- Returns `(True, adjusted_result, "")` if validation passes
- Returns `(False, {}, "reason")` if validation fails

**Spec:**
- All z-scores in [-5, 5] range
- No NaN or Infinity in result
- Defensive trigger calculation is correct
- Returns adjusted result (same as input if valid, empty dict if invalid)

#### `validate_defensive_trigger_calculation(acc_z: float, adx_jerk_z: float, defensive_trigger: int) -> Tuple[bool, str]`

**Contract:**
- Returns `(True, "")` if calculation is correct
- Returns `(False, "reason")` if calculation is incorrect

**Spec:**
- Defensive trigger = 1 if `acc_z < -1.5 AND adx_jerk_z < -0.5`
- Defensive trigger = 0 otherwise
- Thresholds are strict (<, not <=)

---

### 4. Edge Cases

#### Z-Score Bounds Edge Cases

1. **Z-score exactly at bounds:** z = 5.0 or z = -5.0
   - Expected: Valid (at exact boundary)
   - Test: `test_zscore_at_exact_bounds_valid`

2. **Z-score just over bounds:** z = 5.01 or z = -5.01
   - Expected: Invalid (exceeds bounds)
   - Test: `test_zscore_just_over_bounds_invalid`

3. **NaN z-score:** z = NaN
   - Expected: Invalid (invalid value)
   - Test: `test_zscore_nan_invalid`

4. **Infinity z-score:** z = Infinity or z = -Infinity
   - Expected: Invalid (invalid value)
   - Test: `test_zscore_infinity_invalid`

#### Defensive Trigger Edge Cases

5. **Both conditions met:** acc_z = -2.0, adx_jerk_z = -1.0
   - Expected: Trigger = 1 (defensive mode)
   - Test: `test_both_conditions_met_trigger_is_1`

6. **Only acceleration condition met:** acc_z = -2.0, adx_jerk_z = 0.0
   - Expected: Trigger = 0 (jerk condition fails)
   - Test: `test_only_acceleration_met_trigger_is_0`

7. **Only jerk condition met:** acc_z = 0.0, adx_jerk_z = -1.0
   - Expected: Trigger = 0 (acceleration condition fails)
   - Test: `test_only_jerk_met_trigger_is_0`

8. **Neither condition met:** acc_z = 0.0, adx_jerk_z = 0.0
   - Expected: Trigger = 0 (no conditions met)
   - Test: `test_neither_condition_met_trigger_is_0`

9. **At exact thresholds:** acc_z = -1.5, adx_jerk_z = -0.5
   - Expected: Trigger = 0 (strict <, not <=)
   - Test: `test_at_exact_thresholds_trigger_is_0`

10. **Just over thresholds:** acc_z = -1.51, adx_jerk_z = -0.51
   - Expected: Trigger = 1 (meets strict <)
   - Test: `test_just_over_thresholds_trigger_is_1`

#### Derivative Calculation Edge Cases

11. **Insufficient history:** < 21 candles available
   - Expected: Empty result (cannot compute z-scores)
   - Test: `test_insufficient_history_returns_empty`

12. **None values in history:** Some candles have None values
   - Expected: Result without None values (gracefully handled)
   - Test: `test_none_values_handled_gracefully`

13. **Empty history:** No candle history provided
   - Expected: Empty result (cannot compute derivatives)
   - Test: `test_empty_history_returns_empty`

#### Integration Edge Cases

14. **Validation failure on motion data:** Invalid derivatives detected
   - Expected: Motion derivative function returns empty result
   - Test: `test_invalid_derivatives_returns_empty`

15. **Defensive trigger validation failure:** Trigger calculation is incorrect
   - Expected: Motion derivative function logs error, returns empty result
   - Test: `test_defensive_trigger_validation_failure`

---

### 5. Test Plan (Happy Path + Edge Cases)

#### Happy Path Tests (3 tests)

```python
# 1. Valid derivatives with no issues
def test_valid_derivatives_calculated()

# 2. Valid defensive trigger calculation
def test_valid_defensive_trigger_calculated()

# 3. Full derivatives computation flow
def test_full_derivatives_flow_valid()
```

#### Z-Score Bounds Tests (4 tests)

```python
def test_zscore_at_exact_bounds_valid()
def test_zscore_just_over_bounds_invalid()
def test_zscore_nan_invalid()
def test_zscore_infinity_invalid()
```

#### Defensive Trigger Tests (6 tests)

```python
def test_both_conditions_met_trigger_is_1()
def test_only_acceleration_met_trigger_is_0()
def test_only_jerk_met_trigger_is_0()
def test_neither_condition_met_trigger_is_0()
def test_at_exact_thresholds_trigger_is_0()
def test_just_over_thresholds_trigger_is_1()
```

#### Derivative Calculation Tests (3 tests)

```python
def test_insufficient_history_returns_empty()
def test_none_values_handled_gracefully()
def test_empty_history_returns_empty()
```

#### Integration Tests (2 tests)

```python
def test_invalid_derivatives_returns_empty()
def test_defensive_trigger_validation_failure()
```

**Total Tests:** 3 (happy path) + 4 (z-score) + 6 (defensive trigger) + 3 (calculation) + 2 (integration) = **18 tests**

---

## Summary

**Backtesting Integration:**
- 28 tests planned
- 4 contracts defined
- 25 edge cases
- 5 happy path tests
- Integration points: 4 locations in backtest_service.py

**Bear Protection Integration:**
- 18 tests planned
- 2 contracts defined
- 12 edge cases
- 3 happy path tests
- Integration points: 1 location in motion_derivative_service.py (line 138)

**Total Week 2 Tests:** 28 + 18 = **46 tests**

**Previous Tests:**
- Week 1: 50 tests
- Week 2 validators: 54 tests
- Week 3 promotion: 20 tests

**New Total:** 50 + 54 + 20 + 46 = **170 tests**

---

**Ready to proceed with implementation?**

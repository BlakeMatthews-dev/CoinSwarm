"""
Soundness test: lookahead bias regression on calculate_indicators_fast.

DR 2026-04-09 (Step 24): the indicator enrichment pipeline computes ~30
features via rolling/EWM/shift operations. Any function that accidentally
uses FUTURE bars to compute the value at row T introduces lookahead bias —
backtests look great, live trading immediately disappoints.

Strategy: compute indicators on (a) the first N rows of a synthetic series,
and (b) the full series of 2N rows. For each row in the first half, the
indicator value should be IDENTICAL between (a) and (b). If a function
uses future data, the second pass — which has access to bars N..2N — will
produce DIFFERENT values for early rows because the future data leaked
backward into the computation.

This is a structural regression test, not a per-indicator unit test. It
catches the broad class of "this function silently looks at future data"
bugs without needing to inspect each formula.

Skip clauses:
- Indicators that LEGITIMATELY change as more data accumulates because
  they use cumulative-from-start (e.g. OBV) — these depend on full history,
  but only PAST history, so the values for row T must be the same whether
  the data ends at T or 2T. OBV passes this test.
- Indicators with NaN-tail behavior (rolling windows that haven't filled)
  are compared with NaN-equality.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def synthetic_ohlcv() -> pd.DataFrame:
    """
    Build a deterministic OHLCV series long enough to exercise every
    rolling window in calculate_indicators_fast. The longest window in
    the function is the SMA_200, so we need 400+ rows minimum.
    """
    n = 500
    rng = np.random.default_rng(seed=42)
    base_price = 100.0
    # Random walk with mild drift, deterministic via the seed
    returns = rng.normal(0.0005, 0.01, n)
    closes = base_price * np.cumprod(1 + returns)

    highs = closes * (1 + np.abs(rng.normal(0, 0.005, n)))
    lows = closes * (1 - np.abs(rng.normal(0, 0.005, n)))
    opens = np.roll(closes, 1)
    opens[0] = base_price
    volumes = rng.uniform(1000, 10000, n)

    return pd.DataFrame(
        {
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": volumes,
        }
    )


def _series_equal(left: pd.Series, right: pd.Series, tol: float = 1e-9) -> bool:
    """Element-wise equality with NaN-equality and float tolerance."""
    if len(left) != len(right):
        return False
    for a, b in zip(left.values, right.values):
        a_nan = isinstance(a, float) and math.isnan(a)
        b_nan = isinstance(b, float) and math.isnan(b)
        if a_nan and b_nan:
            continue
        if a_nan or b_nan:
            return False
        if abs(float(a) - float(b)) > tol:
            return False
    return True


@pytest.mark.soundness
def test_calculate_indicators_fast_no_lookahead(synthetic_ohlcv: pd.DataFrame):
    """
    Compute indicators on the first 250 rows vs. the full 500 rows. Every
    column's first-250 values must match between the two passes.
    """
    from Fast_Swarm.Infrastructure.Services.indicator_calculation_service import (
        calculate_indicators_fast,
    )

    full_df = synthetic_ohlcv.copy()
    half_df = synthetic_ohlcv.iloc[:250].copy()

    full_enriched = calculate_indicators_fast(full_df, verbose=False)
    half_enriched = calculate_indicators_fast(half_df, verbose=False)

    # Compare every indicator column that exists in both outputs.
    indicator_cols = [
        c for c in full_enriched.columns
        if c not in {"open", "high", "low", "close", "volume"}
        and c in half_enriched.columns
    ]
    assert indicator_cols, "calculate_indicators_fast produced no indicator columns"

    failures = []
    for col in indicator_cols:
        full_vals = full_enriched[col].iloc[:250].reset_index(drop=True)
        half_vals = half_enriched[col].reset_index(drop=True)
        if not _series_equal(full_vals, half_vals):
            # Find the first divergent row to make failures actionable
            first_diff = None
            for i, (a, b) in enumerate(zip(full_vals.values, half_vals.values)):
                a_nan = isinstance(a, float) and math.isnan(a)
                b_nan = isinstance(b, float) and math.isnan(b)
                if a_nan and b_nan:
                    continue
                if a_nan != b_nan or abs(float(a) - float(b)) > 1e-9:
                    first_diff = (i, a, b)
                    break
            failures.append((col, first_diff))

    if failures:
        msg = "Lookahead bias detected in calculate_indicators_fast:\n"
        for col, diff in failures:
            if diff:
                i, a, b = diff
                msg += f"  - {col}: row {i} differs (full={a!r}, half={b!r})\n"
            else:
                msg += f"  - {col}: differs but no point-divergence found\n"
        pytest.fail(msg)

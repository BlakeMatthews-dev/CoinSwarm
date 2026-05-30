"""
P3+P4: shared regime taxonomy + benchmark helpers.

Both agent-backtest paths (backtest_agents API path and the orchestrator's
backtest_agent_on_windows) now classify regime from the window benchmark via
ONE shared helper, so fitness_by_regime uses a single taxonomy and the scalar
sortino / per-regime fitness can no longer come from divergent labellings.
"""

import pandas as pd
import pytest

from Fast_Swarm.Agents.Services.backtest_service import (
    aggregate_regime_alpha,
    build_fitness_by_regime,
    classify_window_regime,
    compute_window_benchmark_pct,
)


# ----------------------------------------------- per-regime alpha aggregation
def test_aggregate_regime_alpha_means_per_regime():
    pairs = [("bull", 10.0), ("bull", 20.0), ("bear", -4.0), ("sideways", 2.0)]
    got = aggregate_regime_alpha(pairs)
    assert got["bull"] == pytest.approx(15.0)
    assert got["bear"] == pytest.approx(-4.0)
    assert got["sideways"] == pytest.approx(2.0)


def test_aggregate_regime_alpha_empty():
    assert aggregate_regime_alpha([]) == {}


def test_aggregate_regime_alpha_skips_none():
    got = aggregate_regime_alpha([("bull", None), ("bull", 5.0), ("", 9.0)])
    assert got == {"bull": pytest.approx(5.0)}


# --------------------------------------------------- per-regime aggregation
def _w(regime, trades, fitness, **over):
    base = {
        "regime": regime,
        "trades": trades,
        "fitness": fitness,
        "win_rate": 0.5,
        "sharpe": 1.0,
        "sortino": 1.0,
        "calmar": 1.0,
        "max_drawdown": 10.0,
        "roi": 5.0,
    }
    base.update(over)
    return base


def test_fitness_by_regime_groups_and_trade_weights():
    # two bull windows (3 + 7 trades) -> trade-weighted fitness
    wm = [_w("bull", 3, 30.0), _w("bull", 7, 100.0), _w("bear", 6, 40.0)]
    fbr = build_fitness_by_regime(wm)
    assert set(fbr) == {"bull", "bear"}
    assert fbr["bull"]["trades"] == 10
    # (30*3 + 100*7)/10 = 79
    assert fbr["bull"]["fitness"] == pytest.approx(79.0)


def test_regime_below_min_trades_excluded():
    # bull has only 4 trades (< default 5) -> dropped
    fbr = build_fitness_by_regime([_w("bull", 4, 90.0), _w("bear", 5, 50.0)])
    assert "bull" not in fbr
    assert "bear" in fbr


def test_tolerates_max_drawdown_pct_key():
    # orchestrator-path windows use 'max_drawdown_pct'; helper must accept it
    w = _w("sideways", 6, 60.0)
    del w["max_drawdown"]
    w["max_drawdown_pct"] = 12.0
    fbr = build_fitness_by_regime([w])
    assert fbr["sideways"]["max_drawdown"] == 12.0


def test_no_random_key_from_canonical_windows():
    fbr = build_fitness_by_regime([_w("bull", 6, 60.0), _w("sideways", 6, 50.0)])
    assert "random" not in fbr


# ------------------------------------------------------------- regime taxonomy
@pytest.mark.parametrize(
    "benchmark_pct,expected",
    [
        (40.0, "bull"),
        (15.0001, "bull"),
        (15.0, "mild_bull"),  # boundary: > 15 is bull, == 15 is mild_bull
        (8.0, "mild_bull"),
        (3.0, "sideways"),  # == 3 is sideways
        (0.0, "sideways"),
        (-3.0, "mild_bear"),  # == -3 is mild_bear
        (-10.0, "mild_bear"),
        (-15.0, "bear"),  # == -15 is bear
        (-40.0, "bear"),
    ],
)
def test_classify_window_regime_boundaries(benchmark_pct, expected):
    assert classify_window_regime(benchmark_pct) == expected


def test_regime_is_one_of_canonical_set():
    canonical = {"bull", "mild_bull", "sideways", "mild_bear", "bear"}
    for b in (-100, -14, -2, 2, 14, 100):
        assert classify_window_regime(float(b)) in canonical
    # "random" must never be produced (that was the bug)
    assert classify_window_regime(0.0) != "random"


# ----------------------------------------------------------------- benchmark
def _candles(closes, start=1000):
    return pd.DataFrame({"timestamp": [start + i for i in range(len(closes))], "close": closes})


def test_benchmark_is_buy_and_hold_pct():
    df = _candles([100.0, 110.0])  # +10%
    assert compute_window_benchmark_pct(df, 1000, 1001) == pytest.approx(10.0)


def test_benchmark_negative_move():
    df = _candles([200.0, 150.0])  # -25%
    assert compute_window_benchmark_pct(df, 1000, 1001) == pytest.approx(-25.0)


def test_benchmark_slices_to_window():
    # close jumps outside the [start,end] window must be ignored.
    df = _candles([100.0, 100.0, 120.0, 999.0], start=1000)  # ts 1000..1003
    # window 1000..1002 -> first 100, last 120 -> +20%
    assert compute_window_benchmark_pct(df, 1000, 1002) == pytest.approx(20.0)


@pytest.mark.parametrize(
    "df,s,e",
    [
        (None, 0, 1),
        (_candles([100.0]), 1000, 1000),  # single candle
        (_candles([0.0, 50.0]), 1000, 1001),  # first close non-positive
        (_candles([100.0, 110.0]), 5000, 6000),  # window selects nothing
    ],
)
def test_benchmark_defensive_zero(df, s, e):
    assert compute_window_benchmark_pct(df, s, e) == 0.0

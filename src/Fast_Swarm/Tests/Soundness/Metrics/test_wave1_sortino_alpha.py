"""
Wave 1 Soundness Tests: Sortino + Alpha correctness after audit fix.

These tests validate that the pattern_backtest.py metrics calculations
use the correct formulas after the DR 2026-04-30 audit remediation.
"""

import math

import numpy as np
import pytest

from Fast_Swarm.utilities.pattern_backtest import calculate_metrics_for_trades


def _make_trades(pnls):
    return [{"pnl_pct": p} for p in pnls]


def _old_sortino(pnls, avg_pnl):
    """Reference: the WRONG formula that was in production before fix."""
    downside = [p for p in pnls if p < 0]
    if not downside:
        return 10.0
    downside_std = float(np.std(downside))
    if downside_std == 0:
        return 10.0
    raw = avg_pnl / downside_std
    return max(-10.0, min(10.0, raw))


def _correct_sortino(pnls, avg_pnl):
    """Reference: the CORRECT formula (standard downside deviation)."""
    n = len(pnls)
    if n == 0:
        return 0.0
    downside_sq = sum((min(p, 0.0)) ** 2 for p in pnls) / n
    if downside_sq == 0:
        return 10.0 if avg_pnl > 0 else 0.0
    downside_std = downside_sq**0.5
    raw = avg_pnl / downside_std
    return max(-10.0, min(10.0, raw))


class TestSortinoFormulaCorrectness:
    """CONTRACT: Sortino uses standard downside deviation sqrt(sum(min(r,0)^2)/n) over ALL returns."""

    def test_standard_downside_deviation_mixed_returns(self):
        pnls = [0.02, -0.01, 0.03, -0.02, 0.01, 0.04, -0.005]
        trades = _make_trades(pnls)
        avg_pnl = sum(pnls) / len(pnls)

        result = calculate_metrics_for_trades(
            trades=trades,
            benchmark_return_pct=0.0,
            window_days=30,
        )

        expected = _correct_sortino(pnls, avg_pnl)
        assert abs(result["sortino_ratio"] - expected) < 0.01, (
            f"Sortino {result['sortino_ratio']} != expected {expected}"
        )

    def test_all_positive_returns_capped(self):
        pnls = [0.01, 0.02, 0.03, 0.04]
        trades = _make_trades(pnls)

        result = calculate_metrics_for_trades(
            trades=trades,
            benchmark_return_pct=0.0,
            window_days=30,
        )
        assert result["sortino_ratio"] == 10.0

    def test_all_negative_returns_negative_sortino(self):
        pnls = [-0.01, -0.02, -0.03]
        trades = _make_trades(pnls)

        result = calculate_metrics_for_trades(
            trades=trades,
            benchmark_return_pct=0.0,
            window_days=30,
        )
        assert result["sortino_ratio"] < 0

    def test_80pct_win_rate_lower_than_old_formula(self):
        pnls = [1.0] * 80 + [-1.0] * 20
        trades = _make_trades(pnls)
        avg_pnl = sum(pnls) / len(pnls)

        result = calculate_metrics_for_trades(
            trades=trades,
            benchmark_return_pct=0.0,
            window_days=30,
        )

        old_result = _old_sortino(pnls, avg_pnl)
        new_result = result["sortino_ratio"]

        assert new_result < old_result * 0.7, f"New Sortino {new_result} should be >= 30% lower than old {old_result}"

    def test_zero_pnl_returns_zero(self):
        pnls = [0.0, 0.0, 0.0]
        trades = _make_trades(pnls)

        result = calculate_metrics_for_trades(
            trades=trades,
            benchmark_return_pct=0.0,
            window_days=30,
        )
        assert result["sortino_ratio"] == 0.0

    def test_no_annualization(self):
        pnls = [0.01, -0.01, 0.02]
        trades = _make_trades(pnls)
        avg_pnl = sum(pnls) / len(pnls)

        result = calculate_metrics_for_trades(
            trades=trades,
            benchmark_return_pct=0.0,
            window_days=30,
        )

        expected_raw = _correct_sortino(pnls, avg_pnl)
        assert abs(result["sortino_ratio"] - expected_raw) < 0.01

        annualized_wrong = expected_raw * math.sqrt(252)
        assert abs(result["sortino_ratio"] - annualized_wrong) > 1.0, "Sortino should NOT be annualized with sqrt(252)"

    def test_bounded_minus_10_to_10(self):
        pnls = [0.5] * 100 + [-0.001] * 1
        trades = _make_trades(pnls)

        result = calculate_metrics_for_trades(
            trades=trades,
            benchmark_return_pct=0.0,
            window_days=30,
        )
        assert -10.0 <= result["sortino_ratio"] <= 10.0


class TestAlphaCompoundAnnualization:
    """CONTRACT: Alpha uses compound annualization (1+r)^(365/days)-1, not linear scaling."""

    def test_365_day_window_raw_difference(self):
        trades = [{"pnl_pct": 10.0}]
        result = calculate_metrics_for_trades(
            trades=trades,
            benchmark_return_pct=5.0,
            window_days=365,
        )

        assert abs(result["alpha_pct"] - 5.0) < 0.2, f"365-day alpha {result['alpha_pct']} should be ~5.0"

    def test_30_day_compound_annualization(self):
        strat_return = 5.0
        bench_return = 2.0
        window_days = 30

        trades = [{"pnl_pct": strat_return}]
        result = calculate_metrics_for_trades(
            trades=trades,
            benchmark_return_pct=bench_return,
            window_days=window_days,
        )

        annual_factor = 365.0 / window_days
        expected_alpha = (
            ((1.0 + strat_return / 100.0) ** annual_factor - 1.0)
            - ((1.0 + bench_return / 100.0) ** annual_factor - 1.0)
        ) * 100.0
        expected_alpha = max(-100.0, min(100.0, expected_alpha))

        assert abs(result["alpha_pct"] - expected_alpha) < 0.2, (
            f"Alpha {result['alpha_pct']} != compound expected {expected_alpha}"
        )

    def test_linear_not_used(self):
        strat_return = 5.0
        bench_return = 2.0
        window_days = 30

        trades = [{"pnl_pct": strat_return}]
        result = calculate_metrics_for_trades(
            trades=trades,
            benchmark_return_pct=bench_return,
            window_days=window_days,
        )

        linear_alpha = (strat_return * 365.0 / window_days) - (bench_return * 365.0 / window_days)
        assert abs(result["alpha_pct"] - linear_alpha) > 1.0, (
            f"Alpha {result['alpha_pct']} should NOT match linear {linear_alpha}"
        )

    def test_negative_returns_negative_alpha(self):
        trades = [{"pnl_pct": -10.0}]
        result = calculate_metrics_for_trades(
            trades=trades,
            benchmark_return_pct=-5.0,
            window_days=7,
        )
        assert result["alpha_pct"] < 0

    def test_alpha_bounded(self):
        trades = [{"pnl_pct": 500.0}]
        result = calculate_metrics_for_trades(
            trades=trades,
            benchmark_return_pct=-50.0,
            window_days=1,
        )
        assert -100.0 <= result["alpha_pct"] <= 100.0

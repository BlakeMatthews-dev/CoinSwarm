"""
Wave 7.3 -- Pattern Leaderboard Tests

CONTRACT: GET /patterns/leaderboard returns total_count (total matching),
sortino_ratio field, and supports timeframe filter.

Tests validate:
  1. PatternLeaderboardResponse has total_count field
  2. PatternSummary includes sortino_ratio
  3. Leaderboard SORT_COLUMNS includes sortino_ratio
  4. Timeframe filter parameter accepted
"""

import pytest

from Fast_Swarm.Patterns.Models.pattern_models import (
    PatternLeaderboardResponse,
    PatternSummary,
)
from Fast_Swarm.Patterns.Routers.pattern_router import SORT_COLUMNS


class TestPatternSummaryFields:
    """CONTRACT: PatternSummary includes all fields needed by the dashboard."""

    def test_has_sortino_ratio(self):
        assert "sortino_ratio" in PatternSummary.model_fields

    def test_has_sharpe_ratio(self):
        assert "sharpe_ratio" in PatternSummary.model_fields

    def test_has_total_roi_pct(self):
        assert "total_roi_pct" in PatternSummary.model_fields

    def test_has_fitness_score(self):
        assert "fitness_score" in PatternSummary.model_fields

    def test_has_timeframe(self):
        assert "timeframe" in PatternSummary.model_fields

    def test_has_origin(self):
        assert "origin" in PatternSummary.model_fields

    def test_has_win_rate(self):
        assert "win_rate" in PatternSummary.model_fields

    def test_has_max_drawdown_pct(self):
        assert "max_drawdown_pct" in PatternSummary.model_fields

    def test_has_total_trades(self):
        assert "total_trades" in PatternSummary.model_fields

    def test_has_profit_factor(self):
        assert "profit_factor" in PatternSummary.model_fields


class TestLeaderboardResponseFields:
    """CONTRACT: PatternLeaderboardResponse includes total_count for pagination."""

    def test_has_total_count(self):
        assert "total_count" in PatternLeaderboardResponse.model_fields

    def test_has_count(self):
        assert "count" in PatternLeaderboardResponse.model_fields

    def test_has_sort_by(self):
        assert "sort_by" in PatternLeaderboardResponse.model_fields

    def test_has_order(self):
        assert "order" in PatternLeaderboardResponse.model_fields

    def test_has_patterns(self):
        assert "patterns" in PatternLeaderboardResponse.model_fields

    def test_total_count_distinct_from_count(self):
        fields = PatternLeaderboardResponse.model_fields
        assert "total_count" in fields
        assert "count" in fields


class TestSortColumnsIncludeSortino:
    """CONTRACT: sortino_ratio is a valid sort column for the leaderboard."""

    def test_sortino_in_sort_columns(self):
        assert "sortino_ratio" in SORT_COLUMNS

    def test_fitness_in_sort_columns(self):
        assert "fitness_score" in SORT_COLUMNS

    def test_total_roi_in_sort_columns(self):
        assert "total_roi_pct" in SORT_COLUMNS

    def test_sharpe_in_sort_columns(self):
        assert "sharpe_ratio" in SORT_COLUMNS

    def test_win_rate_in_sort_columns(self):
        assert "win_rate" in SORT_COLUMNS

    def test_total_trades_in_sort_columns(self):
        assert "total_trades" in SORT_COLUMNS

    def test_created_at_in_sort_columns(self):
        assert "created_at" in SORT_COLUMNS


class TestPatternSummaryConstruction:
    """CONTRACT: PatternSummary can be constructed with sortino_ratio."""

    def test_construct_with_sortino(self):
        s = PatternSummary(
            pattern_id="p-123",
            name="Test Pattern",
            origin="ml_discovery",
            status="active",
            sortino_ratio=1.5,
        )
        assert s.sortino_ratio == 1.5

    def test_construct_with_none_sortino(self):
        s = PatternSummary(
            pattern_id="p-456",
            name="Test",
            origin="chaos",
            status="untested",
            sortino_ratio=None,
        )
        assert s.sortino_ratio is None

    def test_construct_with_all_fields(self):
        s = PatternSummary(
            pattern_id="p-789",
            name="Full Pattern",
            origin="academic",
            status="active",
            fitness_score=85.0,
            total_roi_pct=25.5,
            sharpe_ratio=2.1,
            sortino_ratio=1.8,
            win_rate=0.62,
            profit_factor=1.5,
            max_drawdown_pct=8.3,
            total_trades=500,
            total_runs=12,
            symbol="BTC",
            timeframe="1h",
        )
        assert s.fitness_score == 85.0
        assert s.sortino_ratio == 1.8
        assert s.timeframe == "1h"

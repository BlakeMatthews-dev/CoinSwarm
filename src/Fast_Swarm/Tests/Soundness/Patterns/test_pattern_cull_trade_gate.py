"""
Soundness tests: pattern culling trade-count gate.

Validates that patterns with insufficient lifetime trades are immune from
culling regardless of fitness rank or sit-out credit.

AC: 1.1 - 1.8 from docs/PROFITABILITY_SPECS.md
"""

import os
import pytest
import pytest_asyncio
from decimal import Decimal
from unittest.mock import AsyncMock, MagicMock, patch

from sqlmodel.ext.asyncio.session import AsyncSession

from Fast_Swarm.Patterns.Services.cull_service import (
    PatternCullService,
    ADAPTIVE_CULL_MIN_RUNS,
    ADAPTIVE_CULL_FLOOR,
    compute_adaptive_cull_percentile,
)
from Fast_Swarm.Patterns.Models.pattern_models import Pattern


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_pattern(
    pattern_id: str,
    fitness: float,
    total_runs: int,
    total_trades: int,
    is_active: bool = True,
) -> Pattern:
    p = Pattern(
        pattern_id=pattern_id,
        name=f"Pattern {pattern_id}",
        is_active=is_active,
        status="active",
        fitness_score=Decimal(str(fitness)),
        total_runs=total_runs,
        total_trades=total_trades,
        peak_fitness=fitness,
        tier=2,
    )
    return p


# ---------------------------------------------------------------------------
# Unit tests — compute_adaptive_cull_percentile
# ---------------------------------------------------------------------------

class TestAdaptiveCullCurve:
    """Validate piecewise linear cull rate curve."""

    def test_below_floor_returns_zero(self):
        assert compute_adaptive_cull_percentile(100) == 0.0
        assert compute_adaptive_cull_percentile(150) == 0.0

    def test_at_low_anchor_returns_low_pct(self):
        pct = compute_adaptive_cull_percentile(500)
        assert abs(pct - 0.10) < 0.001

    def test_at_high_anchor_returns_high_pct(self):
        pct = compute_adaptive_cull_percentile(1000)
        assert abs(pct - 0.30) < 0.001

    def test_above_high_anchor_capped(self):
        assert compute_adaptive_cull_percentile(5000) == 0.30

    def test_midpoint_between_anchors_is_interpolated(self):
        # Midpoint between 500 and 1000 should be ~20%
        pct = compute_adaptive_cull_percentile(750)
        assert 0.19 < pct < 0.21


# ---------------------------------------------------------------------------
# Unit tests — cull_patterns with min_total_trades
# ---------------------------------------------------------------------------

class TestCullPatternsTradeGate:
    """
    cull_patterns() must not cull patterns below the trade-count threshold.
    Uses mocked session to avoid DB dependency.
    """

    def _make_session_with_patterns(self, patterns: list[Pattern]) -> AsyncSession:
        session = AsyncMock(spec=AsyncSession)
        mock_result = MagicMock()
        mock_result.all.return_value = patterns
        session.exec = AsyncMock(return_value=mock_result)
        session.add = MagicMock()
        session.commit = AsyncMock()
        return session

    @pytest.mark.asyncio
    async def test_zero_trade_pattern_immune_from_cull(self):
        """AC-1.1: total_trades=0 is immune."""
        patterns = [
            make_pattern("good-1", fitness=80, total_runs=10, total_trades=50),
            make_pattern("good-2", fitness=70, total_runs=10, total_trades=30),
            make_pattern("zero-trade", fitness=15, total_runs=8, total_trades=0),
        ]
        session = self._make_session_with_patterns(patterns)
        svc = PatternCullService()

        result = await svc.cull_patterns(
            session,
            cull_percentile=0.5,
            min_population=0,
            min_total_runs=0,
            min_total_trades=20,
        )

        culled = result["culled_ids"]
        assert "zero-trade" not in culled

    @pytest.mark.asyncio
    async def test_pattern_with_19_trades_immune(self):
        """AC-1.2: total_trades=19 (below threshold=20) is immune."""
        patterns = [
            make_pattern("elite", fitness=90, total_runs=20, total_trades=100),
            make_pattern("borderline", fitness=20, total_runs=10, total_trades=19),
        ]
        session = self._make_session_with_patterns(patterns)
        svc = PatternCullService()

        result = await svc.cull_patterns(
            session,
            cull_percentile=0.5,
            min_population=0,
            min_total_runs=0,
            min_total_trades=20,
        )

        assert "borderline" not in result["culled_ids"]

    @pytest.mark.asyncio
    async def test_pattern_with_20_trades_is_eligible(self):
        """AC-1.3: total_trades=20 (at threshold) is eligible."""
        patterns = [
            make_pattern("strong", fitness=80, total_runs=10, total_trades=50),
            make_pattern("weak", fitness=10, total_runs=10, total_trades=20),
        ]
        session = self._make_session_with_patterns(patterns)
        svc = PatternCullService()

        result = await svc.cull_patterns(
            session,
            cull_percentile=0.5,
            min_population=0,
            min_total_runs=0,
            min_total_trades=20,
        )

        assert "weak" in result["culled_ids"]

    @pytest.mark.asyncio
    async def test_immune_patterns_counted_in_total_for_percentage(self):
        """AC-1.4: immune patterns still count toward total_active."""
        # 10 patterns, 5 below trade threshold, cull 30% = 3
        patterns = (
            [make_pattern(f"immune-{i}", fitness=i*5, total_runs=5, total_trades=5) for i in range(5)]
            + [make_pattern(f"eligible-{i}", fitness=i*10, total_runs=10, total_trades=25) for i in range(5)]
        )
        session = self._make_session_with_patterns(patterns)
        svc = PatternCullService()

        result = await svc.cull_patterns(
            session,
            cull_percentile=0.30,
            min_population=0,
            min_total_runs=0,
            min_total_trades=20,
        )

        # 30% of 10 = 3 to cull; only 5 eligible; should cull 3 of the eligible ones
        assert result["culled_count"] == 3
        assert result["total_active"] == 10
        for cid in result["culled_ids"]:
            assert cid.startswith("eligible-")

    @pytest.mark.asyncio
    async def test_all_patterns_below_trade_threshold_produces_zero_cull(self):
        """AC-1.5: No eligible patterns → cull_count=0."""
        patterns = [
            make_pattern(f"p-{i}", fitness=i * 10, total_runs=10, total_trades=5)
            for i in range(20)
        ]
        session = self._make_session_with_patterns(patterns)
        svc = PatternCullService()

        result = await svc.cull_patterns(
            session,
            cull_percentile=0.30,
            min_population=0,
            min_total_runs=0,
            min_total_trades=20,
        )

        assert result["culled_count"] == 0
        assert result["eligible_for_cull"] == 0

    @pytest.mark.asyncio
    async def test_result_includes_min_total_trades_key(self):
        """AC-1.5: result dict includes the threshold used."""
        patterns = [make_pattern("p1", fitness=50, total_runs=10, total_trades=25)]
        session = self._make_session_with_patterns(patterns)
        svc = PatternCullService()

        result = await svc.cull_patterns(
            session,
            cull_percentile=0.30,
            min_population=0,
            min_total_runs=0,
            min_total_trades=20,
        )

        assert "min_total_trades" in result
        assert result["min_total_trades"] == 20

    def test_env_var_overrides_threshold(self, monkeypatch):
        """AC-1.6: PATTERN_CULL_MIN_TRADES env var controls constant."""
        monkeypatch.setenv("PATTERN_CULL_MIN_TRADES", "50")
        import importlib
        import Fast_Swarm.Patterns.Services.cull_service as cs
        importlib.reload(cs)
        assert cs.PATTERN_CULL_MIN_TRADES == 50
        # Restore
        importlib.reload(cs)

    @pytest.mark.asyncio
    async def test_sit_out_pattern_does_not_block_eligible_culling(self):
        """AC-1.7: High sit-out fitness on zero-trade pattern doesn't protect others."""
        patterns = [
            make_pattern("sit-out-star", fitness=45, total_runs=10, total_trades=0),
            make_pattern("weak-trader", fitness=5, total_runs=10, total_trades=30),
            make_pattern("mid-trader", fitness=50, total_runs=10, total_trades=30),
            make_pattern("strong-trader", fitness=90, total_runs=10, total_trades=30),
        ]
        session = self._make_session_with_patterns(patterns)
        svc = PatternCullService()

        result = await svc.cull_patterns(
            session,
            cull_percentile=0.30,
            min_population=0,
            min_total_runs=0,
            min_total_trades=20,
        )

        assert "sit-out-star" not in result["culled_ids"]
        assert "weak-trader" in result["culled_ids"]


# ---------------------------------------------------------------------------
# Integration tests — with min_total_runs AND min_total_trades combined
# ---------------------------------------------------------------------------

class TestCullGatesCombined:
    """Both run-count and trade-count gates must be satisfied for eligibility."""

    def _session(self, patterns):
        session = AsyncMock(spec=AsyncSession)
        mock_result = MagicMock()
        mock_result.all.return_value = patterns
        session.exec = AsyncMock(return_value=mock_result)
        session.add = MagicMock()
        session.commit = AsyncMock()
        return session

    @pytest.mark.asyncio
    async def test_pattern_must_pass_both_gates(self):
        """Pattern needs both min_runs AND min_trades to be eligible."""
        patterns = [
            # Passes trade gate, fails run gate
            make_pattern("few-runs", fitness=5, total_runs=2, total_trades=50),
            # Passes run gate, fails trade gate
            make_pattern("few-trades", fitness=5, total_runs=10, total_trades=5),
            # Passes both
            make_pattern("eligible", fitness=5, total_runs=10, total_trades=50),
            # Reference high-fitness pattern
            make_pattern("strong", fitness=90, total_runs=20, total_trades=200),
        ]
        session = self._session(patterns)
        svc = PatternCullService()

        result = await svc.cull_patterns(
            session,
            cull_percentile=0.5,
            min_population=0,
            min_total_runs=5,
            min_total_trades=20,
        )

        culled = result["culled_ids"]
        assert "few-runs" not in culled
        assert "few-trades" not in culled
        assert "eligible" in culled

    @pytest.mark.asyncio
    async def test_decay_detection_unaffected_by_trade_gate(self):
        """AC-1.8: detect_decay() uses its own criteria, not the cull gate."""
        svc = PatternCullService()

        decaying = make_pattern("decayed", fitness=10, total_runs=25, total_trades=0)
        decaying.peak_fitness = 60.0

        session = AsyncMock(spec=AsyncSession)
        mock_result = MagicMock()
        mock_result.all.return_value = [decaying]
        session.exec = AsyncMock(return_value=mock_result)
        session.add = MagicMock()
        session.commit = AsyncMock()

        result = await svc.detect_decay(session, fitness_drop_threshold=20.0)

        assert result["decaying_count"] == 1
        assert result["patterns"][0]["pattern_id"] == "decayed"

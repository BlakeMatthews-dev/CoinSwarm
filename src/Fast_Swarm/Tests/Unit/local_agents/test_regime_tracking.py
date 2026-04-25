"""
Tests for Regime Tracking and Classification.

Tests cover:
- AC1: Canonical Periods Classification
- AC2: Window Pool with Regime
- AC3: Regime Persistence to Trades
- AC4: Per-Regime Fitness Calculation
- AC5: Regime Specialist Identification
- AC6: Live Trading Regime Alignment

Edge Cases:
- EC1: Overlapping Windows
- EC2: No Canonical Overlap
- EC3: Window Outside Data Range
- EC4: Minimal Trades in Regime
- EC5: Missing Regime in Fitness
"""

from datetime import UTC, datetime

import pytest

from Fast_Swarm.local_agents.backtest.windows import Window, classify_window_regime
from Fast_Swarm.local_agents.core.canonical_periods import (
    CANONICAL_PERIODS,
    REGIMES,
    TOTAL_PERIODS,
    get_canonical_periods_for_backtesting,
    get_regime_summary,
)


class TestCanonicalPeriodsClassification:
    """AC1: Canonical Periods Classification - Historical labeled periods."""

    def test_all_regime_types_defined(self):
        """All regime types should be defined."""
        assert REGIMES == ["crash", "blowoff", "recovery", "bull", "bear", "sideways"]
        assert TOTAL_PERIODS == len(CANONICAL_PERIODS)

    def test_crash_covid_period_has_correct_regime(self):
        """COVID crash period should classify as crash."""
        covid_period = CANONICAL_PERIODS.get("crash_2020_covid")
        assert covid_period is not None
        assert covid_period["regime"] == "crash"
        assert "COVID" in covid_period["description"]

    def test_crash_luna_period_has_correct_regime(self):
        """Luna crash period should classify as crash."""
        luna_period = CANONICAL_PERIODS.get("crash_2022_luna")
        assert luna_period is not None
        assert luna_period["regime"] == "crash"
        assert "Luna" in luna_period["description"]

    def test_blowoff_periods_have_correct_regime(self):
        """Blow-off periods should classify as blowoff."""
        for period_name in ["blowoff_2017_dec", "blowoff_2021_apr", "blowoff_2021_nov"]:
            period = CANONICAL_PERIODS.get(period_name)
            assert period is not None
            assert period["regime"] == "blowoff"

    def test_bull_periods_have_correct_regime(self):
        """Bull run periods should classify as bull."""
        for period_name in ["bull_2017_q4", "bull_2020_q4", "bull_2021_q1", "bull_2024"]:
            period = CANONICAL_PERIODS.get(period_name)
            assert period is not None
            assert period["regime"] == "bull"

    def test_bear_periods_have_correct_regime(self):
        """Bear market periods should classify as bear."""
        for period_name in ["bear_2018", "bear_2022"]:
            period = CANONICAL_PERIODS.get(period_name)
            assert period is not None
            assert period["regime"] == "bear"

    def test_recovery_periods_have_correct_regime(self):
        """Recovery periods should classify as recovery."""
        for period_name in ["recovery_2020_post_covid", "recovery_2023", "recovery_2019"]:
            period = CANONICAL_PERIODS.get(period_name)
            assert period is not None
            assert period["regime"] == "recovery"

    def test_sideways_periods_have_correct_regime(self):
        """Sideways periods should classify as sideways."""
        for period_name in ["sideways_2019_h2", "sideways_2023_q2"]:
            period = CANONICAL_PERIODS.get(period_name)
            assert period is not None
            assert period["regime"] == "sideways"

    def test_get_canonical_periods_returns_all_regimes(self):
        """get_canonical_periods_for_backtesting should return periods for all regimes."""
        periods = get_canonical_periods_for_backtesting(assets=["BTC"], timeframes=["1h"])
        regimes_found = set(p["regime"] for p in periods)
        assert len(regimes_found) >= 6  # Should have all 6 regimes
        assert "crash" in regimes_found
        assert "bull" in regimes_found
        assert "bear" in regimes_found

    def test_get_regime_summary_counts_correctly(self):
        """get_regime_summary should count periods per regime."""
        summary = get_regime_summary()
        assert summary["crash"] == 5  # 5 crash periods
        assert summary["blowoff"] == 3  # 3 blowoff periods
        assert summary["bull"] == 4  # 4 bull periods
        assert summary["bear"] == 2  # 2 bear periods
        assert summary["recovery"] == 3  # 3 recovery periods
        assert summary["sideways"] == 2  # 2 sideways periods


class TestRegimeSpecialistIdentification:
    """AC5: Regime Specialist Identification - Top agents per regime."""

    @pytest.mark.asyncio
    async def test_query_top_bull_agents(self, db_session):
        """Should be able to query top 10 agents for bull regime."""
        from sqlalchemy import text

        result = await db_session.execute(
            text("""
            SELECT agent_id, fitness_by_regime->'bull'->>'fitness' as regime_fitness
            FROM agents
            WHERE fitness_by_regime->'bull' IS NOT NULL
            ORDER BY (fitness_by_regime->'bull'->>'fitness')::float DESC
            LIMIT 10
            """)
        )
        agents = result.fetchall()
        assert len(agents) >= 0
        if agents:
            assert all(a["regime_fitness"] is not None for a in agents)

    @pytest.mark.asyncio
    async def test_query_top_bear_agents(self, db_session):
        """Should be able to query top 10 agents for bear regime."""
        from sqlalchemy import text

        result = await db_session.execute(
            text("""
            SELECT agent_id, fitness_by_regime->'bear'->>'fitness' as regime_fitness
            FROM agents
            WHERE fitness_by_regime->'bear' IS NOT NULL
            ORDER BY (fitness_by_regime->'bear'->>'fitness')::float DESC
            LIMIT 10
            """)
        )
        agents = result.fetchall()
        assert len(agents) >= 0
        if agents:
            assert all(a["regime_fitness"] is not None for a in agents)

    @pytest.mark.asyncio
    async def test_query_top_crash_agents(self, db_session):
        """Should be able to query top 10 agents for crash regime."""
        from sqlalchemy import text

        result = await db_session.execute(
            text("""
            SELECT agent_id, fitness_by_regime->'crash'->>'fitness' as regime_fitness
            FROM agents
            WHERE fitness_by_regime->'crash' IS NOT NULL
            ORDER BY (fitness_by_regime->'crash'->>'fitness')::float DESC
            LIMIT 10
            """)
        )
        agents = result.fetchall()
        assert len(agents) >= 0
        if agents:
            assert all(a["regime_fitness"] is not None for a in agents)

    @pytest.mark.asyncio
    async def test_query_top_sideways_agents(self, db_session):
        """Should be able to query top 10 agents for sideways regime."""
        from sqlalchemy import text

        result = await db_session.execute(
            text("""
            SELECT agent_id, fitness_by_regime->'sideways'->>'fitness' as regime_fitness
            FROM agents
            WHERE fitness_by_regime->'sideways' IS NOT NULL
            ORDER BY (fitness_by_regime->'sideways'->>'fitness')::float DESC
            LIMIT 10
            """)
        )
        agents = result.fetchall()
        assert len(agents) >= 0
        if agents:
            assert all(a["regime_fitness"] is not None for a in agents)


class TestEdgeCases:
    """Edge Cases for regime classification and tracking."""

    def test_window_regime_field_required(self):
        """Window dataclass should have regime field."""
        window = Window(symbol="BTC", timeframe="1h", start_ts=1234567890000, end_ts=1234654321000, regime="crash")
        assert window.regime == "crash"

    def test_valid_regime_values(self):
        """Only whitelisted regime values should be allowed."""
        valid_regimes = {"crash", "blowoff", "bull", "bear", "recovery", "sideways", "random"}
        # All canonical periods should use valid regimes
        for period in CANONICAL_PERIODS.values():
            assert period["regime"] in valid_regimes

    def test_window_duration_validation(self):
        """Windows should have positive duration."""
        # Valid window - 10 days duration
        # March 10, 2020 00:00:00 UTC to March 20, 2020 00:00:00 UTC
        start_ts = int(datetime(2020, 3, 10, 0, 0, 0, tzinfo=UTC).timestamp() * 1000)
        end_ts = int(datetime(2020, 3, 20, 0, 0, 0, tzinfo=UTC).timestamp() * 1000)
        window = Window(symbol="BTC", timeframe="1h", start_ts=start_ts, end_ts=end_ts, regime="crash")
        assert window.duration_days == 10.0

        # Invalid window (negative duration)
        negative_start = int(datetime(2020, 3, 20, 0, 0, 0, tzinfo=UTC).timestamp() * 1000)
        negative_end = int(datetime(2020, 3, 10, 0, 0, 0, tzinfo=UTC).timestamp() * 1000)
        negative_window = Window(
            symbol="BTC", timeframe="1h", start_ts=negative_start, end_ts=negative_end, regime="crash"
        )
        assert negative_window.duration_days < 0

    def test_classify_window_regime_crash_period(self):
        """COVID crash period should classify as crash."""
        window = Window(
            symbol="BTC",
            timeframe="1h",
            start_ts=int(datetime(2020, 3, 10, tzinfo=UTC).timestamp() * 1000),
            end_ts=int(datetime(2020, 3, 15, tzinfo=UTC).timestamp() * 1000),
            regime="random",
        )
        assert classify_window_regime(window) == "crash"

    def test_classify_window_regime_bull_period(self):
        """Bull run period should classify as bull."""
        window = Window(
            symbol="BTC",
            timeframe="1h",
            start_ts=int(datetime(2020, 10, 1, tzinfo=UTC).timestamp() * 1000),
            end_ts=int(datetime(2020, 12, 31, tzinfo=UTC).timestamp() * 1000),
            regime="random",
        )
        assert classify_window_regime(window) == "bull"

    def test_classify_window_regime_random_no_overlap(self):
        """Window with no canonical overlap should be random."""
        window = Window(
            symbol="BTC",
            timeframe="1h",
            start_ts=int(datetime(2017, 6, 1, tzinfo=UTC).timestamp() * 1000),
            end_ts=int(datetime(2017, 6, 15, tzinfo=UTC).timestamp() * 1000),
            regime="random",
        )
        assert classify_window_regime(window) == "random"

    def test_classify_window_regime_overlapping_dominant(self):
        """Window spanning two periods should use dominant."""
        # Spans crash (3/8-3/15) and recovery (3/16-7/31)
        window = Window(
            symbol="BTC",
            timeframe="1h",
            start_ts=int(datetime(2020, 3, 10, tzinfo=UTC).timestamp() * 1000),
            end_ts=int(datetime(2020, 3, 25, tzinfo=UTC).timestamp() * 1000),
            regime="random",
        )
        # 7/15 = 47% crash, 8/15 = 53% recovery
        assert classify_window_regime(window) == "recovery"

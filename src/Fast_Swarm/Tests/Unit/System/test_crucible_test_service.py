"""
Unit Tests for CrucibleTestService.

Tests the redesigned Crucible two-phase gauntlet:
  Phase 1 -- Canonical regime periods across all 8 majors
  Phase 2 -- Full history for each major sequentially

All tests are async and fully mocked -- no real DB or backtest engine needed.
"""

from datetime import UTC, datetime
from decimal import Decimal
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from Fast_Swarm.System.Services.crucible_test_service import (
    MAJORS,
    REGIME_KEYS,
    STARTING_BALANCE,
    CrucibleTestService,
    _spawn_children_for_agent,
)

# ============================================================================
# Helpers
# ============================================================================


def _make_entry(
    entry_id: int = 1,
    status: str = "pending",
    agent_id: str = "agent-abc",
    assigned_patterns=None,
    traits=None,
    pattern_weights=None,
):
    """Build a mock CrucibleEntry with valid pattern snapshots by default."""
    entry = MagicMock()
    entry.id = entry_id
    entry.status = status
    entry.agent_id = agent_id
    entry.traits = traits or {"risk_tolerance": 0.5}
    entry.pattern_weights = pattern_weights or {"pat-1": 1.0}
    entry.starting_balance = Decimal("100000.0")
    entry.current_balance = Decimal("100000.0")
    entry.overall_fitness = Decimal("0")
    entry.regime_scores = {}
    entry.started_at = None
    entry.completed_at = None
    entry.created_at = datetime.now(UTC)

    if assigned_patterns is None:
        # Default: one valid pattern snapshot with entry_conditions
        entry.assigned_patterns = [
            {
                "pattern_id": "pat-1",
                "entry_conditions": [{"indicator": "rsi", "operator": "<", "value": 30}],
                "exit_conditions": [],
            }
        ]
    else:
        entry.assigned_patterns = assigned_patterns

    return entry


def _mock_session(entry):
    """Return a session whose first exec() returns the given entry."""
    session = AsyncMock()
    result = MagicMock()
    result.first.return_value = entry
    session.exec = AsyncMock(return_value=result)
    session.add = MagicMock()
    session.commit = AsyncMock()
    return session


# Minimal CANONICAL_PERIODS stub so Phase 1 only runs 1 period instead of 19
_ONE_PERIOD = {
    "test_bull_2021": {
        "regime": "bull",
        "start": "2021-01-01",
        "end": "2021-02-01",
    }
}


# ============================================================================
# Module-level constants
# ============================================================================


class TestModuleConstants:
    """Verify module-level constants match the gauntlet spec."""

    def test_starting_balance(self):
        assert STARTING_BALANCE == 100_000.0

    def test_majors_list(self):
        assert MAJORS == ["BTC", "ETH", "SOL", "ADA", "XRP", "DOGE", "BNB", "LTC"]

    def test_regime_keys(self):
        assert set(REGIME_KEYS) == {"crash", "blowoff", "recovery", "bull", "bear", "sideways", "volatile", "random"}
        assert len(REGIME_KEYS) == 8


# ============================================================================
# TestRunCrucibleTest -- lifecycle
# ============================================================================


class TestRunCrucibleTest:
    """Tests for CrucibleTestService.run_crucible_test lifecycle."""

    @pytest.mark.asyncio
    async def test_not_found_raises_value_error(self):
        """Nonexistent entry_id raises ValueError."""
        session = AsyncMock()
        result = MagicMock()
        result.first.return_value = None
        session.exec = AsyncMock(return_value=result)

        service = CrucibleTestService()
        with pytest.raises(ValueError, match="not found"):
            await service.run_crucible_test(session, entry_id=999)

    @pytest.mark.asyncio
    async def test_non_pending_returns_early(self):
        """Entry with status != 'pending' returns immediately without running."""
        for status in ("running", "completed", "failed"):
            entry = _make_entry(status=status)
            session = _mock_session(entry)
            service = CrucibleTestService()

            result = await service.run_crucible_test(session, entry_id=1)

            assert result["status"] == status
            session.commit.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_no_valid_patterns_sets_failed(self):
        """Entry with no usable pattern snapshots transitions to 'failed'."""
        entry = _make_entry(assigned_patterns=[])
        session = _mock_session(entry)
        service = CrucibleTestService()

        result = await service.run_crucible_test(session, entry_id=1)

        assert result["status"] == "failed"
        assert entry.status == "failed"
        assert "No testable patterns" in result["error"]

    @pytest.mark.asyncio
    @patch("Fast_Swarm.System.Services.crucible_test_service.CANONICAL_PERIODS", _ONE_PERIOD)
    @patch("Fast_Swarm.System.Services.crucible_test_service.create_backtest_engine")
    @patch("Fast_Swarm.System.Services.crucible_test_service.calculate_backtest_metrics")
    async def test_status_transitions_pending_to_completed(self, mock_metrics, mock_engine_factory):
        """Status goes pending -> running -> completed on a clean run."""
        entry = _make_entry()
        session = _mock_session(entry)

        engine = MagicMock()
        engine.run.return_value = []
        engine.preloaded_candles = {}
        mock_engine_factory.return_value = engine
        mock_metrics.return_value = {"total_roi_pct": 0.0}

        service = CrucibleTestService()
        with (
            patch.object(service, "_graduate_template", new=AsyncMock(return_value=False)),
            patch(
                "Fast_Swarm.System.Services.crucible_test_service._spawn_children_for_agent",
                new=AsyncMock(return_value=0),
            ),
        ):
            result = await service.run_crucible_test(session, entry_id=1)

        assert result["status"] == "completed"
        assert entry.status == "completed"
        assert entry.started_at is not None
        assert entry.completed_at is not None

    @pytest.mark.asyncio
    @patch("Fast_Swarm.System.Services.crucible_test_service.create_backtest_engine")
    async def test_engine_factory_exception_sets_failed(self, mock_engine_factory):
        """Exception during engine construction (outer try) sets status to 'failed'."""
        entry = _make_entry()
        session = _mock_session(entry)

        # create_backtest_engine itself raises — this escapes the outer try block
        mock_engine_factory.side_effect = RuntimeError("engine factory exploded")

        service = CrucibleTestService()
        result = await service.run_crucible_test(session, entry_id=1)

        assert result["status"] == "failed"
        assert entry.status == "failed"
        assert "engine factory exploded" in result["error"]

    @pytest.mark.asyncio
    @patch("Fast_Swarm.System.Services.crucible_test_service.CANONICAL_PERIODS", _ONE_PERIOD)
    @patch("Fast_Swarm.System.Services.crucible_test_service.create_backtest_engine")
    @patch("Fast_Swarm.System.Services.crucible_test_service.calculate_backtest_metrics")
    async def test_zero_trades_gives_100k_balance(self, mock_metrics, mock_engine_factory):
        """No trades → balance stays at starting $100k and ROI is 0%."""
        entry = _make_entry()
        session = _mock_session(entry)

        engine = MagicMock()
        engine.run.return_value = []
        engine.preloaded_candles = {}
        mock_engine_factory.return_value = engine
        mock_metrics.return_value = {"total_roi_pct": 0.0}

        service = CrucibleTestService()
        with (
            patch.object(service, "_graduate_template", new=AsyncMock(return_value=False)),
            patch(
                "Fast_Swarm.System.Services.crucible_test_service._spawn_children_for_agent",
                new=AsyncMock(return_value=0),
            ),
        ):
            result = await service.run_crucible_test(session, entry_id=1)

        assert result["status"] == "completed"
        assert result["final_balance"] == pytest.approx(100_000.0)
        assert result["overall_roi_pct"] == pytest.approx(0.0)
        assert result["phase1_trades"] == 0
        assert result["phase2_trades"] == 0

    @pytest.mark.asyncio
    @patch("Fast_Swarm.System.Services.crucible_test_service.CANONICAL_PERIODS", _ONE_PERIOD)
    @patch("Fast_Swarm.System.Services.crucible_test_service.create_backtest_engine")
    @patch("Fast_Swarm.System.Services.crucible_test_service.calculate_backtest_metrics")
    async def test_return_keys_present(self, mock_metrics, mock_engine_factory):
        """Success result contains all documented keys."""
        entry = _make_entry()
        session = _mock_session(entry)

        engine = MagicMock()
        engine.run.return_value = []
        engine.preloaded_candles = {}
        mock_engine_factory.return_value = engine
        mock_metrics.return_value = {"total_roi_pct": 5.0}

        service = CrucibleTestService()
        with (
            patch.object(service, "_graduate_template", new=AsyncMock(return_value=False)),
            patch(
                "Fast_Swarm.System.Services.crucible_test_service._spawn_children_for_agent",
                new=AsyncMock(return_value=0),
            ),
        ):
            result = await service.run_crucible_test(session, entry_id=1)

        for key in (
            "entry_id",
            "status",
            "final_balance",
            "overall_roi_pct",
            "regime_scores",
            "phase1_trades",
            "phase2_trades",
            "graduated_to_paper",
        ):
            assert key in result, f"Missing key: {key}"


# ============================================================================
# TestBalanceCompounding
# ============================================================================


class TestBalanceCompounding:
    """Tests for the two-phase balance compounding logic."""

    @pytest.mark.asyncio
    @patch("Fast_Swarm.System.Services.crucible_test_service.CANONICAL_PERIODS", _ONE_PERIOD)
    @patch("Fast_Swarm.System.Services.crucible_test_service.create_backtest_engine")
    @patch("Fast_Swarm.System.Services.crucible_test_service.calculate_backtest_metrics")
    async def test_positive_roi_grows_balance(self, mock_metrics, mock_engine_factory):
        """10% Phase 1 ROI → balance = 110k before Phase 2."""
        entry = _make_entry()
        session = _mock_session(entry)

        engine = MagicMock()
        # Phase 1 returns 1 trade, Phase 2 returns 0
        call_count = [0]

        def _run(**kwargs):
            call_count[0] += 1
            if call_count[0] <= len(MAJORS):
                return [MagicMock()]  # Phase 1 trade
            return []  # Phase 2 no trades

        engine.run.side_effect = _run
        engine.preloaded_candles = {}
        mock_engine_factory.return_value = engine

        mock_metrics.return_value = {"total_roi_pct": 10.0}

        service = CrucibleTestService()
        with (
            patch.object(service, "_graduate_template", new=AsyncMock(return_value=True)),
            patch(
                "Fast_Swarm.System.Services.crucible_test_service._spawn_children_for_agent",
                new=AsyncMock(return_value=0),
            ),
        ):
            result = await service.run_crucible_test(session, entry_id=1)

        # final_balance should be > 100k since we had positive ROI
        assert result["final_balance"] > 100_000.0

    @pytest.mark.asyncio
    @patch("Fast_Swarm.System.Services.crucible_test_service.CANONICAL_PERIODS", _ONE_PERIOD)
    @patch("Fast_Swarm.System.Services.crucible_test_service.create_backtest_engine")
    @patch("Fast_Swarm.System.Services.crucible_test_service.calculate_backtest_metrics")
    async def test_regime_scores_populated_for_active_regime(self, mock_metrics, mock_engine_factory):
        """Trades in the 'bull' canonical period -> regime_scores['bull'] != 0."""
        entry = _make_entry()
        session = _mock_session(entry)

        engine = MagicMock()
        engine.run.return_value = [MagicMock()]
        engine.preloaded_candles = {}
        mock_engine_factory.return_value = engine
        mock_metrics.return_value = {"total_roi_pct": 5.0}

        service = CrucibleTestService()
        with (
            patch.object(service, "_graduate_template", new=AsyncMock(return_value=False)),
            patch(
                "Fast_Swarm.System.Services.crucible_test_service._spawn_children_for_agent",
                new=AsyncMock(return_value=0),
            ),
        ):
            result = await service.run_crucible_test(session, entry_id=1)

        # _ONE_PERIOD has a "bull" period, so bull should be non-zero
        assert "bull" in result["regime_scores"]
        assert result["regime_scores"]["bull"] != 0.0

    @pytest.mark.asyncio
    @patch("Fast_Swarm.System.Services.crucible_test_service.CANONICAL_PERIODS", _ONE_PERIOD)
    @patch("Fast_Swarm.System.Services.crucible_test_service.create_backtest_engine")
    @patch("Fast_Swarm.System.Services.crucible_test_service.calculate_backtest_metrics")
    async def test_regime_scores_has_all_keys(self, mock_metrics, mock_engine_factory):
        """regime_scores always contains all 8 regime keys."""
        entry = _make_entry()
        session = _mock_session(entry)

        engine = MagicMock()
        engine.run.return_value = []
        engine.preloaded_candles = {}
        mock_engine_factory.return_value = engine
        mock_metrics.return_value = {"total_roi_pct": 0.0}

        service = CrucibleTestService()
        with (
            patch.object(service, "_graduate_template", new=AsyncMock(return_value=False)),
            patch(
                "Fast_Swarm.System.Services.crucible_test_service._spawn_children_for_agent",
                new=AsyncMock(return_value=0),
            ),
        ):
            result = await service.run_crucible_test(session, entry_id=1)

        scores = result["regime_scores"]
        for rk in REGIME_KEYS:
            assert rk in scores, f"Missing regime key: {rk}"

    @pytest.mark.asyncio
    @patch("Fast_Swarm.System.Services.crucible_test_service.CANONICAL_PERIODS", _ONE_PERIOD)
    @patch("Fast_Swarm.System.Services.crucible_test_service.create_backtest_engine")
    @patch("Fast_Swarm.System.Services.crucible_test_service.calculate_backtest_metrics")
    async def test_engine_cache_cleared_between_phases(self, mock_metrics, mock_engine_factory):
        """preloaded_candles.clear() is called between Phase 1 and Phase 2."""
        entry = _make_entry()
        session = _mock_session(entry)

        engine = MagicMock()
        engine.run.return_value = []
        cache = MagicMock()
        engine.preloaded_candles = cache
        mock_engine_factory.return_value = engine
        mock_metrics.return_value = {"total_roi_pct": 0.0}

        service = CrucibleTestService()
        with (
            patch.object(service, "_graduate_template", new=AsyncMock(return_value=False)),
            patch(
                "Fast_Swarm.System.Services.crucible_test_service._spawn_children_for_agent",
                new=AsyncMock(return_value=0),
            ),
        ):
            await service.run_crucible_test(session, entry_id=1)

        cache.clear.assert_called_once()


# ============================================================================
# TestAutoGraduation
# ============================================================================


class TestAutoGraduation:
    """Tests for the template graduation gate (positive ROI -> template graduated)."""

    @pytest.mark.asyncio
    @patch("Fast_Swarm.System.Services.crucible_test_service.CANONICAL_PERIODS", _ONE_PERIOD)
    @patch("Fast_Swarm.System.Services.crucible_test_service.create_backtest_engine")
    @patch("Fast_Swarm.System.Services.crucible_test_service.calculate_backtest_metrics")
    async def test_positive_roi_triggers_graduation(self, mock_metrics, mock_engine_factory):
        """ROI >= 0 triggers _graduate_template."""
        entry = _make_entry()
        session = _mock_session(entry)

        engine = MagicMock()
        engine.run.return_value = [MagicMock()]
        engine.preloaded_candles = {}
        mock_engine_factory.return_value = engine
        mock_metrics.return_value = {"total_roi_pct": 5.0}

        service = CrucibleTestService()
        mock_grad = AsyncMock(return_value=True)
        with (
            patch.object(service, "_graduate_template", new=mock_grad),
            patch(
                "Fast_Swarm.System.Services.crucible_test_service._spawn_children_for_agent",
                new=AsyncMock(return_value=0),
            ),
        ):
            result = await service.run_crucible_test(session, entry_id=1)

        mock_grad.assert_awaited_once()
        assert result["graduated_to_paper"] is True

    @pytest.mark.asyncio
    @patch("Fast_Swarm.System.Services.crucible_test_service.CANONICAL_PERIODS", _ONE_PERIOD)
    @patch("Fast_Swarm.System.Services.crucible_test_service.create_backtest_engine")
    @patch("Fast_Swarm.System.Services.crucible_test_service.calculate_backtest_metrics")
    async def test_negative_roi_skips_graduation(self, mock_metrics, mock_engine_factory):
        """ROI < 0 calls _fail_template instead of _graduate_template."""
        entry = _make_entry()
        session = _mock_session(entry)

        engine = MagicMock()
        engine.run.return_value = [MagicMock()]
        engine.preloaded_candles = {}
        mock_engine_factory.return_value = engine
        mock_metrics.return_value = {"total_roi_pct": -10.0}

        service = CrucibleTestService()
        mock_grad = AsyncMock(return_value=True)
        mock_fail = AsyncMock(return_value=True)
        with (
            patch.object(service, "_graduate_template", new=mock_grad),
            patch.object(service, "_fail_template", new=mock_fail),
            patch(
                "Fast_Swarm.System.Services.crucible_test_service._spawn_children_for_agent",
                new=AsyncMock(return_value=0),
            ),
        ):
            result = await service.run_crucible_test(session, entry_id=1)

        mock_grad.assert_not_awaited()
        mock_fail.assert_awaited_once()
        assert result["graduated_to_paper"] is False


# ============================================================================
# TestSpawnChildrenForAgent
# ============================================================================


class TestSpawnChildrenForAgent:
    """Tests for the module-level _spawn_children_for_agent helper."""

    @pytest.mark.asyncio
    async def test_returns_zero_when_agent_not_found(self):
        """Missing agent_id returns 0 children created."""
        session = AsyncMock()
        result = MagicMock()
        result.first.return_value = None
        session.exec = AsyncMock(return_value=result)

        count = await _spawn_children_for_agent(session, "nonexistent-id", count=2)
        assert count == 0

    @pytest.mark.asyncio
    async def test_creates_specified_count(self):
        """Creates exactly `count` children and commits."""
        from Fast_Swarm.Agents.Models.agent_models import Agent

        session = AsyncMock()
        parent = MagicMock(spec=Agent)
        parent.agent_id = "parent-001"
        parent.name = "Alpha"
        parent.generation = 3
        parent.traits = {"patience": 0.5}
        parent.assigned_patterns = {"base": []}
        parent.pattern_weights = {"pat-1": 1.0}

        result = MagicMock()
        result.first.return_value = parent
        session.exec = AsyncMock(return_value=result)
        session.add = MagicMock()
        session.commit = AsyncMock()

        count = await _spawn_children_for_agent(session, "parent-001", count=3)

        assert count == 3
        assert session.add.call_count == 3
        session.commit.assert_awaited_once()

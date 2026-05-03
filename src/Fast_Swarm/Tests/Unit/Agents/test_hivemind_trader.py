"""
HivemindTrader lifecycle tests — CONTRACT-BASED (EDD)

Pure-unit tests for drift detection and the trait drift strategy interface.
DB-dependent operations (instantiate_from_template, retire_trader) are tested
with AsyncMock sessions so no Postgres is required.
"""

from __future__ import annotations

from decimal import Decimal
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from Fast_Swarm.Agents.Hivemind.Models.coach_models import AgentTemplate, HivemindTrader
from Fast_Swarm.Agents.Hivemind.Services.hivemind_trader_service import (
    DRIFT_EPSILON,
    PlaceholderDriftStrategy,
    TraitDriftStrategy,
    apply_drift,
    instantiate_from_template,
    is_duplicate_of_origin,
    retire_trader,
)

# =============================================================================
# Helpers
# =============================================================================


def _make_trader(
    original: dict | None = None,
    current: dict | None = None,
    elo: float = 1500.0,
    elo_games: int = 0,
    patterns: list | None = None,
    status: str = "active",
) -> HivemindTrader:
    orig = original or {"patience": 0.5, "risk": 0.3}
    curr = current or dict(orig)
    t = HivemindTrader(
        instance_id="trader-aaa",
        template_id="template-bbb",
        coach_id="coach-ccc",
        original_traits=orig,
        original_patterns=patterns or [],
        current_traits=curr,
        elo_rating=Decimal(str(elo)),
        elo_games=elo_games,
        status=status,
    )
    return t


def _make_template(template_id: str = "template-bbb") -> AgentTemplate:
    t = AgentTemplate(
        template_id=template_id,
        origin_type="crucible",
        name="TestTemplate",
        traits={"patience": 0.5, "risk": 0.3},
        assigned_patterns=["pat-1", "pat-2"],
        pattern_weights={"pat-1": 0.6, "pat-2": 0.4},
        overall_fitness=Decimal("72.5"),
        regime_scores={"bull": 80.0, "bear": 65.0},
        times_copied=0,
    )
    return t


# =============================================================================
# is_duplicate_of_origin
# =============================================================================


class TestIsDuplicateOfOrigin:
    """CONTRACT: detect whether traits have drifted from the instantiation snapshot."""

    def test_identical_traits_is_duplicate(self):
        trader = _make_trader(
            original={"patience": 0.5, "risk": 0.3},
            current={"patience": 0.5, "risk": 0.3},
        )
        assert is_duplicate_of_origin(trader) is True

    def test_small_drift_within_epsilon_is_duplicate(self):
        """Drift < DRIFT_EPSILON (1%) is considered noise, not a meaningful change."""
        trader = _make_trader(
            original={"patience": 0.5},
            current={"patience": 0.5 * (1 + DRIFT_EPSILON * 0.5)},
        )
        assert is_duplicate_of_origin(trader) is True

    def test_drift_beyond_epsilon_is_not_duplicate(self):
        trader = _make_trader(
            original={"patience": 0.5},
            current={"patience": 0.5 * (1 + DRIFT_EPSILON * 2)},
        )
        assert is_duplicate_of_origin(trader) is False

    def test_missing_key_is_not_duplicate(self):
        trader = _make_trader(
            original={"patience": 0.5, "risk": 0.3},
            current={"patience": 0.5},  # missing "risk"
        )
        assert is_duplicate_of_origin(trader) is False

    def test_extra_key_is_not_duplicate(self):
        trader = _make_trader(
            original={"patience": 0.5},
            current={"patience": 0.5, "extra": 0.1},
        )
        assert is_duplicate_of_origin(trader) is False

    def test_string_trait_changed_is_not_duplicate(self):
        trader = _make_trader(
            original={"style": "aggressive"},
            current={"style": "defensive"},
        )
        assert is_duplicate_of_origin(trader) is False

    def test_string_trait_same_is_duplicate(self):
        trader = _make_trader(
            original={"style": "aggressive"},
            current={"style": "aggressive"},
        )
        assert is_duplicate_of_origin(trader) is True

    def test_zero_original_zero_current_is_duplicate(self):
        trader = _make_trader(original={"zero": 0}, current={"zero": 0})
        assert is_duplicate_of_origin(trader) is True

    def test_zero_original_nonzero_current_is_not_duplicate(self):
        trader = _make_trader(original={"zero": 0}, current={"zero": 0.1})
        assert is_duplicate_of_origin(trader) is False

    def test_empty_traits_is_duplicate(self):
        trader = _make_trader(original={}, current={})
        assert is_duplicate_of_origin(trader) is True


# =============================================================================
# PlaceholderDriftStrategy
# =============================================================================


class TestPlaceholderDriftStrategy:
    """CONTRACT: no-op stub returns 1.0 for un-listed traits, literal values otherwise."""

    def test_returns_1_0_for_all_traits_when_empty_multipliers(self):
        trader = _make_trader(current={"patience": 0.5, "risk": 0.3})
        strategy = PlaceholderDriftStrategy()
        result = strategy.calculate_drift(trader, {})
        assert result == {"patience": 1.0, "risk": 1.0}

    def test_returns_supplied_multipliers(self):
        trader = _make_trader(current={"patience": 0.5, "risk": 0.3})
        strategy = PlaceholderDriftStrategy({"patience": 1.1, "risk": 0.9})
        result = strategy.calculate_drift(trader, {})
        assert result["patience"] == pytest.approx(1.1)
        assert result["risk"] == pytest.approx(0.9)

    def test_missing_trait_defaults_to_1_0(self):
        trader = _make_trader(current={"patience": 0.5, "unknown": 0.2})
        strategy = PlaceholderDriftStrategy({"patience": 1.05})
        result = strategy.calculate_drift(trader, {})
        assert result["unknown"] == pytest.approx(1.0)

    def test_is_abstract_subclass(self):
        assert issubclass(PlaceholderDriftStrategy, TraitDriftStrategy)

    def test_context_accepted_but_ignored(self):
        trader = _make_trader(current={"p": 0.5})
        strategy = PlaceholderDriftStrategy({"p": 2.0})
        ctx = {"regime": "bear", "candle_idx": 999}
        result = strategy.calculate_drift(trader, ctx)
        assert result["p"] == pytest.approx(2.0)


# =============================================================================
# apply_drift
# =============================================================================


class TestApplyDrift:
    """CONTRACT: apply drift mutates current_traits in place."""

    def test_multipliers_applied(self):
        trader = _make_trader(current={"patience": 0.5, "risk": 0.3})
        strategy = PlaceholderDriftStrategy({"patience": 1.1, "risk": 0.9})
        apply_drift(trader, strategy, {})
        assert trader.current_traits["patience"] == pytest.approx(0.55)
        assert trader.current_traits["risk"] == pytest.approx(0.27)

    def test_noop_strategy_leaves_traits_unchanged(self):
        trader = _make_trader(current={"patience": 0.5})
        strategy = PlaceholderDriftStrategy()
        apply_drift(trader, strategy, {})
        assert trader.current_traits["patience"] == pytest.approx(0.5)

    def test_string_traits_not_mutated(self):
        trader = _make_trader(current={"style": "trend", "patience": 0.5})
        strategy = PlaceholderDriftStrategy({"style": 1.5, "patience": 1.1})
        apply_drift(trader, strategy, {})
        assert trader.current_traits["style"] == "trend"  # string: unchanged

    def test_original_traits_not_mutated(self):
        orig = {"patience": 0.5}
        trader = _make_trader(original=dict(orig), current={"patience": 0.5})
        strategy = PlaceholderDriftStrategy({"patience": 2.0})
        apply_drift(trader, strategy, {})
        assert trader.original_traits["patience"] == pytest.approx(0.5)
        assert trader.current_traits["patience"] == pytest.approx(1.0)


# =============================================================================
# instantiate_from_template (mocked session)
# =============================================================================


class TestInstantiateFromTemplate:
    """CONTRACT: creates HivemindTrader from AgentTemplate, increments template.times_copied."""

    @pytest.fixture
    def session(self):
        s = AsyncMock()
        s.add = MagicMock()
        s.commit = AsyncMock()
        s.refresh = AsyncMock(side_effect=lambda obj: None)
        return s

    @pytest.mark.asyncio
    async def test_raises_when_template_not_found(self, session):
        result_mock = AsyncMock()
        result_mock.first = MagicMock(return_value=None)
        session.exec = AsyncMock(return_value=result_mock)
        with pytest.raises(ValueError, match="not found"):
            await instantiate_from_template(session, "bad-id", "coach-1")

    @pytest.mark.asyncio
    async def test_trader_inherits_template_traits(self, session):
        template = _make_template()
        result_mock = MagicMock()
        result_mock.first = MagicMock(return_value=template)
        session.exec = AsyncMock(return_value=result_mock)

        trader = await instantiate_from_template(session, template.template_id, "coach-1")

        assert trader.original_traits == {"patience": 0.5, "risk": 0.3}
        assert trader.current_traits == {"patience": 0.5, "risk": 0.3}

    @pytest.mark.asyncio
    async def test_original_and_current_are_different_objects(self, session):
        """Mutation of current_traits must not affect original_traits."""
        template = _make_template()
        result_mock = MagicMock()
        result_mock.first = MagicMock(return_value=template)
        session.exec = AsyncMock(return_value=result_mock)

        trader = await instantiate_from_template(session, template.template_id, "coach-1")
        trader.current_traits["patience"] = 999.0

        assert trader.original_traits["patience"] == pytest.approx(0.5)

    @pytest.mark.asyncio
    async def test_template_times_copied_incremented(self, session):
        template = _make_template()
        template.times_copied = 3
        result_mock = MagicMock()
        result_mock.first = MagicMock(return_value=template)
        session.exec = AsyncMock(return_value=result_mock)

        await instantiate_from_template(session, template.template_id, "coach-1")
        assert template.times_copied == 4

    @pytest.mark.asyncio
    async def test_trader_status_is_active(self, session):
        template = _make_template()
        result_mock = MagicMock()
        result_mock.first = MagicMock(return_value=template)
        session.exec = AsyncMock(return_value=result_mock)

        trader = await instantiate_from_template(session, template.template_id, "coach-1")
        assert trader.status == "active"

    @pytest.mark.asyncio
    async def test_trader_elo_starts_at_1500(self, session):
        template = _make_template()
        result_mock = MagicMock()
        result_mock.first = MagicMock(return_value=template)
        session.exec = AsyncMock(return_value=result_mock)

        trader = await instantiate_from_template(session, template.template_id, "coach-1")
        assert float(trader.elo_rating) == pytest.approx(1500.0)


# =============================================================================
# retire_trader (mocked session)
# =============================================================================


class TestRetireTrader:
    """CONTRACT: retire sets status=retired; only snapshots if traits drifted."""

    def _session(self):
        s = AsyncMock()
        s.add = MagicMock()
        s.commit = AsyncMock()
        return s

    @pytest.mark.asyncio
    async def test_no_drift_returns_none(self):
        trader = _make_trader()  # current_traits == original_traits
        session = self._session()
        result = await retire_trader(session, trader, "elo_floor")
        assert result is None
        assert trader.status == "retired"
        assert trader.status_reason == "elo_floor"

    @pytest.mark.asyncio
    async def test_drifted_traits_returns_template(self):
        trader = _make_trader(
            original={"patience": 0.5},
            current={"patience": 0.5 * (1 + DRIFT_EPSILON * 5)},  # 5% drift
        )
        session = self._session()
        result = await retire_trader(session, trader, "coach_died")
        assert result is not None
        assert isinstance(result, AgentTemplate)
        assert result.origin_type == "release"

    @pytest.mark.asyncio
    async def test_release_template_uses_current_traits(self):
        trader = _make_trader(
            original={"patience": 0.5},
            current={"patience": 0.8},
        )
        session = self._session()
        result = await retire_trader(session, trader)
        assert result.traits["patience"] == pytest.approx(0.8)

    @pytest.mark.asyncio
    async def test_release_template_origin_type_is_release(self):
        trader = _make_trader(
            original={"patience": 0.5},
            current={"patience": 0.9},
        )
        session = self._session()
        result = await retire_trader(session, trader)
        assert result.origin_type == "release"

    @pytest.mark.asyncio
    async def test_retire_sets_retired_at(self):
        trader = _make_trader()
        session = self._session()
        await retire_trader(session, trader, "manual")
        assert trader.retired_at is not None

    @pytest.mark.asyncio
    async def test_retire_default_reason_is_manual(self):
        trader = _make_trader()
        session = self._session()
        await retire_trader(session, trader)
        assert trader.status_reason == "manual"

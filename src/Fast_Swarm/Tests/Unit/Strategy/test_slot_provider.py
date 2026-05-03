"""
Slot provider tests — CONTRACT-BASED (pure-unit, no DB)

Covers:
  - SlotType enum and SLOT_REGISTRY constants
  - SlotSignal dataclass
  - BaseSlotProvider contract (ABC enforcement)
  - TraderSlotProvider signal logic + availability
  - Stub providers: is_available=False, correct slot_type
  - get_active_providers: allocation reading, TRADER fallback,
    unavailable provider exclusion
"""

from __future__ import annotations

from decimal import Decimal
from unittest.mock import MagicMock

import pytest

from Fast_Swarm.Agents.Hivemind.Models.coach_models import Coach, HivemindTrader
from Fast_Swarm.Agents.Hivemind.Services.slot_provider import (
    BaseSlotProvider,
    MacroSlotProvider,
    OrderflowSlotProvider,
    RiskSlotProvider,
    SentimentSlotProvider,
    TraderSlotProvider,
    get_active_providers,
)
from Fast_Swarm.Strategy.Models.slot_type import (
    SLOT_REGISTRY,
    SlotBehavior,
    SlotConfig,
    SlotSignal,
    SlotType,
    default_slot_allocations,
)

# =============================================================================
# Helpers
# =============================================================================


def _make_trader(
    instance_id: str = "trader-001",
    status: str = "active",
    traits: dict | None = None,
) -> HivemindTrader:
    t = HivemindTrader(
        instance_id=instance_id,
        template_id="template-x",
        coach_id="coach-y",
        original_traits=traits or {"patience": 0.6, "regime_sensitivity": 0.7},
        current_traits=traits or {"patience": 0.6, "regime_sensitivity": 0.7},
        elo_rating=Decimal("1500.0"),
        status=status,
    )
    return t


def _make_coach(allocations: dict | None = None) -> Coach:
    c = Coach(
        coach_id="coach-001",
        name="TestCoach",
        slot_allocations=allocations or default_slot_allocations(),
    )
    return c


# =============================================================================
# SLOT_REGISTRY
# =============================================================================


class TestSlotRegistry:
    """CONTRACT: registry has all 5 slot types; only TRADER is implemented."""

    def test_all_slot_types_in_registry(self):
        for st in SlotType:
            assert st in SLOT_REGISTRY

    def test_trader_is_implemented(self):
        assert SLOT_REGISTRY[SlotType.TRADER].is_implemented is True

    def test_others_not_implemented(self):
        for st in (
            SlotType.SENTIMENT,
            SlotType.RISK,
            SlotType.MACRO,
            SlotType.ORDERFLOW,
        ):
            assert SLOT_REGISTRY[st].is_implemented is False

    def test_trader_behavior_is_vote(self):
        assert SLOT_REGISTRY[SlotType.TRADER].behavior == SlotBehavior.VOTE

    def test_risk_behavior_is_veto(self):
        assert SLOT_REGISTRY[SlotType.RISK].behavior == SlotBehavior.VETO

    def test_sentiment_behavior_is_bias(self):
        assert SLOT_REGISTRY[SlotType.SENTIMENT].behavior == SlotBehavior.BIAS

    def test_macro_behavior_is_context(self):
        assert SLOT_REGISTRY[SlotType.MACRO].behavior == SlotBehavior.CONTEXT

    def test_orderflow_behavior_is_context(self):
        assert SLOT_REGISTRY[SlotType.ORDERFLOW].behavior == SlotBehavior.CONTEXT

    def test_trader_min_count_3(self):
        assert SLOT_REGISTRY[SlotType.TRADER].min_count == 3

    def test_trader_max_count_15(self):
        assert SLOT_REGISTRY[SlotType.TRADER].max_count == 15


# =============================================================================
# default_slot_allocations
# =============================================================================


class TestDefaultSlotAllocations:
    def test_trader_is_5(self):
        assert default_slot_allocations()["trader"] == 5

    def test_others_are_zero(self):
        d = default_slot_allocations()
        for key in ("sentiment", "risk", "macro", "orderflow"):
            assert d[key] == 0

    def test_all_slot_types_present(self):
        d = default_slot_allocations()
        for st in SlotType:
            assert st.value in d


# =============================================================================
# TraderSlotProvider
# =============================================================================


class TestTraderSlotProvider:
    def test_slot_type_is_trader(self):
        p = TraderSlotProvider(_make_trader())
        assert p.slot_type == SlotType.TRADER

    def test_is_available_active_trader(self):
        p = TraderSlotProvider(_make_trader(status="active"))
        assert p.is_available() is True

    def test_not_available_retired_trader(self):
        p = TraderSlotProvider(_make_trader(status="retired"))
        assert p.is_available() is False

    def test_not_available_dead_trader(self):
        p = TraderSlotProvider(_make_trader(status="dead"))
        assert p.is_available() is False

    def test_bull_regime_produces_long(self):
        p = TraderSlotProvider(_make_trader(traits={"patience": 0.6, "regime_sensitivity": 0.8}))
        sig = p.get_signal("BTC", None, {"regime": "bull"})
        assert sig.direction == 1
        assert sig.confidence > 0.0
        assert sig.behavior == SlotBehavior.VOTE

    def test_bear_regime_produces_short(self):
        p = TraderSlotProvider(_make_trader(traits={"patience": 0.6, "regime_sensitivity": 0.8}))
        sig = p.get_signal("BTC", None, {"regime": "bear"})
        assert sig.direction == -1

    def test_unknown_regime_produces_wait(self):
        p = TraderSlotProvider(_make_trader())
        sig = p.get_signal("BTC", None, {"regime": "chop"})
        assert sig.direction == 0
        assert sig.confidence == pytest.approx(0.0)

    def test_low_patience_suppresses_signal(self):
        """patience <= 0.3 → wait even in a bullish regime."""
        p = TraderSlotProvider(_make_trader(traits={"patience": 0.1, "regime_sensitivity": 0.9}))
        sig = p.get_signal("BTC", None, {"regime": "bull"})
        assert sig.direction == 0

    def test_confidence_clamped_to_0_1(self):
        p = TraderSlotProvider(_make_trader(traits={"patience": 0.9, "regime_sensitivity": 5.0}))
        sig = p.get_signal("BTC", None, {"regime": "bull"})
        assert 0.0 <= sig.confidence <= 1.0

    def test_signal_slot_type_is_trader(self):
        p = TraderSlotProvider(_make_trader())
        sig = p.get_signal("BTC", None, {"regime": "bull"})
        assert sig.slot_type == SlotType.TRADER

    def test_is_abstract_subclass(self):
        assert issubclass(TraderSlotProvider, BaseSlotProvider)


# =============================================================================
# Stub providers
# =============================================================================


class TestStubProviders:
    @pytest.mark.parametrize(
        "cls, expected_type",
        [
            (SentimentSlotProvider, SlotType.SENTIMENT),
            (RiskSlotProvider, SlotType.RISK),
            (MacroSlotProvider, SlotType.MACRO),
            (OrderflowSlotProvider, SlotType.ORDERFLOW),
        ],
    )
    def test_slot_type(self, cls, expected_type):
        assert cls().slot_type == expected_type

    @pytest.mark.parametrize(
        "cls",
        [SentimentSlotProvider, RiskSlotProvider, MacroSlotProvider, OrderflowSlotProvider],
    )
    def test_not_available(self, cls):
        assert cls().is_available() is False

    @pytest.mark.parametrize(
        "cls",
        [SentimentSlotProvider, RiskSlotProvider, MacroSlotProvider, OrderflowSlotProvider],
    )
    def test_get_signal_returns_slot_signal(self, cls):
        sig = cls().get_signal("BTC", None, {})
        assert isinstance(sig, SlotSignal)

    @pytest.mark.parametrize(
        "cls",
        [SentimentSlotProvider, RiskSlotProvider, MacroSlotProvider, OrderflowSlotProvider],
    )
    def test_is_abstract_subclass(self, cls):
        assert issubclass(cls, BaseSlotProvider)


# =============================================================================
# get_active_providers
# =============================================================================


class TestGetActiveProviders:
    """CONTRACT: builds provider list from coach allocation, excludes unavailable."""

    def test_five_active_traders_from_default_allocation(self):
        coach = _make_coach()
        traders = [_make_trader(f"t{i}") for i in range(5)]
        providers = get_active_providers(coach, traders)
        assert len(providers) == 5
        assert all(isinstance(p, TraderSlotProvider) for p in providers)

    def test_fewer_traders_than_requested_gives_fewer_providers(self):
        coach = _make_coach({"trader": 5})
        traders = [_make_trader("t1"), _make_trader("t2")]  # only 2
        providers = get_active_providers(coach, traders)
        assert len(providers) == 2

    def test_retired_traders_excluded(self):
        coach = _make_coach({"trader": 3})
        traders = [
            _make_trader("t1", status="active"),
            _make_trader("t2", status="retired"),
            _make_trader("t3", status="active"),
        ]
        providers = get_active_providers(coach, traders)
        assert len(providers) == 2

    def test_unimplemented_slot_type_falls_back_to_trader(self):
        """Requesting 2 SENTIMENT slots → 2 additional TRADER providers."""
        coach = _make_coach({"trader": 2, "sentiment": 2})
        traders = [_make_trader(f"t{i}") for i in range(4)]
        providers = get_active_providers(coach, traders)
        # All 4 should be TraderSlotProvider (sentiment falls back to trader)
        assert all(isinstance(p, TraderSlotProvider) for p in providers)
        assert len(providers) == 4

    def test_zero_count_slot_produces_no_providers(self):
        coach = _make_coach({"trader": 0})
        traders = [_make_trader("t1")]
        providers = get_active_providers(coach, traders)
        assert providers == []

    def test_unknown_slot_type_name_skipped(self):
        coach = _make_coach({"trader": 2, "dragon": 1})
        traders = [_make_trader("t1"), _make_trader("t2")]
        providers = get_active_providers(coach, traders)
        assert len(providers) == 2  # "dragon" skipped, 2 TRADER providers

    def test_providers_only_from_active_traders(self):
        coach = _make_coach({"trader": 3})
        traders = [_make_trader(f"t{i}", status="dead") for i in range(3)]
        providers = get_active_providers(coach, traders)
        assert providers == []

    def test_custom_registry_overrides_default(self):
        """A custom registry where SENTIMENT is implemented returns stub providers."""
        custom_registry = dict(SLOT_REGISTRY)
        # Mark SENTIMENT as implemented (still uses stub class which is_available=False)
        custom_registry[SlotType.SENTIMENT] = SlotConfig(
            behavior=SlotBehavior.BIAS,
            min_count=0,
            max_count=5,
            is_implemented=True,
            source_description="Test only",
        )
        coach = _make_coach({"sentiment": 2})
        providers = get_active_providers(coach, [], slot_registry=custom_registry)
        # SentimentSlotProvider.is_available() → False → excluded
        assert providers == []

    def test_none_slot_allocations_defaults_to_five_trader(self):
        """Coach with slot_allocations=None gets 5 TRADER slots (default)."""
        coach = _make_coach()
        coach.slot_allocations = None
        traders = [_make_trader(f"t{i}") for i in range(5)]
        providers = get_active_providers(coach, traders)
        assert len(providers) == 5

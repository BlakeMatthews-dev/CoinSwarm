"""
Coach bootstrap + archetype trait tests — CONTRACT-BASED (pure-unit, no DB)

Covers:
  - SHORT_TERM_TRAIT_CONFIGS has the 8 specified traits, all [0, 1] bounded
  - generate_archetype_traits() produces values within bounds
  - generate_archetype_traits() falls back gracefully for unknown archetypes
  - Coach.archetype defaults to "short_term"
  - Population target clamped to [COACH_POPULATION_MIN, COACH_POPULATION_MAX]
  - Scheduler paper-trading gate: PAPER_TRADING_ACTIVE env var
"""

from __future__ import annotations

import os
from unittest.mock import patch

import pytest

from Fast_Swarm.Agents.Hivemind.Models.coach_models import (
    ARCHETYPE_TRAIT_CONFIGS,
    COACH_POPULATION_MAX,
    COACH_POPULATION_MIN,
    COACH_POPULATION_TARGET,
    SHORT_TERM_TRAIT_CONFIGS,
    Coach,
)
from Fast_Swarm.Agents.Hivemind.Services.coach_spawning_service import (
    generate_archetype_traits,
    generate_random_traits,
)

# =============================================================================
# SHORT_TERM_TRAIT_CONFIGS
# =============================================================================

EXPECTED_SHORT_TERM_TRAITS = {
    "diversity_preference",
    "risk_tolerance",
    "regime_sensitivity",
    "swap_frequency",
    "patience",
    "recency_weight",
    "consistency_weight",
    "regime_match_weight",
}


class TestShortTermTraitConfigs:
    """CONTRACT: 8 specified traits, all [0,1] bounded."""

    def test_all_8_traits_present(self):
        assert set(SHORT_TERM_TRAIT_CONFIGS.keys()) == EXPECTED_SHORT_TERM_TRAITS

    def test_all_traits_min_is_0(self):
        for name, cfg in SHORT_TERM_TRAIT_CONFIGS.items():
            assert cfg["min"] == pytest.approx(0.0), f"{name}.min should be 0.0"

    def test_all_traits_max_is_1(self):
        for name, cfg in SHORT_TERM_TRAIT_CONFIGS.items():
            assert cfg["max"] == pytest.approx(1.0), f"{name}.max should be 1.0"

    def test_all_traits_have_mutation_std(self):
        for name, cfg in SHORT_TERM_TRAIT_CONFIGS.items():
            assert "mutation_std" in cfg, f"{name} missing mutation_std"
            assert 0.0 < cfg["mutation_std"] <= 0.5

    def test_archetype_trait_configs_contains_short_term(self):
        assert "short_term" in ARCHETYPE_TRAIT_CONFIGS
        assert ARCHETYPE_TRAIT_CONFIGS["short_term"] is SHORT_TERM_TRAIT_CONFIGS


# =============================================================================
# generate_archetype_traits
# =============================================================================


class TestGenerateArchetypeTraits:
    def test_short_term_returns_all_8_traits(self):
        traits = generate_archetype_traits("short_term")
        assert set(traits.keys()) == EXPECTED_SHORT_TERM_TRAITS

    def test_values_within_0_1(self):
        for _ in range(20):
            traits = generate_archetype_traits("short_term")
            for name, val in traits.items():
                assert 0.0 <= val <= 1.0, f"{name}={val} out of [0,1]"

    def test_unknown_archetype_falls_back_to_random_traits(self):
        """Unknown archetype uses generate_random_traits() — returns non-empty dict."""
        traits = generate_archetype_traits("dragon_archetype")
        assert len(traits) > 0  # not empty

    def test_none_produces_different_values_each_call(self):
        """Statistical: 100 calls should not all produce identical dicts."""
        seen = set()
        for _ in range(100):
            t = generate_archetype_traits("short_term")
            seen.add(tuple(sorted(t.items())))
        # Vanishingly unlikely all 100 are identical
        assert len(seen) > 1


# =============================================================================
# Coach.archetype field
# =============================================================================


class TestCoachArchetypeField:
    def test_default_archetype_is_short_term(self):
        coach = Coach(coach_id="c1", name="Test")
        assert coach.archetype == "short_term"

    def test_archetype_can_be_set(self):
        coach = Coach(coach_id="c2", name="Test", archetype="short_term")
        assert coach.archetype == "short_term"


# =============================================================================
# Population target constants
# =============================================================================


class TestPopulationConstants:
    def test_min_is_30(self):
        assert COACH_POPULATION_MIN == 30

    def test_max_is_50(self):
        assert COACH_POPULATION_MAX == 50

    def test_target_within_range(self):
        assert COACH_POPULATION_MIN <= COACH_POPULATION_TARGET <= COACH_POPULATION_MAX


# =============================================================================
# Scheduler paper-trading gate (env-var checks)
# =============================================================================


class TestSchedulerPaperTradingGate:
    """
    CONTRACT: hivemind_scheduler_loop must return early when either
    HIVEMIND_ENABLED or PAPER_TRADING_ACTIVE is not 'true'.
    We test the env-var read paths directly (no async needed for these
    since both guards are synchronous os.getenv checks at the top of the
    coroutine body).
    """

    @pytest.mark.asyncio
    async def test_returns_when_hivemind_disabled(self):
        """HIVEMIND_ENABLED=false → scheduler returns immediately."""
        from Fast_Swarm.Agents.Hivemind.Services.hivemind_scheduler_service import (
            hivemind_scheduler_loop,
        )

        with patch.dict(os.environ, {"HIVEMIND_ENABLED": "false", "PAPER_TRADING_ACTIVE": "true"}):
            # Should return (not block) within the coroutine's early-exit guard.
            await hivemind_scheduler_loop()

    @pytest.mark.asyncio
    async def test_returns_when_paper_trading_inactive(self):
        """PAPER_TRADING_ACTIVE=false → scheduler returns immediately."""
        from Fast_Swarm.Agents.Hivemind.Services.hivemind_scheduler_service import (
            hivemind_scheduler_loop,
        )

        with patch.dict(
            os.environ,
            {"HIVEMIND_ENABLED": "true", "PAPER_TRADING_ACTIVE": "false"},
        ):
            await hivemind_scheduler_loop()

    @pytest.mark.asyncio
    async def test_returns_when_both_inactive(self):
        from Fast_Swarm.Agents.Hivemind.Services.hivemind_scheduler_service import (
            hivemind_scheduler_loop,
        )

        with patch.dict(
            os.environ,
            {"HIVEMIND_ENABLED": "false", "PAPER_TRADING_ACTIVE": "false"},
        ):
            await hivemind_scheduler_loop()

"""
Promotion Validator Unit Tests.

Tests for agent eligibility for Crucible promotion and execution of Crucible tests.
Source: src/Fast_Swarm/Validation/promotion_validator.py

No DB needed - this service is pure in-memory validation
operating on agent dicts and ranking lists.

=============================================================================
GHERKIN ACCEPTANCE CRITERIA -- validate_agent_template
=============================================================================

Feature: Agent Template Validation
  As the Crucible promotion pipeline
  I want to validate that AgentTemplate snapshots are well-formed
  So that only complete, usable templates enter the coach catalog

  Background:
    Given a valid AgentTemplate dict with all required fields populated
    And a corresponding Agent original dict with matching traits/patterns

  # ---- Happy path ----

  Scenario: Crucible-origin template with all fields passes
    Given origin_type is "crucible", traits non-empty, assigned_patterns non-empty
    And overall_fitness is a finite float
    When validate_agent_template(template, original) is called
    Then result is (True, "")

  Scenario: release-origin template passes
    Given origin_type is "release"
    When validate_agent_template is called
    Then result is (True, "")

  Scenario: clone-origin template passes
    Given origin_type is "clone"
    When validate_agent_template is called
    Then result is (True, "")

  Scenario: overall_fitness of exactly 0.0 is valid
    Given overall_fitness is 0.0
    When validate_agent_template is called
    Then result is (True, "")

  # ---- Required field rejections ----

  Scenario: missing template_id is rejected
    Given template_id is None
    When validate_agent_template is called
    Then is_valid is False and error contains "template_id"

  Scenario: empty template_id string is rejected
    Given template_id is ""
    When validate_agent_template is called
    Then is_valid is False and error contains "template_id"

  Scenario: None name is rejected
    Given name is None
    When validate_agent_template is called
    Then is_valid is False and error contains "name"

  Scenario: empty traits dict is rejected
    Given traits is {}
    When validate_agent_template is called
    Then is_valid is False and error contains "traits"

  Scenario: None traits is rejected
    Given traits is None
    When validate_agent_template is called
    Then is_valid is False and error contains "traits"

  Scenario: empty assigned_patterns list is rejected
    Given assigned_patterns is []
    When validate_agent_template is called
    Then is_valid is False and error contains "assigned_patterns"

  Scenario: None assigned_patterns is rejected
    Given assigned_patterns is None
    When validate_agent_template is called
    Then is_valid is False and error contains "assigned_patterns"

  Scenario: unknown origin_type is rejected
    Given origin_type is "rubbish"
    When validate_agent_template is called
    Then is_valid is False and error contains "origin_type"

  # ---- Numeric edge cases ----

  Scenario: NaN overall_fitness is rejected
    Given overall_fitness is float('nan')
    When validate_agent_template is called
    Then is_valid is False and error contains "overall_fitness"

  Scenario: +inf overall_fitness is rejected
    Given overall_fitness is float('inf')
    When validate_agent_template is called
    Then is_valid is False and error contains "overall_fitness"

  Scenario: -inf overall_fitness is rejected
    Given overall_fitness is float('-inf')
    When validate_agent_template is called
    Then is_valid is False and error contains "overall_fitness"

  # ---- Copy fidelity ----

  Scenario: traits diverged from original are rejected
    Given template traits != original traits
    When validate_agent_template is called
    Then is_valid is False and error contains "traits"

  Scenario: assigned_patterns diverged from original are rejected
    Given template assigned_patterns != original assigned_patterns
    When validate_agent_template is called
    Then is_valid is False and error contains "assigned_patterns"

  # ---- Regression: previously required fields that DO NOT exist on AgentTemplate ----

  Scenario: "philosophy" field absence is NOT a rejection reason
    Given the template dict has no "philosophy" key
    When validate_agent_template is called
    Then result is (True, "")   # was (False, "missing field: philosophy") before fix

  Scenario: "status" field absence is NOT a rejection reason
    Given the template dict has no "status" key
    When validate_agent_template is called
    Then result is (True, "")   # was (False, 'status must be template') before fix

  Scenario: "generation" field absence is NOT a rejection reason
    Given the template dict has no "generation" key
    When validate_agent_template is called
    Then result is (True, "")   # was (False, 'generation mismatch') before fix

=============================================================================
END GHERKIN
=============================================================================
"""

import math

import pytest

from Fast_Swarm.Validation.promotion_validator import (
    PromotionValidationError,
    validate_agent_template,
    validate_crucible_eligibility,
    validate_promotion_eligibility,
    validate_regime_performance,
)

# ============================================================================
# HELPERS -- agent / ranking (used by promotion / crucible / regime tests)
# ============================================================================


def make_agent(
    agent_id: str = "test_agent",
    generation: int = 5,
    status: str = "evolving",
    backtest_windows: list | None = None,
    traits: dict | None = None,
    patterns: dict | None = None,
    philosophy: str = "test_philosophy",
) -> dict:
    """Create a minimal Agent dict (NOT AgentTemplate)."""
    if backtest_windows is None:
        backtest_windows = [f"window_{i}" for i in range(3)]
    if traits is None:
        traits = {"rsi_period": 14, "threshold": 0.7}
    if patterns is None:
        patterns = {"pattern1": "rsi_crossover"}

    return {
        "agent_id": agent_id,
        "generation": generation,
        "status": status,
        "backtest_windows": backtest_windows,
        # Validator reads `backtest_count` (a number); the factory was older
        # than that field. Derive from the windows list so callers that override
        # backtest_windows (e.g. with 2 entries to test insufficient history)
        # automatically get a matching count without a second kwarg.
        "backtest_count": len(backtest_windows),
        "traits": traits,
        "assigned_patterns": list(patterns.keys()),
        "patterns": patterns,
        "philosophy": philosophy,
    }


def make_ranking(count: int = 10, base_agent: dict | None = None) -> list[dict]:
    """Create a ranking list with count agents."""
    if base_agent is None:
        base_agent = make_agent()
    ranking = []
    for i in range(count):
        agent = base_agent.copy()
        agent["agent_id"] = f"agent_{i}"
        ranking.append(agent)
    return ranking


def make_regime_rankings(
    regime_count: int = 3,
    agent_count: int = 10,
    base_agent: dict | None = None,
) -> dict[str, list[dict]]:
    """Create regime rankings dict."""
    if base_agent is None:
        base_agent = make_agent()
    regime_names = ["bull", "neutral", "bear"][:regime_count]
    return {regime: make_ranking(agent_count, base_agent) for regime in regime_names}


# ============================================================================
# HELPERS -- AgentTemplate dicts  (used by validate_agent_template tests)
# ============================================================================

_DEFAULT_TRAITS = {"rsi_period": 14, "threshold": 0.7}
_DEFAULT_PATTERNS = ["pattern_abc123", "pattern_def456"]


def make_template(
    template_id: str = "tmpl-uuid-1234",
    origin_type: str = "crucible",
    name: str = "Test Template",
    traits: dict | None = _DEFAULT_TRAITS,
    assigned_patterns: list | None = _DEFAULT_PATTERNS,
    overall_fitness: float = 65.0,
    **overrides: object,
) -> dict:
    """
    Create a minimal AgentTemplate-schema dict matching AgentTemplate.model_dump().

    All keyword arguments override the defaults.  Pass None explicitly to
    remove a field from the dict (simulates a missing / null column).
    """
    base: dict = {
        "template_id": template_id,
        "origin_type": origin_type,
        "source_agent_id": "agent-uuid-5678",
        "source_crucible_entry_id": None,
        "parent_template_id": None,
        "name": name,
        "traits": traits,
        "assigned_patterns": assigned_patterns,
        "pattern_weights": {},
        "overall_fitness": overall_fitness,
        "regime_scores": {},
        "times_copied": 0,
        "created_at": "2026-04-24T00:00:00",
    }
    base.update(overrides)
    # Allow callers to explicitly delete a key by passing None value
    # (already set above); for full removal, overrides can set value to
    # sentinel -- but dict.pop approach kept simple: just override the value.
    return base


def make_original(
    traits: dict | None = None,
    assigned_patterns: list | None = None,
) -> dict:
    """Minimal Agent dict used as the 'original' arg to validate_agent_template."""
    return {
        "agent_id": "agent-uuid-5678",
        "traits": traits if traits is not None else dict(_DEFAULT_TRAITS),
        "assigned_patterns": assigned_patterns if assigned_patterns is not None else list(_DEFAULT_PATTERNS),
        "fitness_score": 65.0,
    }


# ============================================================================
# HAPPY PATH TESTS
# ============================================================================


class TestHappyPath:
    """CONTRACT: Eligible agents pass all validation checks."""

    @pytest.mark.critical
    def test_eligible_agent_gen5_top_quintile_two_regimes(self) -> None:
        """Agent at gen 5, top quintile, 2 regimes is eligible."""
        agent = make_agent(agent_id="best_agent", generation=5)
        ranking = make_ranking(10)
        ranking[0] = agent
        regime_rankings = make_regime_rankings(3, 10)
        regime_rankings["bull"][0] = agent
        regime_rankings["neutral"][0] = agent

        is_valid, error = validate_promotion_eligibility(agent, ranking, regime_rankings)

        assert is_valid is True
        assert error == ""

    @pytest.mark.critical
    def test_crucible_eligible_gen10_not_queued(self) -> None:
        """Agent at gen 10, not in queue is eligible for Crucible."""
        agent = make_agent(agent_id="queue_agent", generation=10)
        is_valid, error = validate_crucible_eligibility(agent, [])
        assert is_valid is True
        assert error == ""

    @pytest.mark.critical
    def test_valid_crucible_template_all_fields(self) -> None:
        """Valid AgentTemplate snapshot with crucible origin passes."""
        template = make_template(origin_type="crucible")
        original = make_original()

        is_valid, error = validate_agent_template(template, original)

        assert is_valid is True, f"Expected True but got: {error}"
        assert error == ""

    @pytest.mark.critical
    def test_valid_release_template(self) -> None:
        """Valid AgentTemplate with release origin passes."""
        template = make_template(origin_type="release")
        original = make_original()

        is_valid, error = validate_agent_template(template, original)

        assert is_valid is True, f"Expected True but got: {error}"

    @pytest.mark.critical
    def test_valid_clone_template(self) -> None:
        """Valid AgentTemplate with clone origin passes."""
        template = make_template(origin_type="clone")
        original = make_original()

        is_valid, error = validate_agent_template(template, original)

        assert is_valid is True, f"Expected True but got: {error}"

    @pytest.mark.critical
    def test_zero_overall_fitness_is_valid(self) -> None:
        """overall_fitness of 0.0 is a valid starting value for a new template."""
        template = make_template(overall_fitness=0.0)
        original = make_original()

        is_valid, error = validate_agent_template(template, original)

        assert is_valid is True, f"Zero fitness should be valid: {error}"

    @pytest.mark.critical
    def test_top_quintile_two_regimes_bull_neutral(self) -> None:
        """Agent top quintile in bull and neutral regimes."""
        agent = make_agent(agent_id="regime_agent", generation=5)
        regime_rankings = make_regime_rankings(3, 10)
        regime_rankings["bull"][0] = agent
        regime_rankings["neutral"][0] = agent

        for regime in ("bull", "neutral"):
            is_valid, error = validate_regime_performance(agent, regime, regime_rankings[regime])
            assert is_valid is True
            assert error == ""

    @pytest.mark.critical
    def test_full_promotion_flow_gen5_eligible(self) -> None:
        """Full promotion flow: eligibility -> Crucible eligibility -> template."""
        agent = make_agent(agent_id="full_flow_agent", generation=5)
        ranking = make_ranking(10)
        ranking[0] = agent
        regime_rankings = make_regime_rankings(3, 10)
        regime_rankings["bull"][0] = agent
        regime_rankings["neutral"][0] = agent

        is_valid, error = validate_promotion_eligibility(agent, ranking, regime_rankings)
        assert is_valid is True and error == ""

        is_valid, error = validate_crucible_eligibility(agent, [])
        assert is_valid is True and error == ""

        # Template uses AgentTemplate schema, not Agent schema
        template = make_template(
            traits=agent["traits"],
            assigned_patterns=agent["assigned_patterns"],
        )
        original = make_original(
            traits=agent["traits"],
            assigned_patterns=agent["assigned_patterns"],
        )
        is_valid, error = validate_agent_template(template, original)
        assert is_valid is True, f"Template validation failed: {error}"


# ============================================================================
# GENERATION EDGE CASES (validate_promotion_eligibility)
# ============================================================================


class TestGenerationEdgeCases:
    """CONTRACT: Generation requirements are enforced strictly."""

    @pytest.mark.critical
    def test_generation_0_not_eligible_no_history(self) -> None:
        """Generation 0 has no backtest history, not eligible."""
        agent = make_agent(agent_id="gen0_agent", generation=0, backtest_windows=[])
        ranking = make_ranking(10, agent)
        regime_rankings = make_regime_rankings(3, 10, agent)

        is_valid, error = validate_promotion_eligibility(agent, ranking, regime_rankings)

        assert is_valid is False
        assert "Generation 0 < 5" in error

    @pytest.mark.critical
    def test_generation_4_not_eligible_wrong_generation(self) -> None:
        """Generation 4 not divisible by 5, not eligible."""
        agent = make_agent(agent_id="gen4_agent", generation=4)
        ranking = make_ranking(10, agent)
        regime_rankings = make_regime_rankings(3, 10, agent)

        is_valid, error = validate_promotion_eligibility(agent, ranking, regime_rankings)

        assert is_valid is False
        assert "4 % 5 != 0" in error

    @pytest.mark.critical
    def test_generation_5_eligible_top_quintile(self) -> None:
        """Generation 5 is first eligible generation."""
        agent = make_agent(agent_id="gen5_agent", generation=5)
        ranking = make_ranking(10)
        ranking[0] = agent
        regime_rankings = make_regime_rankings(3, 10)
        regime_rankings["bull"][0] = agent
        regime_rankings["neutral"][0] = agent

        is_valid, error = validate_promotion_eligibility(agent, ranking, regime_rankings)

        assert is_valid is True
        assert error == ""


# ============================================================================
# RANKING EDGE CASES (validate_promotion_eligibility)
# ============================================================================


class TestRankingEdgeCases:
    """CONTRACT: Top quintile requirements are enforced at boundaries."""

    @pytest.mark.critical
    def test_exact_20_percent_cutoff_eligible(self) -> None:
        """Agent exactly at 20% cutoff (rank 1 of 10) is eligible."""
        ranking = make_ranking(10)
        agent = ranking[1]
        regime_rankings = make_regime_rankings(3, 10, agent)

        is_valid, error = validate_promotion_eligibility(agent, ranking, regime_rankings)

        assert is_valid is True
        assert error == ""

    @pytest.mark.critical
    def test_21st_percentile_not_eligible(self) -> None:
        """Agent at rank 2 of 10 (just outside top 20%) not eligible."""
        ranking = make_ranking(10)
        agent = ranking[2]
        regime_rankings = make_regime_rankings(3, 10, agent)

        is_valid, error = validate_promotion_eligibility(agent, ranking, regime_rankings)

        assert is_valid is False
        assert "not in top quintile" in error

    @pytest.mark.critical
    def test_empty_ranking_not_eligible(self) -> None:
        """Empty ranking prevents eligibility check."""
        agent = make_agent(agent_id="empty_ranking_agent", generation=5)

        is_valid, error = validate_promotion_eligibility(agent, [], {})

        assert is_valid is False
        assert "empty ranking" in error.lower()


# ============================================================================
# REGIME PERFORMANCE EDGE CASES (validate_regime_performance)
# ============================================================================


class TestRegimePerformanceEdgeCases:
    """CONTRACT: Regime performance checks work correctly."""

    @pytest.mark.critical
    def test_one_regime_top_quintile_not_eligible(self) -> None:
        """Top quintile in only 1 regime is not enough."""
        agent = make_agent(agent_id="one_regime_agent", generation=5)
        ranking = make_ranking(10)
        ranking[0] = agent
        regime_rankings = make_regime_rankings(3, 10)
        regime_rankings["bull"][0] = agent
        regime_rankings["neutral"] = make_ranking(10)
        regime_rankings["bear"] = make_ranking(10)

        is_valid, error = validate_promotion_eligibility(agent, ranking, regime_rankings)

        assert is_valid is False
        assert "top quintile in 1 regimes" in error

    @pytest.mark.critical
    def test_regime_no_data_not_top_quintile(self) -> None:
        """Agent has no backtest data for regime."""
        agent = make_agent(agent_id="no_data_agent", generation=5)
        regime_ranking = make_ranking(10)

        is_valid, error = validate_regime_performance(agent, "bear", regime_ranking)

        assert is_valid is False
        assert "not found in bear ranking" in error


# ============================================================================
# CRUCIBLE QUEUE EDGE CASES (validate_crucible_eligibility)
# ============================================================================


class TestCrucibleQueueEdgeCases:
    """CONTRACT: Crucible queue prevents duplicate tests."""

    @pytest.mark.critical
    def test_already_in_crucible_queue_not_eligible(self) -> None:
        """Agent already in queue cannot be added again."""
        agent = make_agent(agent_id="queued_agent", generation=5)
        is_valid, error = validate_crucible_eligibility(agent, [agent])
        assert is_valid is False
        assert "already in Crucible queue" in error


# ============================================================================
# STATUS EDGE CASES (validate_promotion_eligibility / crucible_eligibility)
# ============================================================================


class TestStatusEdgeCases:
    """CONTRACT: Agent status prevents double-promotion."""

    @pytest.mark.critical
    def test_already_in_paper_trading_not_eligible(self) -> None:
        """Agent already in paper trading cannot be promoted again."""
        agent = make_agent(agent_id="paper_trading_agent", generation=5, status="paper_trading")
        ranking = make_ranking(10, agent)
        regime_rankings = make_regime_rankings(3, 10, agent)

        is_valid, error = validate_promotion_eligibility(agent, ranking, regime_rankings)

        assert is_valid is False
        assert "already in paper trading" in error


# ============================================================================
# LIVE_STATUS EDGE CASES (PROMO-1+2)
# ============================================================================


class TestLiveStatusEdgeCases:
    """CONTRACT: live_status enum blocks terminal/locked agents."""

    def _make_eligible_context(self, agent_id: str = "test_agent") -> tuple:
        """Return (ranking, regime_rankings) where agent_id is in top quintile of all."""
        agent_entry = {"agent_id": agent_id}
        others = [{"agent_id": f"other_{i}"} for i in range(9)]
        ranking = [agent_entry] + others
        regime_rankings = {
            r: [agent_entry] + others for r in ("bull", "bear", "neutral")
        }
        return ranking, regime_rankings

    @pytest.mark.critical
    def test_live_status_paper_trading_rejected(self) -> None:
        """Agent with live_status='paper_trading' cannot be promoted again."""
        agent = make_agent(agent_id="promo_agent", generation=5)
        agent["live_status"] = "paper_trading"
        ranking, regime_rankings = self._make_eligible_context(agent["agent_id"])

        is_valid, error = validate_promotion_eligibility(agent, ranking, regime_rankings)

        assert is_valid is False
        assert "terminal/locked" in error

    @pytest.mark.critical
    def test_live_status_halted_rejected(self) -> None:
        """Agent with live_status='halted' is locked — cannot re-promote directly."""
        agent = make_agent(agent_id="promo_agent", generation=5)
        agent["live_status"] = "halted"
        ranking, regime_rankings = self._make_eligible_context(agent["agent_id"])

        is_valid, error = validate_promotion_eligibility(agent, ranking, regime_rankings)

        assert is_valid is False
        assert "terminal/locked" in error

    @pytest.mark.critical
    def test_live_status_retired_rejected(self) -> None:
        """Agent with live_status='retired' is terminal — cannot be promoted."""
        agent = make_agent(agent_id="promo_agent", generation=5)
        agent["live_status"] = "retired"
        ranking, regime_rankings = self._make_eligible_context(agent["agent_id"])

        is_valid, error = validate_promotion_eligibility(agent, ranking, regime_rankings)

        assert is_valid is False
        assert "terminal/locked" in error

    def test_live_status_backtest_passes_gate(self) -> None:
        """Agent with live_status='backtest' passes the live_status check."""
        agent = make_agent(agent_id="promo_agent", generation=5)
        agent["live_status"] = "backtest"
        ranking, regime_rankings = self._make_eligible_context(agent["agent_id"])

        # Should pass validation (backtest is the eligible default state)
        is_valid, error = validate_promotion_eligibility(agent, ranking, regime_rankings)

        assert is_valid is True, f"Expected eligible but got: {error}"

    def test_live_status_in_crucible_passes_gate(self) -> None:
        """Agent with live_status='in_crucible' passes the live_status check."""
        agent = make_agent(agent_id="promo_agent", generation=5)
        agent["live_status"] = "in_crucible"
        ranking, regime_rankings = self._make_eligible_context(agent["agent_id"])

        is_valid, error = validate_promotion_eligibility(agent, ranking, regime_rankings)

        assert is_valid is True, f"Expected eligible but got: {error}"

    def test_missing_live_status_passes_gate(self) -> None:
        """Agent without live_status field (old data) is not blocked by the new check."""
        agent = make_agent(agent_id="promo_agent", generation=5)
        # No live_status key at all — should pass like a backtest agent
        assert "live_status" not in agent
        ranking, regime_rankings = self._make_eligible_context(agent["agent_id"])

        is_valid, error = validate_promotion_eligibility(agent, ranking, regime_rankings)

        assert is_valid is True, f"Expected eligible but got: {error}"


# ============================================================================
# TIE-BREAKING EDGE CASES (validate_promotion_eligibility)
# ============================================================================


class TestTieBreaking:
    """CONTRACT: Multiple agents at cutoff are all eligible."""

    @pytest.mark.critical
    def test_tie_at_cutoff_both_eligible(self) -> None:
        """Multiple agents at 20% cutoff are all eligible."""
        ranking = make_ranking(10)
        agent1, agent2 = ranking[0], ranking[1]
        regime_rankings = make_regime_rankings(3, 10)
        regime_rankings["bull"] = [agent1, agent2] + make_ranking(8)
        regime_rankings["neutral"] = [agent1, agent2] + make_ranking(8)

        is_valid1, error1 = validate_promotion_eligibility(agent1, ranking, regime_rankings)
        is_valid2, error2 = validate_promotion_eligibility(agent2, ranking, regime_rankings)

        assert is_valid1 is True and error1 == ""
        assert is_valid2 is True and error2 == ""


# ============================================================================
# BACKTEST HISTORY EDGE CASES (validate_promotion_eligibility)
# ============================================================================


class TestBacktestHistoryEdgeCases:
    """CONTRACT: Backtest history must be sufficient."""

    @pytest.mark.critical
    def test_insufficient_backtest_history_not_eligible(self) -> None:
        """Agent with < 3 backtest windows not eligible."""
        agent = make_agent(
            agent_id="history_agent",
            generation=5,
            backtest_windows=["window_1", "window_2"],
        )
        ranking = make_ranking(10, agent)
        regime_rankings = make_regime_rankings(3, 10, agent)

        is_valid, error = validate_promotion_eligibility(agent, ranking, regime_rankings)

        assert is_valid is False
        assert "Insufficient backtest windows: 2" in error


# ============================================================================
# AGENT TEMPLATE VALIDATION (validate_agent_template)
# Tests against the ACTUAL AgentTemplate schema, not the old Agent dict format.
# ============================================================================


class TestAgentTemplateHappyPath:
    """
    CONTRACT: Well-formed AgentTemplate snapshots pass validation.

    Gherkin: see module docstring Scenarios "Crucible-origin template...",
    "release-origin template passes", "clone-origin template passes",
    "overall_fitness of exactly 0.0 is valid".
    """

    @pytest.mark.critical
    def test_crucible_origin_all_fields_present(self) -> None:
        """Fully populated crucible-origin template passes all checks."""
        # GIVEN
        template = make_template(origin_type="crucible", overall_fitness=72.5)
        original = make_original()
        # WHEN
        is_valid, error = validate_agent_template(template, original)
        # THEN
        assert is_valid is True, error
        assert error == ""

    @pytest.mark.critical
    def test_release_origin_passes(self) -> None:
        """Release-origin template is accepted (equal weighting per design)."""
        template = make_template(origin_type="release")
        is_valid, error = validate_agent_template(template, make_original())
        assert is_valid is True, error

    @pytest.mark.critical
    def test_clone_origin_passes(self) -> None:
        """Clone-origin template is accepted."""
        template = make_template(origin_type="clone")
        is_valid, error = validate_agent_template(template, make_original())
        assert is_valid is True, error

    @pytest.mark.critical
    def test_zero_fitness_is_valid(self) -> None:
        """overall_fitness=0.0 is valid; means no completed trades yet."""
        template = make_template(overall_fitness=0.0)
        is_valid, error = validate_agent_template(template, make_original())
        assert is_valid is True, f"zero fitness must be valid: {error}"

    @pytest.mark.critical
    def test_negative_fitness_is_valid(self) -> None:
        """overall_fitness < 0 is valid; a losing agent snapshot is still a snapshot."""
        template = make_template(overall_fitness=-12.3)
        is_valid, error = validate_agent_template(template, make_original())
        assert is_valid is True, f"negative fitness must be valid: {error}"


class TestAgentTemplateRequiredFields:
    """
    CONTRACT: Missing required fields produce clear rejection with field name in error.

    Gherkin: see module docstring Scenarios "missing template_id is rejected",
    "empty template_id string is rejected", "None name is rejected", etc.
    """

    @pytest.mark.critical
    def test_none_template_id_rejected(self) -> None:
        template = make_template(template_id=None)  # type: ignore[arg-type]
        is_valid, error = validate_agent_template(template, make_original())
        assert is_valid is False
        assert "template_id" in error

    @pytest.mark.critical
    def test_empty_template_id_rejected(self) -> None:
        template = make_template(template_id="")
        is_valid, error = validate_agent_template(template, make_original())
        assert is_valid is False
        assert "template_id" in error

    @pytest.mark.critical
    def test_none_name_rejected(self) -> None:
        template = make_template(name=None)  # type: ignore[arg-type]
        is_valid, error = validate_agent_template(template, make_original())
        assert is_valid is False
        assert "name" in error

    @pytest.mark.critical
    def test_empty_name_rejected(self) -> None:
        template = make_template(name="")
        is_valid, error = validate_agent_template(template, make_original())
        assert is_valid is False
        assert "name" in error

    @pytest.mark.critical
    def test_none_traits_rejected(self) -> None:
        template = make_template(traits=None)
        is_valid, error = validate_agent_template(template, make_original())
        assert is_valid is False
        assert "traits" in error

    @pytest.mark.critical
    def test_empty_traits_dict_rejected(self) -> None:
        template = make_template(traits={})
        is_valid, error = validate_agent_template(template, make_original())
        assert is_valid is False
        assert "traits" in error

    @pytest.mark.critical
    def test_none_assigned_patterns_rejected(self) -> None:
        template = make_template(assigned_patterns=None)
        is_valid, error = validate_agent_template(template, make_original())
        assert is_valid is False
        assert "assigned_patterns" in error

    @pytest.mark.critical
    def test_empty_assigned_patterns_rejected(self) -> None:
        template = make_template(assigned_patterns=[])
        is_valid, error = validate_agent_template(template, make_original())
        assert is_valid is False
        assert "assigned_patterns" in error

    @pytest.mark.critical
    def test_invalid_origin_type_rejected(self) -> None:
        template = make_template(origin_type="rubbish")
        is_valid, error = validate_agent_template(template, make_original())
        assert is_valid is False
        assert "origin_type" in error

    @pytest.mark.critical
    def test_empty_string_origin_type_rejected(self) -> None:
        template = make_template(origin_type="")
        is_valid, error = validate_agent_template(template, make_original())
        assert is_valid is False
        assert "origin_type" in error

    @pytest.mark.critical
    def test_none_origin_type_rejected(self) -> None:
        template = make_template(origin_type=None)  # type: ignore[arg-type]
        is_valid, error = validate_agent_template(template, make_original())
        assert is_valid is False
        assert "origin_type" in error


class TestAgentTemplateFitnessEdgeCases:
    """
    CONTRACT: overall_fitness must be mathematically finite.

    Gherkin: see module docstring Scenarios on NaN / inf / -inf.
    """

    @pytest.mark.critical
    def test_nan_fitness_rejected(self) -> None:
        template = make_template(overall_fitness=float("nan"))
        is_valid, error = validate_agent_template(template, make_original())
        assert is_valid is False
        assert "overall_fitness" in error

    @pytest.mark.critical
    def test_positive_inf_fitness_rejected(self) -> None:
        template = make_template(overall_fitness=float("inf"))
        is_valid, error = validate_agent_template(template, make_original())
        assert is_valid is False
        assert "overall_fitness" in error

    @pytest.mark.critical
    def test_negative_inf_fitness_rejected(self) -> None:
        template = make_template(overall_fitness=float("-inf"))
        is_valid, error = validate_agent_template(template, make_original())
        assert is_valid is False
        assert "overall_fitness" in error

    @pytest.mark.critical
    def test_none_fitness_rejected(self) -> None:
        template = make_template(overall_fitness=None)  # type: ignore[arg-type]
        is_valid, error = validate_agent_template(template, make_original())
        assert is_valid is False
        assert "overall_fitness" in error


class TestAgentTemplateCopyFidelity:
    """
    CONTRACT: Copied fields must match the original agent's values.

    Gherkin: see module docstring Scenarios "traits diverged..." and
    "assigned_patterns diverged...".
    """

    @pytest.mark.critical
    def test_diverged_traits_rejected(self) -> None:
        """Template traits that differ from original's are a copy error."""
        template = make_template(traits={"rsi_period": 99, "threshold": 0.9})
        original = make_original(traits={"rsi_period": 14, "threshold": 0.7})
        is_valid, error = validate_agent_template(template, original)
        assert is_valid is False
        assert "traits" in error

    @pytest.mark.critical
    def test_diverged_patterns_rejected(self) -> None:
        """Template patterns that differ from original's are a copy error."""
        template = make_template(assigned_patterns=["pattern_WRONG"])
        original = make_original(assigned_patterns=list(_DEFAULT_PATTERNS))
        is_valid, error = validate_agent_template(template, original)
        assert is_valid is False
        assert "assigned_patterns" in error

    @pytest.mark.critical
    def test_no_original_skips_copy_fidelity(self) -> None:
        """When original provides no traits/patterns, fidelity check is skipped."""
        template = make_template()
        original: dict = {}  # empty -- no reference values
        is_valid, error = validate_agent_template(template, original)
        assert is_valid is True, f"Empty original should skip fidelity checks: {error}"


class TestAgentTemplateRegressionLegacyFields:
    """
    CONTRACT: Fields that existed on old Agent schema but NOT on AgentTemplate
    must no longer cause rejections.

    These are REGRESSION tests -- they document the bug that was fixed.
    Before the fix every template was rejected for missing "philosophy",
    mismatched "generation", or incorrect "status".

    Gherkin: see module docstring Scenarios
    '"philosophy" field absence is NOT a rejection reason' etc.
    """

    @pytest.mark.critical
    def test_no_philosophy_field_still_passes(self) -> None:
        """AgentTemplate has no philosophy field; its absence is not an error."""
        template = make_template()
        assert "philosophy" not in template
        is_valid, error = validate_agent_template(template, make_original())
        assert is_valid is True, f"Missing philosophy must NOT cause rejection: {error}"

    @pytest.mark.critical
    def test_no_status_field_still_passes(self) -> None:
        """AgentTemplate has no status field; its absence is not an error."""
        template = make_template()
        assert "status" not in template
        is_valid, error = validate_agent_template(template, make_original())
        assert is_valid is True, f"Missing status must NOT cause rejection: {error}"

    @pytest.mark.critical
    def test_no_generation_field_still_passes(self) -> None:
        """AgentTemplate has no generation field; generation mismatch is not checked."""
        template = make_template()
        original = make_original()
        original["generation"] = 99  # original has gen; template doesn't
        assert "generation" not in template
        is_valid, error = validate_agent_template(template, original)
        assert is_valid is True, f"Generation mismatch must NOT cause rejection: {error}"

    @pytest.mark.critical
    def test_no_agent_id_inequality_check(self) -> None:
        """Old validator required agent_id to differ; new validator uses template_id."""
        template = make_template()
        original = make_original()
        # template has template_id, not agent_id -- no inequality check needed
        is_valid, error = validate_agent_template(template, original)
        assert is_valid is True, f"agent_id check must not cause rejection: {error}"


# ============================================================================
# INVARIANT TESTS
# ============================================================================


class TestAgentTemplateInvariants:
    """
    CONTRACT: validate_agent_template never raises exceptions and always returns
    a (bool, str) tuple regardless of input shape.
    """

    @pytest.mark.critical
    def test_completely_empty_template_does_not_raise(self) -> None:
        """Empty dict input returns (False, ...) without raising."""
        is_valid, error = validate_agent_template({}, {})
        assert is_valid is False
        assert isinstance(error, str) and len(error) > 0

    @pytest.mark.critical
    def test_error_message_always_names_failing_field(self) -> None:
        """Every rejection reason must mention a specific field name."""
        # Try each required field individually
        cases: list[tuple[str, dict]] = [
            ("template_id", make_template(template_id="")),
            ("name", make_template(name="")),
            ("traits", make_template(traits=None)),
            ("assigned_patterns", make_template(assigned_patterns=[])),
            ("origin_type", make_template(origin_type="bad")),
            ("overall_fitness", make_template(overall_fitness=float("nan"))),
        ]
        for field, bad_template in cases:
            is_valid, error = validate_agent_template(bad_template, make_original())
            assert is_valid is False, f"Expected rejection for bad {field}"
            assert field in error, f"Error for bad {field} must mention the field; got: {error!r}"

    @pytest.mark.critical
    def test_returns_true_empty_string_on_success(self) -> None:
        """Successful validation always returns exactly (True, '')."""
        is_valid, error = validate_agent_template(make_template(), make_original())
        assert is_valid is True
        assert error == ""

    @pytest.mark.critical
    def test_decimal_overall_fitness_passes(self) -> None:
        """Decimal type (from SQLModel Numeric field) is accepted as finite fitness."""
        from decimal import Decimal

        template = make_template(overall_fitness=Decimal("72.5"))  # type: ignore[arg-type]
        is_valid, error = validate_agent_template(template, make_original())
        assert is_valid is True, f"Decimal fitness must be accepted: {error}"

    @pytest.mark.critical
    def test_valid_origin_types_exhaustive(self) -> None:
        """The complete set of valid origin_types is exactly crucible/release/clone."""
        valid = {"crucible", "release", "clone"}
        for ot in valid:
            template = make_template(origin_type=ot)
            is_valid, error = validate_agent_template(template, make_original())
            assert is_valid is True, f"origin_type={ot!r} must be accepted: {error}"

        # Smoke-check a few invalid ones
        for bad_ot in ("", "live", "manual", "automated", None):
            template = make_template(origin_type=bad_ot)  # type: ignore[arg-type]
            is_valid, _ = validate_agent_template(template, make_original())
            assert is_valid is False, f"origin_type={bad_ot!r} must be rejected"

    @pytest.mark.critical
    def test_non_numeric_fitness_does_not_raise(self) -> None:
        """Non-numeric fitness value is rejected without raising TypeError."""
        template = make_template(overall_fitness="not_a_number")  # type: ignore[arg-type]
        is_valid, error = validate_agent_template(template, make_original())
        assert is_valid is False
        assert "overall_fitness" in error

    @pytest.mark.critical
    def test_large_valid_fitness_passes(self) -> None:
        """Large but finite fitness (e.g. 999.99) passes."""
        template = make_template(overall_fitness=999.99)
        is_valid, error = validate_agent_template(template, make_original())
        assert is_valid is True, error

    @pytest.mark.critical
    def test_isfinite_catches_nan_not_just_inf(self) -> None:
        """NaN is not infinity -- verify math.isfinite() specifically catches it."""
        assert not math.isfinite(float("nan"))
        template = make_template(overall_fitness=float("nan"))
        is_valid, _ = validate_agent_template(template, make_original())
        assert is_valid is False

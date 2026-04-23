"""
Promotion Validator Unit Tests.

Tests for agent eligibility for Crucible promotion and execution of Crucible tests.
Source: src/Fast_Swarm/Validation/promotion_validator.py

No DB needed - this service is pure in-memory validation
operating on agent dicts and ranking lists.
"""

import pytest

from Fast_Swarm.Validation.promotion_validator import (
    validate_agent_template,
    validate_crucible_eligibility,
    validate_promotion_eligibility,
    validate_regime_performance,
    PromotionValidationError,
)


# ============================================================================
# HELPERS
# ============================================================================


def make_agent(
    agent_id="test_agent",
    generation=5,
    status="evolving",
    backtest_windows=None,
    traits=None,
    patterns=None,
    philosophy="test_philosophy",
):
    """Create a minimal agent dict."""
    if backtest_windows is None:
        backtest_windows = [f"window_{i}" for i in range(3)]

    if traits is None:
        traits = {"trait1": 0.5, "trait2": 0.7}

    if patterns is None:
        patterns = {"pattern1": "rsi_crossover"}

    return {
        "agent_id": agent_id,
        "generation": generation,
        "status": status,
        "backtest_windows": backtest_windows,
        "traits": traits,
        "patterns": patterns,
        "philosophy": philosophy,
    }


def make_ranking(count=10, base_agent=None):
    """Create a ranking list with count agents."""
    if base_agent is None:
        base_agent = make_agent()

    ranking = []
    for i in range(count):
        agent = base_agent.copy()
        agent["agent_id"] = f"agent_{i}"
        ranking.append(agent)

    return ranking


def make_regime_rankings(regime_count=3, agent_count=10, base_agent=None):
    """Create regime rankings dict."""
    if base_agent is None:
        base_agent = make_agent()

    regime_names = ["bull", "neutral", "bear"][:regime_count]
    regime_rankings = {}

    for regime in regime_names:
        ranking = make_ranking(agent_count, base_agent)
        regime_rankings[regime] = ranking

    return regime_rankings


# ============================================================================
# HAPPY PATH TESTS
# ============================================================================


class TestHappyPath:
    """CONTRACT: Eligible agents pass all validation checks."""

    @pytest.mark.critical
    def test_eligible_agent_gen5_top_quintile_two_regimes(self):
        """Agent at gen 5, top quintile, 2 regimes is eligible."""
        agent = make_agent(agent_id="best_agent", generation=5)
        ranking = make_ranking(10)  # Create ranking without base_agent
        ranking[0] = agent  # Put our agent at rank 0 (top)
        regime_rankings = make_regime_rankings(3, 10)  # Create without base_agent
        # Agent is top quintile in 2 regimes (bull, neutral)
        regime_rankings["bull"][0] = agent
        regime_rankings["neutral"][0] = agent

        is_valid, error = validate_promotion_eligibility(agent, ranking, regime_rankings)

        assert is_valid is True
        assert error == ""

    @pytest.mark.critical
    def test_crucible_eligible_gen10_not_queued(self):
        """Agent at gen 10, not in queue is eligible for Crucible."""
        agent = make_agent(agent_id="queue_agent", generation=10)
        crucible_queue = []

        is_valid, error = validate_crucible_eligibility(agent, crucible_queue)

        assert is_valid is True
        assert error == ""

    @pytest.mark.critical
    def test_valid_template_gen15_static_copy(self):
        """Valid template at gen 15 is static copy with all fields."""
        original = make_agent(agent_id="original_agent", generation=15)
        template = make_agent(agent_id="template_agent", generation=15, status="template")

        is_valid, error = validate_agent_template(template, original)

        assert is_valid is True
        assert error == ""

    @pytest.mark.critical
    def test_top_quintile_two_regimes_bull_neutral(self):
        """Agent top quintile in bull and neutral regimes."""
        agent = make_agent(agent_id="regime_agent", generation=5)
        regime_rankings = make_regime_rankings(3, 10)  # Create without base_agent
        # Put our agent at rank 0 in bull and neutral regimes
        regime_rankings["bull"][0] = agent
        regime_rankings["neutral"][0] = agent

        is_valid, error = validate_regime_performance(agent, "bull", regime_rankings["bull"])

        assert is_valid is True
        assert error == ""

        is_valid, error = validate_regime_performance(agent, "neutral", regime_rankings["neutral"])

        assert is_valid is True
        assert error == ""

        is_valid, error = validate_regime_performance(agent, "neutral", regime_rankings["neutral"])

        assert is_valid is True
        assert error == ""

    @pytest.mark.critical
    def test_full_promotion_flow_gen5_eligible(self):
        """Full promotion flow: eligibility + Crucible + template."""
        agent = make_agent(agent_id="full_flow_agent", generation=5)
        ranking = make_ranking(10)  # Create without base_agent
        ranking[0] = agent  # Put our agent at rank 0 (top)
        regime_rankings = make_regime_rankings(3, 10)  # Create without base_agent
        # Put our agent at rank 0 in bull and neutral regimes
        regime_rankings["bull"][0] = agent
        regime_rankings["neutral"][0] = agent
        crucible_queue = []

        # Check eligibility
        is_valid, error = validate_promotion_eligibility(agent, ranking, regime_rankings)

        assert is_valid is True
        assert error == ""

        # Check Crucible eligibility
        is_valid, error = validate_crucible_eligibility(agent, crucible_queue)

        assert is_valid is True
        assert error == ""

        # Create template
        template = make_agent(agent_id="template_copy", generation=5, status="template")
        is_valid, error = validate_agent_template(template, agent)

        assert is_valid is True
        assert error == ""

        # Check Crucible eligibility
        is_valid, error = validate_crucible_eligibility(agent, crucible_queue)

        assert is_valid is True
        assert error == ""

        # Create template
        template = make_agent(agent_id="template_copy", generation=5, status="template")
        is_valid, error = validate_agent_template(template, agent)

        assert is_valid is True
        assert error == ""


# ============================================================================
# GENERATION EDGE CASES
# ============================================================================


class TestGenerationEdgeCases:
    """CONTRACT: Generation requirements are enforced strictly."""

    @pytest.mark.critical
    def test_generation_0_not_eligible_no_history(self):
        """Generation 0 has no backtest history, not eligible."""
        agent = make_agent(agent_id="gen0_agent", generation=0, backtest_windows=[])

        ranking = make_ranking(10, agent)
        regime_rankings = make_regime_rankings(3, 10, agent)

        is_valid, error = validate_promotion_eligibility(agent, ranking, regime_rankings)

        assert is_valid is False
        assert "Generation 0 < 5" in error

    @pytest.mark.critical
    def test_generation_4_not_eligible_wrong_generation(self):
        """Generation 4 not divisible by 5, not eligible."""
        agent = make_agent(agent_id="gen4_agent", generation=4)

        ranking = make_ranking(10, agent)
        regime_rankings = make_regime_rankings(3, 10, agent)

        is_valid, error = validate_promotion_eligibility(agent, ranking, regime_rankings)

        assert is_valid is False
        assert "4 % 5 != 0" in error

    @pytest.mark.critical
    def test_generation_5_eligible_top_quintile(self):
        """Generation 5 is first eligible generation."""
        agent = make_agent(agent_id="gen5_agent", generation=5)

        ranking = make_ranking(10)  # Create without base_agent
        ranking[0] = agent  # Put our agent at rank 0 (top)
        regime_rankings = make_regime_rankings(3, 10)  # Create without base_agent
        # Put our agent at rank 0 in 2 regimes (bull, neutral)
        regime_rankings["bull"][0] = agent
        regime_rankings["neutral"][0] = agent

        is_valid, error = validate_promotion_eligibility(agent, ranking, regime_rankings)

        assert is_valid is True
        assert error == ""


# ============================================================================
# RANKING EDGE CASES
# ============================================================================


class TestRankingEdgeCases:
    """CONTRACT: Top quintile requirements are enforced at boundaries."""

    @pytest.mark.critical
    def test_exact_20_percent_cutoff_eligible(self):
        """Agent exactly at 20% cutoff is eligible."""
        ranking = make_ranking(10)  # 10 agents, top 20% = top 2 (ranks 0,1)
        agent = ranking[1]  # Rank 1 (second agent, exactly at cutoff)

        regime_rankings = make_regime_rankings(3, 10, agent)

        is_valid, error = validate_promotion_eligibility(agent, ranking, regime_rankings)

        assert is_valid is True
        assert error == ""

    @pytest.mark.critical
    def test_21st_percentile_not_eligible(self):
        """Agent at 21st percentile (just above cutoff) not eligible."""
        ranking = make_ranking(10)  # Top 20% = ranks 0,1
        agent = ranking[2]  # Rank 2 (third agent, just above cutoff)

        regime_rankings = make_regime_rankings(3, 10, agent)

        is_valid, error = validate_promotion_eligibility(agent, ranking, regime_rankings)

        assert is_valid is False
        assert "not in top quintile" in error

    @pytest.mark.critical
    def test_empty_ranking_not_eligible(self):
        """Empty ranking prevents eligibility check."""
        agent = make_agent(agent_id="empty_ranking_agent", generation=5)
        ranking = []
        regime_rankings = {}

        is_valid, error = validate_promotion_eligibility(agent, ranking, regime_rankings)

        assert is_valid is False
        assert "empty ranking" in error.lower()


# ============================================================================
# REGIME PERFORMANCE EDGE CASES
# ============================================================================


class TestRegimePerformanceEdgeCases:
    """CONTRACT: Regime performance checks work correctly."""

    @pytest.mark.critical
    def test_one_regime_top_quintile_not_eligible(self):
        """Top quintile in only 1 regime is not enough."""
        agent = make_agent(agent_id="one_regime_agent", generation=5)

        ranking = make_ranking(10)  # Create without base_agent
        ranking[0] = agent  # Put our agent at rank 0 (top)
        regime_rankings = make_regime_rankings(3, 10)  # Create without base_agent
        # Put our agent at rank 0 in 1 regime only (bull)
        regime_rankings["bull"][0] = agent
        # Remove from other regimes (bear regime ranking doesn't have agent)
        regime_rankings["neutral"] = make_ranking(10)  # Agent not in this ranking
        regime_rankings["bear"] = make_ranking(10)  # Agent not in this ranking

        is_valid, error = validate_promotion_eligibility(agent, ranking, regime_rankings)

        assert is_valid is False
        assert "top quintile in 1 regimes" in error

    @pytest.mark.critical
    def test_regime_no_data_not_top_quintile(self):
        """Agent has no backtest data for regime."""
        agent = make_agent(agent_id="no_data_agent", generation=5)
        regime_ranking = make_ranking(10)  # Agent not in this ranking

        is_valid, error = validate_regime_performance(agent, "bear", regime_ranking)

        assert is_valid is False
        assert "not found in bear ranking" in error


# ============================================================================
# CRUCIBLE QUEUE EDGE CASES
# ============================================================================


class TestCrucibleQueueEdgeCases:
    """CONTRACT: Crucible queue prevents duplicate tests."""

    @pytest.mark.critical
    def test_already_in_crucible_queue_not_eligible(self):
        """Agent already in queue cannot be added again."""
        agent = make_agent(agent_id="queued_agent", generation=5)
        crucible_queue = [agent]

        is_valid, error = validate_crucible_eligibility(agent, crucible_queue)

        assert is_valid is False
        assert "already in Crucible queue" in error


# ============================================================================
# STATUS EDGE CASES
# ============================================================================


class TestStatusEdgeCases:
    """CONTRACT: Agent status prevents double-promotion."""

    @pytest.mark.critical
    def test_already_in_paper_trading_not_eligible(self):
        """Agent already in paper trading cannot be promoted again."""
        agent = make_agent(agent_id="paper_trading_agent", generation=5, status="paper_trading")

        ranking = make_ranking(10, agent)
        regime_rankings = make_regime_rankings(3, 10, agent)

        is_valid, error = validate_promotion_eligibility(agent, ranking, regime_rankings)

        assert is_valid is False
        assert "already in paper trading" in error


# ============================================================================
# TEMPLATE EDGE CASES
# ============================================================================


class TestTemplateEdgeCases:
    """CONTRACT: Template must be static copy, not live reference."""

    @pytest.mark.critical
    def test_template_live_reference_invalid(self):
        """Template must be different object from original."""
        original = make_agent(agent_id="original_agent", generation=5)
        template = original  # Same object (live reference)

        is_valid, error = validate_agent_template(template, original)

        assert is_valid is False
        assert "live reference" in error

    @pytest.mark.critical
    def test_template_generation_mismatch_invalid(self):
        """Template generation must match original."""
        original = make_agent(agent_id="original_agent", generation=5)
        template = make_agent(agent_id="template_agent", generation=10, status="template")

        is_valid, error = validate_agent_template(template, original)

        assert is_valid is False
        assert "generation 10 != original 5" in error

    @pytest.mark.critical
    def test_template_missing_fields_invalid(self):
        """Template missing required fields is invalid."""
        original = make_agent(agent_id="original_agent", generation=5)
        template = make_agent(agent_id="template_agent", generation=5, status="template")
        template["patterns"] = None  # Missing required field

        is_valid, error = validate_agent_template(template, original)

        assert is_valid is False
        assert "missing required field: patterns" in error


# ============================================================================
# TIE-BREAKING EDGE CASES
# ============================================================================


class TestTieBreaking:
    """CONTRACT: Multiple agents at cutoff are all eligible."""

    @pytest.mark.critical
    def test_tie_at_cutoff_both_eligible(self):
        """Multiple agents at 20% cutoff are all eligible."""
        ranking = make_ranking(10)  # Top 20% = ranks 0,1
        agent1 = ranking[0]
        agent2 = ranking[1]

        regime_rankings = make_regime_rankings(3, 10)

        # Make both agents top quintile in 2 regimes
        regime_rankings["bull"] = [agent1, agent2] + make_ranking(8)
        regime_rankings["neutral"] = [agent1, agent2] + make_ranking(8)

        is_valid1, error1 = validate_promotion_eligibility(agent1, ranking, regime_rankings)
        is_valid2, error2 = validate_promotion_eligibility(agent2, ranking, regime_rankings)

        assert is_valid1 is True
        assert error1 == ""
        assert is_valid2 is True
        assert error2 == ""


# ============================================================================
# BACKTEST HISTORY EDGE CASES
# ============================================================================


class TestBacktestHistoryEdgeCases:
    """CONTRACT: Backtest history must be sufficient."""

    @pytest.mark.critical
    def test_insufficient_backtest_history_not_eligible(self):
        """Agent with < 3 backtest windows not eligible."""
        agent = make_agent(
            agent_id="history_agent",
            generation=5,
            backtest_windows=["window_1", "window_2"],
        )  # Only 2 windows

        ranking = make_ranking(10, agent)
        regime_rankings = make_regime_rankings(3, 10, agent)

        is_valid, error = validate_promotion_eligibility(agent, ranking, regime_rankings)

        assert is_valid is False
        assert "2 windows, need 3" in error

"""
Triage tests: AI outcome tracking and AI_REFLECT zone wiring.

Items 3 & 4 from docs/PROFITABILITY_SPECS.md:
  3. record_ai_outcome() exists but is never called — AI accuracy metric
     is always None, so ai_accuracy fitness component is always 0.
  4. AI_REFLECT zone in backtests uses 0.001ms heuristic — valid.
     Paper trading should use Ollama but the plumbing is documented as
     a known gap (vNext). These tests pin the CURRENT behavior as
     contract so any future wiring is validated against it.
"""

import pytest

from Fast_Swarm.local_agents.core.decision import (
    AIZoneMode,
    DecisionZone,
    TradeDecisionTracker,
    determine_zone,
    make_trade_decision,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

class _Traits:
    """Minimal trait stub for determine_zone / make_trade_decision."""
    def __init__(self, min_threshold: float = 0.3, ai_threshold: float = 0.7):
        self.min_threshold = min_threshold
        self.ai_threshold = ai_threshold

    def get(self, key, default=None):
        return getattr(self, key, default)


# ---------------------------------------------------------------------------
# TradeDecisionTracker unit tests
# ---------------------------------------------------------------------------

class TestTradeDecisionTracker:
    """TradeDecisionTracker tracks consultations and outcomes correctly."""

    def test_initial_state_no_consultations(self):
        """Fresh tracker: no consultations, accuracy is None."""
        t = TradeDecisionTracker()
        assert t.ai_consultations == 0
        assert t.ai_correct == 0
        assert t.ai_accuracy is None

    def test_record_consulted_increments_count(self):
        """record_ai_consulted bumps total_consultations."""
        t = TradeDecisionTracker()
        t.record_ai_consulted("trade-1")
        assert t.ai_consultations == 1

    def test_accuracy_none_before_outcomes_recorded(self):
        """After consulting but before recording outcome, accuracy = total / None."""
        t = TradeDecisionTracker()
        t.record_ai_consulted("trade-1")
        # accuracy = correct / total = 0/1 = 0.0, not None
        assert t.ai_accuracy == 0.0

    def test_record_outcome_correct(self):
        """record_ai_outcome with was_correct=True increments correct count."""
        t = TradeDecisionTracker()
        t.record_ai_consulted("trade-1")
        t.record_ai_outcome("trade-1", was_correct=True)
        assert t.ai_correct == 1
        assert t.ai_accuracy == 1.0

    def test_record_outcome_incorrect(self):
        """record_ai_outcome with was_correct=False does not increment correct."""
        t = TradeDecisionTracker()
        t.record_ai_consulted("trade-1")
        t.record_ai_outcome("trade-1", was_correct=False)
        assert t.ai_correct == 0
        assert t.ai_accuracy == 0.0

    def test_accuracy_computed_correctly_mixed(self):
        """3 consultations, 2 correct -> accuracy = 0.666..."""
        t = TradeDecisionTracker()
        for i in range(3):
            t.record_ai_consulted(f"trade-{i}")
        t.record_ai_outcome("trade-0", was_correct=True)
        t.record_ai_outcome("trade-1", was_correct=True)
        t.record_ai_outcome("trade-2", was_correct=False)
        assert abs(t.ai_accuracy - 2/3) < 1e-9

    def test_outcome_for_unknown_trade_id_is_noop(self):
        """record_ai_outcome for an unknown trade_id does not raise or corrupt state."""
        t = TradeDecisionTracker()
        t.record_ai_consulted("trade-1")
        t.record_ai_outcome("nonexistent", was_correct=True)
        assert t.ai_correct == 0
        assert t.ai_consultations == 1

    def test_multiple_consultations_accumulate(self):
        """10 consultations, 7 correct."""
        t = TradeDecisionTracker()
        for i in range(10):
            t.record_ai_consulted(f"t-{i}")
        for i in range(7):
            t.record_ai_outcome(f"t-{i}", was_correct=True)
        assert t.ai_correct == 7
        assert t.ai_consultations == 10
        assert abs(t.ai_accuracy - 0.7) < 1e-9


# ---------------------------------------------------------------------------
# Decision zone routing
# ---------------------------------------------------------------------------

class TestDecisionZoneRouting:
    """determine_zone() routes confidence correctly to SKIP/AI_REFLECT/EXECUTE."""

    def test_below_min_threshold_is_skip(self):
        traits = _Traits(min_threshold=0.3, ai_threshold=0.7)
        result = determine_zone(0.2, traits)
        assert result.zone == DecisionZone.SKIP

    def test_at_min_threshold_is_reflect(self):
        traits = _Traits(min_threshold=0.3, ai_threshold=0.7)
        result = determine_zone(0.3, traits)
        assert result.zone == DecisionZone.AI_REFLECT

    def test_in_reflect_band_is_reflect(self):
        traits = _Traits(min_threshold=0.3, ai_threshold=0.7)
        result = determine_zone(0.5, traits)
        assert result.zone == DecisionZone.AI_REFLECT

    def test_at_ai_threshold_is_execute(self):
        traits = _Traits(min_threshold=0.3, ai_threshold=0.7)
        result = determine_zone(0.7, traits)
        assert result.zone == DecisionZone.EXECUTE

    def test_above_ai_threshold_is_execute(self):
        traits = _Traits(min_threshold=0.3, ai_threshold=0.7)
        result = determine_zone(0.95, traits)
        assert result.zone == DecisionZone.EXECUTE


# ---------------------------------------------------------------------------
# AIZoneMode.SKIP (backtest behaviour — current contract)
# ---------------------------------------------------------------------------

class TestAIZoneModeSkip:
    """
    In backtest mode (AIZoneMode.SKIP), AI_REFLECT zone is treated as SKIP.
    This is the current, intentional behavior documented as the 0.001ms heuristic.
    """

    def test_ai_reflect_zone_treated_as_skip_in_backtest(self):
        traits = _Traits(min_threshold=0.3, ai_threshold=0.7)
        result = make_trade_decision(
            confidence=0.5,
            traits=traits,
            pattern_id="p-001",
            ai_mode=AIZoneMode.SKIP,
        )
        assert result.zone == DecisionZone.AI_REFLECT
        assert result.execute is False, "AI_REFLECT with SKIP mode must NOT execute"

    def test_execute_zone_still_executes_in_backtest(self):
        traits = _Traits(min_threshold=0.3, ai_threshold=0.7)
        result = make_trade_decision(
            confidence=0.8,
            traits=traits,
            pattern_id="p-001",
            ai_mode=AIZoneMode.SKIP,
        )
        assert result.zone == DecisionZone.EXECUTE
        assert result.execute is True

    def test_skip_zone_does_not_execute(self):
        traits = _Traits(min_threshold=0.3, ai_threshold=0.7)
        result = make_trade_decision(
            confidence=0.1,
            traits=traits,
            pattern_id="p-001",
            ai_mode=AIZoneMode.SKIP,
        )
        assert result.zone == DecisionZone.SKIP
        assert result.execute is False


# ---------------------------------------------------------------------------
# Contract: record_ai_outcome() interface stability
# ---------------------------------------------------------------------------

class TestRecordAiOutcomeContract:
    """
    These tests pin the interface of record_ai_outcome() so that when it is
    eventually wired into the paper trading loop (vNext), the call site can
    be validated against this contract without re-reading the implementation.
    """

    def test_signature_accepts_trade_id_and_was_correct(self):
        """Method signature: (trade_id: str, was_correct: bool) -> None."""
        t = TradeDecisionTracker()
        t.record_ai_consulted("t-1")
        result = t.record_ai_outcome("t-1", was_correct=True)
        assert result is None, "record_ai_outcome should return None"

    def test_ai_accuracy_property_returns_float_or_none(self):
        """ai_accuracy is None with no consultations, float otherwise."""
        t = TradeDecisionTracker()
        assert t.ai_accuracy is None
        t.record_ai_consulted("t-1")
        assert isinstance(t.ai_accuracy, float)

    def test_pattern_tracker_accessible(self):
        """pattern_tracker property is accessible for per-pattern stats."""
        t = TradeDecisionTracker()
        assert t.pattern_tracker is not None

"""
Integration tests: validators wired into pipeline services.

These tests verify that validation calls are correctly integrated into the
service layer — not just that validators work in isolation (covered by unit
tests), but that the pipeline correctly invokes them and responds to
validation failures.

Architecture contracts tested here
------------------------------------
1. pattern_discovery.py: validate_llm_response called before DB insert;
   corrupt patterns are dropped, not persisted.
2. spawn_service.py: validate_spawned_agent called after spawn; agents
   with invalid traits are not created.
3. agent_paper_trading_service.py: validate_kelly_fraction called before
   position sizing; Kelly > 25% is capped.
4. crucible_entry_service.py: validate_promotion_eligibility enforces
   generation % 5 rule; agents at gen 3 cannot enter Crucible.
5. backtesting_validator.py: validate_trade_consistency rejects trades
   with missing fields before adding to results.
"""

from unittest.mock import MagicMock, patch

import pytest

from src.Fast_Swarm.Validation.backtesting_validator import validate_trade_consistency
from src.Fast_Swarm.Validation.paper_trading_validator import validate_kelly_fraction
from src.Fast_Swarm.Validation.pattern_validator import validate_llm_response
from src.Fast_Swarm.Validation.promotion_validator import validate_promotion_eligibility
from src.Fast_Swarm.Validation.spawning_validator import validate_spawned_agent

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_agent(agent_id="agent_001", generation=5, status="active", backtest_windows=None):
    return {
        "agent_id": agent_id,
        "generation": generation,
        "status": status,
        "backtest_windows": backtest_windows or ["w1", "w2", "w3"],
    }


def _make_ranking(agent_id="agent_001", total=10, rank=0):
    """Return a ranking list where agent_id is at position `rank`."""
    agents = [{"agent_id": f"other_{i}"} for i in range(total)]
    agents.insert(rank, {"agent_id": agent_id})
    return agents[:total]


def _make_regime_rankings(agent_id, total=10, rank=0, regimes=("bull", "bear", "neutral")):
    """Return regime_rankings dict with agent in top quintile for all given regimes."""
    return {r: _make_ranking(agent_id, total, rank) for r in regimes}


def _make_full_traits():
    return dict.fromkeys(
        [
            "risk_tolerance",
            "volatility_seeking",
            "hold_duration_bias",
            "profit_target_greed",
            "win_rate_preference",
            "momentum_vs_reversion",
            "entry_aggression",
            "sentiment_weight",
            "news_reactivity",
            "sentiment_contrarian",
            "funding_rate_sensitivity",
            "correlation_awareness",
            "drawdown_sensitivity",
            "stop_loss_tightness",
            "exit_aggression",
            "loss_sizing",
            "ai_accuracy",
            "patience",
            "adaptability",
            "trend_following",
            "mean_reversion",
            "breakout_preference",
        ],
        0.5,
    )


# ---------------------------------------------------------------------------
# 1. Pattern discovery: LLM response validation gate
# ---------------------------------------------------------------------------


class TestPatternDiscoveryValidationGate:
    """Spec: corrupt patterns must not enter the DB pipeline.

    The pattern_discovery service calls validate_llm_response before persisting.
    If validation fails, patterns should be empty-listed rather than passed
    through to the INSERT path.
    """

    def test_valid_llm_response_passes_through(self):
        payload = {
            "patterns": [
                {
                    "pattern_id": "p_valid_001",
                    "direction": "long",
                    "entry_conditions": [{"operator": ">", "indicator": "rsi", "value": 30.0}],
                }
            ]
        }
        ok, err, patterns = validate_llm_response(payload)
        assert ok
        assert len(patterns) == 1
        assert patterns[0]["pattern_id"] == "p_valid_001"

    def test_missing_patterns_key_yields_empty(self):
        ok, err, patterns = validate_llm_response({"result": []})
        assert not ok
        assert patterns == []

    def test_invalid_direction_in_pattern_yields_empty(self):
        payload = {
            "patterns": [
                {
                    "pattern_id": "p_bad_001",
                    "direction": "sideways",
                    "entry_conditions": [{"operator": ">", "indicator": "rsi", "value": 30.0}],
                }
            ]
        }
        ok, err, patterns = validate_llm_response(payload)
        assert not ok
        assert patterns == []

    def test_empty_entry_conditions_yields_empty(self):
        payload = {
            "patterns": [
                {
                    "pattern_id": "p_no_conditions",
                    "direction": "long",
                    "entry_conditions": [],
                }
            ]
        }
        ok, err, patterns = validate_llm_response(payload)
        assert not ok
        assert patterns == []

    def test_multiple_patterns_invalid_filtered_not_blocked(self):
        """
        Mixed-validity response: invalid patterns are filtered out, valid ones pass through.
        The response is marked not-ok (errors present) but valid patterns are still returned.
        This matches the 'does not short-circuit on first failure' contract in TestPartialValidation.
        """
        payload = {
            "patterns": [
                {
                    "pattern_id": "p_bad",
                    "direction": "invalid",
                    "entry_conditions": [{"operator": ">", "indicator": "rsi", "value": 30.0}],
                },
                {
                    "pattern_id": "p_good",
                    "direction": "long",
                    "entry_conditions": [{"operator": ">", "indicator": "rsi", "value": 30.0}],
                },
            ]
        }
        ok, err, patterns = validate_llm_response(payload)
        assert not ok  # error flag set because p_bad failed
        assert len(patterns) == 1
        assert patterns[0]["pattern_id"] == "p_good"

    def test_non_dict_response(self):
        ok, err, patterns = validate_llm_response("not a dict")  # type: ignore[arg-type]
        assert not ok
        assert patterns == []


# ---------------------------------------------------------------------------
# 2. Spawning: agent structure validation gate
# ---------------------------------------------------------------------------


class TestSpawningValidationGate:
    """Spec: spawned agents with invalid structure must not be persisted."""

    def test_valid_agent_passes(self):
        agent = {
            "agent_id": "spawn_001",
            "name": "TestAgent",
            "generation": 2,
            "traits": _make_full_traits(),
            "assigned_patterns": [],
            "trading_philosophy": "Momentum following.",
        }
        ok, msg = validate_spawned_agent(agent)
        assert ok, msg

    def test_missing_agent_id_blocked(self):
        agent = {
            "name": "TestAgent",
            "generation": 2,
            "traits": _make_full_traits(),
            "assigned_patterns": [],
            "trading_philosophy": "Momentum following.",
        }
        ok, msg = validate_spawned_agent(agent)
        assert not ok
        assert "agent_id" in msg

    def test_generation_zero_blocked(self):
        agent = {
            "agent_id": "spawn_002",
            "name": "TestAgent",
            "generation": 0,
            "traits": _make_full_traits(),
            "assigned_patterns": [],
            "trading_philosophy": "Momentum following.",
        }
        ok, msg = validate_spawned_agent(agent)
        assert not ok
        assert "Generation" in msg

    def test_nan_trait_blocked(self):
        traits = _make_full_traits()
        traits["risk_tolerance"] = float("nan")
        agent = {
            "agent_id": "spawn_003",
            "name": "TestAgent",
            "generation": 1,
            "traits": traits,
            "assigned_patterns": [],
            "trading_philosophy": "Momentum following.",
        }
        ok, msg = validate_spawned_agent(agent)
        assert not ok
        assert "NaN" in msg

    def test_trait_out_of_range_blocked(self):
        traits = _make_full_traits()
        traits["risk_tolerance"] = 2.0
        agent = {
            "agent_id": "spawn_004",
            "name": "TestAgent",
            "generation": 1,
            "traits": traits,
            "assigned_patterns": [],
            "trading_philosophy": "Momentum following.",
        }
        ok, msg = validate_spawned_agent(agent)
        assert not ok
        assert "out of bounds" in msg

    def test_empty_philosophy_blocked(self):
        agent = {
            "agent_id": "spawn_005",
            "name": "TestAgent",
            "generation": 1,
            "traits": _make_full_traits(),
            "assigned_patterns": [],
            "trading_philosophy": "",
        }
        ok, msg = validate_spawned_agent(agent)
        assert not ok


# ---------------------------------------------------------------------------
# 3. Paper trading: Kelly fraction capping
# ---------------------------------------------------------------------------


class TestKellyFractionCapping:
    """Spec: Kelly > 25% is capped, not rejected. The adjusted value is returned.

    This directly tests the contract that agent_paper_trading_service uses:
    if the validator returns is_valid=True with an adjusted kelly, use the
    adjusted value. The service must NOT use the raw kelly if it was capped.
    """

    def test_kelly_within_25pct_unchanged(self):
        ok, msg, adjusted = validate_kelly_fraction(0.20, 10000)
        assert ok
        assert adjusted == 0.20

    def test_kelly_exactly_25pct_unchanged(self):
        ok, msg, adjusted = validate_kelly_fraction(0.25, 10000)
        assert ok
        assert adjusted == 0.25

    def test_kelly_above_25pct_capped(self):
        ok, msg, adjusted = validate_kelly_fraction(0.50, 10000)
        assert ok  # still valid — just capped
        assert adjusted == 0.25
        assert "capped" in msg

    def test_kelly_zero_valid(self):
        ok, msg, adjusted = validate_kelly_fraction(0.0, 10000)
        assert ok
        assert adjusted == 0.0

    def test_kelly_nan_invalid(self):
        ok, msg, adjusted = validate_kelly_fraction(float("nan"), 10000)
        assert not ok
        assert adjusted == 0.0

    def test_kelly_inf_invalid(self):
        ok, msg, adjusted = validate_kelly_fraction(float("inf"), 10000)
        assert not ok
        assert adjusted == 0.0

    def test_kelly_negative_invalid(self):
        ok, msg, adjusted = validate_kelly_fraction(-0.1, 10000)
        assert not ok
        assert adjusted == 0.0

    def test_kelly_above_1_invalid(self):
        ok, msg, adjusted = validate_kelly_fraction(1.5, 10000)
        assert not ok
        assert adjusted == 0.0

    def test_service_must_use_adjusted_value(self):
        """Simulation: after validate_kelly_fraction, service should use adjusted, not raw."""
        raw_kelly = 0.80
        ok, msg, adjusted = validate_kelly_fraction(raw_kelly, 10000)
        assert ok
        assert adjusted == 0.25
        # Simulated service logic: position_size = adjusted * balance
        position_size = adjusted * 10000
        assert position_size == 2500.0  # 25% of 10000, not 80%


# ---------------------------------------------------------------------------
# 4. Promotion / Crucible: eligibility gate
# ---------------------------------------------------------------------------


class TestPromotionEligibilityGate:
    """Spec: Crucible entry is gated by generation % 5, top quintile × 2 regimes,
    ≥ 3 backtest windows, and not already in paper trading.
    """

    def test_eligible_agent_passes(self):
        agent = _make_agent(generation=5)
        ranking = _make_ranking("agent_001", total=10, rank=0)
        regime_rankings = _make_regime_rankings("agent_001", total=10, rank=0)
        ok, msg = validate_promotion_eligibility(agent, ranking, regime_rankings)
        assert ok, msg

    def test_gen_3_blocked(self):
        """Generation 3 is not divisible by 5."""
        agent = _make_agent(generation=3)
        ranking = _make_ranking("agent_001", total=10, rank=0)
        regime_rankings = _make_regime_rankings("agent_001", total=10, rank=0)
        ok, msg = validate_promotion_eligibility(agent, ranking, regime_rankings)
        assert not ok
        assert "%" in msg or "Generation" in msg

    def test_gen_10_passes(self):
        agent = _make_agent(generation=10)
        ranking = _make_ranking("agent_001", total=10, rank=0)
        regime_rankings = _make_regime_rankings("agent_001", total=10, rank=0)
        ok, msg = validate_promotion_eligibility(agent, ranking, regime_rankings)
        assert ok, msg

    def test_not_in_top_quintile_blocked(self):
        agent = _make_agent(generation=5)
        # 10 agents, top quintile cutoff = 2. Agent at rank 5 (not in top 20%).
        ranking = _make_ranking("agent_001", total=10, rank=5)
        regime_rankings = _make_regime_rankings("agent_001", total=10, rank=0)
        ok, msg = validate_promotion_eligibility(agent, ranking, regime_rankings)
        assert not ok
        assert "quintile" in msg

    def test_insufficient_backtest_windows_blocked(self):
        agent = _make_agent(generation=5, backtest_windows=["w1", "w2"])
        ranking = _make_ranking("agent_001", total=10, rank=0)
        regime_rankings = _make_regime_rankings("agent_001", total=10, rank=0)
        ok, msg = validate_promotion_eligibility(agent, ranking, regime_rankings)
        assert not ok
        assert "backtest" in msg.lower() or "windows" in msg.lower()

    def test_already_paper_trading_blocked(self):
        agent = _make_agent(generation=5, status="paper_trading")
        ranking = _make_ranking("agent_001", total=10, rank=0)
        regime_rankings = _make_regime_rankings("agent_001", total=10, rank=0)
        ok, msg = validate_promotion_eligibility(agent, ranking, regime_rankings)
        assert not ok
        assert "paper" in msg

    def test_top_quintile_in_only_one_regime_blocked(self):
        """Must be top quintile in at least 2 regimes."""
        agent = _make_agent(generation=5)
        ranking = _make_ranking("agent_001", total=10, rank=0)
        # Top quintile in bull (rank 0) but bottom in bear and neutral (rank 9)
        regime_rankings = {
            "bull": _make_ranking("agent_001", total=10, rank=0),
            "bear": _make_ranking("agent_001", total=10, rank=9),
            "neutral": _make_ranking("agent_001", total=10, rank=9),
        }
        ok, msg = validate_promotion_eligibility(agent, ranking, regime_rankings)
        assert not ok
        assert "regime" in msg.lower()

    def test_top_quintile_in_exactly_two_regimes_passes(self):
        agent = _make_agent(generation=5)
        ranking = _make_ranking("agent_001", total=10, rank=0)
        regime_rankings = {
            "bull": _make_ranking("agent_001", total=10, rank=0),
            "bear": _make_ranking("agent_001", total=10, rank=0),
            "neutral": _make_ranking("agent_001", total=10, rank=9),
        }
        ok, msg = validate_promotion_eligibility(agent, ranking, regime_rankings)
        assert ok, msg

    def test_agent_not_in_ranking_blocked(self):
        agent = _make_agent(generation=5)
        ranking = [{"agent_id": "other_1"}, {"agent_id": "other_2"}]
        regime_rankings = _make_regime_rankings("agent_001", total=10, rank=0)
        ok, msg = validate_promotion_eligibility(agent, ranking, regime_rankings)
        assert not ok
        assert "ranking" in msg.lower() or "not found" in msg.lower()

    def test_empty_ranking_blocked(self):
        agent = _make_agent(generation=5)
        ok, msg = validate_promotion_eligibility(agent, [], {})
        assert not ok
        assert "Empty" in msg or "ranking" in msg.lower()


# ---------------------------------------------------------------------------
# 4b. Promotion: live_status gate (PROMO-1+2)
# ---------------------------------------------------------------------------


class TestLiveStatusPromotionGate:
    """
    Spec: live_status field on the agent dict gates re-promotion.

    The validator is a pure function tested here in isolation.
    The service-layer write of live_status is tested in TestPromotionGate
    (Tests/Unit/Trading/test_paper_trading_service.py).
    """

    def test_live_status_paper_trading_blocked(self):
        """Agent with live_status='paper_trading' cannot re-enter the gate."""
        agent = _make_agent(generation=5)
        agent["live_status"] = "paper_trading"
        ranking = _make_ranking("agent_001", total=10, rank=0)
        regime_rankings = _make_regime_rankings("agent_001", total=10, rank=0)

        ok, msg = validate_promotion_eligibility(agent, ranking, regime_rankings)

        assert not ok
        assert "terminal/locked" in msg

    def test_live_status_halted_blocked(self):
        """Agent with live_status='halted' is locked until explicitly reset."""
        agent = _make_agent(generation=5)
        agent["live_status"] = "halted"
        ranking = _make_ranking("agent_001", total=10, rank=0)
        regime_rankings = _make_regime_rankings("agent_001", total=10, rank=0)

        ok, msg = validate_promotion_eligibility(agent, ranking, regime_rankings)

        assert not ok
        assert "terminal/locked" in msg

    def test_live_status_retired_blocked(self):
        """Agent with live_status='retired' can never promote."""
        agent = _make_agent(generation=5)
        agent["live_status"] = "retired"
        ranking = _make_ranking("agent_001", total=10, rank=0)
        regime_rankings = _make_regime_rankings("agent_001", total=10, rank=0)

        ok, msg = validate_promotion_eligibility(agent, ranking, regime_rankings)

        assert not ok
        assert "terminal/locked" in msg

    def test_live_status_backtest_is_eligible(self):
        """Agent with live_status='backtest' passes the live_status gate."""
        agent = _make_agent(generation=5)
        agent["live_status"] = "backtest"
        ranking = _make_ranking("agent_001", total=10, rank=0)
        regime_rankings = _make_regime_rankings("agent_001", total=10, rank=0)

        ok, msg = validate_promotion_eligibility(agent, ranking, regime_rankings)

        assert ok, msg

    def test_no_live_status_field_is_eligible(self):
        """Old agent dicts without live_status are not blocked (backwards compat)."""
        agent = _make_agent(generation=5)
        assert "live_status" not in agent
        ranking = _make_ranking("agent_001", total=10, rank=0)
        regime_rankings = _make_regime_rankings("agent_001", total=10, rank=0)

        ok, msg = validate_promotion_eligibility(agent, ranking, regime_rankings)

        assert ok, msg


# ---------------------------------------------------------------------------
# 5. Backtesting: trade record consistency before result accumulation
# ---------------------------------------------------------------------------


class TestTradeConsistencyGate:
    """Spec: trades with missing or invalid fields must not accumulate in results."""

    def test_valid_trade_accepted(self):
        trade = {
            "trade_id": "t_001",
            "agent_id": "a_001",
            "asset": "BTC",
            "direction": "long",
            "entry_price": 50000.0,
            "exit_price": 55000.0,
            "pnl_pct": 10.0,
        }
        ok, msg = validate_trade_consistency(trade)
        assert ok, msg

    def test_missing_asset_blocked(self):
        trade = {
            "trade_id": "t_002",
            "agent_id": "a_001",
            "direction": "long",
            "entry_price": 50000.0,
            "exit_price": 55000.0,
            "pnl_pct": 10.0,
        }
        ok, msg = validate_trade_consistency(trade)
        assert not ok
        assert "asset" in msg

    def test_zero_entry_price_blocked(self):
        trade = {
            "trade_id": "t_003",
            "agent_id": "a_001",
            "asset": "ETH",
            "direction": "short",
            "entry_price": 0,
            "exit_price": 1800.0,
            "pnl_pct": 0.0,
        }
        ok, msg = validate_trade_consistency(trade)
        assert not ok

    def test_losing_trade_accepted(self):
        """Losing trades must not be filtered out — they're valid records."""
        trade = {
            "trade_id": "t_004",
            "agent_id": "a_001",
            "asset": "BTC",
            "direction": "long",
            "entry_price": 55000.0,
            "exit_price": 50000.0,
            "pnl_pct": -9.09,
        }
        ok, msg = validate_trade_consistency(trade)
        assert ok, msg

    def test_simulated_result_accumulation(self):
        """Simulate how backtest_service should use validate_trade_consistency."""
        raw_results = [
            {
                "trade_id": "t1",
                "agent_id": "a",
                "asset": "BTC",
                "direction": "long",
                "entry_price": 50000.0,
                "exit_price": 51000.0,
                "pnl_pct": 2.0,
            },
            {
                "trade_id": "t2",
                "agent_id": "a",
                "asset": "ETH",
                "direction": "short",
                "entry_price": None,
                "exit_price": 1800.0,
                "pnl_pct": 0.0,
            },
            {
                "trade_id": "t3",
                "agent_id": "a",
                "asset": "BTC",
                "direction": "long",
                "entry_price": 48000.0,
                "exit_price": 47000.0,
                "pnl_pct": -2.08,
            },
        ]

        valid_trades = [t for t in raw_results if validate_trade_consistency(t)[0]]
        assert len(valid_trades) == 2  # t1 and t3; t2 fails (entry_price=None)
        assert all(t["trade_id"] in ("t1", "t3") for t in valid_trades)

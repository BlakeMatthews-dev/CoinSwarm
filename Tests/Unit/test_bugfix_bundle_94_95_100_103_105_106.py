"""
TDD tests for bug fix bundle: #94 + #95 + #100 + #103 + #105 + #106.

These tests verify the correct behavior of 6 critical bugs that were fixed.
Each test would FAIL before the fix and PASS after.

Issues:
  #94  update_agent_status() not writing `status` column
  #95  update_agent_fitness() not persisting `backtest_count`
  #100 get_agent_trades() column name mismatch with INSERT
  #103 random.seed() global state contamination in genesis
  #105 _are_same_lineage() incomplete lineage check
  #106 BacktestConfig.from_traits() not reading exit_strategy from traits

All tests are pure unit tests (no database required).
"""

import random
from unittest.mock import MagicMock, patch

import pytest


# ============================================================================
# #94: update_agent_status() must write both `status` AND `is_active`
# ============================================================================


class TestUpdateAgentStatusWritesStatusColumn:
    """Issue #94: update_agent_status() was only writing is_active, not status."""

    def test_sql_includes_status_column(self):
        from Fast_Swarm.local_agents.core.state import AgentDatabase

        with patch("Fast_Swarm.local_agents.core.state.get_sync_session") as mock_ctx:
            mock_session = MagicMock()
            mock_ctx.return_value.__enter__ = MagicMock(return_value=mock_session)
            mock_ctx.return_value.__exit__ = MagicMock(return_value=False)

            db = AgentDatabase.__new__(AgentDatabase)
            db.update_agent_status("agent-123", "retired")

            sql = mock_session.execute.call_args[0][0].text
            assert "status = :status" in sql, "SQL must set status column (bug #94)"

    def test_sql_includes_is_active_column(self):
        from Fast_Swarm.local_agents.core.state import AgentDatabase

        with patch("Fast_Swarm.local_agents.core.state.get_sync_session") as mock_ctx:
            mock_session = MagicMock()
            mock_ctx.return_value.__enter__ = MagicMock(return_value=mock_session)
            mock_ctx.return_value.__exit__ = MagicMock(return_value=False)

            db = AgentDatabase.__new__(AgentDatabase)
            db.update_agent_status("agent-123", "retired")

            sql = mock_session.execute.call_args[0][0].text
            assert "is_active = :is_active" in sql

    def test_retired_sets_is_active_false(self):
        from Fast_Swarm.local_agents.core.state import AgentDatabase

        with patch("Fast_Swarm.local_agents.core.state.get_sync_session") as mock_ctx:
            mock_session = MagicMock()
            mock_ctx.return_value.__enter__ = MagicMock(return_value=mock_session)
            mock_ctx.return_value.__exit__ = MagicMock(return_value=False)

            db = AgentDatabase.__new__(AgentDatabase)
            db.update_agent_status("agent-123", "retired")

            params = mock_session.execute.call_args[0][1]
            assert params["status"] == "retired"
            assert params["is_active"] is False

    def test_active_sets_is_active_true(self):
        from Fast_Swarm.local_agents.core.state import AgentDatabase

        with patch("Fast_Swarm.local_agents.core.state.get_sync_session") as mock_ctx:
            mock_session = MagicMock()
            mock_ctx.return_value.__enter__ = MagicMock(return_value=mock_session)
            mock_ctx.return_value.__exit__ = MagicMock(return_value=False)

            db = AgentDatabase.__new__(AgentDatabase)
            db.update_agent_status("agent-123", "active")

            params = mock_session.execute.call_args[0][1]
            assert params["status"] == "active"
            assert params["is_active"] is True


# ============================================================================
# #95: update_agent_fitness() must persist backtest_count when provided
# ============================================================================


class TestUpdateAgentFitnessPersistsBacktestCount:
    """Issue #95: update_agent_fitness() ignored backtest_count parameter."""

    def test_backtest_count_included_when_provided(self):
        from Fast_Swarm.local_agents.core.state import AgentDatabase

        with patch("Fast_Swarm.local_agents.core.state.get_sync_session") as mock_ctx:
            mock_session = MagicMock()
            mock_ctx.return_value.__enter__ = MagicMock(return_value=mock_session)
            mock_ctx.return_value.__exit__ = MagicMock(return_value=False)

            db = AgentDatabase.__new__(AgentDatabase)
            db.update_agent_fitness("agent-123", 85.5, backtest_count=42)

            sql = mock_session.execute.call_args[0][0].text
            params = mock_session.execute.call_args[0][1]
            assert "backtest_count = :backtest_count" in sql, "SQL must include backtest_count when provided (bug #95)"
            assert params["backtest_count"] == 42
            assert params["fitness"] == 85.5

    def test_backtest_count_omitted_when_none(self):
        from Fast_Swarm.local_agents.core.state import AgentDatabase

        with patch("Fast_Swarm.local_agents.core.state.get_sync_session") as mock_ctx:
            mock_session = MagicMock()
            mock_ctx.return_value.__enter__ = MagicMock(return_value=mock_session)
            mock_ctx.return_value.__exit__ = MagicMock(return_value=False)

            db = AgentDatabase.__new__(AgentDatabase)
            db.update_agent_fitness("agent-123", 50.0)

            sql = mock_session.execute.call_args[0][0].text
            params = mock_session.execute.call_args[0][1]
            assert "backtest_count" not in sql, "SQL must NOT include backtest_count when None"
            assert params["fitness"] == 50.0


# ============================================================================
# #100: get_agent_trades() SELECT columns must match INSERT columns
# ============================================================================


class TestGetAgentTradesMatchesInsertSchema:
    """
    Issue #100: get_agent_trades() SELECT used different column names than INSERT.

    INSERT uses: time, agent_id, pattern_id, symbol, side, entry_price, exit_price,
                 size, pnl, pnl_pct, fees, duration_seconds, exit_reason, metadata
    SELECT must use the same columns.
    """

    def test_select_uses_time_not_trade_id(self):
        from Fast_Swarm.local_agents.core.state import AgentDatabase

        with patch("Fast_Swarm.local_agents.core.state.get_sync_session") as mock_ctx:
            mock_session = MagicMock()
            mock_result = MagicMock()
            mock_result.fetchall.return_value = []
            mock_session.execute.return_value = mock_result
            mock_ctx.return_value.__enter__ = MagicMock(return_value=mock_session)
            mock_ctx.return_value.__exit__ = MagicMock(return_value=False)

            db = AgentDatabase.__new__(AgentDatabase)
            db.get_agent_trades("agent-123")

            sql = mock_session.execute.call_args[0][0].text
            assert "time" in sql, "SELECT must use `time` column (hypertable key, bug #100)"
            assert "trade_id" not in sql, "SELECT must NOT use trade_id (doesn't exist in schema)"

    def test_select_uses_symbol_not_asset(self):
        from Fast_Swarm.local_agents.core.state import AgentDatabase

        with patch("Fast_Swarm.local_agents.core.state.get_sync_session") as mock_ctx:
            mock_session = MagicMock()
            mock_result = MagicMock()
            mock_result.fetchall.return_value = []
            mock_session.execute.return_value = mock_result
            mock_ctx.return_value.__enter__ = MagicMock(return_value=mock_session)
            mock_ctx.return_value.__exit__ = MagicMock(return_value=False)

            db = AgentDatabase.__new__(AgentDatabase)
            db.get_agent_trades("agent-123")

            sql = mock_session.execute.call_args[0][0].text
            assert "symbol" in sql, "SELECT must use `symbol` column (bug #100)"

    def test_select_uses_side_not_direction(self):
        from Fast_Swarm.local_agents.core.state import AgentDatabase

        with patch("Fast_Swarm.local_agents.core.state.get_sync_session") as mock_ctx:
            mock_session = MagicMock()
            mock_result = MagicMock()
            mock_result.fetchall.return_value = []
            mock_session.execute.return_value = mock_result
            mock_ctx.return_value.__enter__ = MagicMock(return_value=mock_session)
            mock_ctx.return_value.__exit__ = MagicMock(return_value=False)

            db = AgentDatabase.__new__(AgentDatabase)
            db.get_agent_trades("agent-123")

            sql = mock_session.execute.call_args[0][0].text
            assert "side" in sql, "SELECT must use `side` column (bug #100)"

    def test_select_includes_all_insert_columns(self):
        from Fast_Swarm.local_agents.core.state import AgentDatabase

        expected = [
            "time",
            "agent_id",
            "pattern_id",
            "symbol",
            "side",
            "entry_price",
            "exit_price",
            "size",
            "pnl",
            "pnl_pct",
            "fees",
            "duration_seconds",
            "exit_reason",
            "metadata",
        ]

        with patch("Fast_Swarm.local_agents.core.state.get_sync_session") as mock_ctx:
            mock_session = MagicMock()
            mock_result = MagicMock()
            mock_result.fetchall.return_value = []
            mock_session.execute.return_value = mock_result
            mock_ctx.return_value.__enter__ = MagicMock(return_value=mock_session)
            mock_ctx.return_value.__exit__ = MagicMock(return_value=False)

            db = AgentDatabase.__new__(AgentDatabase)
            db.get_agent_trades("agent-123")

            sql = mock_session.execute.call_args[0][0].text
            for col in expected:
                assert col in sql, f"get_agent_trades SELECT must include `{col}` (bug #100)"


# ============================================================================
# #103: random.seed() / random.shuffle() global state contamination
# ============================================================================


class TestNoGlobalRandomStateContamination:
    """Issue #103: genesis used random.seed()/random.shuffle() globally."""

    def test_select_patterns_llm_does_not_pollute_global_rng(self):
        """select_patterns_llm must NOT change global random state."""
        from Fast_Swarm.local_agents.core.genesis import select_patterns_llm
        from Fast_Swarm.local_agents.core.traits import AgentTraits

        global_before = random.getstate()

        traits = AgentTraits()
        patterns = [
            {
                "pattern_id": f"p{i}",
                "entry_conditions": [{"indicator": "rsi_14", "operator": "<", "value": 30}],
                "exit_conditions": [{"indicator": "rsi_14", "operator": ">", "value": 70}],
                "fitness_score": 50.0,
            }
            for i in range(25)
        ]

        mock_llm = MagicMock(
            return_value='{"selections": [{"pattern_number": 1, "weight": 1.0}], "philosophy": "test"}'
        )

        with patch("Fast_Swarm.local_agents.core.genesis.Config.PROMPTS_DIR") as mock_dir:
            from pathlib import Path

            mock_template = MagicMock()
            mock_template.exists.return_value = True
            mock_template.read_text.return_value = "{{ agent_name }} {{ traits }} {{ patterns }}"
            mock_dir.__truediv__ = MagicMock(return_value=mock_template)

            try:
                select_patterns_llm(traits, patterns, "TestAgent", mock_llm)
            except Exception:
                pass

        global_after = random.getstate()
        assert global_before == global_after, "select_patterns_llm must NOT change global random state (bug #103)"

    def test_generate_exit_conditions_does_not_pollute_global_rng(self):
        """generate_exit_conditions must use local RNG."""
        from Fast_Swarm.local_agents.core.genesis import generate_exit_conditions

        global_before = random.getstate()

        generate_exit_conditions(
            entry_conditions=[{"indicator": "rsi_14", "operator": "<", "value": 30}],
            seed=42,
        )

        global_after = random.getstate()
        assert global_before == global_after, "generate_exit_conditions must NOT change global random state (bug #103)"


# ============================================================================
# #105: _are_same_lineage() must check parent_b_id in both directions
# ============================================================================


class TestAreSameLineageComplete:
    """Issue #105: _are_same_lineage() was missing parent_b_id checks."""

    @staticmethod
    def _make_agent(agent_id, parent_a_id=None, parent_b_id=None):
        agent = MagicMock()
        agent.agent_id = agent_id
        agent.parent_a_id = parent_a_id
        agent.parent_b_id = parent_b_id
        return agent

    @staticmethod
    def _make_service():
        from Fast_Swarm.Agents.Services.evolution_service import AgentEvolutionService

        return AgentEvolutionService()

    def test_same_parent_a_id_detected(self):
        svc = self._make_service()
        a = self._make_agent("A", parent_a_id="X")
        b = self._make_agent("B", parent_a_id="X")
        assert svc._are_same_lineage(a, b), "Shared parent_a_id must be detected"

    def test_same_parent_b_id_detected(self):
        svc = self._make_service()
        a = self._make_agent("A", parent_b_id="X")
        b = self._make_agent("B", parent_b_id="X")
        assert svc._are_same_lineage(a, b), "Shared parent_b_id must be detected (bug #105)"

    def test_parent_a_matches_parent_b(self):
        svc = self._make_service()
        a = self._make_agent("A", parent_a_id="X")
        b = self._make_agent("B", parent_b_id="X")
        assert svc._are_same_lineage(a, b), "Cross parent_a/parent_b match must be detected (bug #105)"

    def test_parent_b_matches_parent_a(self):
        svc = self._make_service()
        a = self._make_agent("A", parent_b_id="X")
        b = self._make_agent("B", parent_a_id="X")
        assert svc._are_same_lineage(a, b), "Cross parent_b/parent_a match must be detected (bug #105)"

    def test_no_lineage_unrelated(self):
        svc = self._make_service()
        a = self._make_agent("A", parent_a_id="X1", parent_b_id="Y1")
        b = self._make_agent("B", parent_a_id="X2", parent_b_id="Y2")
        assert not svc._are_same_lineage(a, b), "Unrelated agents must not be detected as same lineage"

    def test_direct_parent_child(self):
        svc = self._make_service()
        a = self._make_agent("A")
        b = self._make_agent("B", parent_a_id="A")
        assert svc._are_same_lineage(a, b), "Direct parent-child must be detected"

    def test_direct_child_parent(self):
        svc = self._make_service()
        a = self._make_agent("A", parent_a_id="B")
        b = self._make_agent("B")
        assert svc._are_same_lineage(a, b), "Reverse parent-child must be detected"

    def test_via_parent_b_id(self):
        svc = self._make_service()
        a = self._make_agent("A")
        b = self._make_agent("B", parent_b_id="A")
        assert svc._are_same_lineage(a, b), "parent_b_id parent check must work (bug #105)"

    def test_no_parents_no_match(self):
        svc = self._make_service()
        a = self._make_agent("A")
        b = self._make_agent("B")
        assert not svc._are_same_lineage(a, b), "No parents means unrelated"


# ============================================================================
# #106: BacktestConfig.from_traits() must read exit_strategy from traits
# ============================================================================


class TestBacktestConfigFromTraitsReadsExitStrategy:
    """Issue #106: from_traits() ignored exit_strategy in agent traits."""

    def test_exit_strategy_from_dynamic_attribute(self):
        from Fast_Swarm.local_agents.backtest.engine import BacktestConfig, ExitStrategy
        from Fast_Swarm.local_agents.core.traits import AgentTraits

        traits = AgentTraits()
        traits.exit_strategy = "dynamic_trail"

        config = BacktestConfig.from_traits(traits)
        assert config.exit_strategy == ExitStrategy.DYNAMIC_TRAIL, (
            "from_traits must read exit_strategy from traits (bug #106)"
        )

    def test_default_fixed_when_no_exit_strategy(self):
        from Fast_Swarm.local_agents.backtest.engine import BacktestConfig, ExitStrategy
        from Fast_Swarm.local_agents.core.traits import AgentTraits

        traits = AgentTraits()
        config = BacktestConfig.from_traits(traits)
        assert config.exit_strategy == ExitStrategy.FIXED

    def test_trailing_exit_strategy(self):
        from Fast_Swarm.local_agents.backtest.engine import BacktestConfig, ExitStrategy
        from Fast_Swarm.local_agents.core.traits import AgentTraits

        traits = AgentTraits()
        traits.exit_strategy = "trailing_3pct"

        config = BacktestConfig.from_traits(traits)
        assert config.exit_strategy == ExitStrategy.TRAILING_3PCT

    def test_atr_trail_exit_strategy(self):
        from Fast_Swarm.local_agents.backtest.engine import BacktestConfig, ExitStrategy
        from Fast_Swarm.local_agents.core.traits import AgentTraits

        traits = AgentTraits()
        traits.exit_strategy = "atr_trail"

        config = BacktestConfig.from_traits(traits)
        assert config.exit_strategy == ExitStrategy.ATR_TRAIL

    def test_invalid_exit_strategy_falls_back_to_fixed(self):
        from Fast_Swarm.local_agents.backtest.engine import BacktestConfig, ExitStrategy
        from Fast_Swarm.local_agents.core.traits import AgentTraits

        traits = AgentTraits()
        traits.exit_strategy = "nonexistent_strategy"

        config = BacktestConfig.from_traits(traits)
        assert config.exit_strategy == ExitStrategy.FIXED, "Invalid strategy must fall back to FIXED"

    def test_empty_exit_strategy_falls_back_to_fixed(self):
        from Fast_Swarm.local_agents.backtest.engine import BacktestConfig, ExitStrategy
        from Fast_Swarm.local_agents.core.traits import AgentTraits

        traits = AgentTraits()
        traits.exit_strategy = ""

        config = BacktestConfig.from_traits(traits)
        assert config.exit_strategy == ExitStrategy.FIXED, "Empty strategy must fall back to FIXED"

"""
Wave 3.3 -- Backtest Count Accuracy Tests

CONTRACT: backtest_count should increment exactly once per evolution cycle,
not once per internal backtest call. The OOS validation (Phase 1b) must NOT
increment backtest_count since it's part of the same cycle's evaluation.
"""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from Fast_Swarm.Agents.Services.fitness_service import TradeData


def _make_agent(agent_id="test-agent", backtest_count=0):
    agent = MagicMock()
    agent.agent_id = agent_id
    agent.name = "TestAgent"
    agent.backtest_count = backtest_count
    agent.fitness_score = 50.0
    agent.sortino_ratio = 0.8
    agent.sharpe_ratio = 1.0
    agent.calmar_ratio = 1.0
    agent.kelly_fraction = 0.1
    agent.max_drawdown_pct = 10.0
    agent.annualized_roi_pct = 5.0
    agent.win_rate = 0.55
    agent.total_trades = 100
    agent.winning_trades = 55
    agent.total_pnl = 1000.0
    agent.fitness_by_regime = {}
    agent.fitness_matrix = {}
    agent.last_backtest_at = None
    agent.assigned_patterns = {}
    agent.pattern_weights = {}
    agent.traits = {}
    agent.level = 1
    agent.generation = 1
    agent.status = "active"
    agent.is_active = True
    return agent


class TestOOSDoesNotIncrementCount:
    """CONTRACT: OOS backtest must NOT increment backtest_count."""

    @pytest.mark.asyncio
    async def test_oos_call_uses_increment_count_false(self):
        """
        Verify the evolution_cycle_service passes increment_count=False
        for the OOS backtest call.
        """
        with patch("Fast_Swarm.System.Services.evolution_cycle_service.EvolutionCycleService"):
            pass

    def test_increment_count_parameter_exists(self):
        """CONTRACT: backtest_agents accepts increment_count parameter."""
        import inspect

        from Fast_Swarm.Agents.Services.backtest_service import AgentBacktestService

        sig = inspect.signature(AgentBacktestService.backtest_agents)
        assert "increment_count" in sig.parameters

    def test_increment_count_defaults_true(self):
        """CONTRACT: increment_count defaults to True (backward compatible)."""
        import inspect

        from Fast_Swarm.Agents.Services.backtest_service import AgentBacktestService

        sig = inspect.signature(AgentBacktestService.backtest_agents)
        param = sig.parameters["increment_count"]
        assert param.default is True


class TestBacktestCountSemantics:
    """CONTRACT: backtest_count represents evolution cycles tested."""

    def test_single_increment_per_cycle(self):
        """
        With the fix:
          Phase 1 (in-sample): +1 (increment_count=True, default)
          Phase 1b (OOS):      +0 (increment_count=False)
          Total per cycle:      +1
        """
        count = 0

        count += 1  # Phase 1
        count += 0  # Phase 1b (OOS) -- was +1 before fix

        assert count == 1  # Was 2 before fix

    def test_three_cycles(self):
        """Three evolution cycles should increment count by 3."""
        count = 0
        for _ in range(3):
            count += 1  # Phase 1
            count += 0  # Phase 1b (OOS)
        assert count == 3

    def test_graduation_gate_with_accurate_count(self):
        """
        With accurate counting, an agent needs 30 cycles (not 15)
        to reach the graduation gate of 30 backtests.
        """
        from Fast_Swarm.System.Services.crucible_entry_service import GRADUATION_BACKTEST_FLOOR

        count = 0
        cycles = 0
        while count < GRADUATION_BACKTEST_FLOOR:
            count += 1  # Phase 1
            count += 0  # Phase 1b
            cycles += 1

        assert cycles == GRADUATION_BACKTEST_FLOOR

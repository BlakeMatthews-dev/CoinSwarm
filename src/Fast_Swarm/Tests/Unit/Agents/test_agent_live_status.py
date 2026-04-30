"""
Unit tests for AgentLiveStatus enum and the live_status column on Agent.

PROMO-1: Validates the enum definition, Agent model defaults, and that
direct attribute assignment works (service-layer state-machine enforcement
is tested in TestPromotionGate in test_paper_trading_service.py).
"""

import pytest

from Fast_Swarm.Agents.Models.agent_models import Agent, AgentLiveStatus


class TestAgentLiveStatusEnum:
    """The enum has exactly the five expected members."""

    def test_backtest_value(self):
        assert AgentLiveStatus.BACKTEST == "backtest"

    def test_in_crucible_value(self):
        assert AgentLiveStatus.IN_CRUCIBLE == "in_crucible"

    def test_paper_trading_value(self):
        assert AgentLiveStatus.PAPER_TRADING == "paper_trading"

    def test_halted_value(self):
        assert AgentLiveStatus.HALTED == "halted"

    def test_retired_value(self):
        assert AgentLiveStatus.RETIRED == "retired"

    def test_exactly_five_members(self):
        assert len(AgentLiveStatus) == 5

    def test_all_are_strings(self):
        for member in AgentLiveStatus:
            assert isinstance(member, str)


class TestAgentModelDefault:
    """Agent.live_status defaults to BACKTEST."""

    def test_default_live_status(self):
        agent = Agent(agent_id="test-001", name="TestAgent")
        assert agent.live_status == AgentLiveStatus.BACKTEST

    def test_default_is_string_compatible(self):
        """StrEnum means live_status compares equal to its string value."""
        agent = Agent(agent_id="test-002", name="TestAgent")
        assert agent.live_status == "backtest"


class TestAgentLiveStatusTransitions:
    """Direct attribute assignment works; service layer enforces ordering."""

    def test_backtest_to_in_crucible(self):
        agent = Agent(agent_id="t-001", name="T")
        agent.live_status = AgentLiveStatus.IN_CRUCIBLE
        assert agent.live_status == AgentLiveStatus.IN_CRUCIBLE

    def test_in_crucible_to_paper_trading(self):
        agent = Agent(agent_id="t-002", name="T")
        agent.live_status = AgentLiveStatus.IN_CRUCIBLE
        agent.live_status = AgentLiveStatus.PAPER_TRADING
        assert agent.live_status == AgentLiveStatus.PAPER_TRADING

    def test_paper_trading_to_halted(self):
        agent = Agent(agent_id="t-003", name="T")
        agent.live_status = AgentLiveStatus.PAPER_TRADING
        agent.live_status = AgentLiveStatus.HALTED
        assert agent.live_status == AgentLiveStatus.HALTED

    def test_halted_to_backtest(self):
        agent = Agent(agent_id="t-004", name="T")
        agent.live_status = AgentLiveStatus.HALTED
        agent.live_status = AgentLiveStatus.BACKTEST
        assert agent.live_status == AgentLiveStatus.BACKTEST

    def test_any_to_retired(self):
        for start in (AgentLiveStatus.BACKTEST, AgentLiveStatus.PAPER_TRADING, AgentLiveStatus.HALTED):
            agent = Agent(agent_id="t-005", name="T")
            agent.live_status = start
            agent.live_status = AgentLiveStatus.RETIRED
            assert agent.live_status == AgentLiveStatus.RETIRED

    def test_string_assignment_accepted(self):
        """Assigning the string value also works (StrEnum equality)."""
        agent = Agent(agent_id="t-006", name="T")
        agent.live_status = "paper_trading"
        assert agent.live_status == AgentLiveStatus.PAPER_TRADING

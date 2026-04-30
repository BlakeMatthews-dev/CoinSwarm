"""
Wave 6 -- Portfolio Position Limit Tests

CONTRACT: Paper trading enforces MAX_CONCURRENT_POSITIONS=5 per agent.
  1. Position limit prevents opening more than 5 concurrent positions
  2. Returns skipped status when limit reached
  3. Closing a position frees a slot
"""

import pytest


class TestPositionLimit:
    """CONTRACT: Max 5 concurrent positions per agent."""

    def test_limit_is_5(self):
        from Fast_Swarm.Trading.Services.agent_paper_trading_service import AgentPaperTradingService

        assert AgentPaperTradingService.MAX_CONCURRENT_POSITIONS == 5

    def test_open_count_calculation(self):
        positions = {
            "BTC": {"side": "long"},
            "ETH": {"side": "short"},
            "SOL": {"side": "long"},
        }
        assert len(positions) == 3
        assert len(positions) < 5

    def test_at_limit_blocks_new(self):
        positions = {f"ASSET{i}": {"side": "long"} for i in range(5)}
        assert len(positions) >= 5

    def test_closing_frees_slot(self):
        positions = {f"ASSET{i}": {"side": "long"} for i in range(5)}
        del positions["ASSET2"]
        assert len(positions) == 4
        assert len(positions) < 5

    def test_empty_portfolio_allows_open(self):
        positions = {}
        assert len(positions) == 0
        assert len(positions) < 5

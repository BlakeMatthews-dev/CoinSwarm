"""
Wiring/EDD tests for the asset-selection gate inside the REAL
AgentPaperTradingService.evaluate_and_trade entry path.

Mocks only unrelated collaborators (pattern evaluation, AI-zone gate, position
open) so the asset gate itself runs as production code. Asserts:
  - SOL entries are blocked when the flag is ON (safety invariant)
  - BTC entries proceed (core asset)
  - ETH entries respect the regime gate
  - with the flag OFF, nothing is gated (regression-safe default)
"""

import uuid
from unittest.mock import AsyncMock, MagicMock

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from Fast_Swarm.Trading.Services.agent_paper_trading_service import (
    AgentPaperTradingService,
)

_OPEN_SENTINEL = {"action": "opened", "via": "test-sentinel"}


@pytest.fixture
def service():
    return AgentPaperTradingService()


@pytest.fixture
def agent():
    a = MagicMock()
    a.agent_id = f"asset-test-{uuid.uuid4().hex[:8]}"
    a.name = "Asset Gate Agent"
    a.status = "active"
    a.assigned_patterns = ["pattern-001"]
    a.pattern_weights = {"pattern-001": 1.0}
    a.traits = {"kelly_fraction": 0.1, "risk_tolerance": 0.5}
    return a


@pytest.fixture
def session_for(agent):
    session = AsyncMock(spec=AsyncSession)
    result = MagicMock()
    result.first.return_value = agent
    session.exec = AsyncMock(return_value=result)
    return session


def _prime(service, agent, signal="buy"):
    """Register active position tracking and force a 'buy' signal + open AI gate."""
    service.active_positions[agent.agent_id] = {
        "agent_id": agent.agent_id,
        "balance": 10000.0,
        "initial_balance": 10000.0,
        "positions": {},
    }
    service._evaluate_patterns = AsyncMock(return_value=signal)
    service._ai_zone_gate = MagicMock(return_value=(True, False))
    service._open_position = AsyncMock(return_value=dict(_OPEN_SENTINEL))


async def _run(service, session, agent, symbol, regime):
    return await service.evaluate_and_trade(
        session=session,
        agent_id=agent.agent_id,
        symbol=symbol,
        current_price=100.0,
        candle_data={},
        regime=regime,
        bear_state=None,
    )


@pytest.mark.asyncio
async def test_sol_entry_blocked_when_flag_on(service, agent, session_for, monkeypatch):
    monkeypatch.setenv("ASSET_SELECTION_ENABLED", "true")
    _prime(service, agent)
    result = await _run(service, session_for, agent, "SOL-USDT", "bull")
    assert result is None
    service._open_position.assert_not_called()


@pytest.mark.asyncio
async def test_btc_entry_proceeds_when_flag_on(service, agent, session_for, monkeypatch):
    monkeypatch.setenv("ASSET_SELECTION_ENABLED", "true")
    _prime(service, agent)
    result = await _run(service, session_for, agent, "BTC-USDT", "bull")
    assert result == _OPEN_SENTINEL
    service._open_position.assert_awaited_once()


@pytest.mark.asyncio
async def test_eth_blocked_in_bear_regime(service, agent, session_for, monkeypatch):
    monkeypatch.setenv("ASSET_SELECTION_ENABLED", "true")
    _prime(service, agent)
    result = await _run(service, session_for, agent, "ETH-USDT", "bear")
    assert result is None
    service._open_position.assert_not_called()


@pytest.mark.asyncio
async def test_eth_allowed_in_bull_regime(service, agent, session_for, monkeypatch):
    monkeypatch.setenv("ASSET_SELECTION_ENABLED", "true")
    _prime(service, agent)
    result = await _run(service, session_for, agent, "ETH-USDT", "bull")
    assert result == _OPEN_SENTINEL
    service._open_position.assert_awaited_once()


@pytest.mark.asyncio
async def test_flag_off_does_not_gate_sol(service, agent, session_for, monkeypatch):
    monkeypatch.delenv("ASSET_SELECTION_ENABLED", raising=False)
    _prime(service, agent)
    # With gating disabled, SOL proceeds to open (current behaviour preserved).
    result = await _run(service, session_for, agent, "SOL-USDT", "bull")
    assert result == _OPEN_SENTINEL
    service._open_position.assert_awaited_once()


@pytest.mark.asyncio
async def test_agent_assets_whitelist_blocks_eth_even_in_bull(
    service, agent, session_for, monkeypatch
):
    monkeypatch.setenv("ASSET_SELECTION_ENABLED", "true")
    agent.traits = {**agent.traits, "assets": ["BTC"]}
    _prime(service, agent)
    result = await _run(service, session_for, agent, "ETH-USDT", "bull")
    assert result is None
    service._open_position.assert_not_called()

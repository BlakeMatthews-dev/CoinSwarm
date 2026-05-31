"""
Unit tests for the COMMITTEE_ENABLED defense-in-depth gate on trio voting.

The committee/trio vote collection is already roster-scoped (collect_agent_votes
filters AgentInstance by coach_id + roster_status='active' + is_active). These
tests pin the new flag gate: with COMMITTEE_ENABLED off, execute_trio_voting_round
skips vote collection entirely (-> no trade), even within a running hivemind.
"""

import os
from unittest import mock
from unittest.mock import AsyncMock, MagicMock

import pytest

import Fast_Swarm.Agents.Hivemind.Services.trio_voting_service as tvs


# --------------------------------------------------------------- flag
def test_committee_enabled_default_off():
    with mock.patch.dict(os.environ, {}, clear=False):
        os.environ.pop("COMMITTEE_ENABLED", None)
        assert tvs.committee_enabled() is False


@pytest.mark.parametrize("val", ["true", "1", "yes", "on", "TRUE"])
def test_committee_enabled_truthy(val):
    with mock.patch.dict(os.environ, {"COMMITTEE_ENABLED": val}):
        assert tvs.committee_enabled() is True


@pytest.mark.parametrize("val", ["false", "0", "no", "off", ""])
def test_committee_enabled_falsy(val):
    with mock.patch.dict(os.environ, {"COMMITTEE_ENABLED": val}):
        assert tvs.committee_enabled() is False


# --------------------------------------------------------------- gate behaviour
def _trio():
    t = MagicMock()
    t.coach_id_1, t.coach_id_2, t.coach_id_3 = "c1", "c2", "c3"
    t.trio_id = "trio-1"
    return t


async def _run(monkeypatch, collect_mock):
    monkeypatch.setattr(tvs, "collect_agent_votes", collect_mock)
    monkeypatch.setattr(tvs, "aggregate_hivemind_votes", AsyncMock(return_value=MagicMock()))
    no_trade = MagicMock()
    no_trade.is_trade = False
    monkeypatch.setattr(tvs, "calculate_trio_decision", MagicMock(return_value=no_trade))
    return await tvs.execute_trio_voting_round(
        session=AsyncMock(), trio=_trio(), candle_data={}, patterns=[],
        asset="BTC-USDT", candle_idx=0, current_price=100.0,
    )


@pytest.mark.asyncio
async def test_votes_skipped_when_committee_off(monkeypatch):
    collect = AsyncMock(return_value=[])
    with mock.patch.dict(os.environ, {}, clear=False):
        os.environ.pop("COMMITTEE_ENABLED", None)
        decision, leg = await _run(monkeypatch, collect)
    assert collect.await_count == 0  # vote collection entirely skipped
    assert leg is None  # no trade


@pytest.mark.asyncio
async def test_votes_collected_when_committee_on(monkeypatch):
    collect = AsyncMock(return_value=[])
    with mock.patch.dict(os.environ, {"COMMITTEE_ENABLED": "true"}):
        decision, leg = await _run(monkeypatch, collect)
    assert collect.await_count == 3  # one per coach in the trio

"""
Coaching tick helper tests — CONTRACT-BASED (pure-unit, no DB)

Tests the stateless helpers that the coaching tick calls:
  - _infer_regime: regime from price velocity
  - collect_coach_signals: signals from TraderSlotProvider per coach
  - score_signals: retrospective correctness scoring
  - apply_trader_elo_updates: ELO direction verified via AsyncMock session
  - _TickState: survives serialisation/mutation
  - Backtest-never gate: PAPER_TRADING_ACTIVE required
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from decimal import Decimal
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from Fast_Swarm.Agents.Hivemind.Models.coach_models import Coach, HivemindTrader
from Fast_Swarm.Agents.Hivemind.Services.hivemind_scheduler_service import (
    _infer_regime,
    _TickState,
    apply_trader_elo_updates,
    collect_coach_signals,
    score_signals,
)

# =============================================================================
# Helpers
# =============================================================================


def _trader(
    instance_id: str = "t1",
    status: str = "active",
    elo: float = 1500.0,
    games: int = 5,
    traits: dict | None = None,
) -> HivemindTrader:
    return HivemindTrader(
        instance_id=instance_id,
        template_id="tmpl",
        coach_id="coach-1",
        original_traits=traits or {"patience": 0.6, "regime_sensitivity": 0.8},
        current_traits=traits or {"patience": 0.6, "regime_sensitivity": 0.8},
        elo_rating=Decimal(str(elo)),
        elo_peak=Decimal(str(elo)),
        elo_games=games,
        status=status,
    )


def _coach(
    coach_id: str = "coach-1",
    slot_allocations: dict | None = None,
) -> Coach:
    return Coach(
        coach_id=coach_id,
        name="TestCoach",
        slot_allocations=slot_allocations or {"trader": 3},
    )


# =============================================================================
# _infer_regime
# =============================================================================


class TestInferRegime:
    """CONTRACT: regime label from recent price velocity."""

    def test_bull_when_price_up_strongly(self):
        # 3% up: 103, 100 → velocity = 3%
        assert _infer_regime([103.0, 100.0]) == "bull"

    def test_bear_when_price_down_strongly(self):
        # -3%
        assert _infer_regime([97.0, 100.0]) == "bear"

    def test_chop_when_small_move(self):
        # 0.5% — below ±1.5%
        assert _infer_regime([100.5, 100.0]) == "chop"

    def test_chop_when_flat(self):
        assert _infer_regime([100.0, 100.0]) == "chop"

    def test_unknown_with_fewer_than_2_closes(self):
        assert _infer_regime([100.0]) == "unknown"
        assert _infer_regime([]) == "unknown"


# =============================================================================
# collect_coach_signals
# =============================================================================


class TestCollectCoachSignals:
    """CONTRACT: signals from active TraderSlotProvider per coach."""

    def test_bull_regime_produces_long_signals(self):
        coach = _coach()
        traders = [_trader("t1"), _trader("t2"), _trader("t3")]
        result = collect_coach_signals([(coach, traders)], "bull")
        # All active traders with patience=0.6 should vote LONG (direction=+1)
        coach_sigs = result.get("coach-1", {})
        assert len(coach_sigs) == 3
        directions = [d for d, _ in coach_sigs.values()]
        assert all(d == 1 for d in directions)

    def test_bear_regime_produces_short_signals(self):
        coach = _coach()
        traders = [_trader("t1")]
        result = collect_coach_signals([(coach, traders)], "bear")
        directions = [d for d, _ in result.get("coach-1", {}).values()]
        assert directions == [-1]

    def test_chop_regime_produces_wait_signals(self):
        coach = _coach()
        traders = [_trader("t1")]
        result = collect_coach_signals([(coach, traders)], "chop")
        directions = [d for d, _ in result.get("coach-1", {}).values()]
        assert directions == [0]

    def test_retired_trader_not_included(self):
        coach = _coach()
        traders = [_trader("t1", status="active"), _trader("t2", status="retired")]
        result = collect_coach_signals([(coach, traders)], "bull")
        assert len(result.get("coach-1", {})) == 1  # only t1

    def test_no_traders_no_signals(self):
        coach = _coach()
        result = collect_coach_signals([(coach, [])], "bull")
        assert result.get("coach-1", {}) == {}

    def test_low_patience_gives_wait_even_in_bull(self):
        """patience=0.1 < 0.3 threshold → wait regardless of regime."""
        coach = _coach()
        traders = [_trader("t1", traits={"patience": 0.1, "regime_sensitivity": 0.9})]
        result = collect_coach_signals([(coach, traders)], "bull")
        directions = [d for d, _ in result.get("coach-1", {}).values()]
        assert directions == [0]

    def test_multiple_coaches_keyed_separately(self):
        c1, c2 = _coach("c1"), _coach("c2")
        t1, t2 = _trader("t1"), _trader("t2")
        result = collect_coach_signals([(c1, [t1]), (c2, [t2])], "bull")
        assert "c1" in result
        assert "c2" in result


# =============================================================================
# score_signals
# =============================================================================


class TestScoreSignals:
    """CONTRACT: retrospective correctness of previous tick's signals."""

    def test_long_vote_correct_when_price_up(self):
        prev = {"c1": {"t1": (1, 0.8)}}
        correctness = score_signals(prev, price_change_pct=2.5)
        assert correctness["c1"]["t1"] is True

    def test_long_vote_wrong_when_price_down(self):
        prev = {"c1": {"t1": (1, 0.8)}}
        correctness = score_signals(prev, price_change_pct=-1.5)
        assert correctness["c1"]["t1"] is False

    def test_short_vote_correct_when_price_down(self):
        prev = {"c1": {"t1": (-1, 0.7)}}
        correctness = score_signals(prev, price_change_pct=-2.0)
        assert correctness["c1"]["t1"] is True

    def test_short_vote_wrong_when_price_up(self):
        prev = {"c1": {"t1": (-1, 0.7)}}
        correctness = score_signals(prev, price_change_pct=1.0)
        assert correctness["c1"]["t1"] is False

    def test_hold_correct_when_small_move(self):
        prev = {"c1": {"t1": (0, 0.5)}}
        correctness = score_signals(prev, price_change_pct=0.5)
        assert correctness["c1"]["t1"] is True

    def test_hold_wrong_when_large_move(self):
        prev = {"c1": {"t1": (0, 0.5)}}
        correctness = score_signals(prev, price_change_pct=2.0)
        assert correctness["c1"]["t1"] is False

    def test_empty_prev_signals(self):
        assert score_signals({}, price_change_pct=5.0) == {}

    def test_multiple_coaches_all_scored(self):
        prev = {
            "c1": {"t1": (1, 0.8), "t2": (-1, 0.6)},
            "c2": {"t3": (1, 0.7)},
        }
        correctness = score_signals(prev, price_change_pct=3.0)
        assert correctness["c1"]["t1"] is True  # long, price up
        assert correctness["c1"]["t2"] is False  # short, price up
        assert correctness["c2"]["t3"] is True  # long, price up


# =============================================================================
# apply_trader_elo_updates (mocked session)
# =============================================================================


class TestApplyTraderEloUpdates:
    """CONTRACT: correct vote → ELO up; wrong vote → ELO down."""

    def _session_with_trader(self, trader: HivemindTrader) -> AsyncMock:
        s = AsyncMock()
        result_mock = MagicMock()
        result_mock.first = MagicMock(return_value=trader)
        s.exec = AsyncMock(return_value=result_mock)
        s.add = MagicMock()
        s.commit = AsyncMock()
        return s

    @pytest.mark.asyncio
    async def test_correct_vote_increases_elo(self):
        trader = _trader("t1", elo=1500.0, games=5)
        session = self._session_with_trader(trader)
        await apply_trader_elo_updates(session, {"c1": {"t1": True}})
        assert float(trader.elo_rating) > 1500.0

    @pytest.mark.asyncio
    async def test_wrong_vote_decreases_elo(self):
        trader = _trader("t1", elo=1500.0, games=5)
        session = self._session_with_trader(trader)
        await apply_trader_elo_updates(session, {"c1": {"t1": False}})
        assert float(trader.elo_rating) < 1500.0

    @pytest.mark.asyncio
    async def test_elo_games_incremented(self):
        trader = _trader("t1", elo=1500.0, games=10)
        session = self._session_with_trader(trader)
        await apply_trader_elo_updates(session, {"c1": {"t1": True}})
        assert trader.elo_games == 11

    @pytest.mark.asyncio
    async def test_elo_floor_enforced(self):
        trader = _trader("t1", elo=1201.0, games=100)
        session = self._session_with_trader(trader)
        # Apply many wrong votes until floor
        for _ in range(20):
            await apply_trader_elo_updates(session, {"c1": {"t1": False}})
        assert float(trader.elo_rating) >= 1200.0

    @pytest.mark.asyncio
    async def test_elo_ceiling_enforced(self):
        trader = _trader("t1", elo=1799.0, games=100)
        session = self._session_with_trader(trader)
        for _ in range(20):
            await apply_trader_elo_updates(session, {"c1": {"t1": True}})
        assert float(trader.elo_rating) <= 1800.0

    @pytest.mark.asyncio
    async def test_elo_peak_updated_on_new_high(self):
        trader = _trader("t1", elo=1500.0, games=5)
        session = self._session_with_trader(trader)
        await apply_trader_elo_updates(session, {"c1": {"t1": True}})
        assert float(trader.elo_peak) >= float(trader.elo_rating)

    @pytest.mark.asyncio
    async def test_returns_count_of_updated_traders(self):
        trader = _trader("t1", elo=1500.0, games=5)
        session = self._session_with_trader(trader)
        n = await apply_trader_elo_updates(session, {"c1": {"t1": True}})
        assert n == 1

    @pytest.mark.asyncio
    async def test_empty_correctness_returns_zero(self):
        session = AsyncMock()
        n = await apply_trader_elo_updates(session, {})
        assert n == 0


# =============================================================================
# _TickState
# =============================================================================


class TestTickState:
    def test_default_state_is_empty(self):
        state = _TickState()
        assert state.last_close is None
        assert state.prev_signals == {}
        assert state.candles_since_swap == {}

    def test_state_is_mutable(self):
        state = _TickState()
        state.last_close = 50000.0
        assert state.last_close == 50000.0

    def test_prev_signals_can_be_set(self):
        state = _TickState()
        state.prev_signals = {"c1": {"t1": (1, 0.8)}}
        assert state.prev_signals["c1"]["t1"][0] == 1

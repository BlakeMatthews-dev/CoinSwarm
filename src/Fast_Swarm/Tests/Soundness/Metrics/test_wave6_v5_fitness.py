"""
Wave 6.1 -- V5 Fitness Model Tests

CONTRACT: V5 merges V3 blue + V4 green:
  1. Alpha-adjusted EV gate (bear-market agents survive)
  2. Diminishing returns Sortino curve
  3. Risk discipline penalties for drawdown/consecutive losses
  4. Kelly fraction computed
  5. Interaction penalties (fragile, low trades)
  6. Score always in [0, 100]
"""

import math

import pytest

from Fast_Swarm.Agents.Services.fitness_service import TradeData
from Fast_Swarm.Agents.Services.fitness_service_v5 import (
    MINIMUM_TRADE_COUNT,
    _compute_max_consecutive_losses,
    _compute_payoff_ratio,
    _interaction_penalty,
    _score_edge_quality,
    _score_risk_discipline,
    _score_signal_quality,
    _score_win_drawdown,
    calculate_fitness,
)


def _winning_trade(pnl_pct: float = 1.5) -> TradeData:
    return TradeData(pnl=pnl_pct * 100, pnl_pct=pnl_pct, is_win=True)


def _losing_trade(pnl_pct: float = -1.0) -> TradeData:
    return TradeData(pnl=pnl_pct * 100, pnl_pct=pnl_pct, is_win=False)


def _make_trades(n_wins: int, n_losses: int, win_pct: float = 2.0, loss_pct: float = -1.0) -> list[TradeData]:
    trades = [_winning_trade(win_pct) for _ in range(n_wins)] + [_losing_trade(loss_pct) for _ in range(n_losses)]
    return trades


class TestEVGate:
    """CONTRACT: EV gate uses alpha (EV - benchmark), not raw EV."""

    def test_negative_ev_positive_alpha_passes(self):
        """Agent loses 2% in a -10% bear market -- positive alpha, should pass."""
        trades = _make_trades(4, 6, win_pct=1.0, loss_pct=-1.5)
        result = calculate_fitness(trades, benchmark_pct=-10.0)
        assert result.fitness_score > 0

    def test_zero_trades_returns_zero(self):
        result = calculate_fitness([])
        assert result.fitness_score == 0.0
        assert result.tier == "DIES"

    def test_insufficient_trades_returns_zero(self):
        trades = _make_trades(5, 4)  # 9 < 10 minimum
        result = calculate_fitness(trades)
        assert result.fitness_score == 0.0

    def test_negative_alpha_blocks(self):
        trades = _make_trades(3, 7, win_pct=0.5, loss_pct=-2.0)
        result = calculate_fitness(trades, benchmark_pct=5.0)
        assert result.fitness_score == 0.0


class TestScoreBounds:
    """CONTRACT: Fitness score always in [0, 100]."""

    @pytest.mark.parametrize("n_wins,n_losses", [(8, 2), (5, 5), (2, 8), (10, 0), (0, 10)])
    def test_score_in_bounds(self, n_wins, n_losses):
        trades = _make_trades(n_wins, n_losses)
        if len(trades) < MINIMUM_TRADE_COUNT:
            trades.extend(_make_trades(5, 5))
        result = calculate_fitness(trades)
        assert 0.0 <= result.fitness_score <= 100.0


class TestEdgeQuality:
    """CONTRACT: Edge quality uses diminishing returns for Sortino."""

    def test_sortino_diminishing_returns(self):
        s1 = _score_edge_quality(1.0, 1.0, 2.0, 1.5, 0.6)
        s2 = _score_edge_quality(4.0, 1.0, 2.0, 1.5, 0.6)
        s4 = _score_edge_quality(8.0, 1.0, 2.0, 1.5, 0.6)

        assert s2 > s1
        assert s4 < s2 * 2  # Diminishing: 4x sortino doesn't give 4x points

    def test_positive_ev_better_than_zero(self):
        zero_ev = _score_edge_quality(0.0, 0.0, 0.0, 1.0, 0.5)
        pos_ev = _score_edge_quality(1.0, 1.0, 2.0, 1.5, 0.6)
        assert pos_ev > zero_ev


class TestRiskDiscipline:
    """CONTRACT: Risk discipline penalizes drawdown and consecutive losses."""

    def test_low_dd_no_penalty(self):
        score = _score_risk_discipline(max_dd=10.0, consec_losses=2)
        assert score == 30.0

    def test_high_dd_penalty(self):
        score = _score_risk_discipline(max_dd=50.0, consec_losses=2)
        assert score < 30.0

    def test_consecutive_loss_penalty(self):
        score_low = _score_risk_discipline(max_dd=10.0, consec_losses=3)
        score_high = _score_risk_discipline(max_dd=10.0, consec_losses=10)
        assert score_high < score_low

    def test_risk_score_non_negative(self):
        score = _score_risk_discipline(max_dd=80.0, consec_losses=20)
        assert score >= 0.0


class TestInteractionPenalty:
    """CONTRACT: Interaction penalties are multiplicative."""

    def test_no_penalty_for_robust_agent(self):
        penalty = _interaction_penalty(sortino=1.0, max_dd=10.0, n_trades=30)
        assert penalty == 1.0

    def test_fragile_penalty(self):
        penalty = _interaction_penalty(sortino=3.0, max_dd=40.0, n_trades=30)
        assert penalty < 1.0

    def test_low_trades_penalty(self):
        penalty = _interaction_penalty(sortino=1.0, max_dd=10.0, n_trades=12)
        assert penalty < 1.0

    def test_compound_penalties(self):
        penalty = _interaction_penalty(sortino=3.0, max_dd=40.0, n_trades=12)
        assert penalty < 0.7


class TestKellyFraction:
    """CONTRACT: Kelly fraction is computed (unlike V4 green)."""

    def test_kelly_returned(self):
        trades = _make_trades(7, 3, win_pct=2.0, loss_pct=-1.0)
        result = calculate_fitness(trades)
        assert result.kelly_fraction is not None


class TestComponentBreakdown:
    """CONTRACT: V5 model includes model identifier."""

    def test_model_identifier(self):
        trades = _make_trades(7, 3)
        result = calculate_fitness(trades)
        assert result.component_breakdown.get("model") == "V5_merged"

    def test_all_components_present(self):
        trades = _make_trades(7, 3)
        result = calculate_fitness(trades)
        for key in ("edge_quality", "risk_discipline", "win_drawdown", "signal_quality"):
            assert key in result.component_breakdown


class TestPayoffRatio:
    """CONTRACT: Payoff ratio is avg_win / avg_loss."""

    def test_even_payoff(self):
        trades = _make_trades(5, 5, win_pct=1.0, loss_pct=-1.0)
        ratio = _compute_payoff_ratio(trades)
        assert ratio == pytest.approx(1.0)

    def test_positive_payoff(self):
        trades = _make_trades(5, 5, win_pct=3.0, loss_pct=-1.0)
        ratio = _compute_payoff_ratio(trades)
        assert ratio > 1.0

    def test_capped_at_3(self):
        trades = _make_trades(5, 5, win_pct=100.0, loss_pct=-0.1)
        ratio = _compute_payoff_ratio(trades)
        assert ratio == 3.0


class TestConsecutiveLosses:
    """CONTRACT: Counts longest losing streak."""

    def test_no_losses(self):
        trades = [_winning_trade() for _ in range(10)]
        assert _compute_max_consecutive_losses(trades) == 0

    def test_all_losses(self):
        trades = [_losing_trade() for _ in range(10)]
        assert _compute_max_consecutive_losses(trades) == 10

    def test_mixed(self):
        trades = [
            _winning_trade(),
            _losing_trade(),
            _losing_trade(),
            _losing_trade(),
            _winning_trade(),
            _losing_trade(),
            _winning_trade(),
        ]
        assert _compute_max_consecutive_losses(trades) == 3


class TestSignalQuality:
    """CONTRACT: Signal quality based on win rate deviation from 0.5."""

    def test_perfect_win_rate(self):
        trades = [_winning_trade() for _ in range(20)]
        sq = _score_signal_quality(trades)
        assert sq > 0

    def test_50_50_low_signal(self):
        trades = _make_trades(10, 10)
        sq = _score_signal_quality(trades)
        assert sq == pytest.approx(0.0)

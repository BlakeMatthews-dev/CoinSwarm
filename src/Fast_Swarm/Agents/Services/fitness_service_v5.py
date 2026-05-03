"""
V5 Fitness Service - Merged V3 Blue + V4 Green

Best of both models:
  - V3's alpha-adjusted EV gate (doesn't kill bear-market agents)
  - V4's diminishing returns Sortino curve
  - V4's risk discipline penalties
  - V3's Kelly fraction computation
  - Simplified signal quality from V4

Component budget (100 pts):
  Edge Quality (40):    Sortino(12) + Alpha(10) + Expectancy(8) + Payoff(5) + ExitEff(5)
  Risk Discipline (30): MaxDrawdown(12) + ConsecLoss(8) + Exposure(10)
  Win/Drawdown (20):    WinRate(10) + MaxDrawdown(10)
  Signal Quality (10):  Confidence(10)

EV gate uses V3's alpha-adjustment: gates on (EV - benchmark), not raw EV.
This is critical for agents that lose money in bear markets but outperform
buy-and-hold (positive alpha = positive gate).
"""

import math

from Fast_Swarm.Metrics.metrics_constants import (
    INTERACTION_PENALTIES,
    V5_EDGE_SUBWEIGHTS,
    V5_SORTINO_SATURATION,
)
from Fast_Swarm.Metrics.metrics_engine import (
    calculate_expectancy,
    calculate_max_drawdown,
    calculate_sortino,
    calculate_win_rate,
)

from .fitness_service import (
    FitnessMetrics,
    FitnessResult,
    TradeData,
    _filter_valid_trades,
    _is_valid_number,
    _qs_kelly,
    calculate_ev,
    calculate_ev_multiplier,
    get_tier,
)

MINIMUM_TRADE_COUNT = 10


def calculate_fitness(
    trades: list[TradeData],
    benchmark_pct: float = 0.0,
    calibration_score: float = 0.5,
    exit_efficiency: float | None = None,
    loss_sizing: float | None = None,
    ai_accuracy: float | None = None,
) -> FitnessResult:
    valid_trades = _filter_valid_trades(trades)

    if not valid_trades:
        return _zero_result("No valid trades")

    if len(valid_trades) < MINIMUM_TRADE_COUNT:
        return _zero_result(f"Insufficient trades: {len(valid_trades)} < {MINIMUM_TRADE_COUNT}")

    returns = [t.pnl_pct / 100.0 for t in valid_trades if _is_valid_number(t.pnl_pct)]

    ev = calculate_ev(valid_trades)

    alpha_ev = ev - benchmark_pct if benchmark_pct else ev
    if not _ev_gate(alpha_ev):
        return _zero_result("EV gate failed (negative alpha)")

    ev_multiplier = calculate_ev_multiplier(alpha_ev)

    kelly_fraction = _qs_kelly(returns) if len(returns) >= 2 else 0.0

    sortino = calculate_sortino(returns)
    sortino = max(-4, min(4, sortino))

    max_dd = calculate_max_drawdown(returns) * 100
    win_rate = calculate_win_rate(returns) * 100
    expectancy = calculate_expectancy(returns) * 100

    payoff_ratio = _compute_payoff_ratio(valid_trades)
    if exit_efficiency is None:
        exit_efficiency = _derive_exit_efficiency(valid_trades)
    consec_losses = _compute_max_consecutive_losses(valid_trades)

    edge_score = _score_edge_quality(sortino, ev, expectancy, payoff_ratio, exit_efficiency)
    risk_score = _score_risk_discipline(max_dd, consec_losses)
    win_dd_score = _score_win_drawdown(win_rate, max_dd)
    signal_score = _score_signal_quality(valid_trades)

    raw_score = edge_score + risk_score + win_dd_score + signal_score

    penalty = _interaction_penalty(sortino, max_dd, len(valid_trades))
    weighted_score = raw_score * ev_multiplier * penalty
    fitness_score = max(0.0, min(100.0, weighted_score))

    metrics = FitnessMetrics(
        ev=ev,
        win_rate=win_rate,
        sortino=sortino,
        max_drawdown=max_dd,
        alpha=benchmark_pct,
        calibration=calibration_score,
        exit_efficiency=exit_efficiency,
        loss_sizing=loss_sizing or 1.0,
        ai_accuracy=ai_accuracy or 0.5,
    )

    tier = get_tier(fitness_score)

    return FitnessResult(
        fitness_score=fitness_score,
        tier=tier,
        metrics=metrics,
        ev_multiplier=ev_multiplier,
        component_breakdown={
            "model": "V5_merged",
            "edge_quality": edge_score,
            "risk_discipline": risk_score,
            "win_drawdown": win_dd_score,
            "signal_quality": signal_score,
            "interaction_penalty": penalty,
            "ev_multiplier": ev_multiplier,
            "raw_total": raw_score,
            "n_trades": len(valid_trades),
        },
        kelly_fraction=kelly_fraction,
    )


def _ev_gate(alpha_ev: float) -> bool:
    if not math.isfinite(alpha_ev):
        return False
    return alpha_ev > 0


def _score_edge_quality(sortino, ev, expectancy, payoff_ratio, exit_efficiency) -> float:
    w = V5_EDGE_SUBWEIGHTS

    sortino_norm = (1 - math.exp(-sortino / V5_SORTINO_SATURATION)) if sortino > 0 else 0.0
    sortino_pts = sortino_norm * w["sortino"]

    alpha_clamped = max(-100, min(100, ev))
    alpha_pts = (alpha_clamped + 100) / 200 * w["alpha"]

    exp_clamped = max(0, min(10, expectancy))
    expectancy_pts = exp_clamped / 10 * w["expectancy"]

    payoff_clamped = max(0.5, min(3.0, payoff_ratio))
    payoff_pts = (payoff_clamped - 0.5) / 2.5 * w["payoff_ratio"]

    exit_clamped = max(0.3, min(0.9, exit_efficiency))
    exit_pts = (exit_clamped - 0.3) / 0.6 * w["exit_efficiency"]

    return sortino_pts + alpha_pts + expectancy_pts + payoff_pts + exit_pts


def _score_risk_discipline(max_dd: float, consec_losses: int) -> float:
    score = 30.0

    if max_dd > 30:
        score -= min(12, (max_dd - 30) * 0.4)

    if consec_losses > 5:
        score -= min(8, (consec_losses - 5) * 1.6)

    return max(0.0, score)


def _score_win_drawdown(win_rate: float, max_dd: float) -> float:
    wr_clamped = max(30, min(70, win_rate))
    win_pts = (wr_clamped - 30) / 40 * 10

    dd_clamped = max(0, min(50, max_dd))
    dd_pts = (1 - dd_clamped / 50) * 10

    return win_pts + dd_pts


def _score_signal_quality(trades: list[TradeData]) -> float:
    if not trades:
        return 0.0

    wins = [t for t in trades if t.is_win]
    win_rate = len(wins) / len(trades)
    confidence = abs(win_rate - 0.5) * 2

    return confidence * 10


def _interaction_penalty(sortino: float, max_dd: float, n_trades: int) -> float:
    penalty = 1.0

    fragile = INTERACTION_PENALTIES["fragile"]
    if sortino > fragile["sortino_threshold"] and max_dd > fragile["drawdown_threshold"]:
        penalty *= fragile["penalty_factor"]

    low_t = INTERACTION_PENALTIES["low_trades"]
    if n_trades < low_t["trades_threshold"]:
        penalty *= low_t["penalty_factor"]

    return penalty


def _compute_payoff_ratio(trades: list[TradeData]) -> float:
    wins = [t.pnl_pct for t in trades if t.pnl_pct and t.pnl_pct > 0]
    losses = [abs(t.pnl_pct) for t in trades if t.pnl_pct and t.pnl_pct < 0]
    if not wins or not losses:
        return 1.0
    avg_win = sum(wins) / len(wins)
    avg_loss = sum(losses) / len(losses)
    if avg_loss < 0.0001:
        return 3.0
    return min(3.0, avg_win / avg_loss)


def _compute_max_consecutive_losses(trades: list[TradeData]) -> int:
    max_streak = 0
    current = 0
    for t in trades:
        if t.pnl_pct is not None and t.pnl_pct < 0:
            current += 1
            max_streak = max(max_streak, current)
        else:
            current = 0
    return max_streak


def _derive_exit_efficiency(trades: list[TradeData]) -> float:
    wins = [t.pnl_pct for t in trades if t.is_win and _is_valid_number(t.pnl_pct)]
    losses = [abs(t.pnl_pct) for t in trades if not t.is_win and _is_valid_number(t.pnl_pct)]
    if not wins or not losses:
        return 0.5
    avg_win = sum(wins) / len(wins)
    avg_loss = sum(losses) / len(losses)
    return min(1.0, avg_win / (avg_win + avg_loss)) if (avg_win + avg_loss) > 0 else 0.5


def _zero_result(reason: str) -> FitnessResult:
    return FitnessResult(
        fitness_score=0.0,
        tier="DIES",
        metrics=FitnessMetrics(
            ev=0.0,
            win_rate=0.0,
            sortino=0.0,
            max_drawdown=0.0,
            alpha=0.0,
            calibration=0.5,
            exit_efficiency=0.0,
            loss_sizing=0.0,
            ai_accuracy=0.0,
        ),
        ev_multiplier=0.0,
        component_breakdown={"reason": 0.0, "model": "V5_merged"},
        kelly_fraction=0.0,
    )

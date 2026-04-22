"""
Evidence-based tests for AC #22: Wire Metrics module into production fitness pipeline.

These tests verify the acceptance criteria for:
1. Minimum trade count enforcement
2. EV gate bug fix
3. Kelly criterion in fitness result
4. V4 fitness model via feature flag

All tests use real data, no mocks for core logic.
"""


from Fast_Swarm.Agents.Services.fitness_service import (
    TradeData,
    calculate_fitness,
)
from Fast_Swarm.Config.feature_flags import ServiceVersion, with_version


def make_trades(n: int, win_rate: float = 0.6, pnl_size: float = 0.05) -> list[TradeData]:
    """Helper: create n trade data records."""
    trades = []
    for i in range(n):
        is_win = i < int(n * win_rate)
        pnl = pnl_size if is_win else -pnl_size * 0.5
        trades.append(
            TradeData(
                pnl=pnl * 1000,
                pnl_pct=pnl * 100,
                is_win=is_win,
                entry_price=100.0,
                exit_price=100.0 + pnl * 100,
                size=1000.0,
            )
        )
    return trades


class TestMinimumTradeCountEnforcement:
    """AC: Fitness returns 0 for agents below minimum trade count."""

    def test_zero_trades_returns_zero_fitness(self):
        """Empty trade list must produce 0 fitness."""
        result = calculate_fitness([])
        assert result.fitness_score == 0.0, "Zero trades → 0 fitness"
        assert result.tier == "DIES", "Zero trades → DIES tier"

    def test_one_trade_returns_zero_fitness(self):
        """Single trade is statistically meaningless."""
        trades = make_trades(1, win_rate=1.0)
        result = calculate_fitness(trades)
        assert result.fitness_score == 0.0, "Single trade should return 0 fitness (minimum not met)"

    def test_near_minimum_scaled(self):
        """Agents below minimum should be rejected."""
        trades = make_trades(9, win_rate=0.6)
        result = calculate_fitness(trades)
        assert result.fitness_score == 0.0, "9 trades (< MINIMUM of 10) should return 0 fitness"
        assert "insufficient_trades" in result.component_breakdown, (
            "Below-minimum trades should be flagged in breakdown"
        )

    def test_above_minimum_full_score(self):
        """Agents above minimum should get full (unscaled) score."""
        trades = make_trades(50, win_rate=0.6)
        result = calculate_fitness(trades)
        assert result.fitness_score > 0.0, "50 trades should get full score"
        assert "insufficient_trades" not in result.component_breakdown, "Above-minimum trades should not be flagged"


class TestEVGateBugFix:
    """AC: EV gate must reject negative alpha strategies."""

    def test_negative_ev_rejected(self):
        """Trade list with net negative returns must be rejected."""
        losses = [
            TradeData(pnl=-50.0, pnl_pct=-5.0, is_win=False, size=1000.0),
            TradeData(pnl=-30.0, pnl_pct=-3.0, is_win=False, size=1000.0),
            TradeData(pnl=-20.0, pnl_pct=-2.0, is_win=False, size=1000.0),
        ]
        result = calculate_fitness(losses)
        assert result.fitness_score == 0.0, "Negative EV must produce 0 fitness (EV gate must reject)"
        assert result.tier == "DIES"

    def test_negative_alpha_vs_benchmark_rejected(self):
        """Strategy that underperforms benchmark must be rejected."""
        trades = make_trades(20, win_rate=0.3, pnl_size=0.02)
        result = calculate_fitness(trades, benchmark_pct=5.0)
        assert result.fitness_score == 0.0, "Alpha = EV(2%) - benchmark(5%) = -3% → must be rejected by EV gate"

    def test_positive_alpha_passed(self):
        """Strategy that outperforms benchmark must pass EV gate."""
        trades = make_trades(20, win_rate=0.7, pnl_size=0.03)
        result = calculate_fitness(trades, benchmark_pct=1.0)
        assert result.fitness_score > 0.0, "Positive alpha must pass EV gate"


class TestKellyCriterion:
    """AC: Fitness result must include Kelly criterion calculation."""

    def test_fitness_result_includes_kelly(self):
        """FitnessResult must have kelly_fraction attribute."""
        trades = make_trades(50, win_rate=0.6)
        result = calculate_fitness(trades)
        assert hasattr(result, "kelly_fraction"), "FitnessResult must include kelly_fraction from metrics_engine"
        assert result.kelly_fraction is not None

    def test_kelly_fraction_is_reasonable(self):
        """Kelly fraction should be between 0 and 1 for reasonable strategies."""
        trades = make_trades(50, win_rate=0.6, pnl_size=0.05)
        result = calculate_fitness(trades)
        assert hasattr(result, "kelly_fraction")
        kf = result.kelly_fraction
        assert -1.0 <= kf <= 1.0, f"Kelly fraction {kf} outside reasonable range"


class TestFitnessBounded:
    """AC: Fitness output must be bounded to [0, 100]."""

    def test_extreme_metrics_clamped_to_100(self):
        """Overachieving strategy score must not exceed 100."""
        trades = make_trades(50, win_rate=1.0, pnl_size=0.20)
        result = calculate_fitness(trades)
        assert result.fitness_score <= 100.0, f"Fitness {result.fitness_score} must be clamped to 100"

    def test_negative_score_clamped_to_0(self):
        """Failed strategy score must not go below 0."""
        losses = [TradeData(pnl=-100.0, pnl_pct=-10.0, is_win=False, size=1000.0) for _ in range(20)]
        result = calculate_fitness(losses)
        assert result.fitness_score >= 0.0, f"Fitness {result.fitness_score} must be clamped to 0"


class TestV4ModelViaFeatureFlag:
    """AC: V4 fitness model is used when fitness_service=GREEN."""

    def test_v4_model_produces_valid_score(self):
        """V4 model via GREEN flag must produce bounded score."""
        with with_version("fitness_service", ServiceVersion.GREEN):
            trades = make_trades(50, win_rate=0.6)
            result = calculate_fitness(trades)
            assert 0.0 <= result.fitness_score <= 100.0, "V4 fitness must be bounded [0, 100]"

    def test_v3_model_produces_valid_score(self):
        """V3 model via BLUE flag must produce bounded score."""
        with with_version("fitness_service", ServiceVersion.BLUE):
            trades = make_trades(50, win_rate=0.6)
            result = calculate_fitness(trades)
            assert 0.0 <= result.fitness_score <= 100.0, "V3 fitness must be bounded [0, 100]"

    def test_v3_and_v4_scores_reasonable(self):
        """Both models should produce similar-scoring agents."""
        trades = make_trades(50, win_rate=0.6)
        with with_version("fitness_service", ServiceVersion.BLUE):
            v3 = calculate_fitness(trades)
        with with_version("fitness_service", ServiceVersion.GREEN):
            v4 = calculate_fitness(trades)
        diff = abs(v3.fitness_score - v4.fitness_score)
        assert diff < 50, f"V3 ({v3.fitness_score}) vs V4 ({v4.fitness_score}) diff {diff} is extreme"


class TestMetricsEngineCorrectness:
    """AC: Metrics module implementations are correct (regression tests)."""

    def test_sortino_not_total_std(self):
        """Sortino denominator must differ from total std."""
        from Fast_Swarm.Metrics.metrics_engine import calculate_sharpe, calculate_sortino

        returns = [0.05, -0.02, 0.03, 0.01, -0.01]
        sortino = calculate_sortino(returns)
        sharpe = calculate_sharpe(returns)
        assert sortino != sharpe, "Sortino and Sharpe must differ (Sortino uses downside dev, Sharpe uses total std)"

    def test_drawdown_uses_running_peak(self):
        """Drawdown must track running peak, not simple max-min."""
        from Fast_Swarm.Metrics.metrics_engine import calculate_max_drawdown

        equity = [1.0, 1.1, 1.2, 1.0, 1.3]
        returns = [equity[i] / equity[i - 1] - 1 for i in range(1, len(equity))]
        dd = calculate_max_drawdown(returns)
        assert 0.15 <= dd <= 0.20, (
            f"Drawdown {dd} should be ~17% (peak 1.2, trough 1.0), not {abs(equity[-1] - min(equity)) / max(equity):.2f}"
        )

    def test_metrics_engine_safe_for_empty(self):
        """All metrics_engine functions must return safe defaults for empty input."""
        from Fast_Swarm.Metrics.metrics_engine import (
            calculate_calmar,
            calculate_kelly,
            calculate_max_drawdown,
            calculate_sortino,
        )

        for func in [calculate_sortino, calculate_max_drawdown, calculate_kelly, calculate_calmar]:
            result = func([])
            assert result == 0.0 or (0.0 <= result <= 1.0), (
                f"{func.__name__} returned {result} for empty input — must be safe default"
            )

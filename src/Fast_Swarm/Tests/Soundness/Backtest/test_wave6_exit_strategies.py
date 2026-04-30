"""
Wave 6.3 -- Scaled-Out and Accumulation Exit Strategy Tests

CONTRACT:
  SCALED_OUT: Partial exits at profit milestones (25/25/25/25 tiers)
  ACCUMULATION: Only exits on max drawdown (50%) or end-of-data, never on TP/trailing

Key behaviors:
  1. SCALED_OUT fires tier exits at configured profit fractions
  2. ACCUMULATION never exits from _check_exit (intra-bar max DD handled separately)
  3. Both strategies produce valid trade records
"""

import pytest

from Fast_Swarm.local_agents.backtest.engine import (
    ACCUMULATION_ASSETS,
    BTC_ONLY_ASSETS,
    BacktestConfig,
    ExitStrategy,
    OpenTrade,
)


def _make_open_trade(
    entry_price: float = 100.0,
    direction: str = "long",
    asset: str = "BTC",
) -> OpenTrade:
    return OpenTrade(
        trade_id="test-trade-001",
        agent_id="test-agent-001",
        pattern_id="test-pattern-001",
        asset=asset,
        direction=direction,
        entry_price=entry_price,
        entry_timestamp=1000000,
        entry_confidence=0.7,
        decision_zone="confident",
        ai_consulted=False,
        ai_decision=None,
        position_size_pct=10.0,
    )


class TestScaledOutStrategy:
    """CONTRACT: SCALED_OUT fires partial exits at profit milestones."""

    def test_first_tier_fires_at_25pct_of_tp(self):
        config = BacktestConfig(exit_strategy=ExitStrategy.SCALED_OUT)
        trade = _make_open_trade(entry_price=100.0)
        # TP target = 25%, so 25% of that = 6.25% profit
        # At price 106.25, pnl_pct = 6.25%
        trade.update_mfe_mae(106.25)

        indicators = {}
        from Fast_Swarm.local_agents.backtest.engine import LocalBacktestEngine

        engine = LocalBacktestEngine.__new__(LocalBacktestEngine)
        should_exit, reason = engine._check_exit(trade, indicators, 106.25, [], config)
        assert should_exit is True
        assert "scaled_out" in reason

    def test_no_exit_below_first_tier(self):
        config = BacktestConfig(exit_strategy=ExitStrategy.SCALED_OUT)
        trade = _make_open_trade(entry_price=100.0)
        # Below first tier (1% profit < 6.25% threshold)
        indicators = {}
        from Fast_Swarm.local_agents.backtest.engine import LocalBacktestEngine

        engine = LocalBacktestEngine.__new__(LocalBacktestEngine)
        should_exit, reason = engine._check_exit(trade, indicators, 101.0, [], config)
        assert should_exit is False

    def test_short_direction_profit(self):
        config = BacktestConfig(exit_strategy=ExitStrategy.SCALED_OUT)
        trade = _make_open_trade(entry_price=100.0, direction="short")
        # Short: pnl = (entry - current) / entry * 100
        # At price 93.75, pnl = 6.25%
        indicators = {}
        from Fast_Swarm.local_agents.backtest.engine import LocalBacktestEngine

        engine = LocalBacktestEngine.__new__(LocalBacktestEngine)
        should_exit, reason = engine._check_exit(trade, indicators, 93.75, [], config)
        assert should_exit is True
        assert "scaled_out" in reason


class TestAccumulationStrategy:
    """CONTRACT: ACCUMULATION never exits from _check_exit."""

    def test_no_exit_at_high_profit(self):
        """Even at 100% profit, accumulation doesn't exit via _check_exit."""
        config = BacktestConfig(exit_strategy=ExitStrategy.ACCUMULATION)
        trade = _make_open_trade(entry_price=100.0, asset="BTC")
        indicators = {}
        from Fast_Swarm.local_agents.backtest.engine import LocalBacktestEngine

        engine = LocalBacktestEngine.__new__(LocalBacktestEngine)
        should_exit, reason = engine._check_exit(trade, indicators, 200.0, [], config)
        assert should_exit is False

    def test_no_exit_at_small_loss(self):
        config = BacktestConfig(exit_strategy=ExitStrategy.ACCUMULATION)
        trade = _make_open_trade(entry_price=100.0, asset="BTC")
        indicators = {}
        from Fast_Swarm.local_agents.backtest.engine import LocalBacktestEngine

        engine = LocalBacktestEngine.__new__(LocalBacktestEngine)
        should_exit, reason = engine._check_exit(trade, indicators, 80.0, [], config)
        assert should_exit is False

    def test_btc_is_accumulation_asset(self):
        assert "BTC" in ACCUMULATION_ASSETS

    def test_eth_is_accumulation_asset(self):
        assert "ETH" in ACCUMULATION_ASSETS

    def test_sol_is_accumulation_asset(self):
        assert "SOL" in ACCUMULATION_ASSETS

    def test_btc_is_btc_only(self):
        assert "BTC" in BTC_ONLY_ASSETS


class TestAccumulationMaxDrawdown:
    """CONTRACT: Accumulation assets have max drawdown cap at 50%."""

    def test_config_has_max_dd(self):
        config = BacktestConfig(exit_strategy=ExitStrategy.ACCUMULATION)
        assert config.ACCUMULATION_MAX_DRAWDOWN_PCT == pytest.approx(0.50)


class TestExitStrategyEnum:
    """CONTRACT: All exit strategies are defined."""

    def test_scaled_out_exists(self):
        assert ExitStrategy.SCALED_OUT is not None
        assert ExitStrategy.SCALED_OUT.value == "scaled_out"

    def test_accumulation_exists(self):
        assert ExitStrategy.ACCUMULATION is not None
        assert ExitStrategy.ACCUMULATION.value == "accumulation"

    def test_all_strategies(self):
        expected = {
            "fixed",
            "trailing_2pct",
            "trailing_3pct",
            "trailing_5pct",
            "dynamic_trail",
            "scaled_out",
            "breakeven_trail",
            "atr_trail",
            "accumulation",
        }
        actual = {s.value for s in ExitStrategy}
        assert actual == expected


class TestScaledOutPartialPnL:
    """CONTRACT: Scaled-out partial exits produce proportionally-sized trade records."""

    def test_open_trade_has_scaled_exit_fields(self):
        trade = _make_open_trade()
        assert hasattr(trade, "scaled_tiers_hit")
        assert hasattr(trade, "scaled_exit_remaining")
        assert trade.scaled_exit_remaining == pytest.approx(1.0)

    def test_scaled_tiers_hit_initially_none(self):
        trade = _make_open_trade()
        assert trade.scaled_tiers_hit is None

    def test_after_one_tier_remaining_decreases(self):
        config = BacktestConfig(exit_strategy=ExitStrategy.SCALED_OUT)
        trade = _make_open_trade(entry_price=100.0)
        from Fast_Swarm.local_agents.backtest.engine import LocalBacktestEngine

        engine = LocalBacktestEngine.__new__(LocalBacktestEngine)
        should_exit, reason = engine._check_exit(trade, {}, 106.25, [], config)
        assert should_exit is True
        assert trade.scaled_tiers_hit is not None
        assert len(trade.scaled_tiers_hit) == 1
        assert trade.scaled_exit_remaining < 1.0
        # First tier exits 25%, so 75% remaining
        assert trade.scaled_exit_remaining == pytest.approx(0.75)

    def test_exit_reason_contains_tier_info(self):
        config = BacktestConfig(exit_strategy=ExitStrategy.SCALED_OUT)
        trade = _make_open_trade(entry_price=100.0)
        from Fast_Swarm.local_agents.backtest.engine import LocalBacktestEngine

        engine = LocalBacktestEngine.__new__(LocalBacktestEngine)
        _, reason = engine._check_exit(trade, {}, 106.25, [], config)
        assert "tier" in reason

"""Bear Protection Service - module-surface tests (post-hysteresis refactor).

Source: src/Fast_Swarm/Infrastructure/Services/bear_protection_service.py

After the stateless-stirring-goose refactor this module exposes:
  - Regime enum, RegimeConfig, RegimeState dataclasses,
  - BearProtectionHysteresisService (pure hysteresis function),
  - MarketState (kept only for backward compatibility with legacy scripts/).

The OLD stateful BearProtectionService.evaluate(MarketState) / get_position_limit
/ should_force_exit / get_bear_protection singleton are GONE. Their contracts moved:
  - sticky-regime behavior  -> test_bear_protection_hysteresis.py
  - derivative -> regime classification + thresholds -> test_regime_classification.py
  - forced-exit-in-DEFENSIVE -> the backtest engine / trading loops (bear_state).

This file pins the data contracts (config defaults, enum, dataclass shapes).
"""

from datetime import UTC, datetime

import pytest

from Fast_Swarm.Infrastructure.Services.bear_protection_service import (
    BearProtectionHysteresisService,
    MarketState,
    Regime,
    RegimeConfig,
    RegimeState,
)


class TestRegimeEnum:
    """CONTRACT: the three macro regimes and their string values."""

    def test_regime_values(self):
        assert Regime.DEFENSIVE.value == "DEFENSIVE"
        assert Regime.NEUTRAL.value == "NEUTRAL"
        assert Regime.AGGRESSIVE.value == "AGGRESSIVE"

    def test_regime_membership_lookup(self):
        assert Regime["DEFENSIVE"] is Regime.DEFENSIVE
        assert Regime["AGGRESSIVE"] is Regime.AGGRESSIVE


class TestRegimeConfigDefaults:
    """CONTRACT: position limits, thresholds and cooldown defaults are pinned.

    These are the calibrated values bear protection trades on; a silent change
    here would alter live risk behavior, so they are asserted explicitly.
    """

    def test_position_limits(self):
        cfg = RegimeConfig()
        assert cfg.defensive_max == 0.0
        assert cfg.neutral_max == pytest.approx(0.65)
        assert cfg.aggressive_max == pytest.approx(0.90)

    def test_signal_thresholds(self):
        cfg = RegimeConfig()
        assert cfg.exit_acc_threshold == pytest.approx(-1.5)
        assert cfg.exit_adx_jerk_threshold == pytest.approx(-0.5)
        assert cfg.entry_vel_threshold == pytest.approx(-0.5)
        assert cfg.entry_acc_threshold == pytest.approx(1.5)

    def test_cooldown_default_is_four_hours(self):
        assert RegimeConfig().defensive_cooldown_minutes == 240

    def test_cooldown_is_overridable(self):
        assert RegimeConfig(defensive_cooldown_minutes=120).defensive_cooldown_minutes == 120


class TestRegimeStateShape:
    """CONTRACT: RegimeState carries regime, position limit, trigger, timestamp."""

    def test_regime_state_fields(self):
        now = datetime(2025, 1, 1, tzinfo=UTC)
        st = RegimeState(regime=Regime.DEFENSIVE, max_position=0.0, triggered_by="x", since=now)
        assert st.regime is Regime.DEFENSIVE
        assert st.max_position == 0.0
        assert st.triggered_by == "x"
        assert st.since == now


class TestMarketStateBackCompat:
    """CONTRACT: MarketState dataclass retained for legacy scripts/ only."""

    def test_construct_with_per_tf_derivatives(self):
        now = datetime(2025, 1, 1, tzinfo=UTC)
        ms = MarketState(
            time=now, symbol="BTC",
            tf_1h_vel=-1.0, tf_1h_acc=-2.0, tf_1h_adx_jerk=-1.0,
        )
        assert ms.symbol == "BTC"
        assert ms.tf_1h_acc == -2.0
        # Unset timeframes default to None.
        assert ms.tf_4h_vel is None
        assert ms.tf_1d_adx_jerk is None


class TestHysteresisServiceExposed:
    """CONTRACT: the pure hysteresis service is importable and instantiable.

    Behavioral coverage lives in test_bear_protection_hysteresis.py.
    """

    def test_apply_with_no_observations_is_neutral(self):
        svc = BearProtectionHysteresisService()
        now = datetime(2025, 1, 1, tzinfo=UTC)
        st = svc.apply([], None, now=now, config=RegimeConfig())
        assert st.regime is Regime.NEUTRAL

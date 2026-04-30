"""
Wave 5.3 -- Independent Trader Signal Tests

CONTRACT: Traders with different traits must produce different signals
in the same market regime (anti-herd behavior).

Key behaviors:
  1. Two traders with identical traits produce identical signals
  2. Two traders with different traits CAN produce different signals
  3. Contrarian traders vote against the regime
  4. Low-patience traders abstain (direction=0)
  5. High-momentum-bias traders have directional tilt
"""

from unittest.mock import MagicMock

import pytest

from Fast_Swarm.Agents.Hivemind.Services.slot_provider import TraderSlotProvider
from Fast_Swarm.Strategy.Models.slot_type import SlotBehavior, SlotSignal, SlotType


def _make_trader(traits: dict, trader_id: str = "trader-001"):
    trader = MagicMock()
    trader.instance_id = trader_id
    trader.status = "active"
    trader.current_traits = traits
    return trader


class TestAntiHerdBehavior:
    """CONTRACT: Diverse traits produce diverse signals."""

    def test_same_traits_same_signal(self):
        t1 = _make_trader({"patience": 0.5, "risk_tolerance": 0.5}, "t1")
        t2 = _make_trader({"patience": 0.5, "risk_tolerance": 0.5}, "t2")

        ctx = {"regime": "bull"}
        s1 = TraderSlotProvider(t1).get_signal("BTC", None, ctx)
        s2 = TraderSlotProvider(t2).get_signal("BTC", None, ctx)

        assert s1.direction == s2.direction

    def test_contrarian_votes_against_bull_regime(self):
        traits = {"patience": 0.5, "contrarian_score": 0.8, "regime_sensitivity": 0.6, "risk_tolerance": 0.5}
        t = _make_trader(traits)
        signal = TraderSlotProvider(t).get_signal("BTC", None, {"regime": "bull"})
        assert signal.direction == -1  # Against bull

    def test_contrarian_votes_against_bear_regime(self):
        traits = {"patience": 0.5, "contrarian_score": 0.8, "regime_sensitivity": 0.6, "risk_tolerance": 0.5}
        t = _make_trader(traits)
        signal = TraderSlotProvider(t).get_signal("BTC", None, {"regime": "bear"})
        assert signal.direction == 1  # Against bear

    def test_high_momentum_bias_always_long(self):
        traits = {"patience": 0.5, "momentum_bias": 0.8, "risk_tolerance": 0.5, "regime_sensitivity": 0.5}
        t = _make_trader(traits)

        for regime in ("bull", "bear", "sideways"):
            signal = TraderSlotProvider(t).get_signal("BTC", None, {"regime": regime})
            assert signal.direction == 1

    def test_low_momentum_bias_always_short(self):
        traits = {"patience": 0.5, "momentum_bias": 0.2, "risk_tolerance": 0.5, "regime_sensitivity": 0.5}
        t = _make_trader(traits)

        for regime in ("bull", "bear", "sideways"):
            signal = TraderSlotProvider(t).get_signal("BTC", None, {"regime": regime})
            assert signal.direction == -1

    def test_low_patience_abstains(self):
        traits = {"patience": 0.2, "momentum_bias": 0.8, "risk_tolerance": 0.5, "regime_sensitivity": 0.5}
        t = _make_trader(traits)

        signal = TraderSlotProvider(t).get_signal("BTC", None, {"regime": "bull"})
        assert signal.direction == 0

    def test_diverse_committee_produces_mixed_signals(self):
        traders = (
            [
                _make_trader(
                    {"patience": 0.5, "momentum_bias": 0.8, "regime_sensitivity": 0.6, "risk_tolerance": 0.5}, f"t{i}"
                )
                for i in range(3)
            ]
            + [
                _make_trader(
                    {"patience": 0.5, "contrarian_score": 0.8, "regime_sensitivity": 0.6, "risk_tolerance": 0.5},
                    f"contra-{i}",
                )
                for i in range(2)
            ]
            + [
                _make_trader({"patience": 0.2, "regime_sensitivity": 0.6, "risk_tolerance": 0.5}, f"impatient-{i}")
                for i in range(2)
            ]
        )

        ctx = {"regime": "bull"}
        signals = [TraderSlotProvider(t).get_signal("BTC", None, ctx) for t in traders]

        directions = {s.direction for s in signals}
        assert len(directions) > 1, f"Herd detected: all voted {directions}"

    def test_signal_type_is_vote(self):
        t = _make_trader({"patience": 0.5})
        signal = TraderSlotProvider(t).get_signal("BTC", None, {"regime": "bull"})
        assert signal.slot_type == SlotType.TRADER
        assert signal.behavior == SlotBehavior.VOTE


class TestConfidenceRange:
    """CONTRACT: Confidence is always in [0.0, 1.0]."""

    @pytest.mark.parametrize("risk", [0.0, 0.3, 0.5, 1.0, 1.5])
    @pytest.mark.parametrize("sensitivity", [0.0, 0.3, 0.5, 1.0, 1.5])
    def test_confidence_clamped(self, risk, sensitivity):
        traits = {
            "patience": 0.5,
            "risk_tolerance": risk,
            "regime_sensitivity": sensitivity,
        }
        t = _make_trader(traits)
        signal = TraderSlotProvider(t).get_signal("BTC", None, {"regime": "bull"})
        assert 0.0 <= signal.confidence <= 1.0


class TestMildRegimes:
    """CONTRACT: mild_bull and mild_bear are handled like bull/bear."""

    def test_mild_bull_like_bull(self):
        traits = {"patience": 0.5, "regime_sensitivity": 0.6, "risk_tolerance": 0.5}
        t = _make_trader(traits)

        s_bull = TraderSlotProvider(t).get_signal("BTC", None, {"regime": "bull"})
        s_mild = TraderSlotProvider(t).get_signal("BTC", None, {"regime": "mild_bull"})
        assert s_bull.direction == s_mild.direction

    def test_mild_bear_like_bear(self):
        traits = {"patience": 0.5, "regime_sensitivity": 0.6, "risk_tolerance": 0.5}
        t = _make_trader(traits)

        s_bear = TraderSlotProvider(t).get_signal("BTC", None, {"regime": "bear"})
        s_mild = TraderSlotProvider(t).get_signal("BTC", None, {"regime": "mild_bear"})
        assert s_bear.direction == s_mild.direction

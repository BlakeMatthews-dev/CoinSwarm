"""EDD: derivative -> regime classification thresholds.

After the stateless-stirring-goose refactor, the threshold logic that used to
live in BearProtectionService.evaluate() now lives as two pure module functions
in regime_detection_service:

  _classify_bear_protection(derivs_by_tf) -> per-asset DEFENSIVE/NEUTRAL/AGGRESSIVE
  _blend_bear_protection(per_asset_bp)    -> single global signal

Contract (per asset):
  DEFENSIVE  : acc < -1.5 AND adx_jerk < -0.5, on >= 2 timeframes
  AGGRESSIVE : vel < -0.5 AND acc > 1.5,        on >= 2 timeframes
  DEFENSIVE takes priority over AGGRESSIVE.

NOTE: AGGRESSIVE now requires 2 confirming timeframes (was 1 in the legacy
stateful service). This file pins the CURRENT contract; the boundary cases are
the EDD-critical ones (exact threshold must NOT fire; just-beyond must fire).
"""

from Fast_Swarm.Infrastructure.Services.regime_detection_service import (
    _blend_bear_protection,
    _classify_bear_protection,
)


def tf(vel=None, acc=None, adx_jerk=None) -> dict[str, float | None]:
    return {"vel": vel, "acc": acc, "adx_jerk": adx_jerk}


DANGER = tf(vel=-2.0, acc=-3.0, adx_jerk=-1.0)  # acc<-1.5 and jerk<-0.5
OPPORTUNITY = tf(vel=-1.0, acc=2.0, adx_jerk=0.5)  # vel<-0.5 and acc>1.5
CALM = tf(vel=0.0, acc=0.0, adx_jerk=0.0)


# ---------------------------------------------------------------------------
# DEFENSIVE
# ---------------------------------------------------------------------------


def test_two_tf_danger_triggers_defensive():
    assert _classify_bear_protection({"1h": DANGER, "4h": DANGER, "1d": CALM}) == "DEFENSIVE"


def test_three_tf_danger_triggers_defensive():
    assert _classify_bear_protection({"1h": DANGER, "4h": DANGER, "1d": DANGER}) == "DEFENSIVE"


def test_single_tf_danger_does_not_trigger_defensive():
    assert _classify_bear_protection({"1h": DANGER, "4h": CALM, "1d": CALM}) == "NEUTRAL"


def test_exit_needs_both_acc_and_jerk():
    # acc below threshold but jerk above -> no exit signal on either TF.
    bad_acc_only = tf(vel=-2.0, acc=-3.0, adx_jerk=0.0)
    assert _classify_bear_protection({"1h": bad_acc_only, "4h": bad_acc_only}) == "NEUTRAL"


def test_exit_at_exact_thresholds_does_not_fire():
    # Strict inequalities: acc == -1.5 and jerk == -0.5 must NOT trigger.
    edge = tf(vel=-2.0, acc=-1.5, adx_jerk=-0.5)
    assert _classify_bear_protection({"1h": edge, "4h": edge}) == "NEUTRAL"


def test_exit_just_beyond_thresholds_fires():
    beyond = tf(vel=-2.0, acc=-1.51, adx_jerk=-0.51)
    assert _classify_bear_protection({"1h": beyond, "4h": beyond}) == "DEFENSIVE"


# ---------------------------------------------------------------------------
# AGGRESSIVE
# ---------------------------------------------------------------------------


def test_two_tf_opportunity_triggers_aggressive():
    assert _classify_bear_protection({"1h": OPPORTUNITY, "4h": OPPORTUNITY}) == "AGGRESSIVE"


def test_single_tf_opportunity_is_neutral():
    # Changed contract: AGGRESSIVE now needs >= 2 TFs.
    assert _classify_bear_protection({"1h": OPPORTUNITY, "4h": CALM, "1d": CALM}) == "NEUTRAL"


def test_entry_needs_both_vel_and_acc():
    vel_only = tf(vel=-1.0, acc=0.0, adx_jerk=0.0)
    assert _classify_bear_protection({"1h": vel_only, "4h": vel_only}) == "NEUTRAL"


def test_entry_at_exact_thresholds_does_not_fire():
    edge = tf(vel=-0.5, acc=1.5, adx_jerk=0.0)
    assert _classify_bear_protection({"1h": edge, "4h": edge}) == "NEUTRAL"


# ---------------------------------------------------------------------------
# Priority + missing data
# ---------------------------------------------------------------------------


def test_defensive_wins_over_aggressive():
    assert _classify_bear_protection({"1h": DANGER, "4h": DANGER, "1d": OPPORTUNITY}) == "DEFENSIVE"


def test_all_none_is_neutral():
    none_tf = tf()
    assert _classify_bear_protection({"1h": none_tf, "4h": none_tf, "1d": none_tf}) == "NEUTRAL"


def test_partial_none_does_not_fire():
    # acc present and dangerous, jerk missing -> cannot confirm exit.
    partial = tf(vel=None, acc=-3.0, adx_jerk=None)
    assert _classify_bear_protection({"1h": partial, "4h": partial}) == "NEUTRAL"


def test_empty_derivs_is_neutral():
    assert _classify_bear_protection({}) == "NEUTRAL"


# ---------------------------------------------------------------------------
# Blend across assets
# ---------------------------------------------------------------------------


def test_blend_any_defensive_is_defensive():
    assert _blend_bear_protection({"BTC": "NEUTRAL", "ETH": "DEFENSIVE", "SOL": "AGGRESSIVE"}) == "DEFENSIVE"


def test_blend_btc_aggressive_is_aggressive():
    assert _blend_bear_protection({"BTC": "AGGRESSIVE", "ETH": "NEUTRAL", "SOL": "NEUTRAL"}) == "AGGRESSIVE"


def test_blend_alt_aggressive_without_btc_is_neutral():
    # An alt bounce during a flat BTC is not a BTC buy signal.
    assert _blend_bear_protection({"BTC": "NEUTRAL", "ETH": "AGGRESSIVE", "SOL": "AGGRESSIVE"}) == "NEUTRAL"


def test_blend_all_neutral_is_neutral():
    assert _blend_bear_protection({"BTC": "NEUTRAL", "ETH": "NEUTRAL"}) == "NEUTRAL"


def test_blend_defensive_priority_over_btc_aggressive():
    assert _blend_bear_protection({"BTC": "AGGRESSIVE", "ETH": "DEFENSIVE"}) == "DEFENSIVE"

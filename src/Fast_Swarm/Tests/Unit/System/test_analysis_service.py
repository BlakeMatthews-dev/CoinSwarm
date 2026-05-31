"""
Unit tests for AnalysisService pure helpers.

Focus on build_asset_recommendation (the novel wisdom logic that closes the loop
with the asset-selection gate) and kneedle_analysis summary behaviour.
"""

from Fast_Swarm.System.Services.analysis_service import (
    REGIME_WINDOWS,
    build_asset_recommendation,
    kneedle_analysis,
)


# -------------------------------------------------------- asset recommendation
def test_restrict_to_positive_alpha_assets():
    # BTC positive across regimes, SOL negative -> recommend keep BTC, drop SOL.
    rec = build_asset_recommendation(
        "agent-1", {"BTC": [10.0, 5.0, 2.0], "SOL": [-8.0, -12.0, -3.0]}
    )
    assert rec is not None
    assert rec["recommendation"] == "restrict_assets"
    assert rec["keep_assets"] == ["BTC"]
    assert rec["drop_assets"] == ["SOL"]


def test_no_recommendation_when_alpha_positive_everywhere():
    # Positive on all assets -> no restriction adds value.
    rec = build_asset_recommendation("agent-2", {"BTC": [10.0], "ETH": [4.0]})
    assert rec is None


def test_review_flag_when_negative_everywhere():
    rec = build_asset_recommendation("agent-3", {"BTC": [-2.0], "ETH": [-5.0]})
    assert rec is not None
    assert rec["recommendation"] == "review"
    assert rec["keep_assets"] == []
    assert set(rec["drop_assets"]) == {"BTC", "ETH"}


def test_mean_alpha_decides_not_single_regime():
    # ETH: +20 in one regime, -2 in two others -> mean +5.33 > 0 -> kept.
    rec = build_asset_recommendation(
        "agent-4", {"ETH": [20.0, -2.0, -2.0], "SOL": [-10.0, -10.0, -10.0]}
    )
    assert rec is not None
    assert "ETH" in rec["keep_assets"]
    assert "SOL" in rec["drop_assets"]


def test_zero_alpha_is_dropped_not_kept():
    # Exactly-zero mean alpha counts as non-positive (drop).
    rec = build_asset_recommendation("agent-5", {"BTC": [5.0], "XRP": [0.0]})
    assert rec is not None
    assert rec["keep_assets"] == ["BTC"]
    assert rec["drop_assets"] == ["XRP"]


def test_empty_input_returns_none():
    assert build_asset_recommendation("agent-6", {}) is None


def test_min_observations_filters_thin_assets():
    # LINK has 1 sample but min_observations=2 -> excluded entirely.
    rec = build_asset_recommendation(
        "agent-7", {"BTC": [5.0, 6.0], "LINK": [-9.0]}, min_observations=2
    )
    # Only BTC qualifies, and it's positive everywhere -> no restriction.
    assert rec is None


# -------------------------------------------------------- kneedle
def test_kneedle_too_few_rows_notes_and_no_knees():
    summary = kneedle_analysis([1.0, 2.0, 3.0], [1, 2])
    assert summary["n"] == 3
    assert "note" in summary
    assert summary["knees"] == []


def test_kneedle_summary_stats():
    vals = [float(v) for v in range(0, 100)]  # 0..99 ascending
    summary = kneedle_analysis(vals, [1.0])
    assert summary["n"] == 100
    assert summary["min"] == 0.0
    assert summary["max"] == 99.0
    assert summary["median"] == 50.0
    assert summary["worst_10"] == [float(v) for v in range(10)]


# -------------------------------------------------------- config sanity
def test_regime_windows_are_the_three_expected():
    assert set(REGIME_WINDOWS) == {"blowoff", "chopbull", "bear"}
    for start, end in REGIME_WINDOWS.values():
        assert start < end

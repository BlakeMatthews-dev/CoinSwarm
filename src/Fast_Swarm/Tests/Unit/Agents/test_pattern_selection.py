"""
Tests for pattern_selection_service.

Pure unit tests — no DB. Covers:
- The (gen+3, gen+1) formula
- Per-source caps
- Round-robin merge ordering
- Dedup across sources
- Short sources
- Crossover (3-source) and level-up (2-source) selectors
- Regime-weighted pattern weight (matches the live agent fitness math)
- Affinity-then-fitness two-stage selection respects affinity ordering
- Empty / edge cases
"""

from __future__ import annotations

import pytest

from Fast_Swarm.Agents.Services.pattern_selection_service import (
    _affinity_narrow,
    _interleave_dedupe_trim,
    _pattern_weight,
    fetch_pattern_leaderboard,  # noqa: F401  (imported to confirm symbol exists)
    formula,
    select_patterns_for_child,
    select_patterns_for_levelup,
)

# =============================================================================
# Helpers
# =============================================================================


def _mk(
    pid: str,
    *,
    ptype: str = "momentum",
    vol: float = 0.5,
    fit: float = 50.0,
    wr: float = 0.55,
    regime_fit: float | None = None,
) -> dict:
    """Construct a pattern dict shaped like ``parent.assigned_patterns`` entries."""
    rf = regime_fit if regime_fit is not None else fit
    return {
        "pattern_id": pid,
        "name": pid,
        "type": ptype,
        "volatility": vol,
        "win_rate": wr,
        "fitness_score": fit,
        "fitness_by_regime": {
            "crash": {"fitness": rf * 1.2},
            "mild_bull": {"fitness": rf * 0.8},
        },
    }


def _balanced_traits() -> dict:
    return {
        "momentum_vs_reversion": 0.5,
        "risk_tolerance": 0.5,
        "win_rate_preference": 0.5,
    }


# =============================================================================
# formula()
# =============================================================================


@pytest.mark.parametrize(
    "gen,total,cap",
    [
        (2, 5, 3),
        (3, 6, 4),
        (4, 7, 5),
        (5, 8, 6),
        (10, 13, 11),
    ],
)
def test_formula_progression(gen, total, cap):
    assert formula(gen) == (total, cap)


def test_formula_rejects_gen_1():
    with pytest.raises(ValueError):
        formula(1)


def test_formula_rejects_gen_0():
    with pytest.raises(ValueError):
        formula(0)


# =============================================================================
# _interleave_dedupe_trim()
# =============================================================================


def test_interleave_round_robin_order():
    """Round-robin: each source gets one before any source gets two."""
    src_a = [{"pattern_id": "a0"}, {"pattern_id": "a1"}, {"pattern_id": "a2"}]
    src_b = [{"pattern_id": "b0"}, {"pattern_id": "b1"}, {"pattern_id": "b2"}]
    src_c = [{"pattern_id": "c0"}, {"pattern_id": "c1"}, {"pattern_id": "c2"}]
    out = _interleave_dedupe_trim([src_a, src_b, src_c], 5)
    ids = [p["pattern_id"] for p in out]
    assert ids == ["a0", "b0", "c0", "a1", "b1"]


def test_interleave_dedupe_across_sources():
    """The same pattern in multiple sources is only emitted once."""
    shared = [{"pattern_id": f"s{i}"} for i in range(3)]
    out = _interleave_dedupe_trim([shared, shared, shared], 5)
    ids = [p["pattern_id"] for p in out]
    assert len(set(ids)) == len(ids)
    assert len(ids) == 3  # only 3 unique inputs total


def test_interleave_short_source_other_sources_fill():
    """When one source is short, others fill the gap up to total_target."""
    short = [{"pattern_id": "x0"}]
    big = [{"pattern_id": f"y{i}"} for i in range(10)]
    out = _interleave_dedupe_trim([short, big], 5)
    ids = [p["pattern_id"] for p in out]
    assert len(ids) == 5
    assert "x0" in ids
    # Round 1: x0, y0  → Round 2: (short exhausted), y1  → 3, 4, ...
    assert ids == ["x0", "y0", "y1", "y2", "y3"]


def test_interleave_skips_missing_pattern_id():
    src_a = [{"name": "no_id_here"}, {"pattern_id": "a0"}]
    src_b = [{"pattern_id": "b0"}]
    out = _interleave_dedupe_trim([src_a, src_b], 5)
    ids = [p["pattern_id"] for p in out]
    assert "a0" in ids and "b0" in ids
    assert len(ids) == 2


def test_interleave_empty_inputs():
    assert _interleave_dedupe_trim([], 5) == []
    assert _interleave_dedupe_trim([[], [], []], 5) == []


# =============================================================================
# _pattern_weight()
# =============================================================================


def test_pattern_weight_uses_regime_weighted():
    """A pattern with per-regime data gets the same weighted-fitness math
    that ``backtest_service._calculate_weighted_fitness`` uses for agents."""
    p = _mk("test", fit=50)  # regime_fit = 50, crash=60, mild_bull=40
    w = _pattern_weight(p)
    # (60 * 3.0  +  40 * 0.8) / (3.0 + 0.8)
    expected = (60 * 3.0 + 40 * 0.8) / (3.0 + 0.8)
    assert abs(w - expected) < 1e-9


def test_pattern_weight_falls_back_to_flat_fitness_score():
    p = {"pattern_id": "x", "fitness_score": 42.0}
    assert _pattern_weight(p) == 42.0


def test_pattern_weight_returns_zero_for_no_signal():
    p = {"pattern_id": "y"}
    assert _pattern_weight(p) == 0.0


def test_pattern_weight_handles_string_fitness():
    p = {"pattern_id": "z", "fitness_score": "42.5"}
    assert _pattern_weight(p) == 42.5


# =============================================================================
# _affinity_narrow()
# =============================================================================


def test_affinity_narrow_takes_top_2x_cap():
    pool = [_mk(f"p{i}") for i in range(20)]
    out = _affinity_narrow(_balanced_traits(), pool, cap=3)
    # cap*2 = 6
    assert len(out) == 6


def test_affinity_narrow_handles_small_pool():
    pool = [_mk(f"p{i}") for i in range(2)]
    out = _affinity_narrow(_balanced_traits(), pool, cap=5)
    assert len(out) == 2  # can't return more than pool


def test_affinity_narrow_empty_pool():
    assert _affinity_narrow(_balanced_traits(), [], cap=3) == []


# =============================================================================
# select_patterns_for_child()
# =============================================================================


def test_child_gen2_caps_per_source_and_total():
    """Gen 2 child: max 5 total, max 3 per source."""
    parent_a = [_mk(f"a{i}", fit=80 - i * 5) for i in range(10)]
    parent_b = [_mk(f"b{i}", fit=70 - i * 5, ptype="reversion") for i in range(10)]
    leaderboard = [_mk(f"lb{i}", fit=90 - i * 3) for i in range(10)]

    out = select_patterns_for_child(
        _balanced_traits(),
        parent_a,
        parent_b,
        leaderboard,
        generation=2,
        seed=42,
    )
    ids = [p["pattern_id"] for p in out]

    assert len(ids) == 5
    assert sum(1 for x in ids if x[0] == "a") <= 3
    assert sum(1 for x in ids if x[0] == "b") <= 3
    assert sum(1 for x in ids if x.startswith("lb")) <= 3


def test_child_gen3_total_6_cap_4():
    parent_a = [_mk(f"a{i}", fit=80) for i in range(10)]
    parent_b = [_mk(f"b{i}", fit=80) for i in range(10)]
    leaderboard = [_mk(f"lb{i}", fit=80) for i in range(10)]

    out = select_patterns_for_child(
        _balanced_traits(),
        parent_a,
        parent_b,
        leaderboard,
        generation=3,
        seed=42,
    )
    ids = [p["pattern_id"] for p in out]
    assert len(ids) == 6
    assert sum(1 for x in ids if x[0] == "a") <= 4
    assert sum(1 for x in ids if x[0] == "b") <= 4
    assert sum(1 for x in ids if x.startswith("lb")) <= 4


def test_child_gen5_total_8_cap_6():
    parent_a = [_mk(f"a{i}", fit=80) for i in range(10)]
    parent_b = [_mk(f"b{i}", fit=80) for i in range(10)]
    leaderboard = [_mk(f"lb{i}", fit=80) for i in range(10)]

    out = select_patterns_for_child(
        _balanced_traits(),
        parent_a,
        parent_b,
        leaderboard,
        generation=5,
        seed=42,
    )
    ids = [p["pattern_id"] for p in out]
    assert len(ids) == 8
    assert sum(1 for x in ids if x[0] == "a") <= 6
    assert sum(1 for x in ids if x[0] == "b") <= 6
    assert sum(1 for x in ids if x.startswith("lb")) <= 6


def test_child_leaderboard_contributes_when_parents_have_plenty():
    """Regression for the order-bias bug — leaderboard must not be starved."""
    parent_a = [_mk(f"a{i}", fit=80) for i in range(10)]
    parent_b = [_mk(f"b{i}", fit=80) for i in range(10)]
    leaderboard = [_mk(f"lb{i}", fit=80) for i in range(10)]

    out = select_patterns_for_child(
        _balanced_traits(),
        parent_a,
        parent_b,
        leaderboard,
        generation=3,
        seed=42,
    )
    ids = [p["pattern_id"] for p in out]
    # With round-robin merge, every source contributes ≥1 when all are non-empty
    assert sum(1 for x in ids if x.startswith("lb")) >= 1


def test_child_short_parent_other_sources_fill_to_total():
    parent_a = [_mk("only_a")]
    parent_b = [_mk(f"b{i}", fit=80) for i in range(10)]
    leaderboard = [_mk(f"lb{i}", fit=80) for i in range(10)]

    out = select_patterns_for_child(
        _balanced_traits(),
        parent_a,
        parent_b,
        leaderboard,
        generation=2,
        seed=42,
    )
    ids = [p["pattern_id"] for p in out]
    assert len(ids) == 5
    assert "only_a" in ids


def test_child_dedupes_across_sources():
    """If parent A and leaderboard share the same pattern, output is unique."""
    shared = [_mk(f"s{i}", fit=80) for i in range(5)]
    out = select_patterns_for_child(
        _balanced_traits(),
        shared,
        [],
        shared,
        generation=2,
        seed=42,
    )
    ids = [p["pattern_id"] for p in out]
    assert len(set(ids)) == len(ids)


def test_child_handles_all_empty_sources():
    out = select_patterns_for_child(_balanced_traits(), [], [], [], generation=2, seed=42)
    assert out == []


# =============================================================================
# select_patterns_for_levelup()
# =============================================================================


def test_levelup_two_sources_total_target_respected():
    current = [_mk(f"c{i}", fit=80) for i in range(5)]
    leaderboard = [_mk(f"lb{i}", fit=80) for i in range(10)]

    out = select_patterns_for_levelup(
        _balanced_traits(),
        current,
        leaderboard,
        generation=3,
        seed=42,
    )
    ids = [p["pattern_id"] for p in out]
    assert len(ids) == 6  # gen 3 → 6 total
    assert sum(1 for x in ids if x[0] == "c") <= 4  # cap = 4
    assert sum(1 for x in ids if x.startswith("lb")) <= 4


def test_levelup_leaderboard_contributes():
    current = [_mk(f"c{i}", fit=80) for i in range(10)]
    leaderboard = [_mk(f"lb{i}", fit=80) for i in range(10)]

    out = select_patterns_for_levelup(
        _balanced_traits(),
        current,
        leaderboard,
        generation=2,
        seed=42,
    )
    ids = [p["pattern_id"] for p in out]
    assert sum(1 for x in ids if x.startswith("lb")) >= 1


def test_levelup_with_no_leaderboard_uses_current_only():
    current = [_mk(f"c{i}", fit=80) for i in range(10)]
    out = select_patterns_for_levelup(
        _balanced_traits(),
        current,
        [],
        generation=2,
        seed=42,
    )
    ids = [p["pattern_id"] for p in out]
    assert all(x.startswith("c") for x in ids)
    assert len(ids) == 3  # cap=3 from one source, total=5 but only 3 fit


def test_levelup_with_empty_current_falls_to_leaderboard():
    leaderboard = [_mk(f"lb{i}", fit=80) for i in range(10)]
    out = select_patterns_for_levelup(_balanced_traits(), [], leaderboard, generation=2, seed=42)
    ids = [p["pattern_id"] for p in out]
    assert all(x.startswith("lb") for x in ids)
    assert len(ids) == 3


# =============================================================================
# Determinism with seed
# =============================================================================


def test_same_seed_same_result():
    parent_a = [_mk(f"a{i}", fit=70 - i * 2) for i in range(10)]
    parent_b = [_mk(f"b{i}", fit=70 - i * 2) for i in range(10)]
    leaderboard = [_mk(f"lb{i}", fit=70 - i * 2) for i in range(10)]

    out1 = select_patterns_for_child(_balanced_traits(), parent_a, parent_b, leaderboard, 3, seed=12345)
    out2 = select_patterns_for_child(_balanced_traits(), parent_a, parent_b, leaderboard, 3, seed=12345)
    assert [p["pattern_id"] for p in out1] == [p["pattern_id"] for p in out2]


def test_different_seeds_different_results():
    parent_a = [_mk(f"a{i}", fit=70 - i * 2) for i in range(20)]
    parent_b = [_mk(f"b{i}", fit=70 - i * 2) for i in range(20)]
    leaderboard = [_mk(f"lb{i}", fit=70 - i * 2) for i in range(20)]

    out1 = select_patterns_for_child(_balanced_traits(), parent_a, parent_b, leaderboard, 3, seed=1)
    out2 = select_patterns_for_child(_balanced_traits(), parent_a, parent_b, leaderboard, 3, seed=2)
    # With weighted random sampling and 60-element pools, two different seeds
    # are exceptionally unlikely to produce identical orderings.
    assert [p["pattern_id"] for p in out1] != [p["pattern_id"] for p in out2]

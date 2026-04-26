"""
Generation-aware pattern selection for the spawn pipeline.

Replaces the old "deduped union of all parent patterns" behavior in
``spawn_service.spawn_child`` with a deliberate growth curve:

    Gen N >= 2: total_target = N + 3, per_source_cap = N + 1

    Gen 2 -> 5 patterns total, max 3 from each source
    Gen 3 -> 6 / 4
    Gen 4 -> 7 / 5
    Gen 5 -> 8 / 6
    ...

Sources:
- Crossover children: parent A patterns, parent B patterns, leaderboard
- Level-up re-rolls (in evolution_cycle Phase 3c): current patterns + leaderboard

Selection within each source pool uses a two-stage "affinity narrows, fitness
picks" process:
  1. Compute calculate_pattern_affinity(child_traits, pattern) for every
     pattern in the source. Take the top 2*cap by affinity.
  2. From that narrowed list, weighted-sample `cap` patterns by their
     regime-weighted fitness (the same regime weighting agent fitness uses,
     via Metrics.regime_weights.regime_weighted_fitness).

Final results from all sources are merged, deduplicated by pattern_id, and
trimmed to total_target.
"""

from __future__ import annotations

import random
from typing import Any

from sqlalchemy import text

from Fast_Swarm.Agents.Services.spawn_service import calculate_pattern_affinity
from Fast_Swarm.Metrics.regime_weights import regime_weighted_fitness

# =============================================================================
# Formula
# =============================================================================


def formula(generation: int) -> tuple[int, int]:
    """Return (total_target, per_source_cap) for a given generation.

    Only valid for gen >= 2. Gen 1 (genesis) keeps its current heuristic
    selector and should not call into this module.
    """
    if generation < 2:
        raise ValueError(f"Pattern selector formula only applies for gen >= 2, got {generation}")
    return (generation + 3, generation + 1)


# =============================================================================
# Internal helpers
# =============================================================================


def _affinity_narrow(
    traits: dict[str, float],
    pool: list[dict[str, Any]],
    cap: int,
) -> list[dict[str, Any]]:
    """Take top 2*cap patterns from pool by affinity score against traits."""
    if not pool or cap <= 0:
        return []
    scored = [(calculate_pattern_affinity(traits, p), p) for p in pool]
    scored.sort(key=lambda x: x[0], reverse=True)
    return [p for _, p in scored[: cap * 2]]


def _pattern_weight(pattern: dict[str, Any]) -> float:
    """Compute the weight a pattern gets in fitness-weighted sampling.

    Prefer per-regime fitness via the shared agent regime weighting; fall back
    to flat patterns.fitness_score if per-regime data is missing or empty.
    """
    per_regime = pattern.get("fitness_by_regime") or {}
    weighted = regime_weighted_fitness(per_regime, fallback=0.0)
    if weighted > 0:
        return weighted

    # Fall back to the flat top-level fitness_score column.
    flat = pattern.get("fitness_score")
    if flat is None:
        return 0.0
    try:
        return max(0.0, float(flat))
    except (TypeError, ValueError):
        return 0.0


def _fitness_pick(
    narrowed: list[dict[str, Any]],
    cap: int,
    rng: random.Random,
) -> list[dict[str, Any]]:
    """Weighted random sample of size `cap` from `narrowed` by pattern weight.

    Sampling is without replacement: weights are recomputed after each pick.
    Patterns with zero/missing weight get a small floor so they remain
    selectable as a tiebreaker rather than being excluded entirely.
    """
    if not narrowed or cap <= 0:
        return []

    pool: list[tuple[dict[str, Any], float]] = [(p, max(0.001, _pattern_weight(p))) for p in narrowed]
    n = min(cap, len(pool))
    picked: list[dict[str, Any]] = []

    for _ in range(n):
        if not pool:
            break
        total = sum(w for _, w in pool)
        if total <= 0:
            # All weights collapsed; fall back to uniform.
            idx = rng.randrange(len(pool))
            picked.append(pool.pop(idx)[0])
            continue
        r = rng.uniform(0, total)
        acc = 0.0
        for i, (p, w) in enumerate(pool):
            acc += w
            if acc >= r:
                picked.append(p)
                pool.pop(i)
                break

    return picked


def _pick_from_source(
    traits: dict[str, float],
    pool: list[dict[str, Any]],
    cap: int,
    rng: random.Random,
) -> list[dict[str, Any]]:
    """Affinity narrow then fitness pick. Returns up to `cap` patterns."""
    narrowed = _affinity_narrow(traits, pool, cap)
    return _fitness_pick(narrowed, cap, rng)


def _interleave_dedupe_trim(
    sources: list[list[dict[str, Any]]],
    total_target: int,
) -> list[dict[str, Any]]:
    """Round-robin merge from each source, dedupe by pattern_id, trim to target.

    Why round-robin: a naive concat (``a + b + lb``) then trim is biased toward
    whichever source comes first — parent A would always get its full quota
    while the leaderboard would be the first cut. Round-robin ensures every
    source gets at least one pattern in before any source gets a second one,
    so the exploration channel (leaderboard) actually contributes when both
    parents are full of high-fit patterns.
    """
    seen: set[str] = set()
    out: list[dict[str, Any]] = []

    # Snapshot indices into each source.
    pointers = [0] * len(sources)
    while len(out) < total_target:
        progressed = False
        for src_idx, src in enumerate(sources):
            if len(out) >= total_target:
                break
            # Advance this source's pointer past any duplicates.
            while pointers[src_idx] < len(src):
                p = src[pointers[src_idx]]
                pointers[src_idx] += 1
                pid = p.get("pattern_id") or p.get("id")
                if not pid or pid in seen:
                    continue
                seen.add(pid)
                out.append(p)
                progressed = True
                break
        if not progressed:
            # All sources exhausted (or only contained duplicates of already-seen ids).
            break
    return out


def _make_rng(seed: int | None) -> random.Random:
    return random.Random(seed) if seed is not None else random.Random()


# =============================================================================
# Public selectors
# =============================================================================


def select_patterns_for_child(
    child_traits: dict[str, float],
    parent_a_patterns: list[dict[str, Any]],
    parent_b_patterns: list[dict[str, Any]],
    leaderboard_patterns: list[dict[str, Any]],
    generation: int,
    seed: int | None = None,
) -> list[dict[str, Any]]:
    """Crossover spawn (gen >= 2). Three sources, gen-aware caps.

    The selector pulls up to ``per_source_cap`` patterns from each of the
    three sources via the two-stage affinity-then-fitness process, merges,
    dedupes by pattern_id, and trims to ``total_target``. Sources that come
    up short (because the pool was small or because affinity scores zeroed
    out) just contribute fewer patterns; the other sources fill the rest up
    to total_target.
    """
    total_target, per_source_cap = formula(generation)
    rng = _make_rng(seed)

    a = _pick_from_source(child_traits, parent_a_patterns or [], per_source_cap, rng)
    b = _pick_from_source(child_traits, parent_b_patterns or [], per_source_cap, rng)
    lb = _pick_from_source(child_traits, leaderboard_patterns or [], per_source_cap, rng)

    return _interleave_dedupe_trim([a, b, lb], total_target)


def select_patterns_for_levelup(
    agent_traits: dict[str, float],
    current_patterns: list[dict[str, Any]],
    leaderboard_patterns: list[dict[str, Any]],
    generation: int,
    seed: int | None = None,
) -> list[dict[str, Any]]:
    """Level-up self-re-roll. Two sources (current + leaderboard), gen-aware caps.

    Used by ``evolution_cycle_service`` Phase 3c when an agent reaches a
    spawn-count milestone (every 5 spawns). The agent's existing patterns
    serve as one source so well-performing patterns survive the re-roll, and
    the leaderboard provides the exploration channel.
    """
    total_target, per_source_cap = formula(generation)
    rng = _make_rng(seed)

    current = _pick_from_source(agent_traits, current_patterns or [], per_source_cap, rng)
    lb = _pick_from_source(agent_traits, leaderboard_patterns or [], per_source_cap, rng)

    return _interleave_dedupe_trim([current, lb], total_target)


# =============================================================================
# Leaderboard fetcher
# =============================================================================


async def fetch_pattern_leaderboard(session, limit: int = 50) -> list[dict[str, Any]]:
    """Top patterns by their own backtest fitness.

    Returns a list of pattern dicts in the same shape that
    ``parent.assigned_patterns`` entries use, so the selector helpers can mix
    leaderboard patterns and parent patterns interchangeably.

    Filters to ``status='active'`` and ``fitness_score IS NOT NULL``. The
    JSONB columns (``entry_conditions``, ``exit_conditions``,
    ``fitness_by_regime``) are returned as the raw dicts/lists Postgres
    decodes them to.
    """
    # NB: the patterns table column for the discovery source is `origin`, not
    # `type`. ``calculate_pattern_affinity`` reads ``pattern.get("type", "")``,
    # so alias origin AS type so leaderboard rows look like the parent
    # assigned_patterns entries the rest of the selector consumes.
    rows = await session.execute(
        text(
            """
            SELECT pattern_id, name, origin AS type, entry_conditions, exit_conditions,
                   fitness_score, fitness_by_regime, win_rate
            FROM patterns
            WHERE is_active = true AND status = 'active' AND fitness_score IS NOT NULL
            ORDER BY fitness_score DESC
            LIMIT :limit
            """
        ),
        {"limit": limit},
    )
    return [dict(row._mapping) for row in rows.fetchall()]


# =============================================================================
# Weight Evolution
# =============================================================================


def update_pattern_weights(
    agent_traits: dict,
    pattern_results: dict[str, float],
    learning_rate: float = 0.1,
    weight_range: tuple[float, float] = (0.1, 2.0),
) -> dict[str, float]:
    """
    Update pattern weights based on backtest performance.

    Patterns that produced positive ROI get weight increased.
    Patterns that produced negative ROI get weight decreased.

    Args:
        agent_traits: Agent's traits dict containing pattern_weights
        pattern_results: Dict of pattern_id -> roi_pct from backtest
        learning_rate: How much to adjust (default 0.1)
        weight_range: Min/max allowed weight (default 0.1 to 2.0)

    Returns:
        Updated pattern_weights dict
    """
    weights = dict(agent_traits.get("pattern_weights", {}))

    for pattern_id, roi_pct in pattern_results.items():
        if pattern_id not in weights:
            weights[pattern_id] = 1.0

        current = weights[pattern_id]
        adjustment = learning_rate * (roi_pct / 100.0)
        weights[pattern_id] = max(weight_range[0], min(weight_range[1], current + adjustment))

    return weights

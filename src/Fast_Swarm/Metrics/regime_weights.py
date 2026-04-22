"""
Shared regime-weighting math.

Both agent fitness aggregation (``backtest_service._calculate_weighted_fitness``)
and pattern fitness aggregation (used by the spawn-time pattern selector at
``Agents/Services/pattern_selection_service.py``) need to weight per-regime
results by the same coefficients so the two scoring scales can't drift apart.

Higher weights = harder market conditions worth more in fitness:
- An agent that survives a crash is more valuable than one that profits in a bull
- Sideways markets are where most trading happens — consistency matters
- Bear markets require actual skill, not just momentum riding
"""

from __future__ import annotations

# DR 2026-04-07: extracted from backtest_service.py:131. Any change here
# changes BOTH agent fitness and pattern selection weighting at once.
REGIME_WEIGHTS: dict[str, float] = {
    "bull": 0.5,
    "mild_bull": 0.8,
    "sideways": 2.0,
    "mild_bear": 2.5,
    "bear": 3.0,
    "crash": 3.0,
    "blowoff": 1.5,
    "recovery": 1.5,
    "volatile": 2.0,
    "winter": 2.0,
    "transition": 1.5,
    "random": 1.0,
}


def regime_weighted_fitness(
    fitness_by_regime: dict[str, dict] | None,
    fallback: float = 0.0,
) -> float:
    """Weight per-regime fitness using REGIME_WEIGHTS, return [0, 100].

    Args:
        fitness_by_regime: Dict mapping regime name to either a dict containing
            a ``"fitness"`` key (the agents schema), or a flat float (the
            patterns schema may differ). Missing/empty input returns ``fallback``.
        fallback: Value to return when there is no usable regime data.

    Returns:
        Weighted-average fitness, clamped to [0, 100].
    """
    if not fitness_by_regime:
        return fallback

    weighted_sum = 0.0
    total_weight = 0.0

    for regime, data in fitness_by_regime.items():
        if isinstance(data, dict):
            if "fitness" not in data:
                continue
            value = data["fitness"]
        else:
            try:
                value = float(data)
            except (TypeError, ValueError):
                continue

        try:
            value = float(value)
        except (TypeError, ValueError):
            continue

        weight = REGIME_WEIGHTS.get(regime, 1.0)
        weighted_sum += value * weight
        total_weight += weight

    if total_weight == 0:
        return fallback

    return max(0.0, min(100.0, weighted_sum / total_weight))

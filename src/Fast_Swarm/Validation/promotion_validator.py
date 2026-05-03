"""
Promotion Validation Module for CoinSwarm.

Validates agent eligibility for Crucible promotion and execution of Crucible tests.

Spec:
- Crucible tests run once every 5 generations (gen % 5 == 0)
- Creates a static template/snapshot of agent at that generation
- Agent can be promoted if:
  1. Top quintile in 2 regimes (personal best regimes)
  2. gen % 5 == 0
  3. Has sufficient backtest history (≥ 3 windows)
"""

import math
from typing import Any


class PromotionValidationError(Exception):
    """Raised when promotion validation fails."""

    pass


# Valid origin_types accepted by the coach catalog
_VALID_ORIGIN_TYPES: frozenset[str] = frozenset({"crucible", "release", "clone"})


# =============================================================================
# Constants
# =============================================================================

MINIMUM_GENERATION_FOR_PROMOTION = 5
MINIMUM_BACKTEST_WINDOWS = 3
GENERATION_PROMOTION_CYCLE = 5
QUINTILE_DIVISOR = 5  # Top 20%


# =============================================================================
# Validation Functions
# =============================================================================


def validate_promotion_eligibility(
    agent: dict[str, Any],
    ranking: list[dict[str, Any]],
    regime_rankings: dict[str, list[dict[str, Any]]],
) -> tuple[bool, str]:
    """
    Validate agent is eligible for Crucible promotion.

    Spec:
    1. Agent generation must be divisible by 5 (gen % 5 == 0)
    2. Agent must be in top quintile (top 20%) of overall ranking
    3. Agent must be top quintile in at least 2 regimes
      4. Agent must have ≥ 3 backtest_count of history

    Args:
        agent: Agent dict with 'generation', 'backtest_count', etc.
        ranking: List of agents ranked by fitness (best first)
        regime_rankings: Dict mapping regime names to ranked agent lists

    Returns:
        Tuple of (is_valid, error_message)
    """
    # Validate not already in paper trading (check first to avoid masking).
    # Old path: status field (kept for backwards-compat with test fixtures).
    if agent.get("status") == "paper_trading":
        return False, "Agent already in paper trading"

    # New path: live_status enum (PROMO-1/2) — catches paper_trading, halted,
    # and retired so terminal agents can never re-promote without explicit reset.
    live_status = agent.get("live_status")
    if live_status in ("paper_trading", "halted", "retired"):
        return False, f"Agent live_status={live_status!r} is terminal/locked"

    # Validate generation requirement (check divisibility first)
    generation = agent.get("generation", 0)
    if generation % GENERATION_PROMOTION_CYCLE != 0:
        return False, f"Generation {generation} % {GENERATION_PROMOTION_CYCLE} != 0"

    if generation < MINIMUM_GENERATION_FOR_PROMOTION:
        return False, f"Generation {generation} < {MINIMUM_GENERATION_FOR_PROMOTION}, need min generation"

    # Validate backtest history — callers pass a list under "backtest_windows"
    backtest_windows = agent.get("backtest_windows") or []
    backtest_count = len(backtest_windows) if isinstance(backtest_windows, (list, tuple)) else int(backtest_windows or 0)
    if backtest_count < MINIMUM_BACKTEST_WINDOWS:
        return (
            False,
            f"Insufficient backtest windows: {backtest_count}, need {MINIMUM_BACKTEST_WINDOWS}",
        )

    # Validate top quintile in overall ranking
    if not ranking:
        return False, "Empty ranking"

    agent_id = agent.get("agent_id")
    if agent_id is None:
        return False, "Agent has no agent_id"

    try:
        agent_rank = next(i for i, a in enumerate(ranking) if a.get("agent_id") == agent_id)
        top_quintile_cutoff = len(ranking) // QUINTILE_DIVISOR
    except StopIteration:
        return False, "Agent not found in ranking"

    if agent_rank >= top_quintile_cutoff:
        return False, (f"Agent rank {agent_rank} not in top quintile (cutoff={top_quintile_cutoff})")

    # Validate top quintile in at least 2 regimes
    top_regime_count = 0
    for regime_name, regime_ranking in regime_rankings.items():
        if not regime_ranking:
            continue

        try:
            agent_regime_rank = next(i for i, a in enumerate(regime_ranking) if a.get("agent_id") == agent_id)
            regime_cutoff = len(regime_ranking) // QUINTILE_DIVISOR
            if agent_regime_rank < regime_cutoff:
                top_regime_count += 1
        except StopIteration:
            continue

    if top_regime_count < 2:
        return False, (f"Agent top quintile in {top_regime_count} regimes, need at least 2")

    return True, ""


def validate_crucible_eligibility(
    agent: dict[str, Any],
    crucible_queue: list[dict[str, Any]],
) -> tuple[bool, str]:
    """
    Validate agent is eligible for Crucible test execution.

    Spec:
    1. Agent generation must be divisible by 5 (gen % 5 == 0)
    2. Agent must not be in Crucible queue
    3. Agent must not already be in paper trading

    Args:
        agent: Agent dict with 'generation', 'status'
        crucible_queue: List of agents already queued for Crucible

    Returns:
        Tuple of (is_valid, error_message)
    """
    # Validate generation requirement
    generation = agent.get("generation", 0)
    if generation % GENERATION_PROMOTION_CYCLE != 0:
        return False, f"Generation {generation} % {GENERATION_PROMOTION_CYCLE} != 0"

    # Validate not in queue
    if agent in crucible_queue:
        return False, "Agent already in Crucible queue"

    # Validate not already in paper trading
    if agent.get("status") == "paper_trading":
        return False, "Agent already in paper trading"

    return True, ""


def validate_agent_template(
    template: dict[str, Any],
    original: dict[str, Any],
) -> tuple[bool, str]:
    """
    Validate an AgentTemplate snapshot is well-formed for the coach catalog.

    Checks template's own required fields against the AgentTemplate schema
    (template_id, name, traits, assigned_patterns, origin_type, overall_fitness)
    then cross-references copied fields against original where available.

    Args:
        template: AgentTemplate.model_dump() dict
        original: Agent.model_dump() dict (used for copy-fidelity checks)

    Returns:
        (True, "") on success; (False, reason) on failure -- reason names the field.
    """
    # --- Required non-empty string fields ---
    for field in ("template_id", "name"):
        val = template.get(field)
        if not val:
            return False, f"Template missing required field: {field}"

    # --- traits: must be a non-empty dict ---
    traits = template.get("traits")
    if not traits or not isinstance(traits, dict):
        return False, "Template missing required field: traits"

    # --- assigned_patterns: must be a non-empty list ---
    assigned_patterns = template.get("assigned_patterns")
    if not assigned_patterns or not isinstance(assigned_patterns, list):
        return False, "Template missing required field: assigned_patterns"

    # --- origin_type: must be one of the known catalog types ---
    origin_type = template.get("origin_type")
    if origin_type not in _VALID_ORIGIN_TYPES:
        return False, f"Template has invalid origin_type: {origin_type!r} (valid: {sorted(_VALID_ORIGIN_TYPES)})"

    # --- overall_fitness: must be present and mathematically finite ---
    fitness = template.get("overall_fitness")
    if fitness is None:
        return False, "Template missing required field: overall_fitness"
    try:
        if not math.isfinite(float(fitness)):
            return False, f"Template overall_fitness is not finite: {fitness}"
    except (TypeError, ValueError):
        return False, f"Template overall_fitness is not numeric: {fitness!r}"

    # --- Copy-fidelity: cross-reference against original where fields overlap ---
    orig_traits = original.get("traits")
    if orig_traits is not None and traits != orig_traits:
        return False, "Template traits != original traits (copy fidelity failed)"

    orig_patterns = original.get("assigned_patterns")
    if orig_patterns is not None:
        # Agent stores {"base": [...]}; template stores the flat list — normalise before comparing.
        if isinstance(orig_patterns, dict):
            orig_patterns = orig_patterns.get("base", [])
        if assigned_patterns != orig_patterns:
            return False, "Template assigned_patterns != original assigned_patterns (copy fidelity failed)"

    return True, ""


def validate_regime_performance(
    agent: dict[str, Any],
    regime: str,
    regime_ranking: list[dict[str, Any]],
) -> tuple[bool, str]:
    """
    Validate agent is top quintile in specified regime.

    Spec:
    1. Agent must be in top quintile (top 20%) of regime ranking
    2. Agent must have backtest results for this regime

    Args:
        agent: Agent dict
        regime: Regime name (e.g., "bull", "neutral", "bear")
        regime_ranking: List of agents ranked in this regime

    Returns:
        Tuple of (is_valid, error_message)
    """
    # Validate regime ranking is not empty
    if not regime_ranking:
        return False, f"No regime ranking provided for {regime}"

    agent_id = agent.get("agent_id")
    if agent_id is None:
        return False, "Agent has no agent_id"

    try:
        agent_rank = next(i for i, a in enumerate(regime_ranking) if a.get("agent_id") == agent_id)
        top_quintile_cutoff = len(regime_ranking) // QUINTILE_DIVISOR
    except StopIteration:
        return False, f"Agent not found in {regime} ranking"

    if agent_rank >= top_quintile_cutoff:
        return False, (f"Agent rank {agent_rank} not in top quintile for {regime} (cutoff={top_quintile_cutoff})")

    return True, ""

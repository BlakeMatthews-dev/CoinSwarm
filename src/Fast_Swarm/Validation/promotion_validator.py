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

from typing import Any, Dict, List, Tuple


class PromotionValidationError(Exception):
    """Raised when promotion validation fails."""

    pass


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
    agent: Dict[str, Any],
    ranking: List[Dict[str, Any]],
    regime_rankings: Dict[str, List[Dict[str, Any]]],
) -> Tuple[bool, str]:
    """
    Validate agent is eligible for Crucible promotion.

    Spec:
    1. Agent generation must be divisible by 5 (gen % 5 == 0)
    2. Agent must be in top quintile (top 20%) of overall ranking
    3. Agent must be top quintile in at least 2 regimes
    4. Agent must have ≥ 3 backtest windows of history

    Args:
        agent: Agent dict with 'generation', 'backtest_windows', etc.
        ranking: List of agents ranked by fitness (best first)
        regime_rankings: Dict mapping regime names to ranked agent lists

    Returns:
        Tuple of (is_valid, error_message)
    """
    # Validate not already in paper trading (check first to avoid masking)
    if agent.get("status") == "paper_trading":
        return False, "Agent already in paper trading"

    # Validate generation requirement (check divisibility first)
    generation = agent.get("generation", 0)
    if generation % GENERATION_PROMOTION_CYCLE != 0:
        return False, f"Generation {generation} % {GENERATION_PROMOTION_CYCLE} != 0"

    if generation < MINIMUM_GENERATION_FOR_PROMOTION:
        return False, f"Generation {generation} < {MINIMUM_GENERATION_FOR_PROMOTION}, need min generation"

    # Validate backtest history
    backtest_windows = agent.get("backtest_windows", [])
    if len(backtest_windows) < MINIMUM_BACKTEST_WINDOWS:
        return (
            False,
            f"Insufficient backtest history: {len(backtest_windows)} windows, need {MINIMUM_BACKTEST_WINDOWS}",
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
    agent: Dict[str, Any],
    crucible_queue: List[Dict[str, Any]],
) -> Tuple[bool, str]:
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
    template: Dict[str, Any],
    original: Dict[str, Any],
) -> Tuple[bool, str]:
    """
    Validate agent template is a valid static copy.

    Spec:
    1. Template generation must match original generation
    2. Template must have different agent_id (new ID)
    3. All required fields must be copied (traits, patterns, philosophy)
    4. Template status must be "template"
    5. Template must not be live reference (different object identity)

    Args:
        template: Template agent dict
        original: Original agent dict

    Returns:
        Tuple of (is_valid, error_message)
    """
    # Validate not live reference (check first)
    if template is original:
        return False, "Template is live reference, must be static copy"

    # Validate generation match
    if template.get("generation") != original.get("generation"):
        return (
            False,
            f"Template generation {template.get('generation')} != original {original.get('generation')}",
        )

    # Validate different agent_id
    if template.get("agent_id") == original.get("agent_id"):
        return False, "Template agent_id must be different from original"

    # Validate required fields copied
    required_fields = ["traits", "patterns", "philosophy"]
    for field in required_fields:
        if field not in template or template[field] is None:
            return False, f"Template missing required field: {field}"

        # Validate field is copied (not None/empty)
        if template[field] != original[field]:
            return False, f"Template {field} != original {field}"

    # Validate template status
    if template.get("status") != "template":
        return False, f"Template status must be 'template', got {template.get('status')}"

    return True, ""


def validate_regime_performance(
    agent: Dict[str, Any],
    regime: str,
    regime_ranking: List[Dict[str, Any]],
) -> Tuple[bool, str]:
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

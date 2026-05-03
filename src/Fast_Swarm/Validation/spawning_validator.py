"""
Spawning Validation Module for CoinSwarm.

Validates agent spawning to prevent corrupt agent data.
"""

import math
from typing import Any


class SpawningValidationError(Exception):
    """Raised when spawning validation fails."""

    pass


# =============================================================================
# Validation Functions
# =============================================================================


def validate_generation_tracking(
    generation: int,
    parent_a_generation: int,
    parent_b_generation: int | None = None,
) -> tuple[bool, str]:
    """
    Validate generation increment is correct.

    Spec: Child generation should be max(parent_a_gen, parent_b_gen) + 1.
    For clones (single parent), parent_b_generation is None.

    Args:
        generation: Child's generation
        parent_a_generation: Parent A's generation
        parent_b_generation: Parent B's generation (None for clones)

    Returns:
        Tuple of (is_valid, error_message)
    """
    if not isinstance(generation, int) or generation < 1:
        return False, f"Generation must be >= 1, got: {generation}"

    if not isinstance(parent_a_generation, int) or parent_a_generation < 1:
        return False, f"Parent A generation must be >= 1, got: {parent_a_generation}"

    if parent_b_generation is not None:
        if not isinstance(parent_b_generation, int) or parent_b_generation < 1:
            return False, f"Parent B generation must be >= 1, got: {parent_b_generation}"
        expected = max(parent_a_generation, parent_b_generation) + 1
    else:
        expected = parent_a_generation + 1

    if generation != expected:
        return False, f"Generation increment error: {generation} != expected {expected}"

    return True, ""


def validate_crossover_merge(
    child_patterns: list, parent_a_patterns: list, parent_b_patterns: list
) -> tuple[bool, str]:
    """
    Validate crossover merge result includes patterns from both parents.

    Spec: Child patterns should be union or smart merge of parent patterns,
    not just one parent's patterns.

    Args:
        child_patterns: Patterns assigned to child
        parent_a_patterns: Patterns from parent A
        parent_b_patterns: Patterns from parent B

    Returns:
        Tuple of (is_valid, error_message)
    """

    # Extract pattern IDs
    def extract_pattern_ids(patterns):
        ids = set()
        for p in patterns:
            if isinstance(p, dict):
                pid = p.get("pattern_id")
                if pid:
                    ids.add(pid)
            elif isinstance(p, str):
                ids.add(p)
        return ids

    child_ids = extract_pattern_ids(child_patterns)
    parent_a_ids = extract_pattern_ids(parent_a_patterns)
    parent_b_ids = extract_pattern_ids(parent_b_patterns)

    # Child should have patterns from BOTH parents (union)
    expected_union = parent_a_ids | parent_b_ids

    # Check if child has patterns from both parents
    # Allow for some reduction (smart merge), but not complete loss
    missing_count = len(expected_union - child_ids)
    if missing_count > 5:  # Allow some pruning, but not excessive
        return False, f"Crossover merge missing {missing_count} of {len(expected_union)} expected patterns"

    return True, ""


def validate_pattern_copy(child_patterns: list, parent_patterns: list) -> tuple[bool, str]:
    """
    Validate clone correctly copies parent patterns.

    Spec: Clone should have exactly the same pattern IDs as parent.

    Args:
        child_patterns: Patterns assigned to child
        parent_patterns: Patterns from parent

    Returns:
        Tuple of (is_valid, error_message)
    """

    def extract_pattern_ids(patterns):
        ids = set()
        for p in patterns:
            if isinstance(p, dict):
                pid = p.get("pattern_id")
                if pid:
                    ids.add(pid)
            elif isinstance(p, str):
                ids.add(p)
        return ids

    child_ids = extract_pattern_ids(child_patterns)
    parent_ids = extract_pattern_ids(parent_patterns)

    if child_ids != parent_ids:
        # Sort for comparison
        child_sorted = sorted(child_ids)
        parent_sorted = sorted(parent_ids)

        if child_sorted != parent_sorted:
            return False, f"Pattern copy mismatch: child={child_sorted[:5]} vs parent={parent_sorted[:5]}"

    return True, ""


def validate_spawned_agent(agent_dict: dict[str, Any]) -> tuple[bool, str]:
    """
    Validate a spawned agent has all required fields.

    Args:
        agent_dict: Agent dictionary or SpawnedAgent dataclass

    Returns:
        Tuple of (is_valid, error_message)
    """
    # Support both dict and dataclass (SpawnedAgent)
    if hasattr(agent_dict, "__dict__") and not isinstance(agent_dict, dict):
        agent_dict = {k: v for k, v in agent_dict.__dict__.items() if not k.startswith("_")}

    # Check required fields
    required_fields = ["agent_id", "name", "generation", "traits", "assigned_patterns", "trading_philosophy"]
    for field in required_fields:
        if field not in agent_dict:
            return False, f"Agent missing required field: {field}"

    # Validate agent_id is not empty
    agent_id = agent_dict.get("agent_id")
    if not agent_id or not isinstance(agent_id, str):
        return False, "agent_id must be non-empty string"

    # Validate generation
    generation = agent_dict.get("generation", 1)
    if not isinstance(generation, int) or generation < 1:
        return False, f"Generation must be >= 1, got: {generation}"

    # Validate traits
    traits = agent_dict.get("traits", {})
    if not isinstance(traits, dict) or len(traits) < 22:
        return False, f"Traits must be dict with 22 keys, got: {len(traits)}"

    # Validate all trait values
    for trait_name, trait_value in traits.items():
        if not isinstance(trait_value, (int, float)):
            return False, f"Trait {trait_name} must be numeric, got {type(trait_value).__name__}"

        if math.isnan(trait_value) or math.isinf(trait_value):
            return False, f"Trait {trait_name} has NaN/Infinity"

        if trait_value < 0.0 or trait_value > 1.0:
            return False, f"Trait {trait_name} out of bounds [0, 1]: {trait_value}"

    # Validate assigned_patterns
    assigned_patterns = agent_dict.get("assigned_patterns", [])
    if not isinstance(assigned_patterns, list):
        return False, f"assigned_patterns must be a list, got {type(assigned_patterns).__name__}"

    # Validate trading_philosophy
    philosophy = agent_dict.get("trading_philosophy", "")
    if not isinstance(philosophy, str) or not philosophy:
        return False, "trading_philosophy must be non-empty string"

    return True, ""

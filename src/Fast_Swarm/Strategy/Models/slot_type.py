"""
Slot type definitions for the Coach roster system.

coach-system-design.md:299-336

A coach's roster is composed of SLOTS, each with a SlotType that determines
what kind of signal that slot produces.  The SLOT_REGISTRY declares which
types are currently implemented and what constraints apply.

Currently implemented: TRADER only.
Future: SENTIMENT (bias), RISK (veto), MACRO (context), ORDERFLOW (context).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any


class SlotType(StrEnum):
    TRADER = "trader"  # Voting agent (long / wait / short)
    SENTIMENT = "sentiment"  # Confidence bias from social sentiment
    RISK = "risk"  # Veto power (can block trades)
    MACRO = "macro"  # Macro-economic context
    ORDERFLOW = "orderflow"  # Order-book + tick-flow context


class SlotBehavior(StrEnum):
    VOTE = "vote"  # Directional signal: +1, 0, -1
    BIAS = "bias"  # Scales other slots' confidence up or down
    VETO = "veto"  # Can block the trio's trade decision entirely
    CONTEXT = "context"  # Injects regime/timing data into the coach's prompt


@dataclass(frozen=True)
class SlotConfig:
    """Static configuration for a slot type (declared in SLOT_REGISTRY)."""

    behavior: SlotBehavior
    min_count: int
    max_count: int
    is_implemented: bool
    source_description: str


@dataclass
class SlotSignal:
    """Signal returned by a slot provider for a given asset + timestamp."""

    slot_type: SlotType
    behavior: SlotBehavior

    # VOTE fields
    direction: int = 0  # +1 long, 0 wait/hold, -1 short
    confidence: float = 0.0  # 0.0–1.0

    # VETO field
    veto: bool = False

    # CONTEXT / BIAS field
    context_data: dict[str, Any] = field(default_factory=dict)

    # Human-readable reason for debugging
    reason: str = ""


# =============================================================================
# Registry (coach-system-design.md:319-336)
# =============================================================================

SLOT_REGISTRY: dict[SlotType, SlotConfig] = {
    SlotType.TRADER: SlotConfig(
        behavior=SlotBehavior.VOTE,
        min_count=3,
        max_count=15,
        is_implemented=True,
        source_description="Crucible-graduated trading agents (HivemindTrader)",
    ),
    SlotType.SENTIMENT: SlotConfig(
        behavior=SlotBehavior.BIAS,
        min_count=0,
        max_count=5,
        is_implemented=False,
        source_description="Social media sentiment (future: Reddit, StockTwits, F&G)",
    ),
    SlotType.RISK: SlotConfig(
        behavior=SlotBehavior.VETO,
        min_count=0,
        max_count=3,
        is_implemented=False,
        source_description="Risk analysis veto (future: drawdown, correlation, vol-target)",
    ),
    SlotType.MACRO: SlotConfig(
        behavior=SlotBehavior.CONTEXT,
        min_count=0,
        max_count=2,
        is_implemented=False,
        source_description="Macro economic context (future: FRED, Fed, DXY, M2)",
    ),
    SlotType.ORDERFLOW: SlotConfig(
        behavior=SlotBehavior.CONTEXT,
        min_count=0,
        max_count=2,
        is_implemented=False,
        source_description="Order book + tick flow (future: bid/ask imbalance, volume delta)",
    ),
}


def default_slot_allocations() -> dict[str, int]:
    """Return the default slot allocation for a freshly spawned coach."""
    return {"trader": 5, "sentiment": 0, "risk": 0, "macro": 0, "orderflow": 0}

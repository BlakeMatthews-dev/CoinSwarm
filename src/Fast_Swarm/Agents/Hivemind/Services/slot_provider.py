"""
Slot provider implementations for the Coach roster system.

BaseSlotProvider is the plug-in interface.  Each slot type has a provider:
  - TraderSlotProvider   — IMPLEMENTED: produces VOTE signals from HivemindTrader
  - SentimentSlotProvider — STUB: is_available=False until sentiment pipeline ships
  - RiskSlotProvider      — STUB: is_available=False until risk veto pipeline ships
  - MacroSlotProvider     — STUB: is_available=False until macro feed ships
  - OrderflowSlotProvider — STUB: is_available=False until order-book feed ships

get_active_providers() converts a coach's slot_allocations dict into a live
list of providers, substituting TRADER for any un-implemented slot types
(per M8 acceptance criteria).
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

from ....Strategy.Models.slot_type import (
    SLOT_REGISTRY,
    SlotBehavior,
    SlotConfig,
    SlotSignal,
    SlotType,
)

if TYPE_CHECKING:
    from ..Models.coach_models import Coach, HivemindTrader

logger = logging.getLogger(__name__)


# =============================================================================
# Base interface (coach-system-design.md:551-564)
# =============================================================================


class BaseSlotProvider(ABC):
    """
    Plug-in interface for roster slot signal providers.

    Each provider maps one-to-one with a SlotType.  Before calling
    get_signal(), callers MUST check is_available(); unavailable providers
    must never be included in a voting round.
    """

    @property
    @abstractmethod
    def slot_type(self) -> SlotType: ...

    @abstractmethod
    def get_signal(self, asset: str, timestamp: Any, context: dict[str, Any]) -> SlotSignal: ...

    @abstractmethod
    def is_available(self) -> bool: ...


# =============================================================================
# TRADER — real VOTE provider (coach-system-design.md:300-304)
# =============================================================================


class TraderSlotProvider(BaseSlotProvider):
    """
    VOTE provider backed by a single HivemindTrader.

    In M11 this will delegate to the full trio voting pipeline.
    For M8, produces a deterministic regime-conditioned directional signal
    from the trader's current_traits so the contract can be tested end-to-end.
    """

    def __init__(self, trader: HivemindTrader) -> None:
        self._trader = trader

    @property
    def slot_type(self) -> SlotType:
        return SlotType.TRADER

    def is_available(self) -> bool:
        return self._trader.status == "active"

    def get_signal(self, asset: str, timestamp: Any, context: dict[str, Any]) -> SlotSignal:
        """
        Produce a directional vote from the trader's unique traits.

        Each trader votes independently based on its own trait mix:
          - patience: threshold for acting at all (low patience = impulsive)
          - risk_tolerance: scales confidence
          - momentum_bias: directional tilt (>0.5 = bull-biased, <0.5 = bear-biased)
          - contrarian_score: tendency to go against the prevailing regime
          - regime_sensitivity: how strongly the trader reacts to regime

        This ensures traders with different traits produce different signals
        even in the same market regime (anti-herd behavior).
        """
        traits = self._trader.current_traits or {}
        patience = float(traits.get("patience", 0.5))
        risk_tolerance = float(traits.get("risk_tolerance", 0.5))
        momentum_bias = float(traits.get("momentum_bias", 0.5))
        contrarian_score = float(traits.get("contrarian_score", 0.0))
        regime_sensitivity = float(traits.get("regime_sensitivity", 0.5))
        regime = context.get("regime", "unknown")

        if regime in ("bull", "mild_bull"):
            base_direction = 1
        elif regime in ("bear", "mild_bear"):
            base_direction = -1
        else:
            base_direction = 0

        if contrarian_score > 0.6 and base_direction != 0:
            direction = -base_direction
        elif momentum_bias > 0.6:
            direction = 1
        elif momentum_bias < 0.4:
            direction = -1
        else:
            direction = base_direction

        if patience < 0.3:
            direction = 0

        confidence = 0.0 if direction == 0 else regime_sensitivity * risk_tolerance

        return SlotSignal(
            slot_type=SlotType.TRADER,
            behavior=SlotBehavior.VOTE,
            direction=direction,
            confidence=min(1.0, max(0.0, confidence)),
            reason=f"trader:{self._trader.instance_id[:8]} regime:{regime} mom:{momentum_bias:.1f} contra:{contrarian_score:.1f}",
        )


# =============================================================================
# Stub providers — is_available=False until their pipelines are built
# =============================================================================


class _NotImplementedProvider(BaseSlotProvider):
    """Base for stub providers that are not yet live."""

    def is_available(self) -> bool:
        return False

    def get_signal(self, asset: str, timestamp: Any, context: dict[str, Any]) -> SlotSignal:
        config: SlotConfig = SLOT_REGISTRY[self.slot_type]
        return SlotSignal(
            slot_type=self.slot_type,
            behavior=config.behavior,
            reason=f"{self.slot_type} not yet implemented",
        )


class SentimentSlotProvider(_NotImplementedProvider):
    @property
    def slot_type(self) -> SlotType:
        return SlotType.SENTIMENT


class RiskSlotProvider(_NotImplementedProvider):
    @property
    def slot_type(self) -> SlotType:
        return SlotType.RISK


class MacroSlotProvider(_NotImplementedProvider):
    @property
    def slot_type(self) -> SlotType:
        return SlotType.MACRO


class OrderflowSlotProvider(_NotImplementedProvider):
    @property
    def slot_type(self) -> SlotType:
        return SlotType.ORDERFLOW


# =============================================================================
# Provider factory
# =============================================================================

_STUB_PROVIDERS: dict[SlotType, type[_NotImplementedProvider]] = {
    SlotType.SENTIMENT: SentimentSlotProvider,
    SlotType.RISK: RiskSlotProvider,
    SlotType.MACRO: MacroSlotProvider,
    SlotType.ORDERFLOW: OrderflowSlotProvider,
}


def get_active_providers(
    coach: Coach,
    trader_pool: list[HivemindTrader],
    slot_registry: dict[SlotType, SlotConfig] | None = None,
) -> list[BaseSlotProvider]:
    """
    Build the ordered list of active providers for a coach's current roster.

    Algorithm:
      For each (slot_type, count) in coach.slot_allocations:
        - If slot_type unknown or not implemented → fall back to TRADER
        - Assign the next `count` available traders from trader_pool to that type
        - Only include providers where is_available() == True

    The TRADER fallback ensures a coach that requests un-implemented slot
    types still has a working voting roster.  When a slot type ships its
    real provider, the coach's allocation is honoured automatically without
    any migration.

    Args:
        coach: Coach whose slot_allocations will be read.
        trader_pool: HivemindTrader instances available to fill TRADER slots
                     (already pre-filtered to status="active").
        slot_registry: Overrides SLOT_REGISTRY (for testing).

    Returns:
        List of providers with is_available()==True, in allocation order.
    """
    registry = slot_registry if slot_registry is not None else SLOT_REGISTRY
    allocations: dict[str, int] = coach.slot_allocations or {"trader": 5}

    providers: list[BaseSlotProvider] = []
    trader_iter = iter(trader_pool)

    for type_name, count in allocations.items():
        if count <= 0:
            continue

        try:
            slot_type = SlotType(type_name)
        except ValueError:
            logger.warning("[SlotProvider] Unknown slot type %r — skipping", type_name)
            continue

        config = registry.get(slot_type)
        effective_type = slot_type if (config and config.is_implemented) else SlotType.TRADER

        if effective_type == SlotType.TRADER:
            if effective_type != slot_type:
                logger.debug(
                    "[SlotProvider] %s not implemented — falling back to TRADER (%d slots)",
                    slot_type,
                    count,
                )
            for _ in range(count):
                trader = next(trader_iter, None)
                if trader is None:
                    break
                p = TraderSlotProvider(trader)
                if p.is_available():
                    providers.append(p)
        else:
            stub_cls = _STUB_PROVIDERS.get(slot_type)
            if stub_cls:
                for _ in range(count):
                    p = stub_cls()
                    if p.is_available():  # currently always False for stubs
                        providers.append(p)

    return providers

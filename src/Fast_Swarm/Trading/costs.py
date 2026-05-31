"""
RISK-7: Unified cost model for all trading paths.

A single CostModel instance (CRYPTO_COM) is the canonical source of fee and
slippage assumptions used by the backtest engine, paper trading, and live
execution. This eliminates the drift that was introduced by three separate
hardcoded constants in three different files.

Crypto.com perpetuals fee schedule (as of 2026-04-30):
  Taker: 0.075%  Maker: 0.040%

Tier-based slippage (in basis points) mirrors Backtest/Services/backtest_service.py:
  tier1 (BTC, ETH): 1 bps
  tier2 (SOL, BNB, XRP, ADA, DOGE, AVAX): 3 bps
  tier3 (DOT, LINK, MATIC, ...): 5 bps
  tier4 (everything else): 10 bps
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class CostModel:
    """Fee and slippage assumptions for a single exchange."""

    taker_fee_pct: float = 0.00075  # 0.075% per side
    maker_fee_pct: float = 0.00040  # 0.040% per side
    slippage_bps_per_tier: dict[str, float] = field(
        default_factory=lambda: {
            "tier1": 1.0,
            "tier2": 3.0,
            "tier3": 5.0,
            "tier4": 10.0,
        }
    )
    spread_bps_per_tier: dict[str, float] = field(
        default_factory=lambda: {
            "tier1": 2.0,
            "tier2": 5.0,
            "tier3": 10.0,
            "tier4": 20.0,
        }
    )

    @classmethod
    def from_crypto_com(cls) -> CostModel:
        """Return the canonical Crypto.com perpetuals cost model."""
        return cls()

    # =========================================================================
    # Per-trade cost helpers
    # =========================================================================

    def fee_pct(self, *, order_type: str = "taker") -> float:
        """Fee fraction for a single-side fill."""
        return self.taker_fee_pct if order_type != "maker" else self.maker_fee_pct

    def assumed_fee_usd(self, notional_usd: float, *, order_type: str = "taker") -> float:
        """Assumed fee in USD for a single-side fill at the given notional."""
        return notional_usd * self.fee_pct(order_type=order_type)

    def per_side_slippage_pct(self, symbol: str) -> float:
        """Per-side slippage + spread fraction, used to adjust fill prices."""
        from Fast_Swarm.Backtest.Services.backtest_service import get_asset_tier

        tier = get_asset_tier(symbol)
        slip_bps = self.slippage_bps_per_tier.get(tier, 10.0)
        spread_bps = self.spread_bps_per_tier.get(tier, 20.0)
        return (slip_bps + spread_bps) / 10_000

    def round_trip_fee_only_pct(self, *, order_type: str = "taker") -> float:
        """Fee-only round-trip cost (no slippage/spread) as a decimal fraction."""
        return self.fee_pct(order_type=order_type) * 2

    def assumed_round_trip_pct(self, symbol: str, *, order_type: str = "taker") -> float:
        """
        Full round-trip cost (entry + exit) as a decimal fraction.

        Includes taker fee both ways, per-tier slippage, and per-tier spread.
        Matches the cost assumptions used by the backtest engine.
        """
        from Fast_Swarm.Backtest.Services.backtest_service import get_asset_tier

        tier = get_asset_tier(symbol)
        slip_bps = self.slippage_bps_per_tier.get(tier, 10.0)
        spread_bps = self.spread_bps_per_tier.get(tier, 20.0)
        fee_per_side = self.fee_pct(order_type=order_type)
        return (slip_bps / 10_000 + spread_bps / 10_000 + fee_per_side) * 2


# ---------------------------------------------------------------------------
# Module-level singleton — import this in all callers
# ---------------------------------------------------------------------------
CRYPTO_COM: CostModel = CostModel.from_crypto_com()

"""
Asset-selection strategy.

Turns the multi-regime per-asset alpha analysis into a trading constraint:
which assets an agent is allowed to OPEN new positions in, given the current
regime and a global config. Exit management is never gated here -- only new
entries -- so an excluded asset's existing positions still wind down naturally.

Verdict baked into DEFAULT_CONFIG (from the crucible multi-regime sweep):
  - BTC is the core edge (beats buy-and-hold in bull + blowoff, holds in bear).
  - ETH only earns alpha in bull / recovery -> regime-gated.
  - SOL's buy-and-hold is structurally unbeatable -> excluded from new entries.

Everything here is gated behind the ASSET_SELECTION_ENABLED flag (default OFF):
with the flag unset the system behaves exactly as before (no gating). Flip the
env var to "true" once verified to activate.

The core predicate `entry_allowed` is a PURE function (no I/O) so it can be
unit-tested exhaustively; `load_asset_config` is the thin async adapter that
reads overrides from system_config via ConfigService.
"""

import logging
import os
from typing import Any

logger = logging.getLogger(__name__)

# Default strategy config (the crucible verdict). Overridable per key via
# system_config: asset_selection.core / .excluded / .regime_gated
DEFAULT_CONFIG: dict[str, Any] = {
    "core": ["BTC"],
    "regime_gated": {"ETH": ["bull", "recovery"]},
    "excluded": ["SOL"],
}

_TRUE = ("true", "1", "yes", "on")
_QUOTE_SUFFIXES = ("USDT", "USDC", "USD")

# Process-wide observability counter for the gate. The app loop is async
# single-threaded, so plain dict mutation is safe. Surfaced via
# get_gate_stats() and the /system/analysis/asset-gate-stats endpoint, and
# summarised to INFO every _SUMMARY_EVERY blocks so the canary is watchable.
_GATE_STATS: dict[str, int] = {"total_blocked": 0}
_GATE_BY_ASSET: dict[str, int] = {}
_SUMMARY_EVERY = 25


def record_block(symbol: str, reason: str) -> None:
    """Record (and periodically log) a blocked entry for canary observability."""
    base = normalize_asset(symbol) or "?"
    _GATE_STATS["total_blocked"] += 1
    _GATE_BY_ASSET[base] = _GATE_BY_ASSET.get(base, 0) + 1
    logger.info("[asset_selection] BLOCKED %s entry: %s", base, reason)
    if _GATE_STATS["total_blocked"] % _SUMMARY_EVERY == 0:
        logger.info(
            "[asset_selection] gated %d entries so far: %s",
            _GATE_STATS["total_blocked"],
            ", ".join(f"{a}={n}" for a, n in sorted(_GATE_BY_ASSET.items())),
        )


def get_gate_stats() -> dict[str, Any]:
    """Snapshot of gate activity (for the metrics endpoint)."""
    return {
        "enabled": asset_selection_enabled(),
        "total_blocked": _GATE_STATS["total_blocked"],
        "by_asset": dict(sorted(_GATE_BY_ASSET.items())),
    }


def reset_gate_stats() -> None:
    """Reset the counter (tests)."""
    _GATE_STATS["total_blocked"] = 0
    _GATE_BY_ASSET.clear()


def asset_selection_enabled() -> bool:
    """Whether the asset-selection gate is active. Default OFF (regression-safe)."""
    return os.getenv("ASSET_SELECTION_ENABLED", "false").lower() in _TRUE


def normalize_asset(symbol: str) -> str:
    """
    Reduce any symbol spelling to its uppercase base asset.

    BTC-USDT / BTC/USDT / BTCUSDT / btc  ->  BTC
    """
    if not symbol:
        return ""
    s = symbol.upper().strip()
    for sep in ("/", "-", "_"):
        if sep in s:
            return s.split(sep)[0]
    for quote in _QUOTE_SUFFIXES:
        if s.endswith(quote) and len(s) > len(quote):
            return s[: -len(quote)]
    return s


def entry_allowed(
    symbol: str,
    regime: str | None,
    agent_assets: list[str] | None = None,
    config: dict[str, Any] | None = None,
) -> tuple[bool, str]:
    """
    Decide whether a NEW entry may be opened for `symbol`.

    Pure function -- no I/O. Returns (allowed, reason).

    Rules, in order (first failing rule wins):
      1. base asset in `excluded`                         -> blocked
      2. base asset in `regime_gated` and current regime
         not in that asset's allowed regime list          -> blocked
      3. agent has an explicit `agent_assets` whitelist
         and base asset is not in it                       -> blocked
      4. otherwise                                         -> allowed

    `agent_assets` of None/empty means the agent imposes no per-agent
    restriction (only the global config applies).
    """
    cfg = config if config is not None else DEFAULT_CONFIG
    base = normalize_asset(symbol)
    if not base:
        return False, "empty symbol"

    excluded = {normalize_asset(a) for a in cfg.get("excluded", []) or []}
    if base in excluded:
        return False, f"{base} excluded from new entries"

    regime_gated = {
        normalize_asset(k): {str(r).lower() for r in (v or [])}
        for k, v in (cfg.get("regime_gated", {}) or {}).items()
    }
    if base in regime_gated:
        allowed_regimes = regime_gated[base]
        cur = (regime or "").lower()
        if cur not in allowed_regimes:
            return False, f"{base} gated to {sorted(allowed_regimes)} (regime={regime})"

    if agent_assets:
        allowed_set = {normalize_asset(a) for a in agent_assets}
        if base not in allowed_set:
            return False, f"{base} not in agent assets {sorted(allowed_set)}"

    return True, "allowed"


async def load_asset_config(session: Any | None = None) -> dict[str, Any]:
    """
    Load the effective asset-selection config, applying system_config overrides
    on top of DEFAULT_CONFIG. Cheap when ConfigService's cache is warm
    (post-startup) -- falls back to DEFAULT_CONFIG values otherwise.
    """
    try:
        from Fast_Swarm.Config.config_service import get_config_service

        cfg = get_config_service()
        return {
            "core": await cfg.get("asset_selection.core", DEFAULT_CONFIG["core"], session),
            "excluded": await cfg.get(
                "asset_selection.excluded", DEFAULT_CONFIG["excluded"], session
            ),
            "regime_gated": await cfg.get(
                "asset_selection.regime_gated", DEFAULT_CONFIG["regime_gated"], session
            ),
        }
    except Exception:
        # Config service unavailable (cold start / tests) -> safe default.
        return dict(DEFAULT_CONFIG)

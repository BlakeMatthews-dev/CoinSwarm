"""
Trading Execution Mode - Paper / Sandbox / Live resolver

Single env-var toggle: TRADING_MODE in {paper, sandbox, live}

Live mode requires ALL of:
  1. CRYPTOCOM_API_KEY and CRYPTOCOM_API_SECRET non-empty
  2. MAX_NOTIONAL_USD_PER_TRADE set
  3. TRADING_MODE_LIVE_CONFIRM=YES_I_UNDERSTAND
  4. POST /admin/enable-live called since process start (runtime gate)

Any missing precondition downgrades to sandbox and logs ERROR.
Paper mode never touches the exchange at all.

Mirror of the from_env + module-singleton pattern in Config/feature_flags.py.
"""

import logging
import os
from enum import Enum

_log = logging.getLogger(__name__)

_LIVE_URL = "https://api.crypto.com/exchange/v1"
_UAT_URL = "https://uat-api.3ona.co/exchange/v1"

# Runtime gate: set via POST /admin/enable-live; clears on process restart
_runtime_live_enabled: bool = False


class TradingExecutionMode(Enum):
    PAPER = "paper"
    SANDBOX = "sandbox"
    LIVE = "live"


def enable_live_runtime_gate() -> None:
    """Called by POST /admin/enable-live. Must be combined with env gates."""
    global _runtime_live_enabled
    _runtime_live_enabled = True
    _log.warning("[TradingMode] Runtime live gate ENABLED via admin endpoint")


def disable_live_runtime_gate() -> None:
    """Called by kill-switch or process restart cleanup."""
    global _runtime_live_enabled
    _runtime_live_enabled = False
    _log.warning("[TradingMode] Runtime live gate DISABLED")


def is_runtime_live_gate_enabled() -> bool:
    return _runtime_live_enabled


def assert_live_preconditions() -> list[str]:
    """
    Return a list of unmet precondition descriptions.
    Empty list means all env-based + safety gates are satisfied.
    Runtime gate (admin endpoint) is checked separately in resolve_trading_mode().
    """
    failures: list[str] = []

    if not os.environ.get("CRYPTOCOM_API_KEY", "").strip():
        failures.append("missing env: CRYPTOCOM_API_KEY (api_key required for live trading)")

    if not os.environ.get("CRYPTOCOM_API_SECRET", "").strip():
        failures.append("missing env: CRYPTOCOM_API_SECRET (api_secret required for live trading)")

    if not os.environ.get("MAX_NOTIONAL_USD_PER_TRADE", "").strip():
        failures.append("missing env: MAX_NOTIONAL_USD_PER_TRADE (max_notional/notional cap required)")

    confirm = os.environ.get("TRADING_MODE_LIVE_CONFIRM", "").strip()
    if confirm != "YES_I_UNDERSTAND":
        failures.append(
            "missing env: TRADING_MODE_LIVE_CONFIRM=YES_I_UNDERSTAND "
            "(live_confirm deploy-time gate not set)"
        )

    # Safety: system must not be in halt state before live trading is permitted
    try:
        from Fast_Swarm.Trading.halt_state import is_halted

        if is_halted():
            failures.append(
                "halt_state is engaged — clear the halt before enabling live trading"
            )
    except ImportError:
        pass

    return failures


def resolve_trading_mode() -> TradingExecutionMode:
    """
    Resolve the effective trading mode from environment.

    Returns TradingExecutionMode.PAPER by default.
    Returns TradingExecutionMode.SANDBOX when TRADING_MODE=sandbox.
    Returns TradingExecutionMode.LIVE only when ALL preconditions pass.
    Downgrades to SANDBOX and logs ERROR if live preconditions are unmet.
    """
    raw = os.environ.get("TRADING_MODE", "paper").strip().lower()

    if raw == "paper":
        return TradingExecutionMode.PAPER

    if raw == "sandbox":
        return TradingExecutionMode.SANDBOX

    if raw == "live":
        failures = assert_live_preconditions()
        if failures:
            for msg in failures:
                _log.error("[TradingMode] Live precondition unmet: %s", msg)
            _log.error(
                "[TradingMode] Downgrading TRADING_MODE=live -> sandbox due to %d unmet precondition(s)",
                len(failures),
            )
            return TradingExecutionMode.SANDBOX

        if not _runtime_live_enabled:
            _log.error(
                "[TradingMode] Downgrading TRADING_MODE=live -> sandbox: "
                "POST /admin/enable-live has not been called since process start"
            )
            return TradingExecutionMode.SANDBOX

        return TradingExecutionMode.LIVE

    _log.warning(
        "[TradingMode] Unknown TRADING_MODE=%r; defaulting to paper",
        os.environ.get("TRADING_MODE"),
    )
    return TradingExecutionMode.PAPER


def get_use_sandbox() -> bool:
    """
    Return True if the current mode should route to Crypto.com UAT.
    Paper mode returns False (no exchange contact at all).
    Sandbox mode returns True.
    Live mode returns False (production endpoint).
    """
    mode = resolve_trading_mode()
    return mode == TradingExecutionMode.SANDBOX


def get_trading_endpoint() -> str:
    """Return the base REST URL for the current mode, or '' for paper."""
    mode = resolve_trading_mode()
    if mode == TradingExecutionMode.PAPER:
        return ""
    if mode == TradingExecutionMode.SANDBOX:
        return _UAT_URL
    return _LIVE_URL

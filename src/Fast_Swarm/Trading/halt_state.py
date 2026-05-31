"""
RISK-2: Global synchronous halt flag for live and paper trading.

set_halted() / is_halted() use a threading.Event so they are safe to call
from POSIX signal handlers (which run outside the asyncio event loop) as
well as from async code. No awaits needed — that is the entire point.

Once halted the only way to resume is an explicit set_resumed() call.
HTTP-exposed resume is intentionally not provided; a process restart is the
expected recovery path for production panics.
"""

import logging
import threading

logger = logging.getLogger(__name__)

_halt_event = threading.Event()
_halt_reason: str = ""
_lock = threading.Lock()


def set_halted(reason: str) -> None:
    """
    Raise the global halt flag. Idempotent — repeated calls update the
    reason but do not double-trigger cleanup logic.
    """
    global _halt_reason
    with _lock:
        first_set = not _halt_event.is_set()
        _halt_event.set()
        _halt_reason = reason
    if first_set:
        logger.critical("RISK-2 halt activated: %s", reason)
    else:
        logger.warning("RISK-2 halt already active; reason updated to: %s", reason)


def set_resumed() -> None:
    """Clear the halt flag. Intended for testing and controlled restarts."""
    global _halt_reason
    with _lock:
        _halt_event.clear()
        _halt_reason = ""
    logger.info("RISK-2 halt cleared")


def is_halted() -> bool:
    """Return True if the halt flag is raised. Callable from any thread."""
    return _halt_event.is_set()


def halt_reason() -> str:
    """Return the reason string for the current halt, or '' if not halted."""
    with _lock:
        return _halt_reason if _halt_event.is_set() else ""

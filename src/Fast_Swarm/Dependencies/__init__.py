"""
Dependency Injection Module

DR 2026-04-06: merged from sibling Dependencies.py because the package
(this directory) was shadowing the module file, breaking
`from Fast_Swarm.Dependencies import data_collector, ...` in Main.py.

Uses @lru_cache for lazy singleton initialization instead of module-level globals.
This enables:
- Lazy initialization (created on first use, not import)
- Easy testing via dependency_overrides
- Explicit dependencies in route signatures
- Proper lifecycle management
"""

from functools import lru_cache
from typing import TYPE_CHECKING

from ..Database import async_session_maker

if TYPE_CHECKING:
    from ..Infrastructure.Services.collector_service import DataCollectorService
    from ..Infrastructure.Services.stream_manager_service import StreamManagerService
    from ..System.Services.robustness_service import RobustnessService


@lru_cache
def get_stream_manager() -> "StreamManagerService":
    from ..Infrastructure.Services.stream_manager_service import StreamManagerService

    return StreamManagerService()


@lru_cache
def get_data_collector() -> "DataCollectorService":
    from ..Infrastructure.Services.collector_service import DataCollectorService

    return DataCollectorService(async_session_maker)


@lru_cache
def get_robustness_service() -> "RobustnessService":
    from ..System.Services.robustness_service import RobustnessService

    return RobustnessService()


# =============================================================================
# Backwards compatibility aliases (for existing code that imports globals)
# =============================================================================


class _LazyServiceProxy:
    """Proxy that lazily initializes services on first access."""

    @property
    def stream_manager(self) -> "StreamManagerService":
        return get_stream_manager()

    @property
    def data_collector(self) -> "DataCollectorService":
        return get_data_collector()

    @property
    def robustness_service(self) -> "RobustnessService":
        return get_robustness_service()


_proxy = _LazyServiceProxy()


def __getattr__(name: str):
    """Module-level __getattr__ for lazy service access.

    Handles: `from Fast_Swarm.Dependencies import stream_manager`
    """
    if name == "stream_manager":
        return get_stream_manager()
    elif name == "data_collector":
        return get_data_collector()
    elif name == "robustness_service":
        return get_robustness_service()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

# Tests/Fixtures - Test data factories and fixtures
#
# Usage:
#   from Tests.Fixtures import TradeFactory, AgentFactory, PatternFactory
#   from Tests.Fixtures import CANONICAL_AGENTS, CANONICAL_PATTERNS, CANONICAL_WINDOWS

from Fast_Swarm.Tests.Fixtures.canonical_agents import CANONICAL_AGENTS, get_agent
from Fast_Swarm.Tests.Fixtures.canonical_patterns import CANONICAL_PATTERNS, get_pattern
from Fast_Swarm.Tests.Fixtures.canonical_windows import CANONICAL_WINDOWS, get_window
from Fast_Swarm.Tests.Fixtures.factories import AgentFactory, PatternFactory, TradeFactory

__all__ = [
    # Canonical data
    "CANONICAL_AGENTS",
    "CANONICAL_PATTERNS",
    "CANONICAL_WINDOWS",
    "AgentFactory",
    "PatternFactory",
    # Factories
    "TradeFactory",
    # Helpers
    "get_agent",
    "get_pattern",
    "get_window",
]

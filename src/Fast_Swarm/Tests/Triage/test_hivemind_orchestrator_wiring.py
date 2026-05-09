"""
Triage tests: Hivemind orchestrator wiring contracts.

Item 5 from docs/PROFITABILITY_SPECS.md:
  The Hivemind orchestrator exists and is importable, but is not wired into
  the main orchestration loop. These tests pin the public interface so that
  any future wiring can be validated cheaply.

Tests cover:
  - HivemindConfig and HivemindOrchestrator are importable
  - Constructor signature accepts required args
  - start() / stop() / get_status() interface is stable
  - create_hivemind_orchestrator() factory is importable
"""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch


# ---------------------------------------------------------------------------
# Import contracts
# ---------------------------------------------------------------------------

class TestHivemindImports:
    """All public symbols from hivemind_orchestrator are importable."""

    def test_hivemind_config_importable(self):
        from Fast_Swarm.Agents.Hivemind.Services.hivemind_orchestrator import HivemindConfig
        assert HivemindConfig is not None

    def test_hivemind_orchestrator_importable(self):
        from Fast_Swarm.Agents.Hivemind.Services.hivemind_orchestrator import HivemindOrchestrator
        assert HivemindOrchestrator is not None

    def test_create_hivemind_orchestrator_factory_importable(self):
        from Fast_Swarm.Agents.Hivemind.Services.hivemind_orchestrator import create_hivemind_orchestrator
        assert callable(create_hivemind_orchestrator)

    def test_hivemind_services_init_re_exports(self):
        """__init__.py re-exports orchestrator so callers use the package path."""
        from Fast_Swarm.Agents.Hivemind.Services import HivemindOrchestrator
        assert HivemindOrchestrator is not None


# ---------------------------------------------------------------------------
# HivemindConfig defaults
# ---------------------------------------------------------------------------

class TestHivemindConfig:
    """HivemindConfig dataclass has sensible defaults."""

    def test_default_construction(self):
        from Fast_Swarm.Agents.Hivemind.Services.hivemind_orchestrator import HivemindConfig
        cfg = HivemindConfig()
        assert cfg is not None

    def test_config_has_candle_timeframe(self):
        from Fast_Swarm.Agents.Hivemind.Services.hivemind_orchestrator import HivemindConfig
        cfg = HivemindConfig()
        assert hasattr(cfg, "candle_timeframe")

    def test_config_has_symbols(self):
        from Fast_Swarm.Agents.Hivemind.Services.hivemind_orchestrator import HivemindConfig
        cfg = HivemindConfig()
        assert hasattr(cfg, "symbols")

    def test_config_custom_symbols(self):
        from Fast_Swarm.Agents.Hivemind.Services.hivemind_orchestrator import HivemindConfig
        cfg = HivemindConfig(symbols=["BTC/USDT", "ETH/USDT"])
        assert "BTC/USDT" in cfg.symbols


# ---------------------------------------------------------------------------
# HivemindOrchestrator construction
# ---------------------------------------------------------------------------

class TestHivemindOrchestratorConstruction:
    """Constructor wires dependencies without side effects."""

    def _make_orchestrator(self):
        from Fast_Swarm.Agents.Hivemind.Services.hivemind_orchestrator import (
            HivemindConfig,
            HivemindOrchestrator,
        )
        cfg = HivemindConfig()
        session_factory = MagicMock()
        return HivemindOrchestrator(config=cfg, session_factory=session_factory)

    def test_construction_does_not_raise(self):
        orch = self._make_orchestrator()
        assert orch is not None

    def test_not_running_after_construction(self):
        orch = self._make_orchestrator()
        assert orch._running is False

    def test_started_at_none_before_start(self):
        orch = self._make_orchestrator()
        assert orch._started_at is None

    def test_no_active_trades_at_construction(self):
        orch = self._make_orchestrator()
        assert len(orch._active_trades) == 0

    def test_config_stored(self):
        from Fast_Swarm.Agents.Hivemind.Services.hivemind_orchestrator import (
            HivemindConfig,
            HivemindOrchestrator,
        )
        cfg = HivemindConfig(symbols=["BTC/USDT"])
        orch = HivemindOrchestrator(config=cfg, session_factory=MagicMock())
        assert orch.config is cfg


# ---------------------------------------------------------------------------
# get_status() interface
# ---------------------------------------------------------------------------

class TestHivemindOrchestratorStatus:
    """get_status() returns a dict with expected keys."""

    def test_get_status_returns_dict(self):
        from Fast_Swarm.Agents.Hivemind.Services.hivemind_orchestrator import (
            HivemindConfig,
            HivemindOrchestrator,
        )
        orch = HivemindOrchestrator(
            config=HivemindConfig(), session_factory=MagicMock()
        )
        status = orch.get_status()
        assert isinstance(status, dict)

    def test_get_status_has_running_key(self):
        from Fast_Swarm.Agents.Hivemind.Services.hivemind_orchestrator import (
            HivemindConfig,
            HivemindOrchestrator,
        )
        orch = HivemindOrchestrator(
            config=HivemindConfig(), session_factory=MagicMock()
        )
        status = orch.get_status()
        assert "running" in status

    def test_get_status_not_running_before_start(self):
        from Fast_Swarm.Agents.Hivemind.Services.hivemind_orchestrator import (
            HivemindConfig,
            HivemindOrchestrator,
        )
        orch = HivemindOrchestrator(
            config=HivemindConfig(), session_factory=MagicMock()
        )
        status = orch.get_status()
        assert status["running"] is False

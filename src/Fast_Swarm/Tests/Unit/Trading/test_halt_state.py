"""
Tests for halt_state module — RISK-2.

Feature: Synchronous panic flag blocks new orders immediately.

  Background:
    Given the halt_state module is freshly imported (flag is clear)

  Scenario: Not halted by default
    When is_halted() is called before any set_halted() call
    Then it returns False

  Scenario: set_halted() raises the flag
    When set_halted("test reason") is called
    Then is_halted() returns True

  Scenario: set_halted() is idempotent
    When set_halted() is called twice with different reasons
    Then is_halted() still returns True (no error, no double-trigger)

  Scenario: set_resumed() clears the flag
    Given the flag is set
    When set_resumed() is called
    Then is_halted() returns False

  Scenario: halt_reason() returns the last reason
    When set_halted("test reason") is called
    Then halt_reason() returns "test reason"

  Scenario: halt_reason() returns empty string when not halted
    Given the flag is clear
    Then halt_reason() returns ""
"""

import threading

import pytest

# Helpers to reset module state between tests.
# halt_state uses a module-level threading.Event; we reset it via
# the public API (set_resumed) rather than reaching into internals.


@pytest.fixture(autouse=True)
def _clear_halt(monkeypatch):
    """Ensure halt flag is clear before and after every test."""
    from Fast_Swarm.Trading import halt_state

    halt_state.set_resumed()
    yield
    halt_state.set_resumed()


# =============================================================================
# Core API
# =============================================================================


class TestHaltStateAPI:
    def test_not_halted_by_default(self):
        from Fast_Swarm.Trading.halt_state import is_halted

        assert is_halted() is False

    def test_set_halted_raises_flag(self):
        from Fast_Swarm.Trading.halt_state import is_halted, set_halted

        set_halted("manual test")
        assert is_halted() is True

    def test_set_halted_idempotent(self):
        from Fast_Swarm.Trading.halt_state import is_halted, set_halted

        set_halted("first")
        set_halted("second")
        assert is_halted() is True

    def test_set_resumed_clears_flag(self):
        from Fast_Swarm.Trading.halt_state import is_halted, set_halted, set_resumed

        set_halted("test")
        set_resumed()
        assert is_halted() is False

    def test_halt_reason_reflects_last_set(self):
        from Fast_Swarm.Trading.halt_state import halt_reason, set_halted

        set_halted("sigterm")
        assert halt_reason() == "sigterm"

    def test_halt_reason_idempotent_update(self):
        from Fast_Swarm.Trading.halt_state import halt_reason, set_halted

        set_halted("first")
        set_halted("second")
        assert halt_reason() == "second"

    def test_halt_reason_empty_when_not_halted(self):
        from Fast_Swarm.Trading.halt_state import halt_reason

        assert halt_reason() == ""

    def test_halt_reason_cleared_on_resume(self):
        from Fast_Swarm.Trading.halt_state import halt_reason, set_halted, set_resumed

        set_halted("test")
        set_resumed()
        assert halt_reason() == ""


# =============================================================================
# Thread-safety: can be called from a sync signal handler
# =============================================================================


class TestHaltStateThreadSafety:
    def test_set_halted_from_thread(self):
        from Fast_Swarm.Trading.halt_state import is_halted, set_halted

        def _do_halt():
            set_halted("from-thread")

        t = threading.Thread(target=_do_halt)
        t.start()
        t.join(timeout=1.0)
        assert t.is_alive() is False
        assert is_halted() is True

    def test_concurrent_set_halted_does_not_deadlock(self):
        from Fast_Swarm.Trading.halt_state import is_halted, set_halted

        errors: list[Exception] = []

        def _do_halt():
            try:
                set_halted("concurrent")
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=_do_halt) for _ in range(20)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=2.0)

        assert not errors
        assert is_halted() is True


# =============================================================================
# Integration: evaluate_and_execute / evaluate_and_trade return early
# =============================================================================


class TestEvaluateReturnsEarlyWhenHalted:
    """
    White-box: after set_halted() the two trading-service entry-points
    return immediately without touching session / exchange client.
    """

    @pytest.mark.asyncio
    async def test_live_service_evaluate_skips_when_halted(self):
        from unittest.mock import AsyncMock, MagicMock

        from Fast_Swarm.Trading.halt_state import set_halted
        from Fast_Swarm.Trading.Services.agent_live_trading_service import AgentLiveTradingService

        set_halted("test")

        svc = AgentLiveTradingService.__new__(AgentLiveTradingService)
        svc.active_agents = {"agent-1": {}}

        # session should never be accessed
        mock_session = MagicMock()
        result = await svc.evaluate_and_execute(
            session=mock_session,
            agent_id="agent-1",
            symbol="BTC-USDT",
            current_price=50000.0,
            candle_data={},
        )

        assert result is None
        mock_session.exec.assert_not_called()

    @pytest.mark.asyncio
    async def test_paper_service_evaluate_skips_when_halted(self):
        from unittest.mock import AsyncMock, MagicMock

        from Fast_Swarm.Trading.halt_state import set_halted
        from Fast_Swarm.Trading.Services.agent_paper_trading_service import AgentPaperTradingService

        set_halted("test")

        svc = AgentPaperTradingService.__new__(AgentPaperTradingService)
        svc.active_positions = {"agent-1": {}}

        mock_session = MagicMock()
        result = await svc.evaluate_and_trade(
            session=mock_session,
            agent_id="agent-1",
            symbol="BTC-USDT",
            current_price=50000.0,
            candle_data={},
        )

        assert result is None
        mock_session.exec.assert_not_called()

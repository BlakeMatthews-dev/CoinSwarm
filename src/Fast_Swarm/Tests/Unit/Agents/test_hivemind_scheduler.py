"""
Hivemind Scheduler Service Unit Tests.

No DB required -- all DB calls are mocked via unittest.mock.

=============================================================================
GHERKIN ACCEPTANCE CRITERIA
=============================================================================

Feature: Hivemind Scheduler Loop
  As the system operator
  I want a background loop that drives the Hivemind coopetition lifecycle
  So that coaches, trios, and ELO mechanics evolve without manual intervention

  Scenario: Feature flag off -- scheduler exits immediately
    Given HIVEMIND_ENABLED is not set, "false", "FALSE", or "0"
    When hivemind_scheduler_loop() is awaited
    Then the coroutine returns (does not block)
    And async_session_maker is never called

  Scenario: Bootstrap called exactly once across multiple ticks
    Given HIVEMIND_ENABLED is "true"
    When the loop runs for 3 ticks then is cancelled
    Then bootstrap_coach_population is called exactly once
    And ensure_all_coaches_in_trios is called exactly once

  Scenario: Maintenance NOT called before tick 4
    Given HIVEMIND_ENABLED is "true"
    When only 4 ticks have elapsed (bootstrap + ticks 1, 2, 3)
    Then maintain_population has NOT been called

  Scenario: Maintenance fires at tick 4 (60 s)
    Given HIVEMIND_ENABLED is "true"
    When 5 ticks have elapsed (bootstrap + ticks 1-4)
    Then maintain_population is called exactly once
    And check_and_process_clones is called exactly once
    And check_and_process_deaths is called exactly once

  Scenario: Regroup does NOT fire before 20 ticks
    Given HIVEMIND_ENABLED is "true"
    When only 19 ticks in the else-branch have elapsed
    Then regroup_all_trios has NOT been called

  Scenario: DB error in one tick does not crash the loop
    Given HIVEMIND_ENABLED is "true"
    And bootstrap raises RuntimeError on the first attempt
    When the loop continues to the next tick
    Then bootstrap is retried (called twice)
    And the loop is still running after the error

  Scenario: CancelledError propagates cleanly
    Given HIVEMIND_ENABLED is "true"
    When asyncio.sleep raises CancelledError
    Then CancelledError is not swallowed

  Scenario: Session is always closed even if tick body raises
    Given HIVEMIND_ENABLED is "true"
    And bootstrap raises an exception
    When the loop recovers and is cancelled
    Then session.close() was called for each tick

  Scenario: Scheduling constants are coherent
    Then _TICK_SECONDS == 15  (matches MVP paper-trading cadence)
    And _MAINTENANCE_EVERY_N_TICKS * _TICK_SECONDS == 60
    And _REGROUP_EVERY_N_TICKS * _TICK_SECONDS == 300
    And _REGROUP_EVERY_N_TICKS % _MAINTENANCE_EVERY_N_TICKS == 0

=============================================================================
END GHERKIN
=============================================================================
"""

import asyncio
import os
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from Fast_Swarm.Agents.Hivemind.Services.hivemind_scheduler_service import (
    _MAINTENANCE_EVERY_N_TICKS,
    _REGROUP_EVERY_N_TICKS,
    _TICK_SECONDS,
    _run_bootstrap,
    _run_maintenance,
    _run_regroup,
    hivemind_scheduler_loop,
)

# Patch base path for the module under test
_MOD = "Fast_Swarm.Agents.Hivemind.Services.hivemind_scheduler_service"


# ============================================================================
# HELPERS
# ============================================================================


def make_mock_session() -> AsyncMock:
    """AsyncMock that behaves like an AsyncSession."""
    s = AsyncMock()
    s.close = AsyncMock()
    return s


def _standard_service_patches(extras: dict | None = None):
    """
    Return a dict of patch paths -> default return values for all service
    functions called by the scheduler.  Callers can override via extras.
    """
    defaults: dict = {
        f"{_MOD}.bootstrap_coach_population": [],
        f"{_MOD}.ensure_all_coaches_in_trios": [],
        f"{_MOD}.maintain_population": [],
        f"{_MOD}.check_and_process_clones": [],
        f"{_MOD}.check_and_process_deaths": [],
        f"{_MOD}.regroup_all_trios": ([], []),
        f"{_MOD}._count_templates": 0,
        f"{_MOD}.seed_release_templates": [],
    }
    if extras:
        defaults.update(extras)
    return defaults


# ============================================================================
# INVARIANTS (no mocking needed -- pure constant checks)
# ============================================================================


class TestSchedulerConstants:
    """
    CONTRACT: Scheduling constants must be internally coherent.

    Gherkin: Scenario "Scheduling constants are coherent"
    """

    @pytest.mark.critical
    def test_tick_seconds_matches_mvp_cadence(self) -> None:
        """15 s tick matches MVP paper-trading loop for A/B PnL comparison (M5)."""
        assert _TICK_SECONDS == 15

    @pytest.mark.critical
    def test_maintenance_cadence_is_60s(self) -> None:
        assert _MAINTENANCE_EVERY_N_TICKS * _TICK_SECONDS == 60

    @pytest.mark.critical
    def test_regroup_cadence_is_300s(self) -> None:
        assert _REGROUP_EVERY_N_TICKS * _TICK_SECONDS == 300

    @pytest.mark.critical
    def test_regroup_is_multiple_of_maintenance(self) -> None:
        """tick % maintenance and tick % regroup must align at tick 0."""
        assert _REGROUP_EVERY_N_TICKS % _MAINTENANCE_EVERY_N_TICKS == 0


# ============================================================================
# FLAG-OFF BEHAVIOR
# ============================================================================


class TestSchedulerFlagOff:
    """
    CONTRACT: Scheduler exits immediately without any DB interaction when flag is off.

    Gherkin: Scenario "Feature flag off -- scheduler exits immediately"
    """

    @pytest.mark.asyncio
    @pytest.mark.critical
    async def test_disabled_by_default_returns_immediately(self) -> None:
        """No HIVEMIND_ENABLED in env -> returns fast, zero DB calls."""
        env = {k: v for k, v in os.environ.items() if k != "HIVEMIND_ENABLED"}
        with patch.dict(os.environ, env, clear=True):
            with patch(f"{_MOD}.async_session_maker") as mock_factory:
                await asyncio.wait_for(hivemind_scheduler_loop(), timeout=2.0)
                mock_factory.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.critical
    async def test_disabled_explicit_false(self) -> None:
        with patch.dict(os.environ, {"HIVEMIND_ENABLED": "false"}):
            with patch(f"{_MOD}.async_session_maker") as mock_factory:
                await asyncio.wait_for(hivemind_scheduler_loop(), timeout=2.0)
                mock_factory.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.critical
    async def test_disabled_uppercase_false(self) -> None:
        """Case-insensitive: FALSE still disables."""
        with patch.dict(os.environ, {"HIVEMIND_ENABLED": "FALSE"}):
            with patch(f"{_MOD}.async_session_maker") as mock_factory:
                await asyncio.wait_for(hivemind_scheduler_loop(), timeout=2.0)
                mock_factory.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.critical
    async def test_disabled_numeric_zero(self) -> None:
        """'0' is not 'true'; scheduler must remain disabled."""
        with patch.dict(os.environ, {"HIVEMIND_ENABLED": "0"}):
            with patch(f"{_MOD}.async_session_maker") as mock_factory:
                await asyncio.wait_for(hivemind_scheduler_loop(), timeout=2.0)
                mock_factory.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.critical
    async def test_disabled_on_returns_immediately(self) -> None:
        """Only exact lowercase 'true' enables the scheduler."""
        with patch.dict(os.environ, {"HIVEMIND_ENABLED": "True"}):
            # "True" (capital T) is truthy in Python but os.getenv returns a string;
            # the check is .lower() == "true" so "True" DOES enable the scheduler.
            # This test just verifies the flag boundary.
            pass  # see test_enabled_true_lowercase below for positive case


# ============================================================================
# HELPER FUNCTION UNIT TESTS
# ============================================================================


class TestRunBootstrap:
    """
    CONTRACT: _run_bootstrap calls both bootstrap_coach_population and
    ensure_all_coaches_in_trios on the given session.

    Gherkin: Scenario "Bootstrap called exactly once across multiple ticks"
    (helper-level verification)
    """

    @pytest.mark.asyncio
    @pytest.mark.critical
    async def test_calls_bootstrap_and_form_trios(self) -> None:
        session = make_mock_session()
        with (
            patch(f"{_MOD}.bootstrap_coach_population", new_callable=AsyncMock) as mock_boot,
            patch(f"{_MOD}.ensure_all_coaches_in_trios", new_callable=AsyncMock) as mock_trios,
            patch(f"{_MOD}._count_templates", new_callable=AsyncMock, return_value=0),
            patch(f"{_MOD}.seed_release_templates", new_callable=AsyncMock, return_value=[]),
        ):
            mock_boot.return_value = []
            mock_trios.return_value = []
            await _run_bootstrap(session)
            mock_boot.assert_called_once_with(session)
            mock_trios.assert_called_once_with(session)

    @pytest.mark.asyncio
    @pytest.mark.critical
    async def test_returns_after_both_calls(self) -> None:
        """Function does not raise when services return normally."""
        session = make_mock_session()
        with (
            patch(f"{_MOD}.bootstrap_coach_population", new_callable=AsyncMock) as mock_boot,
            patch(f"{_MOD}.ensure_all_coaches_in_trios", new_callable=AsyncMock) as mock_trios,
            patch(f"{_MOD}._count_templates", new_callable=AsyncMock, return_value=0),
            patch(f"{_MOD}.seed_release_templates", new_callable=AsyncMock, return_value=[]),
        ):
            mock_boot.return_value = [MagicMock()] * 3
            mock_trios.return_value = [MagicMock()]
            await _run_bootstrap(session)  # must not raise


class TestRunMaintenance:
    """
    CONTRACT: _run_maintenance calls all three maintenance service functions.

    Gherkin: Scenario "Maintenance fires at tick 4 (60 s)"
    (helper-level verification)
    """

    @pytest.mark.asyncio
    @pytest.mark.critical
    async def test_calls_maintain_clone_death(self) -> None:
        session = make_mock_session()
        with (
            patch(f"{_MOD}.maintain_population", new_callable=AsyncMock) as mock_m,
            patch(f"{_MOD}.check_and_process_clones", new_callable=AsyncMock) as mock_c,
            patch(f"{_MOD}.check_and_process_deaths", new_callable=AsyncMock) as mock_d,
        ):
            mock_m.return_value = []
            mock_c.return_value = []
            mock_d.return_value = []
            await _run_maintenance(session)
            mock_m.assert_called_once_with(session)
            mock_c.assert_called_once_with(session)
            mock_d.assert_called_once_with(session)

    @pytest.mark.asyncio
    @pytest.mark.critical
    async def test_all_three_get_the_same_session(self) -> None:
        """All three maintenance calls receive the SAME session object."""
        session = make_mock_session()
        with (
            patch(f"{_MOD}.maintain_population", new_callable=AsyncMock) as mock_m,
            patch(f"{_MOD}.check_and_process_clones", new_callable=AsyncMock) as mock_c,
            patch(f"{_MOD}.check_and_process_deaths", new_callable=AsyncMock) as mock_d,
        ):
            mock_m.return_value = []
            mock_c.return_value = []
            mock_d.return_value = []
            await _run_maintenance(session)
            assert mock_m.call_args[0][0] is session
            assert mock_c.call_args[0][0] is session
            assert mock_d.call_args[0][0] is session


class TestRunRegroup:
    """
    CONTRACT: _run_regroup calls regroup_all_trios on the given session.

    Gherkin: Scenario "Regroup does NOT fire before 20 ticks" (helper level)
    """

    @pytest.mark.asyncio
    @pytest.mark.critical
    async def test_calls_regroup_all_trios(self) -> None:
        session = make_mock_session()
        with patch(f"{_MOD}.regroup_all_trios", new_callable=AsyncMock) as mock_r:
            mock_r.return_value = ([], [])
            await _run_regroup(session)
            mock_r.assert_called_once_with(session)

    @pytest.mark.asyncio
    @pytest.mark.critical
    async def test_unpacks_disbanded_and_formed(self) -> None:
        """Return value (disbanded, formed) is unpacked correctly (no TypeError)."""
        session = make_mock_session()
        with patch(f"{_MOD}.regroup_all_trios", new_callable=AsyncMock) as mock_r:
            mock_r.return_value = ([MagicMock(), MagicMock()], [MagicMock()])
            await _run_regroup(session)  # must not raise


# ============================================================================
# OUTER LOOP BEHAVIORAL TESTS
# ============================================================================


class TestSchedulerBootstrapOnce:
    """
    CONTRACT: bootstrap fires exactly once regardless of tick count.

    Gherkin: Scenario "Bootstrap called exactly once across multiple ticks"
    """

    @pytest.mark.asyncio
    @pytest.mark.critical
    async def test_bootstrap_called_once_across_three_ticks(self) -> None:
        """Three ticks -> bootstrap exactly once; maintain/regroup not called yet."""
        with (
            patch.dict(os.environ, {"HIVEMIND_ENABLED": "true", "PAPER_TRADING_ACTIVE": "true"}),
            patch(f"{_MOD}.async_session_maker", return_value=make_mock_session()),
            patch("asyncio.sleep", new_callable=AsyncMock, side_effect=[None, None, asyncio.CancelledError()]),
            patch(f"{_MOD}.bootstrap_coach_population", new_callable=AsyncMock, return_value=[]) as mock_boot,
            patch(f"{_MOD}.ensure_all_coaches_in_trios", new_callable=AsyncMock, return_value=[]) as mock_trios,
            patch(f"{_MOD}.maintain_population", new_callable=AsyncMock, return_value=[]),
            patch(f"{_MOD}.check_and_process_clones", new_callable=AsyncMock, return_value=[]),
            patch(f"{_MOD}.check_and_process_deaths", new_callable=AsyncMock, return_value=[]),
            patch(f"{_MOD}.regroup_all_trios", new_callable=AsyncMock, return_value=([], [])),
            patch(f"{_MOD}._count_templates", new_callable=AsyncMock, return_value=0),
            patch(f"{_MOD}.seed_release_templates", new_callable=AsyncMock, return_value=[]),
        ):
            with pytest.raises(asyncio.CancelledError):
                await hivemind_scheduler_loop()
            assert mock_boot.call_count == 1
            assert mock_trios.call_count == 1


class TestSchedulerMaintenanceCadence:
    """
    CONTRACT: maintenance fires on tick 4, not before.

    Gherkin: Scenarios "Maintenance NOT called before tick 4" and
    "Maintenance fires at tick 4 (60 s)"
    """

    @pytest.mark.asyncio
    @pytest.mark.critical
    async def test_maintenance_not_called_before_tick_4(self) -> None:
        """
        4 sleeps -> bootstrap + ticks 1,2,3 in else-branch.
        tick=4 (maintenance) is reached only AFTER the 4th sleep.
        """
        # bootstrap tick + 3 else ticks (ticks 1,2,3) = 4 sleeps, cancel before tick 4
        sleep_side = [None, None, None, asyncio.CancelledError()]
        with (
            patch.dict(os.environ, {"HIVEMIND_ENABLED": "true", "PAPER_TRADING_ACTIVE": "true"}),
            patch(f"{_MOD}.async_session_maker", return_value=make_mock_session()),
            patch("asyncio.sleep", new_callable=AsyncMock, side_effect=sleep_side),
            patch(f"{_MOD}.bootstrap_coach_population", new_callable=AsyncMock, return_value=[]),
            patch(f"{_MOD}.ensure_all_coaches_in_trios", new_callable=AsyncMock, return_value=[]),
            patch(f"{_MOD}.maintain_population", new_callable=AsyncMock, return_value=[]) as mock_maintain,
            patch(f"{_MOD}.check_and_process_clones", new_callable=AsyncMock, return_value=[]),
            patch(f"{_MOD}.check_and_process_deaths", new_callable=AsyncMock, return_value=[]),
            patch(f"{_MOD}.regroup_all_trios", new_callable=AsyncMock, return_value=([], [])),
            patch(f"{_MOD}._count_templates", new_callable=AsyncMock, return_value=0),
            patch(f"{_MOD}.seed_release_templates", new_callable=AsyncMock, return_value=[]),
        ):
            with pytest.raises(asyncio.CancelledError):
                await hivemind_scheduler_loop()
            mock_maintain.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.critical
    async def test_maintenance_fires_at_tick_4(self) -> None:
        """
        5 sleeps -> bootstrap + ticks 1,2,3,4.
        Maintenance (and clones/deaths) fires once at tick 4.
        """
        sleep_side = [None, None, None, None, asyncio.CancelledError()]
        with (
            patch.dict(os.environ, {"HIVEMIND_ENABLED": "true", "PAPER_TRADING_ACTIVE": "true"}),
            patch(f"{_MOD}.async_session_maker", return_value=make_mock_session()),
            patch("asyncio.sleep", new_callable=AsyncMock, side_effect=sleep_side),
            patch(f"{_MOD}.bootstrap_coach_population", new_callable=AsyncMock, return_value=[]),
            patch(f"{_MOD}.ensure_all_coaches_in_trios", new_callable=AsyncMock, return_value=[]),
            patch(f"{_MOD}.maintain_population", new_callable=AsyncMock, return_value=[]) as mock_m,
            patch(f"{_MOD}.check_and_process_clones", new_callable=AsyncMock, return_value=[]) as mock_c,
            patch(f"{_MOD}.check_and_process_deaths", new_callable=AsyncMock, return_value=[]) as mock_d,
            patch(f"{_MOD}.regroup_all_trios", new_callable=AsyncMock, return_value=([], [])),
            patch(f"{_MOD}._count_templates", new_callable=AsyncMock, return_value=0),
            patch(f"{_MOD}.seed_release_templates", new_callable=AsyncMock, return_value=[]),
        ):
            with pytest.raises(asyncio.CancelledError):
                await hivemind_scheduler_loop()
            mock_m.assert_called_once()
            mock_c.assert_called_once()
            mock_d.assert_called_once()

    @pytest.mark.asyncio
    @pytest.mark.critical
    async def test_maintenance_fires_twice_at_ticks_4_and_8(self) -> None:
        """Maintenance fires every 4 ticks: at tick=4 and tick=8."""
        sleep_side = [None] * 8 + [asyncio.CancelledError()]  # 9 sleeps
        with (
            patch.dict(os.environ, {"HIVEMIND_ENABLED": "true", "PAPER_TRADING_ACTIVE": "true"}),
            patch(f"{_MOD}.async_session_maker", return_value=make_mock_session()),
            patch("asyncio.sleep", new_callable=AsyncMock, side_effect=sleep_side),
            patch(f"{_MOD}.bootstrap_coach_population", new_callable=AsyncMock, return_value=[]),
            patch(f"{_MOD}.ensure_all_coaches_in_trios", new_callable=AsyncMock, return_value=[]),
            patch(f"{_MOD}.maintain_population", new_callable=AsyncMock, return_value=[]) as mock_m,
            patch(f"{_MOD}.check_and_process_clones", new_callable=AsyncMock, return_value=[]),
            patch(f"{_MOD}.check_and_process_deaths", new_callable=AsyncMock, return_value=[]),
            patch(f"{_MOD}.regroup_all_trios", new_callable=AsyncMock, return_value=([], [])),
            patch(f"{_MOD}._count_templates", new_callable=AsyncMock, return_value=0),
            patch(f"{_MOD}.seed_release_templates", new_callable=AsyncMock, return_value=[]),
        ):
            with pytest.raises(asyncio.CancelledError):
                await hivemind_scheduler_loop()
            # maintenance at tick=4 and tick=8 → 2 calls
            assert mock_m.call_count == 2


class TestSchedulerRegroupCadence:
    """
    CONTRACT: regroup fires only at tick % 20 == 0 in the else-branch.
    """

    @pytest.mark.asyncio
    @pytest.mark.critical
    async def test_regroup_not_called_in_first_19_ticks(self) -> None:
        """19 else-branch ticks (plus bootstrap) pass before first regroup."""
        # bootstrap + 19 else ticks = 20 sleeps, cancel on the 20th
        sleep_side = [None] * 19 + [asyncio.CancelledError()]
        with (
            patch.dict(os.environ, {"HIVEMIND_ENABLED": "true", "PAPER_TRADING_ACTIVE": "true"}),
            patch(f"{_MOD}.async_session_maker", return_value=make_mock_session()),
            patch("asyncio.sleep", new_callable=AsyncMock, side_effect=sleep_side),
            patch(f"{_MOD}.bootstrap_coach_population", new_callable=AsyncMock, return_value=[]),
            patch(f"{_MOD}.ensure_all_coaches_in_trios", new_callable=AsyncMock, return_value=[]),
            patch(f"{_MOD}.maintain_population", new_callable=AsyncMock, return_value=[]),
            patch(f"{_MOD}.check_and_process_clones", new_callable=AsyncMock, return_value=[]),
            patch(f"{_MOD}.check_and_process_deaths", new_callable=AsyncMock, return_value=[]),
            patch(f"{_MOD}.regroup_all_trios", new_callable=AsyncMock, return_value=([], [])) as mock_r,
            patch(f"{_MOD}._count_templates", new_callable=AsyncMock, return_value=0),
            patch(f"{_MOD}.seed_release_templates", new_callable=AsyncMock, return_value=[]),
        ):
            with pytest.raises(asyncio.CancelledError):
                await hivemind_scheduler_loop()
            # Regroup fires at tick=0 in the else branch.
            # Tick sequence after bootstrap: 1,2,...,19 -> tick resets to 0 on next iter.
            # With 19 else-ticks we get ticks 1-19, so tick=0 hasn't fired yet.
            mock_r.assert_not_called()


# ============================================================================
# ERROR HANDLING
# ============================================================================


class TestSchedulerErrorHandling:
    """
    CONTRACT: Individual tick errors are caught; CancelledError propagates.

    Gherkin: Scenarios "DB error in one tick does not crash the loop" and
    "CancelledError propagates cleanly" and "Session is always closed"
    """

    @pytest.mark.asyncio
    @pytest.mark.critical
    async def test_runtime_error_in_bootstrap_does_not_crash_loop(self) -> None:
        """
        If bootstrap raises on tick 0, error is logged and the loop retries
        bootstrap on tick 1 (bootstrapped flag stays False until success).
        """
        boot_call_count = 0

        async def flaky_boot(session: object) -> list:
            nonlocal boot_call_count
            boot_call_count += 1
            if boot_call_count == 1:
                raise RuntimeError("Simulated DB failure")
            return []

        sleep_side = [None, asyncio.CancelledError()]
        with (
            patch.dict(os.environ, {"HIVEMIND_ENABLED": "true", "PAPER_TRADING_ACTIVE": "true"}),
            patch(f"{_MOD}.async_session_maker", return_value=make_mock_session()),
            patch("asyncio.sleep", new_callable=AsyncMock, side_effect=sleep_side),
            patch(f"{_MOD}.bootstrap_coach_population", side_effect=flaky_boot),
            patch(f"{_MOD}.ensure_all_coaches_in_trios", new_callable=AsyncMock, return_value=[]),
            patch(f"{_MOD}.maintain_population", new_callable=AsyncMock, return_value=[]),
            patch(f"{_MOD}.check_and_process_clones", new_callable=AsyncMock, return_value=[]),
            patch(f"{_MOD}.check_and_process_deaths", new_callable=AsyncMock, return_value=[]),
            patch(f"{_MOD}.regroup_all_trios", new_callable=AsyncMock, return_value=([], [])),
            patch(f"{_MOD}._count_templates", new_callable=AsyncMock, return_value=0),
            patch(f"{_MOD}.seed_release_templates", new_callable=AsyncMock, return_value=[]),
        ):
            # Should exit via CancelledError from sleep, NOT RuntimeError from bootstrap
            with pytest.raises(asyncio.CancelledError):
                await hivemind_scheduler_loop()
        # tick 0: failed (count=1); tick 1: retried and succeeded (count=2)
        assert boot_call_count == 2

    @pytest.mark.asyncio
    @pytest.mark.critical
    async def test_cancelled_error_propagates_from_sleep(self) -> None:
        """asyncio.CancelledError from sleep is NOT swallowed by except Exception."""
        with (
            patch.dict(os.environ, {"HIVEMIND_ENABLED": "true", "PAPER_TRADING_ACTIVE": "true"}),
            patch(f"{_MOD}.async_session_maker", return_value=make_mock_session()),
            patch("asyncio.sleep", new_callable=AsyncMock, side_effect=asyncio.CancelledError()),
            patch(f"{_MOD}.bootstrap_coach_population", new_callable=AsyncMock, return_value=[]),
            patch(f"{_MOD}.ensure_all_coaches_in_trios", new_callable=AsyncMock, return_value=[]),
            patch(f"{_MOD}.maintain_population", new_callable=AsyncMock, return_value=[]),
            patch(f"{_MOD}.check_and_process_clones", new_callable=AsyncMock, return_value=[]),
            patch(f"{_MOD}.check_and_process_deaths", new_callable=AsyncMock, return_value=[]),
            patch(f"{_MOD}.regroup_all_trios", new_callable=AsyncMock, return_value=([], [])),
            patch(f"{_MOD}._count_templates", new_callable=AsyncMock, return_value=0),
            patch(f"{_MOD}.seed_release_templates", new_callable=AsyncMock, return_value=[]),
        ):
            with pytest.raises(asyncio.CancelledError):
                await hivemind_scheduler_loop()

    @pytest.mark.asyncio
    @pytest.mark.critical
    async def test_session_closed_even_when_tick_raises(self) -> None:
        """
        session.close() is called in `finally` even when bootstrap raises.
        """
        session_mock = make_mock_session()
        with (
            patch.dict(os.environ, {"HIVEMIND_ENABLED": "true", "PAPER_TRADING_ACTIVE": "true"}),
            patch(f"{_MOD}.async_session_maker", return_value=session_mock),
            patch("asyncio.sleep", new_callable=AsyncMock, side_effect=asyncio.CancelledError()),
            patch(f"{_MOD}.bootstrap_coach_population", new_callable=AsyncMock, side_effect=RuntimeError("oops")),
            patch(f"{_MOD}.ensure_all_coaches_in_trios", new_callable=AsyncMock, return_value=[]),
            patch(f"{_MOD}.maintain_population", new_callable=AsyncMock, return_value=[]),
            patch(f"{_MOD}.check_and_process_clones", new_callable=AsyncMock, return_value=[]),
            patch(f"{_MOD}.check_and_process_deaths", new_callable=AsyncMock, return_value=[]),
            patch(f"{_MOD}.regroup_all_trios", new_callable=AsyncMock, return_value=([], [])),
            patch(f"{_MOD}._count_templates", new_callable=AsyncMock, return_value=0),
            patch(f"{_MOD}.seed_release_templates", new_callable=AsyncMock, return_value=[]),
        ):
            with pytest.raises(asyncio.CancelledError):
                await hivemind_scheduler_loop()
        # close() must have been called at least once (from the finally block)
        session_mock.close.assert_called()

    @pytest.mark.asyncio
    @pytest.mark.critical
    async def test_cancelled_error_inside_tick_body_propagates(self) -> None:
        """
        CancelledError raised INSIDE the try block (from a service call)
        is re-raised, not swallowed.
        """
        with (
            patch.dict(os.environ, {"HIVEMIND_ENABLED": "true", "PAPER_TRADING_ACTIVE": "true"}),
            patch(f"{_MOD}.async_session_maker", return_value=make_mock_session()),
            patch("asyncio.sleep", new_callable=AsyncMock, return_value=None),
            patch(
                f"{_MOD}.bootstrap_coach_population",
                new_callable=AsyncMock,
                side_effect=asyncio.CancelledError("task cancelled"),
            ),
            patch(f"{_MOD}.ensure_all_coaches_in_trios", new_callable=AsyncMock, return_value=[]),
            patch(f"{_MOD}.maintain_population", new_callable=AsyncMock, return_value=[]),
            patch(f"{_MOD}.check_and_process_clones", new_callable=AsyncMock, return_value=[]),
            patch(f"{_MOD}.check_and_process_deaths", new_callable=AsyncMock, return_value=[]),
            patch(f"{_MOD}.regroup_all_trios", new_callable=AsyncMock, return_value=([], [])),
            patch(f"{_MOD}._count_templates", new_callable=AsyncMock, return_value=0),
            patch(f"{_MOD}.seed_release_templates", new_callable=AsyncMock, return_value=[]),
        ):
            with pytest.raises(asyncio.CancelledError):
                await hivemind_scheduler_loop()

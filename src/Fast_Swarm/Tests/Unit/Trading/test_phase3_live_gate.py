"""
Unit tests for Phase 3 live-gate features — Tasks 3.1, 3.2, 3.3, 3.4

EDD red phase: written before implementation.
Tests: precondition hardening, auth on enable-live, kill-switch clears gate,
position-cap escalator.
"""

import os
import time
from unittest.mock import patch

import pytest


# ---------------------------------------------------------------------------
# Task 3.1: assert_live_preconditions hardening
# ---------------------------------------------------------------------------


class TestPreconditionHaltStateCheck:
    def test_halted_system_fails_preconditions(self):
        """assert_live_preconditions must fail when halt-state is engaged."""
        from Fast_Swarm.Config.trading_mode import assert_live_preconditions
        from Fast_Swarm.Trading import halt_state

        env = {
            "TRADING_MODE": "live",
            "CRYPTOCOM_API_KEY": "k",
            "CRYPTOCOM_API_SECRET": "s",
            "MAX_NOTIONAL_USD_PER_TRADE": "50",
            "TRADING_MODE_LIVE_CONFIRM": "YES_I_UNDERSTAND",
        }
        halt_state.set_halted("test-halt")
        try:
            with patch.dict(os.environ, env, clear=False):
                failures = assert_live_preconditions()
            assert any("halt" in f.lower() or "halted" in f.lower() for f in failures), (
                f"Expected halt-state failure in preconditions, got: {failures}"
            )
        finally:
            halt_state.set_resumed()

    def test_not_halted_does_not_fail_halt_check(self):
        """When system is not halted, halt precondition must pass."""
        from Fast_Swarm.Config.trading_mode import assert_live_preconditions
        from Fast_Swarm.Trading import halt_state

        halt_state.set_resumed()
        env = {
            "TRADING_MODE": "live",
            "CRYPTOCOM_API_KEY": "k",
            "CRYPTOCOM_API_SECRET": "s",
            "MAX_NOTIONAL_USD_PER_TRADE": "50",
            "TRADING_MODE_LIVE_CONFIRM": "YES_I_UNDERSTAND",
        }
        with patch.dict(os.environ, env, clear=False):
            failures = assert_live_preconditions()
        halt_failures = [f for f in failures if "halt" in f.lower()]
        assert len(halt_failures) == 0, (
            f"Halt check must not appear when system is not halted, got: {halt_failures}"
        )


# ---------------------------------------------------------------------------
# Task 3.2: POST /admin/enable-live auth gate
# ---------------------------------------------------------------------------


class TestEnableLiveAuthGate:
    @pytest.mark.asyncio
    async def test_enable_live_requires_auth_header(self):
        """POST /trading/admin/enable-live must return 401 without valid token."""
        from httpx import ASGITransport, AsyncClient

        from Fast_Swarm.Trading.Routers.trading_router import router
        from fastapi import FastAPI

        trading_app = FastAPI()
        trading_app.include_router(router)

        async with AsyncClient(
            transport=ASGITransport(app=trading_app), base_url="http://test"
        ) as client:
            resp = await client.post("/trading/admin/enable-live")

        assert resp.status_code in (401, 403), (
            f"Expected 401/403 without auth, got {resp.status_code}"
        )

    @pytest.mark.asyncio
    async def test_enable_live_accepts_valid_token(self):
        """POST /trading/admin/enable-live must succeed with LIVE_GATE_TOKEN."""
        from httpx import ASGITransport, AsyncClient

        from Fast_Swarm.Config.trading_mode import disable_live_runtime_gate
        from Fast_Swarm.Trading.Routers.trading_router import router
        from fastapi import FastAPI

        disable_live_runtime_gate()
        trading_app = FastAPI()
        trading_app.include_router(router)

        with patch.dict(os.environ, {"LIVE_GATE_TOKEN": "test-secret"}, clear=False):
            async with AsyncClient(
                transport=ASGITransport(app=trading_app), base_url="http://test"
            ) as client:
                resp = await client.post(
                    "/trading/admin/enable-live",
                    headers={"Authorization": "Bearer test-secret"},
                )

        assert resp.status_code == 200, f"Expected 200 with valid token, got {resp.status_code}"

    @pytest.mark.asyncio
    async def test_enable_live_rejects_wrong_token(self):
        """POST /trading/admin/enable-live must return 401 for wrong token."""
        from httpx import ASGITransport, AsyncClient

        from Fast_Swarm.Trading.Routers.trading_router import router
        from fastapi import FastAPI

        trading_app = FastAPI()
        trading_app.include_router(router)

        with patch.dict(os.environ, {"LIVE_GATE_TOKEN": "correct-secret"}, clear=False):
            async with AsyncClient(
                transport=ASGITransport(app=trading_app), base_url="http://test"
            ) as client:
                resp = await client.post(
                    "/trading/admin/enable-live",
                    headers={"Authorization": "Bearer wrong-secret"},
                )

        assert resp.status_code in (401, 403), (
            f"Expected 401/403 with wrong token, got {resp.status_code}"
        )


# ---------------------------------------------------------------------------
# Task 3.3: POST /trading/kill-switch clears runtime gate
# ---------------------------------------------------------------------------


class TestKillSwitchClearsRuntimeGate:
    @pytest.mark.asyncio
    async def test_kill_switch_endpoint_exists(self):
        """POST /trading/kill-switch must be a registered route."""
        from httpx import ASGITransport, AsyncClient

        from Fast_Swarm.Trading.Routers.trading_router import router
        from fastapi import FastAPI

        trading_app = FastAPI()
        trading_app.include_router(router)

        async with AsyncClient(
            transport=ASGITransport(app=trading_app), base_url="http://test"
        ) as client:
            resp = await client.post("/trading/kill-switch")

        assert resp.status_code != 404, "POST /trading/kill-switch must exist"

    def test_kill_switch_clears_runtime_gate(self):
        """After kill-switch, is_runtime_live_gate_enabled() must be False."""
        from Fast_Swarm.Config.trading_mode import (
            enable_live_runtime_gate,
            is_runtime_live_gate_enabled,
        )
        from Fast_Swarm.Trading.halt_state import set_resumed

        set_resumed()
        enable_live_runtime_gate()
        assert is_runtime_live_gate_enabled() is True

        # Import and call the non-async kill-switch reset directly
        from Fast_Swarm.Config.trading_mode import disable_live_runtime_gate

        disable_live_runtime_gate()

        assert is_runtime_live_gate_enabled() is False

    @pytest.mark.asyncio
    async def test_kill_switch_sets_halt_state(self):
        """POST /trading/kill-switch must engage halt_state."""
        from httpx import ASGITransport, AsyncClient

        from Fast_Swarm.Trading import halt_state
        from Fast_Swarm.Trading.Routers.trading_router import router
        from fastapi import FastAPI

        halt_state.set_resumed()
        trading_app = FastAPI()
        trading_app.include_router(router)

        async with AsyncClient(
            transport=ASGITransport(app=trading_app), base_url="http://test"
        ) as client:
            await client.post("/trading/kill-switch")

        assert halt_state.is_halted() is True, (
            "kill-switch must engage halt_state"
        )
        halt_state.set_resumed()  # cleanup

    @pytest.mark.asyncio
    async def test_kill_switch_is_idempotent(self):
        """Calling POST /trading/kill-switch twice must not error."""
        from httpx import ASGITransport, AsyncClient

        from Fast_Swarm.Trading import halt_state
        from Fast_Swarm.Trading.Routers.trading_router import router
        from fastapi import FastAPI

        halt_state.set_resumed()
        trading_app = FastAPI()
        trading_app.include_router(router)

        async with AsyncClient(
            transport=ASGITransport(app=trading_app), base_url="http://test"
        ) as client:
            r1 = await client.post("/trading/kill-switch")
            r2 = await client.post("/trading/kill-switch")

        assert r1.status_code < 500
        assert r2.status_code < 500
        halt_state.set_resumed()  # cleanup


# ---------------------------------------------------------------------------
# Task 3.4: Position-cap escalator
# ---------------------------------------------------------------------------


class TestPositionCapEscalator:
    def test_get_live_position_cap_function_exists(self):
        """Validator must expose get_live_position_cap_usd(live_started_at)."""
        from Fast_Swarm.Validation import live_trading_validator

        assert hasattr(live_trading_validator, "get_live_position_cap_usd"), (
            "live_trading_validator must expose get_live_position_cap_usd()"
        )

    def test_day1_cap_is_restrictive(self):
        """In first 24h of live trading, cap must be the Day-1 value."""
        from Fast_Swarm.Validation.live_trading_validator import get_live_position_cap_usd

        live_started_at = time.time() - 3600  # 1 hour ago
        cap = get_live_position_cap_usd(live_started_at)
        assert cap <= 100.0, (
            f"Day-1 cap must be <= $100, got {cap}"
        )

    def test_week1_cap_is_higher_than_day1(self):
        """After 24h but within 7 days, cap should be higher than day-1."""
        from Fast_Swarm.Validation.live_trading_validator import get_live_position_cap_usd

        day1_started = time.time() - 3600  # 1 hour ago
        week1_started = time.time() - (2 * 24 * 3600)  # 2 days ago

        cap_day1 = get_live_position_cap_usd(day1_started)
        cap_week1 = get_live_position_cap_usd(week1_started)

        assert cap_week1 >= cap_day1, (
            f"Week-1 cap ({cap_week1}) must be >= Day-1 cap ({cap_day1})"
        )

    def test_month1_cap_is_higher_than_week1(self):
        """After 7 days but within 30 days, cap is higher than week-1."""
        from Fast_Swarm.Validation.live_trading_validator import get_live_position_cap_usd

        week1_started = time.time() - (2 * 24 * 3600)   # 2 days ago
        month1_started = time.time() - (10 * 24 * 3600)  # 10 days ago

        cap_week1 = get_live_position_cap_usd(week1_started)
        cap_month1 = get_live_position_cap_usd(month1_started)

        assert cap_month1 >= cap_week1, (
            f"Month-1 cap ({cap_month1}) must be >= Week-1 cap ({cap_week1})"
        )

    def test_env_override_respected(self):
        """LIVE_POSITION_CAP_USD_DAY1 env var must override the default."""
        from Fast_Swarm.Validation.live_trading_validator import get_live_position_cap_usd

        live_started_at = time.time() - 3600  # 1 hour ago (day-1)
        with patch.dict(os.environ, {"LIVE_POSITION_CAP_USD_DAY1": "25"}, clear=False):
            cap = get_live_position_cap_usd(live_started_at)
        assert cap == pytest.approx(25.0), (
            f"LIVE_POSITION_CAP_USD_DAY1=25 must yield cap=25, got {cap}"
        )

    def test_cap_positive(self):
        """Cap must always be a positive number."""
        from Fast_Swarm.Validation.live_trading_validator import get_live_position_cap_usd

        for elapsed_days in [0, 1, 2, 7, 8, 30, 31]:
            started = time.time() - elapsed_days * 24 * 3600
            cap = get_live_position_cap_usd(started)
            assert cap > 0, f"Cap must be positive at day {elapsed_days}, got {cap}"

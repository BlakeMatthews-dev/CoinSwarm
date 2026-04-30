"""
Wave 4.2 -- API Auth Middleware Tests

CONTRACT: verify_api_key must:
  1. Reject requests when COINSWARM_API_KEY env var is not set (503)
  2. Reject requests with wrong API key (401)
  3. Accept requests with correct API key (200)
"""

import os
from unittest.mock import patch

import pytest
from fastapi import HTTPException

from Fast_Swarm.Dependencies.auth import verify_api_key


class TestVerifyApiKey:
    """CONTRACT: Auth gate protects all router endpoints."""

    def test_correct_key_passes(self):
        with patch.dict(os.environ, {"COINSWARM_API_KEY": "test-secret-123"}):
            from Fast_Swarm.Dependencies import auth as auth_mod

            auth_mod._API_KEY = "test-secret-123"
            result = verify_api_key(x_api_key="test-secret-123")
            assert result == "test-secret-123"

    def test_wrong_key_rejected_401(self):
        with patch.dict(os.environ, {"COINSWARM_API_KEY": "correct-key"}):
            from Fast_Swarm.Dependencies import auth as auth_mod

            auth_mod._API_KEY = "correct-key"
            with pytest.raises(HTTPException) as exc_info:
                verify_api_key(x_api_key="wrong-key")
            assert exc_info.value.status_code == 401

    def test_empty_server_key_rejected_503(self):
        with patch.dict(os.environ, {"COINSWARM_API_KEY": ""}):
            from Fast_Swarm.Dependencies import auth as auth_mod

            auth_mod._API_KEY = ""
            with pytest.raises(HTTPException) as exc_info:
                verify_api_key(x_api_key="any-key")
            assert exc_info.value.status_code == 503

    def test_unconfigured_server_rejected(self):
        with patch.dict(os.environ, {}, clear=False):
            if "COINSWARM_API_KEY" in os.environ:
                del os.environ["COINSWARM_API_KEY"]
            from Fast_Swarm.Dependencies import auth as auth_mod

            auth_mod._API_KEY = ""
            with pytest.raises(HTTPException) as exc_info:
                verify_api_key(x_api_key="any-key")
            assert exc_info.value.status_code == 503

    def test_empty_key_header_vs_configured_server(self):
        """Empty header key should be rejected even with configured server."""
        with patch.dict(os.environ, {"COINSWARM_API_KEY": "real-key"}):
            from Fast_Swarm.Dependencies import auth as auth_mod

            auth_mod._API_KEY = "real-key"
            with pytest.raises(HTTPException) as exc_info:
                verify_api_key(x_api_key="")
            assert exc_info.value.status_code == 401

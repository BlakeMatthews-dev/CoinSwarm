"""Regression tests for logging_config_postgres.ctx_exception().

These pin the fix made on 2026-04-06 for the bug that caused the
``base_ws._message_loop`` exception handler to self-crash with
``TypeError: ctx_exception() got an unexpected keyword argument 'exchange'``
every time a WebSocket message-loop exception fired.

If a future refactor reverts ``**extra`` forwarding, both tests will fail
loudly before the change can land.
"""

from Fast_Swarm.logging_config_postgres import ctx_exception


def test_ctx_exception_accepts_arbitrary_kwargs():
    """Domain-specific kwargs (the actual bug) must be forwarded to ctx()."""
    out = ctx_exception(
        ValueError("boom"),
        function_name="_message_loop",
        exchange="coinbase",
        reason="ws_drop",
        attempt=3,
    )
    assert out["error_type"] == "ValueError"
    assert out["error_msg"] == "boom"
    assert out["function_name"] == "_message_loop"
    assert out["exchange"] == "coinbase"
    assert out["reason"] == "ws_drop"
    assert out["attempt"] == 3


def test_ctx_exception_legacy_signature_still_works():
    """The original 4-arg call form must keep returning the same shape."""
    out = ctx_exception(
        RuntimeError("x"),
        function_name="f",
        operation="op",
        recovery="retry",
    )
    assert out["error_type"] == "RuntimeError"
    assert out["error_msg"] == "x"
    assert out["function_name"] == "f"
    assert out["operation"] == "op"
    assert out["recovery"] == "retry"


def test_ctx_exception_only_exception_arg():
    """Bare-minimum call form (just the exception) must still work."""
    out = ctx_exception(KeyError("missing"))
    assert out["error_type"] == "KeyError"
    # str(KeyError("missing")) == "'missing'"
    assert "missing" in out["error_msg"]

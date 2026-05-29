"""
Notification dispatcher for critical trading events.
Supports webhook, email (via conductor), and logging.
"""

import json
import logging
import os
from datetime import UTC, datetime
from typing import Any

import httpx

logger = logging.getLogger(__name__)

NOTIFICATION_WEBHOOK_URL = os.getenv("NOTIFICATION_WEBHOOK_URL", "")
NOTIFICATION_EMAIL = os.getenv("NOTIFICATION_EMAIL", "")
NOTIFICATIONS_ENABLED = os.getenv("NOTIFICATIONS_ENABLED", "0") == "1"


async def notify_critical(event_type: str, message: str, details: dict[str, Any] | None = None):
    """Send a critical notification via all configured channels."""
    payload = {
        "event_type": event_type,
        "message": message,
        "details": details or {},
        "timestamp": datetime.now(UTC).isoformat(),
        "source": "coinswarm",
    }

    logger.critical(f"[NOTIFICATION] {event_type}: {message}")

    if not NOTIFICATIONS_ENABLED:
        return

    if NOTIFICATION_WEBHOOK_URL:
        try:
            async with httpx.AsyncClient(timeout=10) as client:
                await client.post(NOTIFICATION_WEBHOOK_URL, json=payload)
        except Exception as e:
            logger.error(f"Webhook notification failed: {e}")

    try:
        from Fast_Swarm.Database import async_session_maker
        session = async_session_maker()
        try:
            from sqlalchemy import text
            await session.execute(
                text("""
                    INSERT INTO notification_log (event_type, message, details, created_at)
                    VALUES (:event_type, :message, :details::jsonb, NOW())
                """),
                {"event_type": event_type, "message": message, "details": json.dumps(payload)}
            )
            await session.commit()
        finally:
            await session.close()
    except Exception as e:
        logger.error("Failed to log critical notification to DB: %s", e)


async def notify_warning(event_type: str, message: str, details: dict[str, Any] | None = None):
    """Send a warning-level notification."""
    logger.warning(f"[NOTIFICATION] {event_type}: {message}")
    if NOTIFICATIONS_ENABLED and NOTIFICATION_WEBHOOK_URL:
        payload = {
            "event_type": event_type,
            "message": message,
            "details": details or {},
            "timestamp": datetime.now(UTC).isoformat(),
            "severity": "warning",
            "source": "coinswarm",
        }
        try:
            async with httpx.AsyncClient(timeout=10) as client:
                await client.post(NOTIFICATION_WEBHOOK_URL, json=payload)
        except Exception:
            pass

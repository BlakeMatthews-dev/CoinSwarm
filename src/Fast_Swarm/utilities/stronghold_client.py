"""
Client for calling Stronghold's Ranger Elite agent to fetch web pages.

DR 2026-04-09: CoinSwarm's channel #2 scrapers need to fetch pages from
Cloudflare-protected sites (Investopedia, BabyPips, TradingView). The
Stronghold platform hosts Ranger Elite, an agent with access to a
Camoufox-powered browser_fetch tool that defeats anti-bot WAFs.

This client calls Stronghold's streaming request endpoint, specifying
`ranger-elite` as the agent and `browser_fetch` as the intent hint, then
parses the SSE stream for the final result containing the fetched HTML.

Env vars:
  STRONGHOLD_URL   - Stronghold API base (default: http://10.10.42.31:30100)
  STRONGHOLD_TOKEN - Bearer token for the coinswarm-svc service account
"""

from __future__ import annotations

import json
import os
from typing import Any

try:
    import httpx
    HAS_HTTPX = True
except ImportError:
    HAS_HTTPX = False

STRONGHOLD_URL = os.getenv("STRONGHOLD_URL", "http://10.10.42.31:30100")
STRONGHOLD_TOKEN = os.getenv("STRONGHOLD_TOKEN", "")
STRONGHOLD_TIMEOUT_SECONDS = 60.0


class StrongholdClient:
    """Fetch web pages via Stronghold's Ranger Elite agent."""

    async def fetch(self, url: str) -> tuple[str, int]:
        """
        Fetch a URL via Ranger Elite's browser_fetch tool.

        Returns (html, http_status). On any failure returns ("", 0).
        """
        if not HAS_HTTPX:
            return "", 0
        if not STRONGHOLD_TOKEN:
            print("[StrongholdClient] STRONGHOLD_TOKEN not set")
            return "", 0

        body = {
            "agent_name": "ranger-elite",
            "goal": f"Use browser_fetch to retrieve the full HTML of this page: {url}",
            "intent_hint": "browser_fetch",
        }

        try:
            async with httpx.AsyncClient(timeout=STRONGHOLD_TIMEOUT_SECONDS) as client:
                async with client.stream(
                    "POST",
                    f"{STRONGHOLD_URL}/v1/stronghold/request/stream",
                    json=body,
                    headers={
                        "Authorization": f"Bearer {STRONGHOLD_TOKEN}",
                        "Content-Type": "application/json",
                    },
                ) as resp:
                    if resp.status_code == 403:
                        print(f"[StrongholdClient] 403 — not authorized for ranger-elite")
                        return "", 403
                    if resp.status_code != 200:
                        print(f"[StrongholdClient] HTTP {resp.status_code}")
                        return "", resp.status_code

                    # Parse SSE stream for the "done" event.
                    result_data: dict[str, Any] = {}
                    async for line in resp.aiter_lines():
                        if not line.startswith("data: "):
                            continue
                        try:
                            event = json.loads(line[6:])
                        except json.JSONDecodeError:
                            continue
                        if event.get("type") == "done":
                            # The content field contains the agent's response.
                            # For browser_fetch, the tool result is in the content
                            # as a JSON string with {url, status, html, engine}.
                            content = event.get("content", "")
                            result_data = _extract_fetch_result(content)
                            break
                        elif event.get("type") == "error":
                            print(f"[StrongholdClient] Error: {event.get('message')}")
                            return "", 0

        except httpx.ConnectError as e:
            print(f"[StrongholdClient] Stronghold unreachable: {e}")
            return "", 0
        except Exception as e:
            print(f"[StrongholdClient] Error: {e}")
            return "", 0

        html = result_data.get("html", "")
        status = result_data.get("status", 0)
        return html, int(status) if status else 0


def _extract_fetch_result(content: str) -> dict[str, Any]:
    """
    Try to extract the browser_fetch JSON from the agent's response content.

    The agent may wrap the JSON in prose. Try JSON-first, then scan for
    the first {url:..., status:..., html:...} object in the text.
    """
    content = content.strip()

    # Direct JSON
    try:
        data = json.loads(content)
        if isinstance(data, dict) and "html" in data:
            return data
    except json.JSONDecodeError:
        pass

    # Scan for embedded JSON object
    start = content.find('{"')
    if start >= 0:
        depth = 0
        for i in range(start, len(content)):
            if content[i] == "{":
                depth += 1
            elif content[i] == "}":
                depth -= 1
                if depth == 0:
                    try:
                        data = json.loads(content[start:i + 1])
                        if isinstance(data, dict) and "html" in data:
                            return data
                    except json.JSONDecodeError:
                        pass
                    break

    return {}

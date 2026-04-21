"""
Tiny standalone LLM caller for use by discovery channels.

DR 2026-04-09: channel #2 (web TA scraping) needs the same Conductor →
Ollama fallback chain that channel #1 uses internally, but channel #1's
implementation is private to its service class. Rather than risk breaking
channel #1 by refactoring, this module provides an independent module-level
async caller that uses the same env vars (CONDUCTOR_URL, CONDUCTOR_KEY,
OLLAMA_URL, OLLAMA_MODEL, LLM_PROVIDER). Duplication is small (~60 lines)
and the isolation is worth it.
"""

from __future__ import annotations

import os

try:
    import httpx

    HAS_HTTPX = True
except ImportError:
    HAS_HTTPX = False

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://host.docker.internal:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5-coder:32b")

LLM_TIMEOUT_SECONDS = 120.0


async def call_llm(prompt: str) -> str | None:
    """
    Call Ollama directly. DR 2026-04-09: Conductor is unreachable from
    coinswarm-app-1's network and the user prefers running everything on
    the in-house P40 (now power-limited to 125W). Skip the Conductor
    fallback chain entirely; if Ollama is down, return None and let the
    extractor regex fallback take over.
    """
    if not HAS_HTTPX:
        return None
    return await _call_ollama(prompt)


async def _call_ollama(prompt: str) -> str | None:
    try:
        async with httpx.AsyncClient(timeout=LLM_TIMEOUT_SECONDS) as client:
            r = await client.post(
                f"{OLLAMA_URL}/api/generate",
                json={
                    "model": OLLAMA_MODEL,
                    "prompt": prompt,
                    "stream": False,
                    "options": {"temperature": 0.2, "num_predict": 1500},
                },
            )
            if r.status_code != 200:
                print(f"[llm_client] Ollama HTTP {r.status_code}")
                return None
            return r.json().get("response", "") or None
    except Exception as e:
        print(f"[llm_client] Ollama error: {e}")
        return None

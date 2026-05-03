import os

from fastapi import Header, HTTPException

_API_KEY = os.environ.get("COINSWARM_API_KEY", "")


def verify_api_key(x_api_key: str = Header(..., alias="X-API-Key")) -> str:
    if not _API_KEY:
        raise HTTPException(
            status_code=503,
            detail="Server not configured: COINSWARM_API_KEY env var is not set",
        )
    if x_api_key != _API_KEY:
        raise HTTPException(status_code=401, detail="Invalid API key")
    return x_api_key

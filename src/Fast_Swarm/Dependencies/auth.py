import os

from fastapi import Header, HTTPException


def verify_api_key(x_api_key: str = Header(..., alias="X-API-Key")) -> str:
    if x_api_key != os.environ.get("COINSWARM_API_KEY", ""):
        raise HTTPException(status_code=401, detail="Invalid API key")
    return x_api_key

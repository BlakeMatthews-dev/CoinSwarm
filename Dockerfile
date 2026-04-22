FROM python:3.12-slim

WORKDIR /app

# System deps for psycopg (libpq), Pillow, and build tools
RUN apt-get update && apt-get install -y --no-install-recommends \
    libpq-dev gcc g++ && \
    rm -rf /var/lib/apt/lists/*

# Install Python dependencies
# Core: FastAPI + uvicorn + psycopg3 + SQLModel + async DB
# Data: numpy, pandas, polars, yfinance, ccxt
# Web: httpx, aiohttp, websockets, requests
# Other: pillow, pyyaml, quantstats, python-dotenv, hypothesis (tests)
RUN pip install --no-cache-dir \
    fastapi uvicorn[standard] \
    sqlmodel "sqlalchemy[asyncio]" "psycopg[binary]" \
    python-dotenv httpx aiohttp websockets requests \
    pydantic numpy pandas polars \
    yfinance ccxt quantstats \
    pillow pyyaml python-multipart \
    beautifulsoup4 \
    hypothesis pytest pytest-asyncio

# Optional: Playwright for the TradingView scraper (channel #2). Off by
# default to keep image size down (~500MB chromium). Opt in with:
#   docker build --build-arg INSTALL_PLAYWRIGHT=1 .
ARG INSTALL_PLAYWRIGHT=0
RUN if [ "$INSTALL_PLAYWRIGHT" = "1" ]; then \
        pip install --no-cache-dir playwright && \
        playwright install --with-deps chromium; \
    fi

# Copy the full repo (the .dockerignore excludes the dead top-level mirror tree
# and _archive/ so neither gets baked into the image)
COPY . .

# Canonical package lives in src/Fast_Swarm. The legacy /app entry that used
# to point at the dead top-level mirror is gone — leaving it would let any
# accidentally reintroduced top-level package shadow the canonical one.
ENV PYTHONPATH=/app/src

EXPOSE 8080

CMD ["uvicorn", "Fast_Swarm.Main:app", "--host", "0.0.0.0", "--port", "8080", "--loop", "asyncio"]

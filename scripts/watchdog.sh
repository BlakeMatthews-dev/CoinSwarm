#!/bin/bash
# CoinSwarm Dead Man's Switch Watchdog
# Run via cron every 1 minute:
# * * * * * /path/to/watchdog.sh
#
# If the health endpoint is unreachable for 2 consecutive checks,
# triggers the global kill switch to close all positions.

HEALTH_URL="${HEALTH_URL:-http://localhost:8080/health}"
PANIC_URL="${PANIC_URL:-http://localhost:8080/trading/panic}"
STATE_FILE="/tmp/coinswarm-watchdog-state"
MAX_FAILURES=2

failures=0
if [ -f "$STATE_FILE" ]; then
    failures=$(cat "$STATE_FILE")
fi

if curl -sf --max-time 5 "$HEALTH_URL" > /dev/null 2>&1; then
    echo 0 > "$STATE_FILE"
    exit 0
fi

failures=$((failures + 1))
echo "$failures" > "$STATE_FILE"

if [ "$failures" -ge "$MAX_FAILURES" ]; then
    echo "[WATCHDOG] Health check failed $failures times. Triggering kill switch..."
    curl -sf --max-time 10 -X POST "$PANIC_URL" || echo "[WATCHDOG] Kill switch call failed!"
    echo 0 > "$STATE_FILE"
fi

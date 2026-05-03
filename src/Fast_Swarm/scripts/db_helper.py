"""
Shared database connection helper for scripts.

All scripts should use get_connection() instead of hardcoded credentials.
Credentials come from environment variables with dev defaults.
"""

import os

import psycopg2


def get_connection():
    """Get a PostgreSQL connection using env vars with dev defaults."""
    return psycopg2.connect(
        host=os.getenv("POSTGRES_HOST", "localhost"),
        port=int(os.getenv("POSTGRES_PORT", "5432")),
        dbname=os.getenv("POSTGRES_DB", "coinswarm"),
        user=os.getenv("POSTGRES_USER", "coinswarm"),
        password=os.getenv("POSTGRES_PASSWORD", "coinswarm_dev_2024"),
    )


def get_connection_params():
    """Get connection parameters as a dict (for functions that take **kwargs)."""
    return {
        "host": os.getenv("POSTGRES_HOST", "localhost"),
        "port": int(os.getenv("POSTGRES_PORT", "5432")),
        "dbname": os.getenv("POSTGRES_DB", "coinswarm"),
        "user": os.getenv("POSTGRES_USER", "coinswarm"),
        "password": os.getenv("POSTGRES_PASSWORD", "coinswarm_dev_2024"),
    }

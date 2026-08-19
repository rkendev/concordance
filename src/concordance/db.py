"""Database access for the probe.

Vectors travel as text literals rather than through a binary adapter so the
project needs no extra dependency; Postgres parses them with the vector input
function. Nine significant digits round-trips float32 exactly.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import numpy as np
import psycopg

from concordance import config


def vector_literal(vector: np.ndarray) -> str:
    return "[" + ",".join(f"{float(v):.9g}" for v in vector) + "]"


@contextmanager
def connect(autocommit: bool = True) -> Iterator[psycopg.Connection[Any]]:
    """Open a connection with the build-time settings pinned on the session.

    Each index build takes its own connection on purpose. pgvector seeds its
    level-assignment PRNG once per backend from OS entropy, so the connection
    boundary is the boundary of the randomness being measured.
    """
    conn = psycopg.connect(config.db_dsn(), autocommit=autocommit)
    try:
        with conn.cursor() as cur:
            cur.execute("SET max_parallel_maintenance_workers = 0")
            cur.execute("SET maintenance_work_mem = '512MB'")
            cur.execute("SET max_parallel_workers_per_gather = 0")
        yield conn
    finally:
        conn.close()


def server_versions() -> dict[str, str]:
    with connect() as conn, conn.cursor() as cur:
        cur.execute("SELECT version()")
        row = cur.fetchone()
        server = str(row[0]) if row else "unknown"
        cur.execute("SELECT extversion FROM pg_extension WHERE extname = 'vector'")
        row = cur.fetchone()
        extension = str(row[0]) if row else "absent"
    return {"postgres": server, "pgvector": extension}


def ensure_extension() -> None:
    with connect() as conn, conn.cursor() as cur:
        cur.execute("CREATE EXTENSION IF NOT EXISTS vector")

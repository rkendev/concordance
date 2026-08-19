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


def graph_fingerprint(index_name: str) -> dict[str, str]:
    """Hash an index's on-disk pages, so graph identity can be compared directly
    rather than inferred from query results.

    Two details matter. A CHECKPOINT has to run first: immediately after a build,
    pages still sit in shared buffers and the file on disk is incomplete, so
    hashing it returns a value that changes on the next read. And each page's
    first ten bytes hold pd_lsn and pd_checksum, which differ between builds
    whatever the graph looks like, so a second hash masks them. Agreement
    between builds on the masked hash is the structural claim; the full hash is
    reported alongside it.
    """
    import hashlib

    page = 8192
    chunk = page * 512
    full = hashlib.sha256()
    masked = hashlib.sha256()
    with connect() as conn, conn.cursor() as cur:
        cur.execute("CHECKPOINT")
        cur.execute("SELECT pg_relation_filepath(%s)", (index_name,))
        row = cur.fetchone()
        if row is None or row[0] is None:
            raise SystemExit(f"no file path for index {index_name}")
        path = str(row[0])
        cur.execute("SELECT size FROM pg_stat_file(%s)", (path,))
        row = cur.fetchone()
        size = int(row[0]) if row else 0

        offset = 0
        while offset < size:
            length = min(chunk, size - offset)
            cur.execute("SELECT pg_read_binary_file(%s, %s, %s)", (path, offset, length))
            row = cur.fetchone()
            if row is None:
                break
            data = bytes(row[0])
            full.update(data)
            for start in range(0, len(data), page):
                block = bytearray(data[start : start + page])
                block[0:10] = b"\x00" * 10
                masked.update(block)
            offset += length
    return {
        "index": index_name,
        "bytes": str(size),
        "sha256": full.hexdigest(),
        "sha256_header_masked": masked.hexdigest(),
    }

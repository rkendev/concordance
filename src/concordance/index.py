"""Build the index three times from one cache of vectors.

The whole point is that A, B and C differ in exactly one respect each:

  A  documents in ascending numeric id order
  B  identical order, identical settings, separate connection
  C  shuffled with a fixed seed, same settings

pgvector exposes no HNSW seed. CREATE INDEX accepts only m and ef_construction,
and level assignment draws from a PRNG that Postgres seeds per backend from OS
entropy. So B cannot be "the same build with a different seed"; it is the same
build repeated, which measures the variance that randomness produces on its own.
"""

from __future__ import annotations

import random
import sys
from typing import Any

import numpy as np
import psycopg

from concordance import config, db
from concordance.corpus import Document, read_corpus
from concordance.embed import load_cache
from concordance.metrics import doc_order_key


def insertion_order(build: str, doc_ids: list[str]) -> list[int]:
    """Row positions in the order they will be written to the heap.

    A serial HNSW build scans the heap in physical order, so this is the graph's
    insertion order and the only thing separating build C from build A.
    """
    if build in {"a", "b"}:
        return sorted(range(len(doc_ids)), key=lambda i: doc_order_key(doc_ids[i]))
    if build == "c":
        positions = sorted(range(len(doc_ids)), key=lambda i: doc_order_key(doc_ids[i]))
        random.Random(config.SHUFFLE_SEED).shuffle(positions)
        return positions
    raise ValueError(f"unknown build {build!r}")


def _create_table(conn: psycopg.Connection[Any], table: str) -> None:
    with conn.cursor() as cur:
        cur.execute(f"DROP TABLE IF EXISTS {table}")
        cur.execute(
            f"""
            CREATE TABLE {table} (
                id      text NOT NULL,
                body    text NOT NULL,
                embedding vector({config.EMBED_DIM}) NOT NULL,
                tsv     tsvector GENERATED ALWAYS AS (to_tsvector('english', body)) STORED
            )
            """
        )


def _load_rows(
    conn: psycopg.Connection[Any],
    table: str,
    documents: dict[str, Document],
    doc_ids: list[str],
    vectors: np.ndarray,
    order: list[int],
) -> None:
    total = len(order)
    with conn.cursor() as cur, cur.copy(f"COPY {table} (id, body, embedding) FROM STDIN") as copy:
        for written, position in enumerate(order, start=1):
            doc_id = doc_ids[position]
            copy.write_row((doc_id, documents[doc_id].text, db.vector_literal(vectors[position])))
            if written % 10_000 == 0 or written == total:
                print(f"  [{written}/{total}] rows copied", flush=True)


def _build_indexes(conn: psycopg.Connection[Any], table: str, build: str) -> list[str]:
    notices: list[str] = []
    conn.add_notice_handler(lambda diag: notices.append(diag.message_primary or ""))
    with conn.cursor() as cur:
        print(f"  building hnsw index for {build}", flush=True)
        cur.execute(
            f"CREATE INDEX {table}_hnsw ON {table} "
            f"USING hnsw (embedding vector_cosine_ops) "
            f"WITH (m = {config.HNSW_M}, ef_construction = {config.HNSW_EF_CONSTRUCTION})"
        )
        print(f"  building gin index for {build}", flush=True)
        cur.execute(f"CREATE INDEX {table}_gin ON {table} USING gin (tsv)")
    return notices


def build_one(
    build: str,
    documents: dict[str, Document],
    doc_ids: list[str],
    vectors: np.ndarray,
) -> None:
    """One build, one connection. The connection boundary is deliberate."""
    table = f"docs_{build}"
    order = insertion_order(build, doc_ids)
    print(f"\nbuild {build.upper()} -> {table}", flush=True)
    with db.connect() as conn:
        _create_table(conn, table)
        _load_rows(conn, table, documents, doc_ids, vectors, order)
        notices = _build_indexes(conn, table, build)

    spilled = [n for n in notices if "maintenance_work_mem" in n]
    if spilled:
        raise SystemExit(
            f"build {build} spilled out of maintenance_work_mem: {spilled}. "
            "A spill changes the graph, so the comparison would be measuring the "
            "spill. Raise maintenance_work_mem and rebuild all three."
        )
    with db.connect() as conn, conn.cursor() as cur:
        cur.execute(f"SELECT count(*) FROM {table}")
        row = cur.fetchone()
        count = int(row[0]) if row else 0
    if count != config.INDEXED_DOCS:
        raise SystemExit(f"{table} holds {count} rows, expected {config.INDEXED_DOCS}")
    print(f"  {table}: {count} rows indexed", flush=True)


def main() -> int:
    db.ensure_extension()
    versions = db.server_versions()
    print(f"postgres: {versions['postgres'].split(' on ')[0]}", flush=True)
    print(f"pgvector: {versions['pgvector']}", flush=True)
    print("pgvector exposes no HNSW seed; only m and ef_construction.", flush=True)

    corpus = read_corpus()
    documents = {d.doc_id: d for d in corpus.documents}
    doc_ids, vectors = load_cache()
    if len(doc_ids) != len(documents):
        raise SystemExit("embedding cache does not match the corpus; re-run make embed")

    for build in config.BUILDS:
        build_one(build, documents, doc_ids, vectors)

    # A and B must hold byte-identical heaps. If they do not, any difference
    # between them would be an ordering difference wearing a randomness costume.
    with db.connect() as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT (SELECT md5(string_agg(id, ',' ORDER BY ctid)) FROM docs_a) "
            "     = (SELECT md5(string_agg(id, ',' ORDER BY ctid)) FROM docs_b)"
        )
        row = cur.fetchone()
        if not (row and row[0]):
            raise SystemExit("docs_a and docs_b heap order differ; B is not a repeat of A")
        cur.execute(
            "SELECT (SELECT md5(string_agg(id, ',' ORDER BY ctid)) FROM docs_a) "
            "     = (SELECT md5(string_agg(id, ',' ORDER BY ctid)) FROM docs_c)"
        )
        row = cur.fetchone()
        if row and row[0]:
            raise SystemExit("docs_c heap order matches docs_a; the shuffle did nothing")
    print("\nheap order verified: A == B, C differs", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

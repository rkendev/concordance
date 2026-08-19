"""Retrieval: dense, lexical, and their fusion.

Both arms are re-sorted in Python before anything downstream sees them.
pgvector's comparator returns 0 on equal distances, so tie order otherwise falls
out of heap insertion order, and ts_rank ties are common. Neither is index
construction, and leaving them in would put noise into the very measurement the
probe exists to make.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import psycopg

from concordance import config, db
from concordance.corpus import read_qrels, read_queries
from concordance.metrics import doc_order_key, reciprocal_rank_fusion

QUERY_MATRIX_PATH = config.EMBED_DIR / "queries.npy"
QUERY_IDS_PATH = config.EMBED_DIR / "query_ids.json"

# The null control repeats build A against the same table. Anything it detects
# is the harness measuring itself rather than the index.
PASSES: tuple[tuple[str, str], ...] = (
    ("a", "docs_a"),
    ("a2", "docs_a"),
    ("b", "docs_b"),
    ("c", "docs_c"),
)


@dataclass(frozen=True)
class Ranked:
    doc_ids: list[str]
    scores: list[float]


def embed_queries(qids: list[str], texts: list[str]) -> np.ndarray:
    """Cache query vectors so scoring and the probe never need the model."""
    from concordance.embed import encode, load_model

    if QUERY_MATRIX_PATH.exists() and QUERY_IDS_PATH.exists():
        cached_ids = json.loads(QUERY_IDS_PATH.read_text(encoding="utf-8"))
        if cached_ids == qids:
            return np.asarray(np.load(QUERY_MATRIX_PATH), dtype=np.float32)
    model = load_model()
    vectors = encode(model, [config.QUERY_PREFIX + t for t in texts])
    config.EMBED_DIR.mkdir(parents=True, exist_ok=True)
    np.save(QUERY_MATRIX_PATH, vectors)
    QUERY_IDS_PATH.write_text(json.dumps(qids), encoding="utf-8")
    return vectors


def assert_index_used(conn: psycopg.Connection[Any], table: str, vector: np.ndarray) -> None:
    """Confirm the planner actually uses the HNSW index.

    A sequential scan would compute exact nearest neighbours, which are identical
    across all three builds by construction. The probe would then report perfect
    determinism while never having touched the graph.
    """
    literal = db.vector_literal(vector)
    with conn.cursor() as cur:
        cur.execute(
            f"EXPLAIN SELECT id FROM {table} ORDER BY embedding <=> %s::vector LIMIT %s",
            (literal, config.CANDIDATES),
        )
        plan = " ".join(str(r[0]) for r in cur.fetchall())
    if f"{table}_hnsw" not in plan:
        raise SystemExit(
            f"{table} query did not use the HNSW index. Plan: {plan}. "
            "An exact scan would make every build agree for the wrong reason."
        )


def dense(conn: psycopg.Connection[Any], table: str, vector: np.ndarray) -> Ranked:
    literal = db.vector_literal(vector)
    with conn.cursor() as cur:
        cur.execute(
            f"SELECT id, embedding <=> %s::vector AS distance FROM {table} "
            f"ORDER BY embedding <=> %s::vector LIMIT %s",
            (literal, literal, config.CANDIDATES),
        )
        rows = [(str(r[0]), float(r[1])) for r in cur.fetchall()]
    rows.sort(key=lambda r: (r[1], doc_order_key(r[0])))
    return Ranked([r[0] for r in rows], [r[1] for r in rows])


def lexical(conn: psycopg.Connection[Any], table: str, text: str) -> Ranked:
    with conn.cursor() as cur:
        cur.execute(
            f"SELECT id, ts_rank(tsv, q) AS rank FROM {table}, "
            f"plainto_tsquery('english', %s) q WHERE tsv @@ q "
            f"ORDER BY rank DESC LIMIT %s",
            (text, config.CANDIDATES),
        )
        rows = [(str(r[0]), float(r[1])) for r in cur.fetchall()]
    rows.sort(key=lambda r: (-r[1], doc_order_key(r[0])))
    return Ranked([r[0] for r in rows], [r[1] for r in rows])


def run_path(pass_name: str, arm: str, ef_search: int | None) -> Path:
    suffix = "" if ef_search is None else f"_ef{ef_search}"
    return config.RUNS_DIR / f"{pass_name}_{arm}{suffix}.jsonl"


def write_run(pass_name: str, arm: str, ef_search: int | None, runs: dict[str, Ranked]) -> None:
    config.RUNS_DIR.mkdir(parents=True, exist_ok=True)
    path = run_path(pass_name, arm, ef_search)
    with open(path, "w", encoding="utf-8") as fh:
        for qid in sorted(runs, key=doc_order_key):
            ranked = runs[qid]
            fh.write(
                json.dumps({"qid": qid, "docs": ranked.doc_ids, "scores": ranked.scores}) + "\n"
            )


def read_run(pass_name: str, arm: str, ef_search: int | None) -> dict[str, Ranked]:
    path = run_path(pass_name, arm, ef_search)
    runs: dict[str, Ranked] = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            record = json.loads(line)
            runs[record["qid"]] = Ranked(record["docs"], record["scores"])
    return runs


def retrieve_pass(
    pass_name: str, table: str, qids: list[str], texts: dict[str, str], vectors: np.ndarray
) -> None:
    print(f"\npass {pass_name} against {table}", flush=True)
    with db.connect() as conn:
        assert_index_used(conn, table, vectors[0])

        # Lexical does not depend on ef_search, so it is retrieved once.
        lex: dict[str, Ranked] = {}
        for i, qid in enumerate(qids, start=1):
            lex[qid] = lexical(conn, table, texts[qid])
            if i % 200 == 0 or i == len(qids):
                print(f"  [{i}/{len(qids)}] lexical", flush=True)
        write_run(pass_name, "lexical", None, lex)

        for ef_search in config.EF_SEARCH_SETTINGS:
            with conn.cursor() as cur:
                cur.execute(f"SET hnsw.ef_search = {ef_search}")
            dense_runs: dict[str, Ranked] = {}
            hybrid_runs: dict[str, Ranked] = {}
            for i, qid in enumerate(qids, start=1):
                ranked = dense(conn, table, vectors[i - 1])
                dense_runs[qid] = ranked
                fused = reciprocal_rank_fusion([ranked.doc_ids, lex[qid].doc_ids])
                hybrid_runs[qid] = Ranked(
                    fused[: config.CANDIDATES],
                    [0.0] * len(fused[: config.CANDIDATES]),
                )
                if i % 200 == 0 or i == len(qids):
                    print(f"  [{i}/{len(qids)}] dense ef_search={ef_search}", flush=True)
            write_run(pass_name, "dense", ef_search, dense_runs)
            write_run(pass_name, "hybrid", ef_search, hybrid_runs)


def main() -> int:
    qrels = read_qrels()
    all_queries = read_queries()
    qids = sorted(qrels, key=doc_order_key)
    texts = {qid: all_queries[qid] for qid in qids}
    print(f"retrieving {len(qids)} test queries", flush=True)

    vectors = embed_queries(qids, [texts[q] for q in qids])
    for pass_name, table in PASSES:
        retrieve_pass(pass_name, table, qids, texts, vectors)
    print("\nall runs written", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

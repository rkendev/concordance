"""The determinism probe.

One question: is index construction deterministic?

Everything is held fixed except the thing being varied. The vectors come from a
single disk cache, so the embedder cannot contribute. Ties are broken in Python,
so heap order cannot contribute. Parallel builds are off and maintenance_work_mem
is pinned, so neither can contribute. What is left is HNSW level assignment and
insertion order.

The A-vs-A null control runs first. It compares two retrieval passes over the
same graph, so it measures the harness rather than the index. If it is not
exactly zero, no comparison below can be attributed to construction and the
probe reports that instead.
"""

from __future__ import annotations

import json
import sys
from dataclasses import asdict, dataclass

from concordance import config, db
from concordance.corpus import read_corpus, read_qrels
from concordance.evaluate import arm_settings, label, score_run
from concordance.metrics import doc_order_key, top10_changed
from concordance.retrieve import read_run

COMPARISONS: tuple[tuple[str, str, str, str], ...] = (
    ("a", "a2", "NULL CONTROL  A vs A", "same graph, same settings, retrieved twice"),
    ("a", "b", "A vs B        seed", "same insertion order, separate connection"),
    ("a", "c", "A vs C        order", "shuffled insertion order, fixed seed"),
)


@dataclass(frozen=True)
class Comparison:
    left: str
    right: str
    arm: str
    ef_search: int | None
    ndcg10_left: float
    ndcg10_right: float
    ndcg10_delta: float
    recall50_left: float
    recall50_right: float
    recall50_delta: float
    queries_top10_reordered: int
    queries_top10_membership_changed: int
    queries_total: int


def compare(
    left: str, right: str, arm: str, ef_search: int | None, qrels: dict[str, set[str]]
) -> Comparison:
    left_runs = read_run(left, arm, ef_search)
    right_runs = read_run(right, arm, ef_search)
    left_scores = score_run(left_runs, qrels)
    right_scores = score_run(right_runs, qrels)

    reordered = 0
    membership = 0
    for qid in qrels:
        left_docs = left_runs[qid].doc_ids if qid in left_runs else []
        right_docs = right_runs[qid].doc_ids if qid in right_runs else []
        order_changed, member_changed = top10_changed(left_docs, right_docs)
        reordered += int(order_changed)
        membership += int(member_changed)

    return Comparison(
        left=left,
        right=right,
        arm=arm,
        ef_search=ef_search,
        ndcg10_left=left_scores.ndcg10,
        ndcg10_right=right_scores.ndcg10,
        ndcg10_delta=right_scores.ndcg10 - left_scores.ndcg10,
        recall50_left=left_scores.recall50,
        recall50_right=right_scores.recall50,
        recall50_delta=right_scores.recall50 - left_scores.recall50,
        queries_top10_reordered=reordered,
        queries_top10_membership_changed=membership,
        queries_total=len(qrels),
    )


def changed_queries(
    left: str, right: str, arm: str, ef_search: int | None, qrels: dict[str, set[str]]
) -> list[str]:
    left_runs = read_run(left, arm, ef_search)
    right_runs = read_run(right, arm, ef_search)
    out = []
    for qid in sorted(qrels, key=doc_order_key):
        order_changed, _ = top10_changed(
            left_runs[qid].doc_ids if qid in left_runs else [],
            right_runs[qid].doc_ids if qid in right_runs else [],
        )
        if order_changed:
            out.append(qid)
    return out


def graph_check() -> list[dict[str, str]]:
    """Compare the graphs themselves, not only what they return.

    Query results can agree while the graphs differ, so the structural question
    is asked directly. Page headers are masked because pd_lsn and pd_checksum
    move between builds whatever the graph contains.
    """
    fingerprints = [db.graph_fingerprint(f"docs_{build}_hnsw") for build in config.BUILDS]
    print("\ngraph structure", flush=True)
    for fingerprint in fingerprints:
        print(
            f"  {fingerprint['index']:<14} {fingerprint['bytes']:>10} bytes  "
            f"masked sha256 {fingerprint['sha256_header_masked'][:16]}",
            flush=True,
        )
    masked = {f["sha256_header_masked"] for f in fingerprints}
    if len(masked) == 1:
        print("  all three graphs are byte-identical once page headers are masked.", flush=True)
    else:
        print(
            f"  {len(masked)} distinct graphs from {len(fingerprints)} builds: "
            "construction does not reproduce a graph.",
            flush=True,
        )
    return fingerprints


def embedding_check() -> list[dict[str, object]]:
    from concordance.embed import check_embedding_determinism, load_model

    corpus = read_corpus()
    model = load_model()
    results = check_embedding_determinism(model, list(corpus.documents))
    print("\nembedding determinism", flush=True)
    for result in results:
        print(result.line(), flush=True)
    print(
        "  batch composition is fixed by the one-time cache, so the second line "
        "does not reach the index comparisons below.",
        flush=True,
    )
    return [
        {
            "label": r.label,
            "bitwise_identical": r.identical,
            "max_abs_diff": r.max_abs_diff,
            "blocking": r.blocking,
        }
        for r in results
    ]


def print_block(title: str, note: str, rows: list[Comparison]) -> None:
    print(f"\n{title}", flush=True)
    print(f"  {note}", flush=True)
    header = (
        f"  {'arm':<14} {'nDCG@10 delta':>14} {'recall@50 delta':>16} "
        f"{'top10 reordered':>16} {'top10 members':>14}"
    )
    print(header, flush=True)
    print("  " + "-" * (len(header) - 2), flush=True)
    for row in rows:
        name = label(row.arm, row.ef_search)
        capped = " *" if row.ef_search == 40 and row.arm != "lexical" else ""
        print(
            f"  {name:<14} {row.ndcg10_delta:>+14.6f} {row.recall50_delta:>+15.6f}{capped:<1} "
            f"{row.queries_top10_reordered:>10} / {row.queries_total:<3} "
            f"{row.queries_top10_membership_changed:>8} / {row.queries_total}",
            flush=True,
        )


def main() -> int:
    qrels = read_qrels()
    versions = db.server_versions()

    print("determinism probe", flush=True)
    print(f"  postgres  {versions['postgres'].split(' on ')[0]}", flush=True)
    print(f"  pgvector  {versions['pgvector']}", flush=True)
    print(
        "  pgvector exposes no HNSW seed. CREATE INDEX accepts only m and "
        "ef_construction, and level assignment draws from a PRNG that Postgres "
        "seeds per backend from OS entropy.",
        flush=True,
    )
    print(
        f"  m={config.HNSW_M}  ef_construction={config.HNSW_EF_CONSTRUCTION}  "
        f"parallel_maintenance_workers=0  maintenance_work_mem=512MB",
        flush=True,
    )

    graphs = graph_check()
    embedding = embedding_check()

    all_rows: list[Comparison] = []
    blocks: list[tuple[str, str, list[Comparison]]] = []
    for left, right, title, note in COMPARISONS:
        rows = [compare(left, right, arm, ef_search, qrels) for arm, ef_search in arm_settings()]
        all_rows.extend(rows)
        blocks.append((title, note, rows))

    null_rows = blocks[0][2]
    null_clean = all(
        r.ndcg10_delta == 0.0
        and r.recall50_delta == 0.0
        and r.queries_top10_reordered == 0
        and r.queries_top10_membership_changed == 0
        for r in null_rows
    )

    print_block(*blocks[0])
    if not null_clean:
        print(
            "\nNULL CONTROL FAILED. Two passes over the same graph disagree, so "
            "the apparatus is not stable and no A-vs-B or A-vs-C number can be "
            "attributed to index construction. Nothing further is published from "
            "this run.",
            flush=True,
        )
        offenders = {
            label(r.arm, r.ef_search): changed_queries("a", "a2", r.arm, r.ef_search, qrels)
            for r in null_rows
            if r.queries_top10_reordered
        }
        for name, qids in offenders.items():
            print(f"  {name}: {qids[:20]}", flush=True)
        _write(all_rows, embedding, graphs, versions, null_clean, offenders)
        return 1

    print("\n  null control clean: the apparatus contributes zero.", flush=True)
    for block in blocks[1:]:
        print_block(*block)
    print(
        "\n  * recall@50 at ef_search=40 is capped by construction: a beam of 40 "
        "cannot return 50 candidates. Compare nDCG@10 and the top-10 counts "
        "across settings, not recall.",
        flush=True,
    )

    _write(all_rows, embedding, graphs, versions, null_clean, {})
    print(f"\nwritten to {config.RESULTS_DIR / 'probe.json'}", flush=True)
    return 0


def _write(
    rows: list[Comparison],
    embedding: list[dict[str, object]],
    graphs: list[dict[str, str]],
    versions: dict[str, str],
    null_clean: bool,
    offenders: dict[str, list[str]],
) -> None:
    payload = {
        "versions": versions,
        "settings": {
            "m": config.HNSW_M,
            "ef_construction": config.HNSW_EF_CONSTRUCTION,
            "ef_search": list(config.EF_SEARCH_SETTINGS),
            "shuffle_seed": config.SHUFFLE_SEED,
            "hnsw_seed_available": False,
            "max_parallel_maintenance_workers": 0,
            "maintenance_work_mem": "512MB",
        },
        "embedding_determinism": embedding,
        "graph_fingerprints": graphs,
        "distinct_graphs": len({g["sha256_header_masked"] for g in graphs}),
        "null_control_clean": null_clean,
        "null_control_offenders": offenders,
        "comparisons": [asdict(r) for r in rows],
    }
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (config.RESULTS_DIR / "probe.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    sys.exit(main())

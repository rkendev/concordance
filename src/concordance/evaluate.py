"""Score stored retrieval runs.

Scoring never re-runs retrieval. It reads the run files written by retrieve.py,
so any number here can be reproduced without a database, a model, or a rebuild.
"""

from __future__ import annotations

import csv
import json
import sys
from dataclasses import dataclass

from concordance import config
from concordance.corpus import read_qrels
from concordance.metrics import doc_order_key, ndcg_at_k, recall_at_k
from concordance.retrieve import PASSES, Ranked, read_run


def arm_settings() -> list[tuple[str, int | None]]:
    """Arm and ef_search combinations. Lexical does not depend on ef_search."""
    combos: list[tuple[str, int | None]] = [("lexical", None)]
    for ef_search in config.EF_SEARCH_SETTINGS:
        combos.append(("dense", ef_search))
        combos.append(("hybrid", ef_search))
    return combos


def label(arm: str, ef_search: int | None) -> str:
    return arm if ef_search is None else f"{arm}_ef{ef_search}"


@dataclass(frozen=True)
class Scores:
    ndcg10: float
    recall50: float
    per_query: dict[str, tuple[float, float]]


def score_run(runs: dict[str, Ranked], qrels: dict[str, set[str]]) -> Scores:
    per_query: dict[str, tuple[float, float]] = {}
    for qid, relevant in qrels.items():
        ranked = runs.get(qid, Ranked([], [])).doc_ids
        per_query[qid] = (
            ndcg_at_k(ranked, relevant, config.NDCG_K),
            recall_at_k(ranked, relevant, config.RECALL_K),
        )
    n = len(qrels)
    return Scores(
        ndcg10=sum(v[0] for v in per_query.values()) / n,
        recall50=sum(v[1] for v in per_query.values()) / n,
        per_query=per_query,
    )


def write_per_query(
    pass_name: str, arm: str, ef_search: int | None, scores: Scores, qrels: dict[str, set[str]]
) -> None:
    config.PER_QUERY_DIR.mkdir(parents=True, exist_ok=True)
    path = config.PER_QUERY_DIR / f"{pass_name}_{label(arm, ef_search)}.csv"
    with open(path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["qid", "ndcg@10", "recall@50", "positives"])
        for qid in sorted(scores.per_query, key=doc_order_key):
            ndcg, recall = scores.per_query[qid]
            writer.writerow([qid, f"{ndcg:.10f}", f"{recall:.10f}", len(qrels[qid])])


def write_top10(pass_name: str, arm: str, ef_search: int | None, runs: dict[str, Ranked]) -> None:
    """Commit the top-10 lists.

    The headline number is how many of the 648 queries changed their top-10. A
    stranger has to be able to recompute that from the repository alone, without
    a model download, a database and three index builds.
    """
    config.TOP10_DIR.mkdir(parents=True, exist_ok=True)
    path = config.TOP10_DIR / f"{pass_name}_{label(arm, ef_search)}.csv"
    with open(path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["qid", "rank", "doc_id", "score"])
        for qid in sorted(runs, key=doc_order_key):
            ranked = runs[qid]
            for rank, doc in enumerate(ranked.doc_ids[:10], start=1):
                score = ranked.scores[rank - 1] if rank - 1 < len(ranked.scores) else 0.0
                writer.writerow([qid, rank, doc, f"{score:.10f}"])


def main() -> int:
    qrels = read_qrels()
    summary: dict[str, dict[str, float]] = {}
    print(f"scoring {len(qrels)} test queries from stored runs\n", flush=True)
    header = f"{'pass':<6} {'arm':<14} {'nDCG@10':>9} {'recall@50':>10}"
    print(header, flush=True)
    print("-" * len(header), flush=True)
    for pass_name, _table in PASSES:
        for arm, ef_search in arm_settings():
            runs = read_run(pass_name, arm, ef_search)
            scores = score_run(runs, qrels)
            write_per_query(pass_name, arm, ef_search, scores, qrels)
            write_top10(pass_name, arm, ef_search, runs)
            name = label(arm, ef_search)
            summary[f"{pass_name}_{name}"] = {
                "ndcg@10": scores.ndcg10,
                "recall@50": scores.recall50,
            }
            print(
                f"{pass_name:<6} {name:<14} {scores.ndcg10:>9.4f} {scores.recall50:>10.4f}",
                flush=True,
            )
    (config.RESULTS_DIR / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"\nper-query scores: {config.PER_QUERY_DIR}", flush=True)
    print(f"top-10 lists:     {config.TOP10_DIR}", flush=True)
    print(
        "\nrecall@50 at ef_search=40 is capped by construction: the dense arm "
        "cannot return 50 candidates from a beam of 40.",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Corpus, query and qrels readers, plus the assertions that gate ingest.

The exclusion rule is simple: a document whose text is blank cannot be
retrieved, so indexing it would inflate the denominator with something that can
never be found. The 38 such documents are dropped and the count is restated.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

from concordance import config


@dataclass(frozen=True)
class Document:
    doc_id: str
    text: str


@dataclass(frozen=True)
class Corpus:
    documents: tuple[Document, ...]
    excluded_ids: tuple[str, ...]


def read_corpus(path: Path | None = None) -> Corpus:
    """Read corpus.jsonl, splitting blank-text documents out rather than dropping
    them silently. Insertion order here is file order; callers impose their own."""
    src = path or config.CORPUS_PATH
    kept: list[Document] = []
    excluded: list[str] = []
    with open(src, encoding="utf-8") as fh:
        for line in fh:
            record = json.loads(line)
            doc_id = str(record["_id"])
            text = record.get("text") or ""
            if text.strip():
                kept.append(Document(doc_id=doc_id, text=text))
            else:
                excluded.append(doc_id)
    return Corpus(documents=tuple(kept), excluded_ids=tuple(excluded))


def read_queries(path: Path | None = None) -> dict[str, str]:
    """Read queries.jsonl. Covers all splits; callers filter to the test qids."""
    src = path or config.QUERIES_PATH
    queries: dict[str, str] = {}
    with open(src, encoding="utf-8") as fh:
        for line in fh:
            record = json.loads(line)
            queries[str(record["_id"])] = record.get("text") or ""
    return queries


def read_qrels(path: Path | None = None) -> dict[str, set[str]]:
    """Read a BEIR qrels tsv into qid -> set of relevant doc ids.

    The header row is detected rather than assumed, matching pin_corpus.sh.
    Judgements are positives only; a zero score is treated as no judgement.
    """
    src = path or config.QRELS_TEST_PATH
    lines = src.read_text(encoding="utf-8").splitlines()
    if lines and lines[0].lower().startswith("query-id"):
        lines = lines[1:]
    qrels: dict[str, set[str]] = {}
    for line in lines:
        if not line.strip():
            continue
        qid, doc_id, score = line.split("\t")[:3]
        if score.strip() not in {"0", ""}:
            qrels.setdefault(qid, set()).add(doc_id)
    return qrels


def _idcg(n_relevant: int, k: int) -> float:
    return sum(1.0 / math.log2(i + 2) for i in range(min(n_relevant, k)))


def attainable_ceiling(qrels: dict[str, set[str]], unretrievable: set[str]) -> tuple[float, float]:
    """Best possible mean nDCG@10 and recall@50 given some judged documents can
    never be returned. A ceiling below 1.0 is a data property, not a retrieval
    failure, and has to be known before any floor is set against it."""
    n = len(qrels)
    ndcg = 0.0
    recall = 0.0
    for relevant in qrels.values():
        reachable = relevant - unretrievable
        ideal = _idcg(len(relevant), config.NDCG_K)
        ndcg += _idcg(len(reachable), config.NDCG_K) / ideal if ideal else 0.0
        recall += len(reachable) / len(relevant)
    return ndcg / n, recall / n


def check_judged_exclusions(qrels: dict[str, set[str]], excluded: set[str]) -> set[tuple[str, str]]:
    """Compare judged-and-excluded pairs against the enumerated allowlist.

    A judged-relevant document that cannot be retrieved lowers the achievable
    ceiling for a data reason rather than a retrieval reason, so it has to be
    known before any floor is set against it. One such pair exists in this
    corpus and is enumerated. Anything else is new and stops the build, in
    either direction: an unexpected pair means the ceiling moved, and a missing
    one means the corpus or the qrels changed underneath.
    """
    overlap = {(q, d) for q, rel in qrels.items() for d in rel if d in excluded}
    unexpected = overlap - config.EXCLUDED_JUDGED_ALLOWLIST
    if unexpected:
        raise SystemExit(
            "judged-and-empty pairs outside the allowlist: "
            f"{sorted(unexpected)}. The ceiling changed; re-measure before proceeding."
        )
    absent = config.EXCLUDED_JUDGED_ALLOWLIST - overlap
    if absent:
        raise SystemExit(
            f"allowlisted judged-and-empty pairs no longer present: {sorted(absent)}. "
            "The corpus or qrels changed."
        )
    return overlap


def assert_ingest_invariants(corpus: Corpus, qrels: dict[str, set[str]]) -> dict[str, float]:
    """Fail the build on anything that would quietly change what is measured.

    Returns the measured ceiling so callers can record it.
    """
    excluded = set(corpus.excluded_ids)

    if len(corpus.documents) != config.INDEXED_DOCS:
        raise SystemExit(f"indexed count {len(corpus.documents)} != pinned {config.INDEXED_DOCS}")
    if len(excluded) != config.EXCLUDED_DOCS:
        raise SystemExit(f"excluded count {len(excluded)} != pinned {config.EXCLUDED_DOCS}")
    if len(qrels) != config.TEST_QUERIES:
        raise SystemExit(f"test query count {len(qrels)} != pinned {config.TEST_QUERIES}")

    judgements = sum(len(v) for v in qrels.values())
    if judgements != config.TEST_JUDGEMENTS:
        raise SystemExit(f"judgement count {judgements} != pinned {config.TEST_JUDGEMENTS}")

    known = {doc.doc_id for doc in corpus.documents} | excluded
    missing = {d for rel in qrels.values() for d in rel if d not in known}
    if missing:
        raise SystemExit(f"judged ids absent from the corpus entirely: {sorted(missing)}")

    check_judged_exclusions(qrels, excluded)

    ndcg_ceiling, recall_ceiling = attainable_ceiling(qrels, excluded)
    if round(ndcg_ceiling, 6) != config.MAX_ATTAINABLE_NDCG10:
        raise SystemExit(
            f"attainable nDCG@10 ceiling {ndcg_ceiling:.6f} != pinned "
            f"{config.MAX_ATTAINABLE_NDCG10}"
        )
    if round(recall_ceiling, 6) != config.MAX_ATTAINABLE_RECALL50:
        raise SystemExit(
            f"attainable recall@50 ceiling {recall_ceiling:.6f} != pinned "
            f"{config.MAX_ATTAINABLE_RECALL50}"
        )
    return {"ndcg10_ceiling": ndcg_ceiling, "recall50_ceiling": recall_ceiling}

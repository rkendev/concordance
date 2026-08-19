"""Scoring. Pure functions over ranked lists, computed in code.

Relevance is binary: qrels carry positives only and an unjudged document counts
as non-relevant. Nothing here calls a model.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence

from concordance import config


def doc_order_key(doc_id: str) -> tuple[int, int, str]:
    """Total, deterministic order over document ids, used as a tiebreak.

    Numeric ids sort numerically so that "9" precedes "10" rather than following
    it. Anything non-numeric sorts after, lexically. Every tie in this codebase
    is broken with this so that no result order depends on dict or heap
    insertion order.
    """
    if doc_id.lstrip("-").isdigit():
        return (0, int(doc_id), "")
    return (1, 0, doc_id)


def ndcg_at_k(ranked: Sequence[str], relevant: set[str], k: int = config.NDCG_K) -> float:
    """nDCG@k with binary gains.

    The ideal ranking places min(len(relevant), k) positives at the top, so a
    query with fewer positives than k can still reach 1.0.
    """
    if not relevant:
        return 0.0
    gain = sum(1.0 / math.log2(i + 2) for i, doc in enumerate(ranked[:k]) if doc in relevant)
    ideal = sum(1.0 / math.log2(i + 2) for i in range(min(len(relevant), k)))
    return gain / ideal if ideal else 0.0


def recall_at_k(ranked: Sequence[str], relevant: set[str], k: int = config.RECALL_K) -> float:
    if not relevant:
        return 0.0
    return len(set(ranked[:k]) & relevant) / len(relevant)


def reciprocal_rank_fusion(rankings: Iterable[Sequence[str]], k: int = config.RRF_K) -> list[str]:
    """Fuse ranked lists by reciprocal rank.

    Ties on the fused score are broken by ascending numeric document id. Without
    that the output order would depend on dict insertion order, which is a
    nondeterminism source unrelated to anything being measured.
    """
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking, start=1):
            scores[doc] = scores.get(doc, 0.0) + 1.0 / (k + rank)
    return sorted(scores, key=lambda doc: (-scores[doc], doc_order_key(doc)))


def top10_changed(left: Sequence[str], right: Sequence[str]) -> tuple[bool, bool]:
    """Compare two top-10 lists.

    Returns (order_changed, membership_changed). The split matters: a reordering
    within the same ten documents and a genuinely different document surfacing
    are different failures, and a gate watching only aggregate score would miss
    both.
    """
    a, b = list(left[:10]), list(right[:10])
    return a != b, set(a) != set(b)

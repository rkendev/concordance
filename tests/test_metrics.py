"""Metric behaviour, checked against values worked out by hand."""

from __future__ import annotations

import math

import pytest

from concordance.metrics import (
    doc_order_key,
    ndcg_at_k,
    recall_at_k,
    reciprocal_rank_fusion,
    top10_changed,
)


def test_perfect_ranking_scores_one() -> None:
    assert ndcg_at_k(["a", "b", "c"], {"a", "b"}) == 1.0


def test_single_relevant_at_rank_two() -> None:
    assert ndcg_at_k(["x", "a"], {"a"}) == pytest.approx(1 / math.log2(3))


def test_relevant_beyond_k_is_not_counted() -> None:
    ranked = [f"d{i}" for i in range(20)]
    assert ndcg_at_k(ranked, {"d15"}, k=10) == 0.0


def test_ideal_uses_min_of_positives_and_k() -> None:
    # Three positives, only k=2 slots. Both retrieved, so the score is 1.0.
    assert ndcg_at_k(["a", "b"], {"a", "b", "c"}, k=2) == 1.0


def test_no_positives_scores_zero_rather_than_dividing_by_zero() -> None:
    assert ndcg_at_k(["a"], set()) == 0.0
    assert recall_at_k(["a"], set()) == 0.0


@pytest.mark.parametrize(
    ("ranked", "relevant", "expected"),
    [
        (["a", "b"], {"a", "c"}, 0.5),
        (["a", "b"], {"a", "b"}, 1.0),
        (["x"], {"a"}, 0.0),
    ],
)
def test_recall(ranked: list[str], relevant: set[str], expected: float) -> None:
    assert recall_at_k(ranked, relevant, k=50) == expected


def test_recall_truncates_at_k() -> None:
    ranked = [f"d{i}" for i in range(60)]
    assert recall_at_k(ranked, {"d55"}, k=50) == 0.0
    assert recall_at_k(ranked, {"d49"}, k=50) == 1.0


def test_document_ids_sort_numerically_not_lexically() -> None:
    assert sorted(["10", "9", "100"], key=doc_order_key) == ["9", "10", "100"]


def test_non_numeric_ids_still_have_a_total_order() -> None:
    assert sorted(["b", "10", "a"], key=doc_order_key) == ["10", "a", "b"]


def test_fusion_is_symmetric_under_argument_order() -> None:
    left, right = ["1", "2", "3"], ["3", "2", "1"]
    assert reciprocal_rank_fusion([left, right]) == reciprocal_rank_fusion([right, left])


def test_fusion_breaks_ties_by_document_id() -> None:
    # Every document ties on score, so the id tiebreak decides the whole order.
    assert reciprocal_rank_fusion([["10", "9"], ["9", "10"]]) == ["9", "10"]


def test_fusion_rewards_agreement() -> None:
    # "a" is first in both lists; "z" is first in one and last in the other.
    fused = reciprocal_rank_fusion([["a", "z"], ["a", "z"]])
    assert fused[0] == "a"
    fused = reciprocal_rank_fusion([["z", "a"], ["a", "z"]])
    assert fused == ["a", "z"]


def test_fusion_favours_extremes_over_the_middle_under_reversal() -> None:
    # Worth pinning because it is counterintuitive. 1/(k+1) + 1/(k+3) exceeds
    # 2/(k+2) by convexity, so a symmetric reversal pushes the middle document
    # below both ends rather than lifting it above them.
    fused = reciprocal_rank_fusion([["a", "b", "c"], ["c", "b", "a"]])
    assert fused[-1] == "b"


def test_top10_separates_reordering_from_membership() -> None:
    assert top10_changed(["a", "b"], ["b", "a"]) == (True, False)
    assert top10_changed(["a", "b"], ["a", "c"]) == (True, True)
    assert top10_changed(["a", "b"], ["a", "b"]) == (False, False)


def test_top10_ignores_positions_past_ten() -> None:
    base = [str(i) for i in range(12)]
    changed = base[:10] + ["99", "98"]
    assert top10_changed(base, changed) == (False, False)

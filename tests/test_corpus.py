"""Corpus and qrels readers, and the assertions that gate ingest."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from concordance import config
from concordance.corpus import (
    attainable_ceiling,
    check_judged_exclusions,
    read_corpus,
    read_qrels,
)


def write_corpus(tmp_path: Path, records: list[dict[str, str]]) -> Path:
    path = tmp_path / "corpus.jsonl"
    path.write_text(
        "\n".join(json.dumps({"title": "", "metadata": {}, **r}) for r in records) + "\n",
        encoding="utf-8",
    )
    return path


def test_blank_text_documents_are_excluded_not_dropped_silently(tmp_path: Path) -> None:
    path = write_corpus(
        tmp_path,
        [
            {"_id": "1", "text": "real content"},
            {"_id": "2", "text": ""},
            {"_id": "3", "text": "   "},
            {"_id": "4", "text": "more content"},
        ],
    )
    corpus = read_corpus(path)
    assert [d.doc_id for d in corpus.documents] == ["1", "4"]
    assert set(corpus.excluded_ids) == {"2", "3"}


def test_qrels_header_row_is_detected(tmp_path: Path) -> None:
    path = tmp_path / "qrels.tsv"
    path.write_text("query-id\tcorpus-id\tscore\n8\t566392\t1\n", encoding="utf-8")
    assert read_qrels(path) == {"8": {"566392"}}


def test_qrels_without_a_header_still_parse(tmp_path: Path) -> None:
    path = tmp_path / "qrels.tsv"
    path.write_text("8\t566392\t1\n", encoding="utf-8")
    assert read_qrels(path) == {"8": {"566392"}}


def test_zero_scores_are_not_treated_as_positives(tmp_path: Path) -> None:
    path = tmp_path / "qrels.tsv"
    path.write_text("query-id\tcorpus-id\tscore\n8\t1\t1\n8\t2\t0\n", encoding="utf-8")
    assert read_qrels(path) == {"8": {"1"}}


def test_ceiling_is_one_when_nothing_is_unretrievable() -> None:
    qrels = {"q1": {"a", "b"}, "q2": {"c"}}
    ndcg, recall = attainable_ceiling(qrels, set())
    assert ndcg == 1.0
    assert recall == 1.0


def test_ceiling_falls_when_a_judged_document_cannot_be_retrieved() -> None:
    qrels = {"q1": {"a", "b"}}
    ndcg, recall = attainable_ceiling(qrels, {"b"})
    assert recall == 0.5
    assert ndcg < 1.0


def test_the_known_pair_passes_the_exclusion_check() -> None:
    qrels = {"5206": {"117276", "201982"}}
    assert check_judged_exclusions(qrels, {"117276"}) == {("5206", "117276")}


def test_a_new_judged_and_empty_pair_fails_the_build() -> None:
    qrels = {"5206": {"117276"}, "999": {"424242"}}
    with pytest.raises(SystemExit, match="outside the allowlist"):
        check_judged_exclusions(qrels, {"117276", "424242"})


def test_a_vanished_allowlisted_pair_also_fails_the_build() -> None:
    # Silence here would mean the corpus changed without anyone noticing.
    with pytest.raises(SystemExit, match="no longer present"):
        check_judged_exclusions({"5206": {"201982"}}, set())


def test_allowlist_holds_exactly_one_pair() -> None:
    assert frozenset({("5206", "117276")}) == config.EXCLUDED_JUDGED_ALLOWLIST


@pytest.mark.integration
def test_real_corpus_matches_every_pinned_count() -> None:
    from concordance.corpus import assert_ingest_invariants

    corpus = read_corpus()
    qrels = read_qrels()
    ceiling = assert_ingest_invariants(corpus, qrels)
    assert len(corpus.documents) == config.INDEXED_DOCS
    assert round(ceiling["ndcg10_ceiling"], 6) == config.MAX_ATTAINABLE_NDCG10

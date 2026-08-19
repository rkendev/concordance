"""Scoring and probe comparison, driven from synthetic run files.

These cover the headline number the probe reports, which is how many of the
queries changed their top-10, without needing a database or the model.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from concordance import config
from concordance.evaluate import arm_settings, label, score_run
from concordance.probe import compare
from concordance.retrieve import Ranked, read_run, write_run


@pytest.fixture()
def runs_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(config, "RUNS_DIR", tmp_path)
    return tmp_path


def test_run_files_round_trip(runs_dir: Path) -> None:
    original = {"7": Ranked(["3", "1"], [0.1, 0.2]), "8": Ranked(["9"], [0.5])}
    write_run("a", "dense", 200, original)
    restored = read_run("a", "dense", 200)
    assert restored["7"].doc_ids == ["3", "1"]
    assert restored["8"].scores == [0.5]


def test_lexical_runs_carry_no_ef_suffix(runs_dir: Path) -> None:
    write_run("a", "lexical", None, {"1": Ranked(["2"], [0.3])})
    assert (runs_dir / "a_lexical.jsonl").exists()


def test_score_run_counts_a_missing_query_as_zero(runs_dir: Path) -> None:
    scores = score_run({}, {"1": {"a"}, "2": {"b"}})
    assert scores.ndcg10 == 0.0
    assert scores.recall50 == 0.0


def test_score_run_averages_over_queries_not_over_judgements() -> None:
    qrels = {"1": {"a"}, "2": {"b"}}
    runs = {"1": Ranked(["a"], [0.0]), "2": Ranked(["x"], [0.0])}
    assert score_run(runs, qrels).ndcg10 == pytest.approx(0.5)


def test_arm_settings_pairs_every_ef_with_dense_and_hybrid() -> None:
    combos = arm_settings()
    assert ("lexical", None) in combos
    for ef_search in config.EF_SEARCH_SETTINGS:
        assert ("dense", ef_search) in combos
        assert ("hybrid", ef_search) in combos
    assert sum(1 for arm, _ in combos if arm == "lexical") == 1


def test_label_omits_ef_for_lexical() -> None:
    assert label("lexical", None) == "lexical"
    assert label("dense", 200) == "dense_ef200"


def test_identical_runs_compare_to_exactly_zero(runs_dir: Path) -> None:
    runs = {"1": Ranked(["a", "b"], [0.1, 0.2]), "2": Ranked(["c"], [0.3])}
    write_run("a", "dense", 200, runs)
    write_run("a2", "dense", 200, runs)
    result = compare("a", "a2", "dense", 200, {"1": {"a"}, "2": {"c"}})
    assert result.ndcg10_delta == 0.0
    assert result.recall50_delta == 0.0
    assert result.queries_top10_reordered == 0
    assert result.queries_top10_membership_changed == 0


def test_reordering_is_counted_even_when_scores_match(runs_dir: Path) -> None:
    # The case a gate watching only the aggregate would miss entirely: both
    # documents are relevant, so nDCG is unchanged, but the list did change.
    write_run("a", "dense", 200, {"1": Ranked(["a", "b"], [0.1, 0.2])})
    write_run("b", "dense", 200, {"1": Ranked(["b", "a"], [0.1, 0.2])})
    result = compare("a", "b", "dense", 200, {"1": {"a", "b"}})
    assert result.ndcg10_delta == 0.0
    assert result.queries_top10_reordered == 1
    assert result.queries_top10_membership_changed == 0


def test_membership_change_is_reported_separately(runs_dir: Path) -> None:
    write_run("a", "dense", 200, {"1": Ranked(["a", "b"], [0.1, 0.2])})
    write_run("c", "dense", 200, {"1": Ranked(["a", "z"], [0.1, 0.2])})
    result = compare("a", "c", "dense", 200, {"1": {"a"}})
    assert result.queries_top10_reordered == 1
    assert result.queries_top10_membership_changed == 1


def test_delta_sign_is_right_minus_left(runs_dir: Path) -> None:
    write_run("a", "dense", 200, {"1": Ranked(["x", "a"], [0.1, 0.2])})
    write_run("b", "dense", 200, {"1": Ranked(["a", "x"], [0.1, 0.2])})
    result = compare("a", "b", "dense", 200, {"1": {"a"}})
    assert result.ndcg10_delta > 0

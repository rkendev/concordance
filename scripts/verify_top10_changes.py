#!/usr/bin/env python3
"""Recompute the probe's headline number from committed files alone.

The claim in FINDINGS.md is "N of 648 queries changed their top-10". This
script checks that against results/top10/, using nothing but the standard
library. No model download, no database, no index rebuild.

Usage:  python3 scripts/verify_top10_changes.py
"""

from __future__ import annotations

import csv
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
TOP10 = ROOT / "results" / "top10"
PROBE = ROOT / "results" / "probe.json"


def load(name: str) -> dict[str, list[str]]:
    path = TOP10 / f"{name}.csv"
    if not path.exists():
        raise SystemExit(f"missing {path}. Run `make eval` first.")
    lists: dict[str, list[str]] = {}
    with open(path, encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            lists.setdefault(row["qid"], []).append(row["doc_id"])
    return lists


def count_changes(left: str, right: str) -> tuple[int, int, int]:
    a, b = load(left), load(right)
    qids = sorted(set(a) | set(b))
    reordered = sum(1 for q in qids if a.get(q, []) != b.get(q, []))
    membership = sum(1 for q in qids if set(a.get(q, [])) != set(b.get(q, [])))
    return reordered, membership, len(qids)


def main() -> int:
    if not PROBE.exists():
        raise SystemExit(f"missing {PROBE}. Run `make probe` first.")
    probe = json.loads(PROBE.read_text(encoding="utf-8"))

    print(f"{'comparison':<34} {'reordered':>12} {'membership':>12} {'matches probe':>14}")
    print("-" * 74)
    failures = 0
    for entry in probe["comparisons"]:
        arm = entry["arm"]
        suffix = "" if entry["ef_search"] is None else f"_ef{entry['ef_search']}"
        left = f"{entry['left']}_{arm}{suffix}"
        right = f"{entry['right']}_{arm}{suffix}"
        reordered, membership, total = count_changes(left, right)
        ok = (
            reordered == entry["queries_top10_reordered"]
            and membership == entry["queries_top10_membership_changed"]
        )
        failures += 0 if ok else 1
        name = f"{entry['left']} vs {entry['right']}  {arm}{suffix}"
        print(
            f"{name:<34} {reordered:>7} / {total:<3} {membership:>7} / {total:<3} "
            f"{'yes' if ok else 'NO':>14}"
        )
    if failures:
        print(f"\n{failures} comparisons do not match results/probe.json")
        return 1
    print("\nEvery number in results/probe.json is reproduced from the committed top-10 lists.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

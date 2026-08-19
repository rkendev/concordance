#!/usr/bin/env bash
# concordance: profile the corpus for C1 slice viability.
#
# C1 seeds degradations into a document band and derives the affected query
# slice from qrels. That design has an UNVERIFIED dependency: the corpus must
# actually contain bands that carve out query slices big enough to carry signal.
# Nobody has checked. This checks it, before the contract is frozen.
#
# Run from the repo root after scripts/pin_corpus.sh has unpacked data/fiqa.
# Usage:  ./scripts/profile_slices.sh [dataset]      (default: fiqa)

set -euo pipefail

DATASET="${1:-fiqa}"
ROOT="${DATA_DIR:-data}/${DATASET}"

for f in "${ROOT}/corpus.jsonl" "${ROOT}/qrels/test.tsv"; do
  [[ -f "$f" ]] || { echo "MISSING: $f  (run scripts/pin_corpus.sh first)" >&2; exit 1; }
done

python3 - "$ROOT" <<'PY'
import sys, json, pathlib, statistics

root = pathlib.Path(sys.argv[1])

# ---- corpus -------------------------------------------------------------
fields, lengths, has_title = set(), {}, 0
with open(root / "corpus.jsonl", encoding="utf-8") as fh:
    for line in fh:
        d = json.loads(line)
        fields.update(d.keys())
        text = (d.get("title") or "") + " " + (d.get("text") or "")
        lengths[d["_id"]] = len(text.split())
        if (d.get("title") or "").strip():
            has_title += 1

n = len(lengths)
vals = sorted(lengths.values())
print(f"documents                 : {n}")
print(f"fields present            : {sorted(fields)}")
print(f"documents with a title    : {has_title}  ({has_title/n:.1%})")
print(f"length in words, min/med/max : {vals[0]} / {statistics.median(vals)} / {vals[-1]}")
print(f"length p10/p50/p90/p99    : "
      f"{vals[n//10]} / {vals[n//2]} / {vals[9*n//10]} / {vals[99*n//100]}")
print()

# ---- qrels --------------------------------------------------------------
raw = (root / "qrels" / "test.tsv").read_text(encoding="utf-8").splitlines()
rows = [r for r in (raw[1:] if raw and raw[0].lower().startswith("query-id") else raw) if r.strip()]
rel = {}
for r in rows:
    q, d, s = r.split("\t")[:3]
    if s.strip() not in {"0", ""}:
        rel.setdefault(q, set()).add(d)

nq = len(rel)
missing = sum(1 for ds in rel.values() for d in ds if d not in lengths)
print(f"test queries with positives : {nq}")
print(f"positives per query min/med/max : "
      f"{min(len(v) for v in rel.values())} / "
      f"{statistics.median(len(v) for v in rel.values())} / "
      f"{max(len(v) for v in rel.values())}")
if missing:
    print(f"  WARNING: {missing} judged doc ids are not in the corpus")
print()

# ---- bands by length decile --------------------------------------------
print("Slice sizes if bands are length deciles.")
print("  ANY  = queries with at least one positive in the band (slice used for detection)")
print("  ALL  = queries whose positives are entirely inside the band (cleanest signal)")
print()
print(f"  {'band':<6} {'docs':>7} {'word range':>16} {'ANY':>6} {'ALL':>6}")
order = sorted(lengths, key=lambda k: lengths[k])
viable_any = viable_all = 0
FLOOR = 30
for i in range(10):
    band = set(order[i * n // 10 : (i + 1) * n // 10])
    lo, hi = lengths[order[i * n // 10]], lengths[order[min((i + 1) * n // 10, n - 1)]]
    a = sum(1 for ds in rel.values() if ds & band)
    b = sum(1 for ds in rel.values() if ds and ds <= band)
    viable_any += a >= FLOOR
    viable_all += b >= FLOOR
    print(f"  d{i:<5} {len(band):>7} {f'{lo}-{hi}':>16} {a:>6} {b:>6}")

print()
print(f"bands with ANY slice >= {FLOOR} queries : {viable_any} of 10")
print(f"bands with ALL slice >= {FLOOR} queries : {viable_all} of 10")
print()
print("READ THIS BEFORE FREEZING C1")
print("  C1 needs 6 seeds, each confined to a band. It needs 6 bands whose slice is")
print("  large enough that one query flipping does not move slice nDCG@10 more than")
print("  index-construction noise does.")
print("  The paired design helps: candidate and live are scored on the SAME queries,")
print("  so query-sampling noise cancels and only rebuild noise remains. That is why")
print("  a slice in the tens can work at all. It is not a licence for a slice of 5.")
if viable_any >= 6:
    print(f"  VERDICT: {viable_any} usable bands on the ANY definition. C1 is buildable as written.")
else:
    print(f"  VERDICT: only {viable_any} usable bands. C1 as written does NOT fit this corpus.")
    print("  Options, in order: widen bands beyond deciles; band on an axis other than")
    print("  length; cut C1 to fewer seeds; change corpus. Decide BEFORE freezing.")
PY

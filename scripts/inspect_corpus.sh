#!/usr/bin/env bash
# concordance: inspect what the profile surfaced but did not explain.
#
# Three things came out of profile_slices.sh that change the C1 design:
#   1. title is empty on 100% of documents. Anything that weights title is dead here.
#   2. min document length is 0 words. There are empty documents in the corpus.
#   3. there is a `metadata` field nobody has looked in. If it carries a source,
#      a date, or a type, that is a FAR better banding axis than document length,
#      because "one source broke during reindex" is a real production failure and
#      "long documents broke" is an artificial one.
#
# Usage:  ./scripts/inspect_corpus.sh [dataset]      (default: fiqa)

set -euo pipefail
ROOT="${DATA_DIR:-data}/${1:-fiqa}"
[[ -f "${ROOT}/corpus.jsonl" ]] || { echo "MISSING ${ROOT}/corpus.jsonl" >&2; exit 1; }

python3 - "$ROOT" <<'PY'
import sys, json, pathlib, collections

root = pathlib.Path(sys.argv[1])

empty, blank_title, meta_shapes, meta_examples = 0, 0, collections.Counter(), []
meta_key_values = collections.defaultdict(collections.Counter)
n = 0
short_ids = []

with open(root / "corpus.jsonl", encoding="utf-8") as fh:
    for line in fh:
        d = json.loads(line); n += 1
        text = (d.get("text") or "")
        if not text.split():
            empty += 1
            if len(short_ids) < 5:
                short_ids.append(d["_id"])
        if not (d.get("title") or "").strip():
            blank_title += 1
        m = d.get("metadata")
        if isinstance(m, dict):
            meta_shapes[tuple(sorted(m.keys()))] += 1
            for k, v in m.items():
                if isinstance(v, (str, int, bool)) and len(str(v)) < 40:
                    meta_key_values[k][str(v)] += 1
        else:
            meta_shapes[type(m).__name__] += 1
            if len(meta_examples) < 3:
                meta_examples.append(repr(m)[:120])

print(f"documents                 : {n}")
print(f"documents with EMPTY text : {empty}  ({empty/n:.3%})")
if short_ids:
    print(f"  example empty ids       : {short_ids}")
print(f"documents with no title   : {blank_title}  ({blank_title/n:.1%})")
print()
print("metadata field shapes:")
for shape, count in meta_shapes.most_common(8):
    print(f"  {count:>7}  {shape}")
if meta_examples:
    print("  non-dict examples:")
    for e in meta_examples:
        print(f"    {e}")
print()
if meta_key_values:
    print("metadata keys with low-cardinality values (candidate banding axes):")
    for k, vals in meta_key_values.items():
        card = len(vals)
        flag = "  <-- USABLE AS A BAND" if 2 <= card <= 50 else ""
        print(f"  {k}: {card} distinct values{flag}")
        for v, c in vals.most_common(5):
            print(f"      {c:>7}  {v}")
else:
    print("metadata carries nothing usable as a banding axis.")
print()
print("WHAT THIS DECIDES")
print("  If a low-cardinality metadata key exists, band on THAT and not on length.")
print("  Banding by source or type makes the seeded failure a real one ('a source")
print("  broke during reindex'). Banding by length makes it a contrived one.")
print("  If metadata is empty, length banding stands and the contract says why.")
if empty:
    print(f"  The {empty} empty documents are unretrievable and must be declared:")
    print("  either excluded from the corpus before indexing (and the count restated),")
    print("  or kept and named in the contract so the denominator stays honest.")
PY

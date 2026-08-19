#!/usr/bin/env bash
# concordance: pin the measurement corpus.
#
# Produces the section 7 freeze block for CLAIMS.md. Run once, paste the output
# into the contract, commit, and that commit is the freeze point.
#
# This script is the reproducibility record. It belongs in the repo at
# scripts/pin_corpus.sh and CI re-runs it to confirm the checksum still matches.
#
# Usage:  ./scripts/pin_corpus.sh [dataset]      (default: fiqa)

set -euo pipefail

DATASET="${1:-fiqa}"
BASE_URL="${BEIR_BASE_URL:-https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets}"
URL="${BASE_URL}/${DATASET}.zip"
DATA_DIR="${DATA_DIR:-data}"
ZIP="${DATA_DIR}/${DATASET}.zip"

mkdir -p "${DATA_DIR}"

echo "==> free disk on $(df -P "${DATA_DIR}" | awk 'NR==2{print $6}')"
df -Ph "${DATA_DIR}" | awk 'NR==2{print "    "$4" available"}'

if [[ -f "${ZIP}" ]]; then
  echo "==> ${ZIP} already present, not re-downloading"
else
  echo "==> downloading ${URL}"
  # --fail so a 404 stops the script instead of writing an HTML error page to disk.
  if ! curl --fail --location --progress-bar --output "${ZIP}" "${URL}"; then
    echo
    echo "DOWNLOAD FAILED. Do not improvise a different corpus." >&2
    echo "Fallbacks, in order of preference:" >&2
    echo "  1. Confirm the BEIR download path at https://github.com/beir-cellar/beir" >&2
    echo "     and re-run with:  BEIR_BASE_URL=<correct-base> ./scripts/pin_corpus.sh" >&2
    echo "  2. huggingface-cli download BeIR/${DATASET} --repo-type dataset" >&2
    echo "     (note: the HF layout differs, the counts below assume the BEIR zip layout)" >&2
    exit 1
  fi
fi

echo "==> checksum"
SHA="$(sha256sum "${ZIP}" | cut -d' ' -f1)"
BYTES="$(stat -c%s "${ZIP}")"
echo "    ${SHA}"

echo "==> unpacking"
unzip -o -q "${ZIP}" -d "${DATA_DIR}"
ROOT="${DATA_DIR}/${DATASET}"

for f in "${ROOT}/corpus.jsonl" "${ROOT}/queries.jsonl" "${ROOT}/qrels/test.tsv"; do
  [[ -f "$f" ]] || { echo "MISSING: $f" >&2; echo "Layout is not what the contract assumes. Stop and inspect." >&2; exit 1; }
done

echo "==> counting"
python3 - "$ROOT" "$SHA" "$BYTES" "$URL" <<'PY'
import sys, hashlib, pathlib

root, sha, nbytes, url = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
root = pathlib.Path(root)

def logical_lines(path):
    """Count logical lines. wc -l counts newlines, so it undercounts a file
    with no trailing newline. A frozen denominator cannot be off by one."""
    n = 0
    with open(path, "rb") as fh:
        for _ in fh:
            n += 1
    return n

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

corpus_p  = root / "corpus.jsonl"
queries_p = root / "queries.jsonl"
qrels_p   = root / "qrels" / "test.tsv"

docs        = logical_lines(corpus_p)
all_queries = logical_lines(queries_p)

# qrels: BEIR ships a "query-id corpus-id score" header. Detect it, do not assume it.
raw = qrels_p.read_text(encoding="utf-8").splitlines()
has_header = bool(raw) and raw[0].lower().startswith("query-id")
rows = raw[1:] if has_header else raw
rows = [r for r in rows if r.strip()]

judgements   = len(rows)
test_qids    = {r.split("\t")[0] for r in rows}
distinct_qs  = len(test_qids)
positives    = sum(1 for r in rows if r.split("\t")[2].strip() not in {"0", ""})

print()
print("  header row detected in qrels/test.tsv:", has_header)
print("  judgements with a nonzero score:", positives)
print()

FLOOR = 10_000
verdict = "PASS" if docs >= FLOOR else "FAIL"
print(f"  admissibility: {docs} documents against the {FLOOR} floor -> {verdict}")
if verdict == "FAIL":
    print("  The corpus choice is reopened BEFORE any claim is written. Do not proceed.")
print()
print("  ---- paste this into CLAIMS.md section 7 ----")
print()
print(f"corpus download URL      : {url}")
print(f"archive sha256           : {sha}")
print(f"archive bytes            : {nbytes}")
print(f"corpus.jsonl sha256      : {sha256(corpus_p)}")
print(f"qrels/test.tsv sha256    : {sha256(qrels_p)}")
print(f"documents                : {docs}")
print(f"queries, all splits      : {all_queries}")
print(f"distinct test queries    : {distinct_qs}")
print(f"test judgements          : {judgements}")
print()
print("  --------------------------------------------")
PY

echo
echo "==> done. Three reminders:"
echo "    1. ${DATA_DIR}/ is gitignored. The corpus is pinned by URL and checksum, never committed."
echo "    2. Paste the block above into CLAIMS.md section 7, then commit. That commit is the freeze."
echo "    3. Compare the counts against the three published sources that disagreed:"
echo "       BEIR wiki 57K/648 test, HuggingFace 57,638/6,648 all splits, ir-datasets 8.8K/506 test."
echo "       Whichever the local count matches, record which sources were wrong. That is a finding."

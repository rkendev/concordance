# concordance

A retrieval measurement harness over BEIR FiQA, built to answer one question
before anything is built on top of it: **is index construction deterministic?**

A promotion gate whose threshold is three standard deviations of
rebuild-to-rebuild variance needs that variance to be a measured number. If it
is zero the threshold is zero, every seeded degradation trips the gate, the
headline claim passes for free, and every legitimate reindex blocks. So the gate
does not get built until the number exists.

`FINDINGS.md` holds the answer and the numbers behind it.
`CONTRACT_STATUS.md` records why the measurement contract is not frozen yet and
what has to be decided first.

## What it does

Ingest 57,600 FiQA documents, embed them once to a disk cache, build the index
three times from those identical vectors, run the 648 test queries against each,
and compare. Retrieval is hybrid: dense vectors in pgvector HNSW, lexical via
Postgres `tsvector` and `ts_rank`, fused with reciprocal rank fusion. Scoring is
nDCG@10 and recall@50 computed in code against `qrels/test.tsv`.

Dense, lexical and hybrid are reported separately. The lexical arm cannot be
affected by HNSW construction, so fusing it with a stable arm damps the signal
the probe exists to detect.

## Running it

```
make setup      # dependencies and hooks
make db-up      # Postgres with pgvector on 127.0.0.1:5437
make all        # embed, index, retrieve, score, probe
```

Or the pieces:

```
make embed      # determinism check, then the vector cache
make index      # three builds from that one cache
make retrieve   # 648 queries against every build
make eval       # nDCG@10 and recall@50 from stored runs
make probe      # the determinism comparison
make check      # lint, types, tests
```

`make eval` never re-runs retrieval. It reads the run files, so every published
number is reproducible from stored artifacts.

## Corpus

BEIR FiQA, pinned by URL and checksum in `scripts/pin_corpus.sh`. `data/` is
gitignored and the corpus is never committed.

The archive holds 57,638 documents. 38 have empty text and are excluded at
ingest, because a document with no text cannot be retrieved and indexing it
would inflate the denominator with something that can never be found. That
leaves 57,600 indexed. One excluded document is judged relevant to a test query,
which puts a ceiling below 1.0 on the achievable score; the ceiling is measured,
pinned as a build assertion, and recorded in `FINDINGS.md`.

Titles are empty on every document and `metadata` is an empty object on every
document, so neither carries anything to weight or band on.

## Layout

| path | what it holds |
| --- | --- |
| `src/concordance/config.py` | every pinned constant |
| `src/concordance/corpus.py` | readers and the ingest assertions |
| `src/concordance/embed.py` | determinism check and the vector cache |
| `src/concordance/index.py` | the three builds |
| `src/concordance/retrieve.py` | dense, lexical, fusion |
| `src/concordance/metrics.py` | nDCG, recall, RRF, tiebreaks |
| `src/concordance/probe.py` | the comparison |
| `results/` | per-query scores and top-10 lists, committed |
| `scripts/` | corpus pinning and profiling |

`results/top10/` is committed on purpose. The headline number is how many of the
648 queries changed their top-10, and that has to be checkable from the
repository alone, without a model download, a database and three index builds.

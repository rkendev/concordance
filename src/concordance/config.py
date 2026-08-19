"""Every pinned constant in one place.

A determinism probe is only meaningful against named settings. Anything that
could move a result and is not derived from the data lives here, gets written
into the run manifest, and is quoted in FINDINGS.md.
"""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"
FIQA_DIR = DATA_DIR / "fiqa"
CORPUS_PATH = FIQA_DIR / "corpus.jsonl"
QUERIES_PATH = FIQA_DIR / "queries.jsonl"
QRELS_TEST_PATH = FIQA_DIR / "qrels" / "test.tsv"

EMBED_DIR = DATA_DIR / "embeddings"
RUNS_DIR = DATA_DIR / "runs"
RESULTS_DIR = REPO_ROOT / "results"
PER_QUERY_DIR = RESULTS_DIR / "per_query"
TOP10_DIR = RESULTS_DIR / "top10"

# ---- embedding -----------------------------------------------------------
# Local model. A hosted embedding API would add a nondeterminism source that
# cannot be controlled or reproduced, which would make the whole probe
# uninterpretable.
MODEL_ID = "BAAI/bge-small-en-v1.5"
EMBED_DIM = 384
MAX_SEQ_LENGTH = 512
EMBED_BATCH_SIZE = 32
# Reduction order in a batched kernel depends on thread count, so this is
# pinned rather than left to the machine. embed.py verifies it bitwise before
# committing to a corpus pass.
TORCH_THREADS = 4
# bge asks for an instruction prefix on the query side only. Documents are
# embedded bare.
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

# ---- index ---------------------------------------------------------------
HNSW_M = 16
HNSW_EF_CONSTRUCTION = 64
SHUFFLE_SEED = 1729
BUILDS: tuple[str, ...] = ("a", "b", "c")

# ---- retrieval -----------------------------------------------------------
CANDIDATES = 100
RRF_K = 60
# 200 is a working setting. 40 is the pgvector default, so it is what an
# unconfigured deployment actually runs; at 40 the dense arm cannot return 50
# candidates and recall@50 is capped by construction.
EF_SEARCH_SETTINGS: tuple[int, ...] = (200, 40)
ARMS: tuple[str, ...] = ("dense", "lexical", "hybrid")

# ---- scoring -------------------------------------------------------------
NDCG_K = 10
RECALL_K = 50

# ---- facts established before any code ran -------------------------------
# scripts/pin_corpus.sh, scripts/profile_slices.sh, scripts/inspect_corpus.sh
ARCHIVE_DOCS = 57_638
EXCLUDED_DOCS = 38
INDEXED_DOCS = 57_600
TEST_QUERIES = 648
TEST_JUDGEMENTS = 1_706

# One judged-relevant document has empty text and is therefore excluded at
# ingest. Enumerated rather than tolerated by rule: any judged-and-empty pair
# outside this set is new information and fails the build.
EXCLUDED_JUDGED_ALLOWLIST: frozenset[tuple[str, str]] = frozenset({("5206", "117276")})
# The ceiling that allowlisted pair imposes, measured over all 648 test
# queries. Pinned so a silent change in exclusion behaviour cannot pass.
MAX_ATTAINABLE_NDCG10 = 0.999834
MAX_ATTAINABLE_RECALL50 = 0.999743


def db_dsn() -> str:
    """Connection string for the probe database, from the environment."""
    return (
        f"host={os.environ.get('POSTGRES_HOST', '127.0.0.1')} "
        f"port={os.environ.get('POSTGRES_PORT', '5437')} "
        f"user={os.environ.get('POSTGRES_USER', 'concordance')} "
        f"password={os.environ.get('POSTGRES_PASSWORD', 'concordance')} "
        f"dbname={os.environ.get('POSTGRES_DB', 'concordance')}"
    )

"""Embed once, cache to disk, and prove the embedder is reproducible first.

This is a hard requirement rather than an optimisation. The three index builds
all read one cache, which is what separates index-construction nondeterminism
from embedding nondeterminism. If the embedder itself is not reproducible then
every downstream number is contaminated and that is the finding.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import sys
from dataclasses import dataclass
from typing import Any

import numpy as np

from concordance import config
from concordance.corpus import Document

MATRIX_PATH = config.EMBED_DIR / "documents.npy"
IDS_PATH = config.EMBED_DIR / "document_ids.json"
MANIFEST_PATH = config.EMBED_DIR / "manifest.json"


def _pin_threads() -> None:
    """Pin every knob that can change reduction order in a batched kernel.

    Must run before torch is imported for the OMP variables to take effect.
    """
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[var] = str(config.TORCH_THREADS)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def load_model() -> Any:
    """Load the encoder with every source of run-to-run drift pinned."""
    _pin_threads()
    import torch
    from sentence_transformers import SentenceTransformer

    torch.set_num_threads(config.TORCH_THREADS)
    torch.manual_seed(0)
    random.seed(0)
    np.random.seed(0)
    torch.set_grad_enabled(False)

    model = SentenceTransformer(config.MODEL_ID, device="cpu")
    model.max_seq_length = config.MAX_SEQ_LENGTH
    model.eval()
    return model


def encode(model: Any, texts: list[str]) -> np.ndarray:
    """Encode to normalized float32. Normalized because the index uses cosine."""
    vectors = model.encode(
        texts,
        batch_size=config.EMBED_BATCH_SIZE,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    return np.asarray(vectors, dtype=np.float32)


# Perturbing batch shape reorders floating point reductions, so vectors may
# differ in the last bits. That is rounding rather than nondeterminism, and it
# does not reach the probe: the cache is built once and all three index builds
# read it. Anything larger than this would be something else and must fail.
BATCH_SHAPE_TOLERANCE = 1e-6


@dataclass(frozen=True)
class DeterminismResult:
    label: str
    identical: bool
    max_abs_diff: float
    blocking: bool

    def line(self) -> str:
        verdict = "bitwise identical" if self.identical else "differs"
        note = "" if self.blocking else "  (informational)"
        return f"  {self.label:<34} {verdict:<18} max_abs_diff={self.max_abs_diff:.3e}{note}"

    def passed(self) -> bool:
        if self.blocking:
            return self.identical
        return self.max_abs_diff <= BATCH_SHAPE_TOLERANCE


def check_embedding_determinism(model: Any, documents: list[Document]) -> list[DeterminismResult]:
    """Two comparisons on the same ten documents.

    The first repeats an identical call. The second re-encodes those ten inside
    a different set of neighbours, which changes batch shape and padding. That
    second one is the realistic failure mode, because reduction order in a
    batched kernel depends on the shape of the batch rather than on the text.
    """
    sample = documents[:10]
    texts = [d.text for d in sample]

    first = encode(model, texts)
    second = encode(model, texts)
    same_batch = DeterminismResult(
        "same batch, encoded twice",
        bool(np.array_equal(first, second)),
        float(np.max(np.abs(first - second))) if first.size else 0.0,
        blocking=True,
    )

    # Pad with long documents so the batch is shaped differently, then pull the
    # same ten rows back out.
    padding = [d.text for d in sorted(documents[10:400], key=lambda d: -len(d.text))[:22]]
    mixed = encode(model, texts + padding)[: len(texts)]
    diff_batch = DeterminismResult(
        "different batch composition",
        bool(np.array_equal(first, mixed)),
        float(np.max(np.abs(first - mixed))) if first.size else 0.0,
        blocking=False,
    )
    return [same_batch, diff_batch]


def build_cache(documents: tuple[Document, ...], model: Any) -> np.ndarray:
    """Embed every document, reporting progress so a stall is visible."""
    config.EMBED_DIR.mkdir(parents=True, exist_ok=True)
    total = len(documents)
    block = 1_000
    out = np.zeros((total, config.EMBED_DIM), dtype=np.float32)
    for start in range(0, total, block):
        chunk = documents[start : start + block]
        out[start : start + len(chunk)] = encode(model, [d.text for d in chunk])
        print(f"[{min(start + block, total)}/{total}] embedded", flush=True)
    return out


def write_cache(documents: tuple[Document, ...], vectors: np.ndarray, model: Any) -> None:
    np.save(MATRIX_PATH, vectors)
    IDS_PATH.write_text(json.dumps([d.doc_id for d in documents]), encoding="utf-8")
    digest = hashlib.sha256(vectors.tobytes()).hexdigest()
    truncated, truncated_ids = count_truncated(model, documents)
    manifest = {
        "model_id": config.MODEL_ID,
        "dimensions": config.EMBED_DIM,
        "max_seq_length": config.MAX_SEQ_LENGTH,
        "batch_size": config.EMBED_BATCH_SIZE,
        "torch_threads": config.TORCH_THREADS,
        "normalized": True,
        "documents": len(documents),
        "matrix_sha256": digest,
        "tokenizer_truncated_documents": truncated,
        "tokenizer_truncated_share": round(truncated / len(documents), 6),
        "tokenizer_truncated_example_ids": truncated_ids[:10],
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def count_truncated(model: Any, documents: tuple[Document, ...]) -> tuple[int, list[str]]:
    """Exact count of documents whose text is cut by the 512 token limit.

    Text past the cut never reaches the encoder, so it is absent from the vector.
    Any later work that seeds a change into that tail would be seeding it into
    something the index cannot see, and would measure a spurious zero effect.
    """
    tokenizer = model.tokenizer
    truncated: list[str] = []
    block = 512
    for start in range(0, len(documents), block):
        chunk = documents[start : start + block]
        encoded = tokenizer([d.text for d in chunk], add_special_tokens=True, truncation=False)[
            "input_ids"
        ]
        for doc, ids in zip(chunk, encoded, strict=True):
            if len(ids) > config.MAX_SEQ_LENGTH:
                truncated.append(doc.doc_id)
    return len(truncated), truncated


def load_cache() -> tuple[list[str], np.ndarray]:
    ids = json.loads(IDS_PATH.read_text(encoding="utf-8"))
    vectors = np.load(MATRIX_PATH)
    if len(ids) != vectors.shape[0]:
        raise SystemExit("embedding cache is inconsistent: id count != row count")
    return list(ids), vectors


def main() -> int:
    from concordance.corpus import assert_ingest_invariants, read_corpus, read_qrels

    corpus = read_corpus()
    qrels = read_qrels()
    ceiling = assert_ingest_invariants(corpus, qrels)
    print(
        f"ingest assertions passed: {len(corpus.documents)} documents indexed, "
        f"{len(corpus.excluded_ids)} excluded",
        flush=True,
    )
    print(
        f"attainable ceiling: nDCG@10 {ceiling['ndcg10_ceiling']:.6f}, "
        f"recall@50 {ceiling['recall50_ceiling']:.6f}",
        flush=True,
    )

    model = load_model()
    print(f"\nembedding determinism check ({config.TORCH_THREADS} threads)", flush=True)
    results = check_embedding_determinism(model, list(corpus.documents))
    for result in results:
        print(result.line(), flush=True)
    if not all(r.passed() for r in results):
        print(
            "\nEmbedding is not reproducible at this thread count. Everything "
            "downstream would be contaminated. Lower TORCH_THREADS and re-run.",
            flush=True,
        )
        return 1

    print(f"\nembedding {len(corpus.documents)} documents", flush=True)
    vectors = build_cache(corpus.documents, model)
    write_cache(corpus.documents, vectors, model)
    print(f"\ncache written to {config.EMBED_DIR}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

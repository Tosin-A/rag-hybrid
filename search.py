"""
Hybrid retrieval: Chroma (dense) + BM25 (sparse), fused with RRF.

Dependencies: pip install chromadb sentence-transformers rank-bm25
"""

from __future__ import annotations

import json
import logging
import pickle
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import chromadb
from chromadb.utils import embedding_functions
from rank_bm25 import BM25Okapi

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent
INDEX_DIR = ROOT / ".index"
CHROMA_PATH = INDEX_DIR / "chroma"
BM25_PATH = INDEX_DIR / "bm25.pkl"
META_PATH = INDEX_DIR / "chunks_meta.json"
COLLECTION_NAME = "rag_hybrid_docs"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# RRF constant; 60 is a common default.
RRF_K = 60


def tokenize_for_bm25(text: str) -> list[str]:
    return re.findall(r"[a-zA-Z0-9]+", text.lower())


@dataclass(frozen=True)
class Hit:
    chunk_id: str
    text: str
    dense_rank: int | None
    sparse_rank: int | None
    rrf_score: float


def _load_meta() -> dict[str, Any]:
    if not META_PATH.is_file():
        raise FileNotFoundError(
            f"Index metadata not found at {META_PATH}. Run: python ingest.py"
        )
    return json.loads(META_PATH.read_text(encoding="utf-8"))


def _load_bm25() -> tuple[BM25Okapi, list[str], list[str]]:
    if not BM25_PATH.is_file():
        raise FileNotFoundError(f"BM25 index not found at {BM25_PATH}. Run: python ingest.py")
    data = pickle.loads(BM25_PATH.read_bytes())
    chunks: list[str] = data["chunks"]
    ids: list[str] = data["ids"]
    tokenized: list[list[str]] = data["tokenized"]
    return BM25Okapi(tokenized), chunks, ids


def _get_collection():
    ef = embedding_functions.SentenceTransformerEmbeddingFunction(model_name=EMBED_MODEL)
    client = chromadb.PersistentClient(path=str(CHROMA_PATH))
    return client.get_collection(name=COLLECTION_NAME, embedding_function=ef)


def reciprocal_rank_fusion(ranked_id_lists: list[list[str]], k: int = RRF_K) -> list[tuple[str, float]]:
    scores: dict[str, float] = {}
    for lst in ranked_id_lists:
        for rank, cid in enumerate(lst, start=1):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)


def hybrid_search(
    query: str,
    top_k_dense: int = 8,
    top_k_sparse: int = 8,
    top_k_final: int = 5,
) -> list[Hit]:
    """
    Return fused hits sorted by RRF score (higher is better).
    """
    query = (query or "").strip()
    if not query:
        return []

    _load_meta()
    bm25, chunks_by_id_order, ids = _load_bm25()
    id_to_text = dict(zip(ids, chunks_by_id_order, strict=True))

    collection = _get_collection()
    dense = collection.query(
        query_texts=[query],
        n_results=min(top_k_dense, len(ids)),
        include=["documents"],
    )
    dense_ids = dense["ids"][0] if dense["ids"] else []

    q_tokens = tokenize_for_bm25(query)
    scores = bm25.get_scores(q_tokens)
    sparse_order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[
        : min(top_k_sparse, len(scores))
    ]
    sparse_ids = [ids[i] for i in sparse_order]

    fused = reciprocal_rank_fusion([dense_ids, sparse_ids], k=RRF_K)[:top_k_final]

    dense_ranks = {cid: r for r, cid in enumerate(dense_ids, start=1)}
    sparse_ranks = {cid: r for r, cid in enumerate(sparse_ids, start=1)}

    hits: list[Hit] = []
    for cid, rrf in fused:
        hits.append(
            Hit(
                chunk_id=cid,
                text=id_to_text.get(cid, ""),
                dense_rank=dense_ranks.get(cid),
                sparse_rank=sparse_ranks.get(cid),
                rrf_score=rrf,
            )
        )
    return hits


def format_context(hits: list[Hit]) -> str:
    parts = []
    for i, h in enumerate(hits, start=1):
        parts.append(f"[{i}] (id={h.chunk_id})\n{h.text}")
    return "\n\n".join(parts)


if __name__ == "__main__":
    import sys

    q = " ".join(sys.argv[1:]).strip() or "What is hybrid search?"
    for h in hybrid_search(q):
        print(f"--- {h.chunk_id} rrf={h.rrf_score:.4f} dense#{h.dense_rank} sparse#{h.sparse_rank}")
        print(h.text[:500])
        print()

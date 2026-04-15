"""
Load data/docs.txt, chunk text, build Chroma (dense) + BM25 (sparse) indexes.

Dependencies: pip install chromadb sentence-transformers rank-bm25
"""

from __future__ import annotations

import argparse
import json
import logging
import pickle
import re
from pathlib import Path

import chromadb
from chromadb.utils import embedding_functions
from rank_bm25 import BM25Okapi

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "docs.txt"
INDEX_DIR = ROOT / ".index"
CHROMA_PATH = INDEX_DIR / "chroma"
META_PATH = INDEX_DIR / "chunks_meta.json"

DEFAULT_CHUNK_CHARS = 400
DEFAULT_CHUNK_OVERLAP = 80
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
COLLECTION_NAME = "rag_hybrid_docs"


def tokenize_for_bm25(text: str) -> list[str]:
    return re.findall(r"[a-zA-Z0-9]+", text.lower())


def chunk_text(
    text: str,
    chunk_chars: int = DEFAULT_CHUNK_CHARS,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[str]:
    text = text.strip()
    if not text:
        return []
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + chunk_chars, len(text))
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break
        start = max(0, end - overlap)
    return chunks


def run_ingest(
    docs_path: Path = DATA_PATH,
    chunk_chars: int = DEFAULT_CHUNK_CHARS,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> None:
    if not docs_path.is_file():
        raise FileNotFoundError(f"Missing corpus file: {docs_path}")

    raw = docs_path.read_text(encoding="utf-8")
    chunks = chunk_text(raw, chunk_chars=chunk_chars, overlap=overlap)
    if not chunks:
        raise ValueError("No chunks produced; check docs content.")

    INDEX_DIR.mkdir(parents=True, exist_ok=True)

    ids = [f"chunk_{i}" for i in range(len(chunks))]
    metadatas = [{"chunk_index": i, "source": str(docs_path.name)} for i in range(len(chunks))]

    ef = embedding_functions.SentenceTransformerEmbeddingFunction(model_name=EMBED_MODEL)
    client = chromadb.PersistentClient(path=str(CHROMA_PATH))
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=ef,
        metadata={"hnsw:space": "cosine"},
    )
    collection.add(ids=ids, documents=chunks, metadatas=metadatas)
    logger.info("Chroma collection %r: %d chunks", COLLECTION_NAME, len(chunks))

    tokenized = [tokenize_for_bm25(c) for c in chunks]
    bm25 = BM25Okapi(tokenized)

    bm25_payload = {
        "chunks": chunks,
        "ids": ids,
        "tokenized": tokenized,
    }
    (INDEX_DIR / "bm25.pkl").write_bytes(
        pickle.dumps(bm25_payload, protocol=pickle.HIGHEST_PROTOCOL)
    )

    META_PATH.write_text(
        json.dumps(
            {
                "embed_model": EMBED_MODEL,
                "collection": COLLECTION_NAME,
                "chroma_path": str(CHROMA_PATH),
                "num_chunks": len(chunks),
                "chunk_chars": chunk_chars,
                "overlap": overlap,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    logger.info("Wrote indexes under %s", INDEX_DIR)


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest docs into hybrid RAG indexes.")
    parser.add_argument(
        "--docs",
        type=Path,
        default=DATA_PATH,
        help="Path to text file to ingest",
    )
    parser.add_argument("--chunk-chars", type=int, default=DEFAULT_CHUNK_CHARS)
    parser.add_argument("--overlap", type=int, default=DEFAULT_CHUNK_OVERLAP)
    args = parser.parse_args()
    run_ingest(docs_path=args.docs, chunk_chars=args.chunk_chars, overlap=args.overlap)


if __name__ == "__main__":
    main()

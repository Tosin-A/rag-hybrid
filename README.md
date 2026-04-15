# RAG Hybrid

Local **Retrieval-Augmented Generation** pipeline: your text corpus is chunked and indexed twice (semantic + keyword), results are merged with **Reciprocal Rank Fusion (RRF)**, and a local **Ollama** model answers using only the retrieved passages.


## Setup

- **Python 3** with a virtual environment recommended.
- Install dependencies:

  ```bash
  python3 -m venv .venv
  source .venv/bin/activate   # Windows: .venv\Scripts\activate
  pip install -r requirements.txt
  ```

- First run needs network access to download the embedding model (Hugging Face cache).


## End-to-end flow

### 1. Corpus

You keep plain text in **`data/docs.txt`**. That file is the only source of truth the retriever sees; edit it and re-run ingest when your knowledge changes.

### 2. Ingest (`ingest.py`)

Ingest reads `data/docs.txt` and:

1. **Chunks** the text into overlapping segments (default ~400 characters with ~80 character overlap) so each piece fits the retriever and keeps some continuity across boundaries.
2. **Dense index (Chroma)**  
   Each chunk is embedded with **`sentence-transformers/all-MiniLM-L6-v2`** and stored in a persistent Chroma collection (`cosine` space). This captures **meaning** and paraphrases.
3. **Sparse index (BM25)**  
   The same chunks are tokenized (alphanumeric words, lowercased) and indexed with **BM25**. This favors **exact or rare terms** and keyword-style queries.
4. **On disk**  
   Everything lands under **`.index/`** (gitignored in practice): Chroma files, `bm25.pkl`, and `chunks_meta.json` (embedding model name, chunk counts, paths).

You must run ingest **before** search or the app, whenever `docs.txt` changes or you change chunking settings.

```bash
python ingest.py
# Optional: custom file or chunk size
python ingest.py --docs data/docs.txt --chunk-chars 400 --overlap 80
```

### 3. Hybrid search (`search.py`)

When you ask a question, **`hybrid_search(query)`** does not pick a single ranker—it combines two ranked lists:

1. **Dense retrieval**  
   The query is embedded with the same model as ingest; Chroma returns the top similar chunks by vector similarity.
2. **Sparse retrieval**  
   BM25 scores the query against all chunks and yields a keyword-ranked list.
3. **Fusion (RRF)**  
   For each chunk ID, scores are combined as  
   \(\sum 1 / (k + \text{rank})\)  
   across the two lists (with a fixed \(k\), default 60). IDs that rank well in **either** list rise to the top without hand-tuning weights between dense and sparse.

The function returns ordered **`Hit`** objects (chunk id, text, optional per-list ranks, fused score). **`format_context`** turns the top hits into a single string block suitable for prompting.

CLI smoke test:

```bash
python search.py your question words here
```

### 4. App (`app.py`)

The app is a simple **REPL**: it loops on `input("Ask: ")`, runs **`hybrid_search` → `format_context`**, builds a prompt that instructs the model to answer **using only that context**, and sends it to **Ollama** with model **`mistral`**.

- **Ollama** must be installed and running (e.g. the desktop app or `ollama serve`).
- The **`mistral`** model must be available locally (`ollama pull mistral`).

```bash
python app.py
```

If Ollama is down or the model is missing, you’ll see an error message; retrieval still works if the indexes exist.

### 5. Full pipeline in order

| Step | What happens |
|------|----------------|
| 1 | Put or update knowledge in `data/docs.txt`. |
| 2 | Run `python ingest.py` to build `.index/` (Chroma + BM25 + metadata). |
| 3 | (Optional) Run `python search.py …` to debug retrieval without generation. |
| 4 | Start Ollama and ensure `mistral` is pulled. |
| 5 | Run `python app.py`: ask questions → hybrid retrieval → Mistral answers from context only. |

```mermaid
flowchart LR
  subgraph ingest [Ingest]
    docs[data/docs.txt]
    chunk[Chunking]
    chroma[Chroma embeddings]
    bm25[BM25 index]
    docs --> chunk --> chroma
    chunk --> bm25
  end
  subgraph retrieve [Search]
    q[User query]
    d[Dense top-k]
    s[Sparse top-k]
    rrf[RRF fusion]
    q --> d
    q --> s
    d --> rrf
    s --> rrf
  end
  subgraph gen [App]
    ctx[Context string]
    llm[Ollama mistral]
    rrf --> ctx --> llm
  end
  chroma --> retrieve
  bm25 --> retrieve
```

## Project layout

| Path | Role |
|------|------|
| `data/docs.txt` | Source corpus |
| `ingest.py` | Build indexes from the corpus |
| `search.py` | Hybrid retrieval + `format_context` |
| `app.py` | CLI chat: retrieval + Ollama |
| `.index/` | Generated indexes (created by ingest) |
| `requirements.txt` | Python dependencies |

## Troubleshooting

- **`Run: python ingest.py`** (or missing `.index/chunks_meta.json`): indexes not built; run ingest from the `rag-hybrid` directory so paths resolve correctly.
- **`Ollama error`**: start Ollama and run `ollama pull mistral`.
- **`python` not found** on macOS: use `python3` or `python` inside an activated venv (`python3 -m venv .venv` creates a `python` shim in `.venv/bin` on most setups).

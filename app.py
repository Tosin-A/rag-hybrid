"""
CLI loop: hybrid retrieval + Ollama (local mistral). Requires Ollama running: `ollama serve`

Dependencies: pip install -r requirements.txt
Run: python app.py
"""

from __future__ import annotations

import ollama

from search import format_context, hybrid_search

while True:
    query = input("Ask: ").strip()
    if not query:
        continue

    hits = hybrid_search(query)
    context = format_context(hits) if hits else "(no retrieved context)"

    prompt = f"""Answer using ONLY this context:

{context}

Question: {query}
"""

    try:
        response = ollama.chat(
            model="mistral",
            messages=[{"role": "user", "content": prompt}],
        )
    except Exception as e:
        print(f"Ollama error: {e}\n(Is `ollama serve` running and is `mistral` pulled?)")
        continue

    msg = response.get("message") or {}
    print(msg.get("content", response))
    print()

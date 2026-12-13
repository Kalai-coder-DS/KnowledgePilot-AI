"""Check that the real embedding model loads and ranks a related passage first.

Run from the project folder:  python scripts/check_embeddings.py
The first run downloads BAAI/bge-small-en-v1.5 (about 130 MB) and caches it.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from knowledgepilot.adapters.embedder import EmbeddingError, SentenceTransformerEmbedder  # noqa: E402
from knowledgepilot.config import get_settings  # noqa: E402

PASSAGES = [
    "Employees receive twenty days of paid annual leave each year.",
    "Quarterly revenue grew because of strong cloud subscription sales.",
    "The office is closed on public holidays.",
]
QUESTION = "How much vacation time do staff get?"


def main() -> int:
    model = get_settings().embedding_model
    if model == "hashing-test":
        model = "BAAI/bge-small-en-v1.5"
    print(f"Loading {model} on CPU (first run downloads it)...")
    embedder = SentenceTransformerEmbedder(model)
    started = time.perf_counter()
    try:
        docs = embedder.embed_documents(PASSAGES)
        query = embedder.embed_query(QUESTION)
    except EmbeddingError as exc:
        print(f"FAILED: {exc}")
        return 1
    scores = [sum(a * b for a, b in zip(query, d, strict=True)) for d in docs]
    print(f"Loaded in {time.perf_counter() - started:.1f}s, dimension {embedder.dimension}")
    for score, text in sorted(zip(scores, PASSAGES, strict=True), reverse=True):
        print(f"  {score:.3f}  {text}")
    ok = scores.index(max(scores)) == 0
    print("OK: the leave passage ranks first." if ok else "UNEXPECTED: ranking looks wrong.")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

"""Measure retrieval quality on the evaluation set and write docs/evaluation.md.

Run from the project folder:

    python scripts/evaluate_retrieval.py            # similarity and MMR, 6 chunk settings
    python scripts/evaluate_retrieval.py --rerank   # also the cross-encoder (~90 MB download)
    python scripts/evaluate_retrieval.py --quick    # one chunk setting, for a fast check

Uses the embedding model from your .env (BAAI/bge-small-en-v1.5 by default). Your own
documents and data folder are not touched: the corpus is indexed in a temporary folder.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from knowledgepilot.adapters.embedder import EmbeddingError, create_embedder  # noqa: E402
from knowledgepilot.adapters.reranker import RerankError, create_reranker  # noqa: E402
from knowledgepilot.config import get_settings  # noqa: E402
from knowledgepilot.evaluation import evaluate, render_report  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rerank", action="store_true", help="also evaluate the reranker")
    parser.add_argument("--quick", action="store_true", help="only chunk size 800, overlap 150")
    parser.add_argument(
        "--output", type=Path, default=ROOT / "docs" / "evaluation.md", help="report path"
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)

    settings = get_settings()
    embedder = create_embedder(settings.embedding_model)
    reranker = create_reranker(settings.reranker_model) if args.rerank else None
    print(f"Embedding model: {settings.embedding_model}")
    started = time.perf_counter()
    try:
        dataset, results = evaluate(
            ROOT / "eval",
            settings,
            embedder,
            reranker,
            chunk_sizes=(800,) if args.quick else (500, 800, 1200),
            overlaps=(150,) if args.quick else (0, 150),
        )
    except (EmbeddingError, RerankError) as exc:
        print(f"FAILED: {exc}")
        return 1
    report = render_report(
        dataset,
        results,
        settings.embedding_model,
        settings.reranker_model if args.rerank else None,
        settings,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report, encoding="utf-8")
    print(f"Done in {time.perf_counter() - started:.0f}s. Report written to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

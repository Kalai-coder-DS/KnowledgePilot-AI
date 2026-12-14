"""Run the 60 evaluation questions through the full answer pipeline.

    python scripts/evaluate_answers.py              # all questions, real AI (uses quota)
    python scripts/evaluate_answers.py --limit 10   # first 10 questions only
    python scripts/evaluate_answers.py --delay 10   # wait longer between calls

Uses the provider, model and retrieval settings from your .env. Each answerable question
makes one AI call (no calls for questions below the similarity threshold). The report is
written to docs/answer-evaluation.md. Your own documents are not touched.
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
from knowledgepilot.adapters.llm import LLMError, create_provider  # noqa: E402
from knowledgepilot.adapters.reranker import create_reranker  # noqa: E402
from knowledgepilot.config import get_settings  # noqa: E402
from knowledgepilot.evaluation import evaluate_answers, render_answer_report  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--limit", type=int, default=None, help="only the first N questions")
    parser.add_argument("--delay", type=float, default=6.0, help="seconds between AI calls")
    parser.add_argument(
        "--output", type=Path, default=ROOT / "docs" / "answer-evaluation.md", help="report"
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)

    settings = get_settings()
    try:
        provider = create_provider(settings)
    except LLMError as exc:
        print(f"FAILED: {exc.message}")
        return 1
    reranker = (
        create_reranker(settings.reranker_model)
        if settings.retrieval_strategy == "rerank"
        else None
    )
    print(f"AI: {provider.name} / {provider.model}; embeddings: {settings.embedding_model}")
    started = time.perf_counter()
    try:
        dataset, runs = evaluate_answers(
            ROOT / "eval",
            settings,
            create_embedder(settings.embedding_model),
            provider,
            reranker,
            limit=args.limit,
            delay_s=args.delay if provider.name != "mock" else 0,
        )
    except EmbeddingError as exc:
        print(f"FAILED: {exc}")
        return 1
    report = render_answer_report(dataset, runs, f"{provider.name} / {provider.model}", settings)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report, encoding="utf-8")
    print(f"Done in {time.perf_counter() - started:.0f}s. Report written to {args.output}")
    return 0 if all(r.error is None for r in runs) else 1


if __name__ == "__main__":
    raise SystemExit(main())

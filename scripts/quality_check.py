"""One command to measure KnowledgePilot's quality on this computer.

Run from the project folder:

    python scripts/quality_check.py                 # retrieval only (no AI calls, ~2 min)
    python scripts/quality_check.py --answers 12    # also 12 questions through the real AI
    python scripts/quality_check.py --full          # all 6 chunk settings (slower)
    python scripts/quality_check.py --apply         # write the recommended threshold to .env

It indexes the fictional evaluation documents in eval/ in a temporary folder (your own
documents are never touched), measures how often the right page is found, recommends a
similarity threshold from the results, and writes docs/evaluation.md (and
docs/answer-evaluation.md with --answers). Nothing is changed in .env unless you pass
--apply, and the API key is never printed.
"""

from __future__ import annotations

import argparse
import logging
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from knowledgepilot.adapters.embedder import EmbeddingError, create_embedder  # noqa: E402
from knowledgepilot.config import Settings, get_settings  # noqa: E402
from knowledgepilot.evaluation import (  # noqa: E402
    ConfigResult,
    answer_metrics,
    best_threshold,
    evaluate,
    evaluate_answers,
    render_answer_report,
    render_report,
    retrieval_metrics,
    threshold_sweep,
)


def pick_current(results: list[ConfigResult], s: Settings) -> ConfigResult:
    """The result that matches the settings the app is using now, else the first."""
    for r in results:
        if (r.chunk_size, r.chunk_overlap, r.strategy) == (
            s.chunk_size,
            s.chunk_overlap,
            s.retrieval_strategy,
        ):
            return r
    for r in results:
        if r.strategy == s.retrieval_strategy:
            return r
    return results[0]


def apply_threshold(env_path: Path, value: float) -> str:
    """Set KP_SIMILARITY_THRESHOLD in .env, keeping every other line exactly as it was."""
    line = f"KP_SIMILARITY_THRESHOLD={value:.2f}"
    text = env_path.read_text(encoding="utf-8") if env_path.exists() else ""
    pattern = re.compile(r"^\s*KP_SIMILARITY_THRESHOLD\s*=.*$", re.MULTILINE)
    if pattern.search(text):
        text = pattern.sub(line, text)
    else:
        text = (text.rstrip("\n") + "\n" if text else "") + line + "\n"
    env_path.write_text(text, encoding="utf-8")
    return line


def pct(x: float | None) -> str:
    return "n/a" if x is None else f"{100 * x:.0f}%"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--full", action="store_true", help="try all 6 chunk settings")
    parser.add_argument("--answers", type=int, default=0, metavar="N", help="AI questions")
    parser.add_argument("--delay", type=float, default=6.0, help="seconds between AI calls")
    parser.add_argument("--apply", action="store_true", help="write threshold to .env")
    parser.add_argument("--env", type=Path, default=ROOT / ".env", help=argparse.SUPPRESS)
    parser.add_argument("--docs", type=Path, default=ROOT / "docs", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING)

    s = get_settings()
    print(f"Embedding model: {s.embedding_model}")
    print("Step 1 of 2: retrieval (no AI calls)...")
    started = time.perf_counter()
    try:
        embedder = create_embedder(s.embedding_model)
        dataset, results = evaluate(
            ROOT / "eval",
            s,
            embedder,
            None,
            chunk_sizes=(500, 800, 1200) if args.full else (s.chunk_size,),
            overlaps=(0, 150) if args.full else (s.chunk_overlap,),
            progress=lambda *_: None,
        )
    except EmbeddingError as exc:
        print(f"FAILED: {exc}")
        return 1
    args.docs.mkdir(parents=True, exist_ok=True)
    (args.docs / "evaluation.md").write_text(
        render_report(dataset, results, s.embedding_model, None, s), encoding="utf-8"
    )

    current = pick_current(results, s)
    m = retrieval_metrics(current.runs)
    chosen = best_threshold(threshold_sweep(current.runs))
    print(f"  Settings measured: {current.label}")
    print(f"  Right page in top 5 results (Hit@5): {pct(m.get('hit@5'))}")
    print(f"  Ranking quality (MRR@10): {m.get('mrr@10', 0):.3f}")
    if "all_sources@5" in m:
        print(f"  Multi-document questions with every source found: {pct(m['all_sources@5'])}")
    exit_code = 0
    if chosen:
        print(
            f"  Similarity threshold: now {s.similarity_threshold:.2f}, recommended "
            f"{chosen.threshold:.2f} (answers {pct(chosen.answered_ok)} of answerable "
            f"questions, refuses {pct(chosen.refused_ok)} of unanswerable ones)"
        )
        if args.apply and abs(chosen.threshold - s.similarity_threshold) > 1e-9:
            print(f"  Updated .env: {apply_threshold(args.env, chosen.threshold)}")
            print("  Restart the app to use it.")
        elif not args.apply and abs(chosen.threshold - s.similarity_threshold) > 1e-9:
            print("  Run again with --apply to write it to .env.")
    print(f"  Report: {args.docs / 'evaluation.md'} ({time.perf_counter() - started:.0f}s)")

    if args.answers > 0:
        from knowledgepilot.adapters.llm import LLMError, create_provider

        print(f"Step 2 of 2: {args.answers} questions through the AI (uses quota)...")
        try:
            provider = create_provider(s)
        except LLMError as exc:
            print(f"FAILED: {exc.message}")
            return 1
        _, runs = evaluate_answers(
            ROOT / "eval",
            s,
            embedder,
            provider,
            None,
            limit=args.answers,
            delay_s=args.delay if provider.name != "mock" else 0,
            progress=lambda *_: None,
        )
        a = answer_metrics(runs)
        (args.docs / "answer-evaluation.md").write_text(
            render_answer_report(dataset, runs, f"{provider.name} / {provider.model}", s),
            encoding="utf-8",
        )
        print(f"  Questions: {a['questions']}, errors: {a['errors']}")
        print(f"  Unanswerable questions correctly refused: {pct(a.get('unanswerable_refused'))}")
        print(f"  Answers citing the right page: {pct(a.get('cites_gold_page'))}")
        print(f"  Answers with only valid citations: {pct(a.get('valid_citations_only'))}")
        print(f"  Report: {args.docs / 'answer-evaluation.md'}")
        exit_code = 1 if a["errors"] else 0
    else:
        print("Step 2 of 2 skipped. Add --answers 12 to test real answers (uses AI quota).")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())

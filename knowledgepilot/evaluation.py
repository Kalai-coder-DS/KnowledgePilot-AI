"""Retrieval evaluation on a hand-written question set with known source pages.

The evaluation set lives in ``eval/``:

- ``corpus/manifest.json`` lists the documents (all fictional, written for this set);
- ``corpus/*.txt`` hold their text, one ``---page---`` marker per page;
- ``questions.jsonl`` holds the questions, each with a type and gold pages.

Every configuration is measured end to end through the real services: the documents
are uploaded, extracted, cleaned, chunked, embedded and searched exactly as in the app,
in a temporary data folder that is deleted afterwards.

Metrics
- Hit rate @K: share of answerable questions with a gold page in the top K passages.
- MRR @10: mean of 1/rank of the first passage from a gold page (0 if none in the top 10).
- All sources @5: for multi-page and conflicting questions, share where every gold page
  (or every gold document) appears in the top 5.
- Abstention: with a similarity threshold, answerable questions should pass and
  unanswerable ones should not. Reported for a sweep of thresholds.
"""

from __future__ import annotations

import json
import platform
import re
import shutil
import statistics
import tempfile
import time
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from knowledgepilot.adapters.embedder import Embedder
from knowledgepilot.adapters.reranker import Reranker
from knowledgepilot.adapters.vector_store import ChromaVectorStore
from knowledgepilot.config import Settings
from knowledgepilot.db import init_db
from knowledgepilot.services.documents import DocumentService
from knowledgepilot.services.indexing import IndexingService
from knowledgepilot.services.ingestion import IngestionService
from knowledgepilot.services.retrieval import RetrievalService

PAGE_MARK = "---page---"
ANSWERABLE = ("single", "multi", "paraphrase", "conflict")
KS = (3, 5, 8)


# ---------- dataset ----------


@dataclass(frozen=True)
class EvalDocument:
    id: str
    title: str
    pages: list[str]
    upload_as: str  # "pdf" or "txt"


@dataclass(frozen=True)
class Gold:
    doc: str
    pages: tuple[int, ...]  # empty = any page of that document


@dataclass(frozen=True)
class Question:
    id: str
    type: str
    question: str
    gold: tuple[Gold, ...]
    expected: str = ""

    @property
    def answerable(self) -> bool:
        return bool(self.gold)


@dataclass(frozen=True)
class Dataset:
    version: str
    documents: list[EvalDocument]
    questions: list[Question]


def load_dataset(eval_dir: Path) -> Dataset:
    manifest = json.loads((eval_dir / "corpus" / "manifest.json").read_text(encoding="utf-8"))
    docs = []
    for entry in manifest["documents"]:
        raw = (eval_dir / "corpus" / entry["source"]).read_text(encoding="utf-8")
        title, *pages = [p.strip() for p in raw.split(PAGE_MARK)]
        docs.append(EvalDocument(entry["id"], title, pages, entry["upload_as"]))
    questions = []
    for line in (eval_dir / "questions.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        q = json.loads(line)
        gold = tuple(Gold(g["doc"], tuple(g["pages"])) for g in q["gold"])
        questions.append(Question(q["id"], q["type"], q["question"], gold, q.get("expected", "")))
    known = {d.id for d in docs}
    for q in questions:
        for g in q.gold:
            if g.doc not in known:
                raise ValueError(f"{q.id}: unknown document {g.doc!r}")
    return Dataset(manifest["version"], docs, questions)


def build_file(doc: EvalDocument) -> tuple[str, bytes]:
    """Turn a corpus entry into the bytes a user would upload."""
    if doc.upload_as == "txt":
        return f"{doc.id}.txt", "\n\n".join(doc.pages).encode("utf-8")
    import pymupdf

    pdf = pymupdf.open()
    total = len(doc.pages)
    for n, text in enumerate(doc.pages, start=1):
        page = pdf.new_page()
        page.insert_text((72, 50), doc.title, fontsize=9)  # running header
        page.insert_textbox(pymupdf.Rect(72, 80, 523, 760), text, fontsize=11)
        page.insert_text((72, 800), f"Page {n} of {total}", fontsize=9)  # running footer
    pdf.set_metadata({"title": doc.title})
    data = pdf.tobytes()
    pdf.close()
    return f"{doc.id}.pdf", data


# ---------- running ----------


@dataclass
class QuestionRun:
    question: Question
    ranked: list[tuple[str, int, int]]  # (eval doc id, page_start, page_end) by rank
    best_similarity: float | None
    duration_ms: int


@dataclass
class ConfigResult:
    chunk_size: int
    chunk_overlap: int
    strategy: str
    chunks: int
    runs: list[QuestionRun] = field(default_factory=list)

    @property
    def label(self) -> str:
        return f"size {self.chunk_size}, overlap {self.chunk_overlap}, {self.strategy}"


def _matches(hit: tuple[str, int, int], gold: Gold) -> bool:
    doc, start, end = hit
    return doc == gold.doc and (not gold.pages or any(start <= p <= end for p in gold.pages))


def first_gold_rank(run: QuestionRun, limit: int = 10) -> int | None:
    for i, hit in enumerate(run.ranked[:limit], start=1):
        if any(_matches(hit, g) for g in run.question.gold):
            return i
    return None


def all_gold_found(run: QuestionRun, k: int = 5) -> bool:
    top = run.ranked[:k]
    units = [Gold(g.doc, (p,)) for g in run.question.gold for p in (g.pages or ())] + [
        g for g in run.question.gold if not g.pages
    ]
    return all(any(_matches(h, u) for h in top) for u in units)


def ingest(
    dataset: Dataset,
    base: Settings,
    data_dir: Path,
    embedder: Embedder,
    chunk_size: int,
    chunk_overlap: int,
) -> tuple[RetrievalService, dict[str, str], int]:
    """Upload and index the corpus in ``data_dir``. Returns the service, id map and chunks."""
    settings = base.model_copy(
        update={"data_dir": data_dir, "chunk_size": chunk_size, "chunk_overlap": chunk_overlap}
    )
    settings.ensure_dirs()
    conn = init_db(settings.db_path)
    store = ChromaVectorStore(settings.chroma_dir, embedder.model_name)
    indexer = IndexingService(conn, embedder, store)
    docs = DocumentService(conn, settings, vector_cleanup=store.delete_document)
    ingestion = IngestionService(conn, settings, store.delete_document, indexer)
    to_eval: dict[str, str] = {}
    for doc in dataset.documents:
        name, data = build_file(doc)
        outcome = docs.add_upload(name, data)
        if outcome.result != "added":
            raise RuntimeError(f"{doc.id}: upload failed ({outcome.message})")
        result = ingestion.process(outcome.document_id)
        stored = docs.get(outcome.document_id)
        if not result.ok or stored.status != "indexed":
            raise RuntimeError(f"{doc.id}: processing failed ({stored.error_code})")
        to_eval[outcome.document_id] = doc.id
    chunks = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    service = RetrievalService(conn, embedder, store, log_events=False)
    return service, to_eval, chunks


def run_questions(
    service: RetrievalService,
    to_eval: dict[str, str],
    questions: Iterable[Question],
    strategy: str,
    candidates: int = 20,
    depth: int = 10,
) -> list[QuestionRun]:
    runs = []
    for q in questions:
        started = time.perf_counter()
        outcome = service.retrieve(
            q.question, top_k=depth, candidates=max(candidates, depth), strategy=strategy
        )
        duration = int((time.perf_counter() - started) * 1000)
        ranked = [(to_eval[p.document_id], p.page, p.page_end or p.page) for p in outcome.passages]
        runs.append(QuestionRun(q, ranked, outcome.best_similarity, duration))
    return runs


# ---------- metrics ----------


def retrieval_metrics(runs: list[QuestionRun]) -> dict[str, float]:
    answerable = [r for r in runs if r.question.answerable]
    if not answerable:
        return {}
    ranks = [first_gold_rank(r) for r in answerable]
    out = {f"hit@{k}": sum(1 for x in ranks if x and x <= k) / len(ranks) for k in KS}
    out["mrr@10"] = sum(1 / x for x in ranks if x) / len(ranks)
    multi = [r for r in answerable if r.question.type in ("multi", "conflict")]
    if multi:
        out["all_sources@5"] = sum(all_gold_found(r) for r in multi) / len(multi)
    times = sorted(r.duration_ms for r in runs)
    out["latency_median_ms"] = statistics.median(times)
    out["latency_p90_ms"] = times[min(len(times) - 1, int(round(0.9 * (len(times) - 1))))]
    return out


def by_type(runs: list[QuestionRun], k: int = 5) -> dict[str, tuple[int, float]]:
    out = {}
    for t in ANSWERABLE:
        group = [r for r in runs if r.question.type == t]
        if group:
            hits = sum(1 for r in group if (first_gold_rank(r) or 99) <= k)
            out[t] = (len(group), hits / len(group))
    return out


@dataclass(frozen=True)
class ThresholdRow:
    threshold: float
    answered_ok: float  # answerable questions that pass the threshold
    refused_ok: float  # unanswerable questions that fall below it
    balanced: float


def threshold_sweep(
    runs: list[QuestionRun], thresholds: Iterable[float] | None = None
) -> list[ThresholdRow]:
    answerable = [r.best_similarity or 0.0 for r in runs if r.question.answerable]
    unanswerable = [r.best_similarity or 0.0 for r in runs if not r.question.answerable]
    if not answerable or not unanswerable:
        return []
    rows = []
    for t in thresholds or [round(0.20 + 0.05 * i, 2) for i in range(15)]:
        a = sum(s >= t for s in answerable) / len(answerable)
        u = sum(s < t for s in unanswerable) / len(unanswerable)
        rows.append(ThresholdRow(t, a, u, (a + u) / 2))
    return rows


def best_threshold(rows: list[ThresholdRow]) -> ThresholdRow | None:
    # Highest balanced accuracy; on a tie prefer the higher (more cautious) threshold.
    return max(rows, key=lambda r: (round(r.balanced, 6), r.threshold), default=None)


# ---------- report ----------


def _pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def render_report(
    dataset: Dataset,
    results: list[ConfigResult],
    embed_model: str,
    reranker_model: str | None,
    current: Settings,
) -> str:
    when = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    n_ans = sum(q.answerable for q in dataset.questions)
    lines = [
        "# Retrieval evaluation",
        "",
        "Generated by `python scripts/evaluate_retrieval.py`. Do not edit by hand; run the",
        "script again to refresh it.",
        "",
        f"- **Date:** {when}",
        f"- **Dataset:** version {dataset.version}, {len(dataset.documents)} fictional "
        f"documents, {len(dataset.questions)} questions ({n_ans} answerable, "
        f"{len(dataset.questions) - n_ans} unanswerable)",
        f"- **Embedding model:** {embed_model}",
        f"- **Reranker:** {reranker_model or 'not run'}",
        f"- **Machine:** {platform.system()} {platform.release()}, "
        f"{platform.processor() or platform.machine()}, Python {platform.python_version()}",
        "",
        "## Parameter experiments",
        "",
        "Hit rate and MRR use answerable questions only. 'All sources' covers multi-page and",
        "conflicting questions, where every gold page must appear in the top 5.",
        "",
        "| Chunk size | Overlap | Method | Passages | Hit@3 | Hit@5 | Hit@8 | MRR@10 "
        "| All sources@5 | Median ms |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    scored = []
    for r in results:
        m = retrieval_metrics(r.runs)
        scored.append((m, r))
        lines.append(
            f"| {r.chunk_size} | {r.chunk_overlap} | {r.strategy} | {r.chunks} "
            f"| {_pct(m['hit@3'])} | {_pct(m['hit@5'])} | {_pct(m['hit@8'])} "
            f"| {m['mrr@10']:.3f} | {_pct(m.get('all_sources@5', 0))} "
            f"| {m['latency_median_ms']:.0f} |"
        )
    best_m, best = max(scored, key=lambda x: (x[0]["hit@5"], x[0]["mrr@10"], -x[1].chunks))
    lines += [
        "",
        f"**Best configuration:** {best.label} (Hit@5 {_pct(best_m['hit@5'])}, "
        f"MRR@10 {best_m['mrr@10']:.3f}). Ties are broken by MRR, then by fewer passages.",
        "",
        "## Results by question type (best configuration, Hit@5)",
        "",
        "| Type | Questions | Hit@5 |",
        "|---|---|---|",
    ]
    for t, (n, rate) in by_type(best.runs).items():
        lines.append(f"| {t} | {n} | {_pct(rate)} |")

    rows = threshold_sweep(best.runs)
    chosen = best_threshold(rows)
    lines += [
        "",
        "## Similarity threshold (best configuration)",
        "",
        "A question passes when its best passage similarity is at or above the threshold.",
        "Answerable questions should pass; unanswerable ones should not.",
        "",
        "| Threshold | Answerable passed | Unanswerable refused | Balanced accuracy |",
        "|---|---|---|---|",
    ]
    for row in rows:
        mark = " **(best)**" if chosen and row.threshold == chosen.threshold else ""
        lines.append(
            f"| {row.threshold:.2f}{mark} | {_pct(row.answered_ok)} | {_pct(row.refused_ok)} "
            f"| {_pct(row.balanced)} |"
        )
    lines += [
        "",
        "## Current defaults compared with the measured best",
        "",
        "| Setting | Current | Measured best |",
        "|---|---|---|",
        f"| Chunk size | {current.chunk_size} | {best.chunk_size} |",
        f"| Chunk overlap | {current.chunk_overlap} | {best.chunk_overlap} |",
        f"| Method | {current.retrieval_strategy} | {best.strategy} |",
        f"| Similarity threshold | {current.similarity_threshold:.2f} | {chosen.threshold:.2f} |"
        if chosen
        else "| Similarity threshold | n/a | n/a |",
        "",
        "## Limits of this evaluation",
        "",
        "- The set is small (60 questions) and every document was written for it, so the",
        "  numbers show relative differences between settings, not real-world accuracy.",
        "- Most pages are shorter than 800 characters, so larger chunk sizes change little here.",
        "  Phase 12 extends the set with longer documents.",
        "- Unanswerable questions are few (9), so each one moves the refusal rate by about 11%.",
        "",
    ]
    return "\n".join(lines)


def evaluate(
    eval_dir: Path,
    base: Settings,
    embedder: Embedder,
    reranker: Reranker | None = None,
    chunk_sizes: Iterable[int] = (500, 800, 1200),
    overlaps: Iterable[int] = (0, 150),
    strategies: Iterable[str] = ("similarity", "mmr"),
    progress=print,
) -> tuple[Dataset, list[ConfigResult]]:
    dataset = load_dataset(eval_dir)
    strategies = list(strategies)
    if reranker is not None and "rerank" not in strategies:
        strategies.append("rerank")
    results: list[ConfigResult] = []
    work = Path(tempfile.mkdtemp(prefix="kp-eval-"))
    try:
        for size in chunk_sizes:
            for overlap in overlaps:
                if overlap >= size:
                    continue
                progress(f"Indexing corpus: chunk size {size}, overlap {overlap}")
                service, to_eval, chunks = ingest(
                    dataset, base, work / f"s{size}-o{overlap}", embedder, size, overlap
                )
                service.reranker = reranker
                for strategy in strategies:
                    runs = run_questions(service, to_eval, dataset.questions, strategy)
                    results.append(ConfigResult(size, overlap, strategy, chunks, runs))
                    m = retrieval_metrics(runs)
                    progress(
                        f"  {strategy:<10} hit@5 {_pct(m['hit@5']):>6}  mrr@10 {m['mrr@10']:.3f}"
                    )
                service.conn.close()
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return dataset, results


# ---------- answer evaluation (Phase 7) ----------


@dataclass
class AnswerRun:
    question: Question
    insufficient: bool
    cited: list[tuple[str, int]]  # (eval doc id, page) of cited sources
    flags: tuple[str, ...]
    answer: str
    latency_ms: int
    error: str | None = None


def _numbers(text: str) -> set[str]:
    return set(re.findall(r"\d+(?:\.\d+)?", text))


def answer_metrics(runs: list[AnswerRun]) -> dict[str, float | int]:
    ok = [r for r in runs if r.error is None]
    ans = [r for r in ok if r.question.answerable]
    una = [r for r in ok if not r.question.answerable]
    answered = [r for r in ans if not r.insufficient]
    out: dict[str, float | int] = {"questions": len(runs), "errors": len(runs) - len(ok)}
    if una:
        out["unanswerable_refused"] = sum(r.insufficient for r in una) / len(una)
    if ans:
        out["answerable_wrongly_refused"] = sum(r.insufficient for r in ans) / len(ans)
    if answered:
        out["valid_citations_only"] = sum(
            "citations_removed" not in r.flags for r in answered
        ) / len(answered)
        out["uncited_answers"] = sum("no_citations" in r.flags for r in answered) / len(answered)
        out["cites_gold_page"] = sum(
            any(_matches((d, p, p), g) for d, p in r.cited for g in r.question.gold)
            for r in answered
        ) / len(answered)
        numeric = [r for r in answered if _numbers(r.question.expected)]
        if numeric:
            out["expected_numbers_present"] = sum(
                _numbers(r.question.expected) <= _numbers(r.answer) for r in numeric
            ) / len(numeric)
            out["numeric_questions"] = len(numeric)
        conflicts = [r for r in answered if r.question.type == "conflict"]
        if conflicts:
            out["conflicts_cite_both"] = sum(
                {g.doc for g in r.question.gold} <= {d for d, _ in r.cited} for r in conflicts
            ) / len(conflicts)
    times = sorted(r.latency_ms for r in ok)
    if times:
        out["latency_median_ms"] = statistics.median(times)
        out["latency_p90_ms"] = times[min(len(times) - 1, int(round(0.9 * (len(times) - 1))))]
    return out


def evaluate_answers(
    eval_dir: Path,
    base: Settings,
    embedder: Embedder,
    provider,
    reranker: Reranker | None = None,
    limit: int | None = None,
    delay_s: float = 0.0,
    progress=print,
) -> tuple[Dataset, list[AnswerRun]]:
    from knowledgepilot.adapters.llm.base import LLMError
    from knowledgepilot.services.answers import AnswerService

    dataset = load_dataset(eval_dir)
    questions = dataset.questions[:limit] if limit else dataset.questions
    work = Path(tempfile.mkdtemp(prefix="kp-answers-"))
    runs: list[AnswerRun] = []
    try:
        progress(f"Indexing corpus: chunk size {base.chunk_size}, overlap {base.chunk_overlap}")
        service, to_eval, _ = ingest(
            dataset, base, work / "data", embedder, base.chunk_size, base.chunk_overlap
        )
        service.reranker = reranker
        service.candidates = base.retrieval_candidates
        service.top_k = base.top_k
        service.threshold = base.similarity_threshold
        service.strategy = base.retrieval_strategy
        service.mmr_lambda = base.mmr_lambda
        answers = AnswerService(service.conn, service, provider, base)
        for i, q in enumerate(questions, start=1):
            if i > 1 and delay_s:
                time.sleep(delay_s)
            started = time.perf_counter()
            try:
                _, msg = answers.ask(q.question)
            except LLMError as exc:
                runs.append(AnswerRun(q, False, [], (), "", 0, exc.code))
                progress(f"  {q.id} ERROR {exc.code}: {exc.message}")
                if exc.code in ("AUTH", "MISSING_KEY", "MODEL_NOT_FOUND"):
                    break  # every other question would fail the same way
                continue
            ms = int((time.perf_counter() - started) * 1000)
            cited = [(to_eval[c.document_id], c.page) for c in msg.cited_sources]
            runs.append(AnswerRun(q, msg.insufficient, cited, msg.flags, msg.content, ms))
            state = "refused" if msg.insufficient else f"cited {len(cited)}"
            progress(f"  {q.id} {q.type:<12} {state}")
        service.conn.close()
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return dataset, runs


def render_answer_report(
    dataset: Dataset, runs: list[AnswerRun], model: str, current: Settings
) -> str:
    m = answer_metrics(runs)
    when = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")

    def row(label: str, key: str, note: str) -> str:
        value = m.get(key)
        shown = "n/a" if value is None else _pct(float(value))
        return f"| {label} | {shown} | {note} |"

    lines = [
        "# Answer evaluation",
        "",
        "Generated by `python scripts/evaluate_answers.py`. Do not edit by hand.",
        "",
        f"- **Date:** {when}",
        f"- **Dataset:** version {dataset.version}, {m['questions']} questions run "
        f"({m['errors']} errors)",
        f"- **AI model:** {model}",
        f"- **Retrieval:** chunk {current.chunk_size}/{current.chunk_overlap}, "
        f"{current.retrieval_strategy}, top-{current.top_k}, threshold "
        f"{current.similarity_threshold:.2f}, embeddings {current.embedding_model}",
        "",
        "| Metric | Result | What it means |",
        "|---|---|---|",
        row("Unanswerable questions refused", "unanswerable_refused", "higher is better"),
        row(
            "Answerable questions wrongly refused",
            "answerable_wrongly_refused",
            "lower is better",
        ),
        row(
            "Answers with only valid citations",
            "valid_citations_only",
            "no invented source numbers",
        ),
        row("Answers with no citations", "uncited_answers", "lower is better"),
        row("Answers citing a gold page", "cites_gold_page", "cited the right page"),
        row(
            "Expected numbers present",
            "expected_numbers_present",
            "automatic check on questions with numbers; not a full correctness judgement",
        ),
        row("Conflicts citing both versions", "conflicts_cite_both", "higher is better"),
        "",
    ]
    if "latency_median_ms" in m:
        lines += [
            f"Latency per answer: median {m['latency_median_ms'] / 1000:.1f} s, "
            f"90th percentile {m['latency_p90_ms'] / 1000:.1f} s (includes waiting for the AI).",
            "",
        ]
    lines += [
        "## Answers for manual review",
        "",
        "Faithfulness (is every statement supported by the cited text?) still needs a human",
        "check; Phase 12 adds a structured review.",
        "",
        "| Id | Type | Result | Cited pages | Flags | Answer (first 160 characters) |",
        "|---|---|---|---|---|---|",
    ]
    for r in runs:
        if r.error:
            result, answer = f"error {r.error}", ""
        else:
            result = "refused" if r.insufficient else "answered"
            answer = " ".join(r.answer.split())[:160].replace("|", "/")
        cited = ", ".join(f"{d} p{p}" for d, p in r.cited) or "-"
        lines.append(
            f"| {r.question.id} | {r.question.type} | {result} | {cited} "
            f"| {', '.join(r.flags) or '-'} | {answer} |"
        )
    lines.append("")
    return "\n".join(lines)

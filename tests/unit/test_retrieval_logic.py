"""Phase 6: pure retrieval logic, highlighting, export and evaluation metrics."""

import csv
import io
from pathlib import Path

from knowledgepilot.adapters.reranker import WordOverlapReranker, create_reranker
from knowledgepilot.adapters.vector_store import VectorHit
from knowledgepilot.evaluation import (
    Gold,
    Question,
    QuestionRun,
    all_gold_found,
    best_threshold,
    first_gold_rank,
    load_dataset,
    retrieval_metrics,
    threshold_sweep,
)
from knowledgepilot.services import search_export
from knowledgepilot.services.retrieval import RetrievedPassage, SearchOutcome, mmr_select
from knowledgepilot.ui.components import highlight_html, query_terms, search_hit_html

ROOT = Path(__file__).resolve().parents[2]


def hit(cid, sim, vec):
    return VectorHit(cid, sim, {}, vec)


def test_mmr_skips_near_duplicates():
    hits = [
        hit("a", 0.90, [1.0, 0.0]),
        hit("a-copy", 0.89, [1.0, 0.0]),
        hit("b", 0.70, [0.0, 1.0]),
    ]
    assert [h.chunk_id for h in mmr_select(hits, 2, 0.5)] == ["a", "b"]
    # lambda 1.0 is plain similarity order
    assert [h.chunk_id for h in mmr_select(hits, 2, 1.0)] == ["a", "a-copy"]


def test_query_terms_and_highlight_escape_markup():
    terms = query_terms("How many days of annual leave do I get?")
    assert terms == ["many", "days", "annual", "leave", "get"]
    html = highlight_html("<script>x</script> Annual leave: 24 days", ["annual", "leave"])
    assert "<script>" not in html and "&lt;script&gt;" in html
    assert "<mark>Annual</mark> <mark>leave</mark>" in html
    assert highlight_html("a < b", []) == "a &lt; b"


def test_hit_card_escapes_label():
    html = search_hit_html(1, "<b>evil</b>.pdf", "Page 2", 0.8, 0.45, "text")
    assert "&lt;b&gt;evil" in html and "kp-chip ok" in html
    assert "kp-chip warn" in search_hit_html(1, "x", "Page 1", 0.3, 0.45, "t")


def passage(rank, text, label="Policy", sim=0.8):
    return RetrievedPassage("c", "d", label, 2, "page", None, text, sim, 2, rank)


def test_exports_include_sources_and_block_formulas():
    out = SearchOutcome(
        "leave?",
        [passage(1, "=HYPERLINK(evil)"), passage(2, "Line one")],
        "similarity",
        20,
        0.8,
        0.45,
        12,
    )
    md = search_export.to_markdown(out)
    assert "## 1. Policy, Page 2" in md and "> Line one" in md and "weak matches" not in md
    rows = list(csv.reader(io.StringIO(search_export.to_csv(out))))
    assert rows[0][:3] == ["rank", "document", "location"]
    assert rows[1][5] == "'=HYPERLINK(evil)"
    weak = SearchOutcome("x", [passage(1, "t", sim=0.2)], "mmr", 5, 0.2, 0.45, 3)
    assert not weak.sufficient and "weak matches" in search_export.to_markdown(weak)


def test_word_overlap_reranker():
    r = create_reranker("word-overlap-test")
    assert isinstance(r, WordOverlapReranker)
    assert r.score("annual leave", ["annual leave days", "revenue"]) == [1.0, 0.0]


# ---------- evaluation metrics ----------


def run(qtype, gold, ranked, best=0.8):
    q = Question("q", qtype, "?", tuple(gold))
    return QuestionRun(q, ranked, best, 5)


def test_gold_rank_and_all_sources():
    r = run("multi", [Gold("hr", (1, 2))], [("x", 1, 1), ("hr", 2, 2), ("hr", 1, 1)])
    assert first_gold_rank(r) == 2 and all_gold_found(r)
    assert not all_gold_found(run("multi", [Gold("hr", (1, 3))], [("hr", 1, 1)]))
    any_page = run("single", [Gold("lec", ())], [("lec", 7, 7)])
    assert first_gold_rank(any_page) == 1


def test_metrics_and_threshold_sweep():
    runs = [
        run("single", [Gold("a", (1,))], [("a", 1, 1)], best=0.8),
        run("single", [Gold("a", (2,))], [("b", 1, 1)] * 5 + [("a", 2, 2)], best=0.7),
        run("unanswerable", [], [("a", 1, 1)], best=0.3),
    ]
    m = retrieval_metrics(runs)
    assert m["hit@5"] == 0.5 and m["hit@8"] == 1.0
    assert abs(m["mrr@10"] - (1 + 1 / 6) / 2) < 1e-9
    rows = threshold_sweep(runs, [0.2, 0.5, 0.9])
    assert [(r.answered_ok, r.refused_ok) for r in rows] == [(1, 0), (1, 1), (0, 1)]
    assert best_threshold(rows).threshold == 0.5


def test_evaluation_set_is_consistent():
    ds = load_dataset(ROOT / "eval")
    assert len(ds.documents) == 6 and len(ds.questions) == 60
    assert len({q.id for q in ds.questions}) == 60
    types = [q.type for q in ds.questions]
    assert types.count("unanswerable") == 9 and types.count("conflict") == 6
    pages = {d.id: len(d.pages) for d in ds.documents}
    for q in ds.questions:
        assert q.answerable == (q.type != "unanswerable")
        for g in q.gold:
            assert all(1 <= p <= pages[g.doc] for p in g.pages), q.id

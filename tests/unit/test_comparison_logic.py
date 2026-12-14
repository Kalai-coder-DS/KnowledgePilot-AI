"""Phase 8: comparison parsing, verification rules and sentence diff (offline)."""

import pytest

from knowledgepilot.services.comparison import (
    ComparisonService,
    Source,
    parse_json_reply,
    parse_topics,
)
from knowledgepilot.services.text_diff import diff_sentences, sentences, word_diff_html


def test_parse_json_reply_tolerates_fences_and_text():
    assert parse_json_reply('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json_reply('Here it is: ["x", "y"] thanks') == ["x", "y"]
    with pytest.raises(ValueError):
        parse_json_reply("no json here")


def test_parse_topics_dedupes_and_limits():
    assert parse_topics("Annual leave, remote work\n- annual LEAVE\n;; expenses") == [
        "Annual leave",
        "remote work",
        "expenses",
    ]
    assert len(parse_topics("\n".join(f"t{i}" for i in range(20)))) == 8


def src(marker, letter):
    return Source(marker, letter, f"doc{letter}", letter, 1, "page", f"c{marker}", "t", 0.9)


def test_verify_removes_cross_document_citations_and_fixes_status():
    sources = [src(1, "A"), src(2, "B")]
    by_topic = {
        "leave": {"A": [1], "B": [2]},
        "pets": {"A": [], "B": []},
        "cars": {"A": [1], "B": []},
    }
    data = {
        "overview": "Both cover leave [S1][S2][S7].",
        "topics": [
            {
                "topic": "Leave",
                "status": "conflict",
                "summary": "20 vs 24 [S1][S2]",
                "documents": {"A": "20 days [S1]", "B": "24 days [S1][S2]"},
            },
            {"topic": "pets", "status": "same", "summary": "x", "documents": {}},
            {
                "topic": "cars",
                "status": "same",
                "summary": "y [S1]",
                "documents": {"A": "a [S1]", "B": "invented [S1]"},
            },
        ],
    }
    svc = ComparisonService(None, None, None, None)
    overview, results, flags = svc._verify(data, sources, by_topic, ["A", "B"])
    assert "[S7]" not in overview and "citations_removed" in flags
    leave, pets, cars = results
    assert leave.status == "conflict"
    assert leave.documents["B"] == "24 days [S2]" and "citations_removed" in leave.flags
    assert pets.status == "not_found"  # nothing retrieved: the AI cannot claim "same"
    assert cars.status == "partial" and cars.documents["B"] == "Not covered."


def test_missing_topic_is_flagged():
    svc = ComparisonService(None, None, None, None)
    _, results, _ = svc._verify(
        {"overview": "", "topics": []}, [src(1, "A")], {"leave": {"A": [1], "B": []}}, ["A", "B"]
    )
    assert results[0].flags == ["missing_from_reply"] and results[0].status == "partial"


def test_sentence_diff_finds_changes_with_pages():
    a = sentences(["Leave is 20 days. Sick leave is 10 days.", "Hotels up to 150 EUR."])
    b = sentences(["Leave is 24 days. Sick leave is 10 days.", "Hotels up to 150 EUR. New rule."])
    d = diff_sentences(a, b)
    kinds = [(c.kind, c.old_page, c.new_page) for c in d.changes]
    assert kinds == [("changed", 1, 1), ("added", None, 2)]
    assert d.unchanged == 2 and 0 < d.similarity < 1
    assert diff_sentences(a, a).changes == [] and diff_sentences(a, a).similarity == 1


def test_word_diff_marks_and_escapes():
    old, new = word_diff_html("Leave is <b>20</b> days", "Leave is <b>24</b> days")
    assert '<del class="kp-del">&lt;b&gt;20&lt;/b&gt;</del>' in old
    assert '<ins class="kp-ins">&lt;b&gt;24&lt;/b&gt;</ins>' in new

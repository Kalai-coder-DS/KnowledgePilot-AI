"""Phase 9: part splitting and page validation (offline)."""

from knowledgepilot.services.summaries import (
    Item,
    Summary,
    clean_items,
    page_block,
    split_parts,
    to_markdown,
)


def test_split_parts_keeps_page_order_and_budget():
    pages = {1: "a" * 400, 2: "b" * 400, 3: "c" * 400, 4: "d" * 1500}
    parts = split_parts(pages, budget=1000)
    assert [list(p) for p in parts] == [[1, 2], [3], [4]]
    assert len(parts[2][4]) == 1000  # an oversized page is cut, never sent whole
    assert split_parts({}, 1000) == []


def test_page_block_marks_pages():
    assert page_block({2: "Hello", 3: "  ", 4: "World"}) == "[p2]\nHello\n\n[p4]\nWorld"


def test_clean_items_drops_unknown_pages():
    raw = [
        {"text": "Leave is 24 days", "pages": [1, "p2", 9, 1]},
        {"text": "  ", "pages": [1]},
        {"text": "No pages"},
        "not a dict",
        {"text": "Term", "definition": " meaning ", "pages": ["x"]},
    ]
    items, removed = clean_items(raw, {1, 2}, with_definition=True)
    assert [(i.text, i.pages) for i in items] == [
        ("Leave is 24 days", [1, 2]),
        ("No pages", []),
        ("Term", []),
    ]
    assert items[2].definition == "meaning" and removed == 2
    assert clean_items("nonsense", {1}) == ([], 0)


def test_markdown_export():
    s = Summary(
        "d",
        "Policy",
        "section",
        "short",
        1,
        2,
        "",
        [Item("Gist.", [1])],
        [Item("Point", [2])],
        [],
        [Item("Leave", [1], "time off")],
        "m",
        1,
    )
    md = to_markdown(s)
    assert "Gist. (s. 1)" in md and "- Point (s. 2)" in md and "**Leave**: time off" in md

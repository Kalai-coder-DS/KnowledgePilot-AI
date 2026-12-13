import pytest

from knowledgepilot.adapters.chunker import chunk_page_text, chunk_pages
from knowledgepilot.adapters.extractors.base import split_logical_pages
from knowledgepilot.utils.cleaning import clean_pages, normalize, remove_repeated_edges


def test_normalize_fixes_hyphenation_spaces_and_controls():
    raw = "Informa-\ntion   retrieval works.\x00\n\n\n\nNext  para"
    assert normalize(raw) == "Information retrieval works.\n\nNext para"


def test_normalize_unicode_ligatures():
    assert normalize("ﬁle ﬂow") == "file flow"


def test_repeated_headers_and_page_numbers_removed():
    topics = ["revenue", "hiring", "research", "risks", "outlook"]
    pages = [
        f"ACME Report\nThis page covers {t}.\nMore detail on {t}.\nPage {n} of 5"
        for n, t in enumerate(topics, start=1)
    ]
    cleaned = remove_repeated_edges(pages)
    for t, text in zip(topics, cleaned, strict=True):
        assert "ACME Report" not in text
        assert "Page" not in text
        assert f"This page covers {t}." in text and f"More detail on {t}." in text


def test_repeated_body_line_on_short_pages_is_kept():
    pages = [f"Header\nBody text {n}.\nFooter" for n in range(5)]
    for text in remove_repeated_edges(pages):
        assert text.startswith("Body text")


def test_short_documents_keep_edges():
    pages = ["Title\nbody", "Title\nbody"]
    assert remove_repeated_edges(pages) == pages


def test_clean_pages_keeps_page_count():
    assert len(clean_pages(["a", "", "c"])) == 3


SENTENCE = "Retrieval augmented generation grounds answers in sources. "


def test_chunks_respect_size_limit():
    text = SENTENCE * 100
    chunks = chunk_page_text(text, 400, 80)
    assert len(chunks) > 5
    assert all(len(c) <= 400 for c in chunks)


def test_chunks_overlap_with_previous():
    chunks = chunk_page_text(SENTENCE * 40, 300, 100)
    for prev, nxt in zip(chunks, chunks[1:], strict=False):
        assert nxt[:30] in prev


def test_zero_overlap_loses_nothing():
    text = " ".join(f"word{i}" for i in range(500))
    chunks = chunk_page_text(text, 200, 0)
    assert " ".join(chunks).split() == text.split()


def test_prefers_paragraph_boundaries():
    paras = ["First paragraph " * 10, "Second paragraph " * 10, "Third paragraph " * 10]
    chunks = chunk_page_text("\n\n".join(p.strip() for p in paras), 200, 0)
    assert chunks[0].startswith("First") and chunks[0].rstrip().endswith("paragraph")
    assert any(c.startswith("Second") for c in chunks)


def test_long_token_is_hard_split():
    assert [len(c) for c in chunk_page_text("x" * 450, 200, 0)] == [200, 200, 50]


def test_tiny_tail_is_merged():
    text = SENTENCE * 6 + "End."
    chunks = chunk_page_text(text, 200, 40)
    assert chunks[-1].endswith("End.")
    assert len(chunks[-1]) > 20


def test_empty_text_gives_no_chunks():
    assert chunk_page_text("   \n ", 300, 50) == []


def test_chunks_never_cross_pages_and_keep_page_numbers():
    pages = [(1, SENTENCE * 20, "Intro"), (2, "", None), (3, SENTENCE * 5, "Methods")]
    chunks = chunk_pages(pages, 300, 50)
    assert {c.page for c in chunks} == {1, 3}
    assert [c.ordinal for c in chunks] == list(range(len(chunks)))
    assert all(c.section == ("Intro" if c.page == 1 else "Methods") for c in chunks)
    assert all(len(c.content_hash) == 64 for c in chunks)


def test_overlap_must_be_smaller_than_size():
    with pytest.raises(ValueError):
        chunk_pages([(1, "text", None)], 100, 100)


def test_logical_pages_group_blocks_and_track_headings():
    blocks = [
        ("Intro text " * 30, "Intro"),
        ("More intro " * 30, None),
        ("Policy text " * 30, "Policy"),
    ]
    pages = split_logical_pages(blocks, target=700)
    assert [p.number for p in pages] == list(range(1, len(pages) + 1))
    assert pages[0].heading == "Intro"
    assert pages[-1].heading == "Policy"
    assert "".join(p.text for p in pages).count("Policy text") == 30

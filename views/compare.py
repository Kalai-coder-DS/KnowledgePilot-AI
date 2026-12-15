import re
from html import escape

import streamlit as st

from knowledgepilot.adapters.llm import LLMError, create_provider
from knowledgepilot.services import text_diff
from knowledgepilot.services.comparison import (
    LETTERS,
    STATUS_LABELS,
    Comparison,
    parse_topics,
    to_markdown,
)
from knowledgepilot.ui.components import (
    compact,
    empty_state,
    explainer,
    highlight_html,
    md_cited,
    page_header,
)
from knowledgepilot.ui.preview import source_dialog
from knowledgepilot.ui.state import comparisons, documents, settings

page_header(
    "Compare",
    "See how 2 to 4 documents agree, differ or conflict, topic by topic.",
)
explainer(
    what="Compares 2 to 4 documents topic by topic, and shows exact wording changes between "
    "two versions of a document.",
    why="Differences and contradictions between documents, such as two versions of a "
    "policy, are easy to miss when reading them one by one.",
    how="Choose the documents, type the topics to compare (or let the AI suggest them), and "
    "press Compare. For two documents you can also show every changed sentence, without AI.",
    results="Each topic gets a status: Same, Different details, Conflict (incompatible "
    "facts), Only some documents, or Not covered. Every statement cites the passages it is "
    "based on, and a statement about one document may only cite that document.",
    advanced="For each topic the closest passages are retrieved from each document "
    "separately. If a document has no passage above the similarity threshold, it is marked "
    "'Not covered' before the AI is involved, and the status is corrected by code if the AI "
    "disagrees. 'Overall similarity' compares the average meaning of all passages of two "
    "documents (1.00 means identical in meaning). Wording changes come from a sentence-by-"
    "sentence comparison of the extracted text, not from the AI.",
)

s = settings()
svc = comparisons()
docs = documents()
indexed = docs.list_documents(statuses=["indexed"], sort="name")
if len(indexed) < 2:
    empty_state(
        "Two indexed documents are needed",
        "Upload at least two documents and wait until they show Indexed in the Library.",
    )
    st.page_link("views/upload.py", label="Go to Upload", icon=":material/upload_file:")
    st.stop()

labels = {d.id: d.label for d in indexed}
by_id = {d.id: d for d in indexed}
ai_error: LLMError | None = None
try:
    create_provider(s)
except LLMError as exc:
    ai_error = exc

CHIP = {"same": "ok", "different": "info", "conflict": "err", "partial": "warn", "not_found": ""}


def letter_html(letter: str) -> str:
    return f'<span class="kp-letter">{escape(letter)}</span>'


def status_chip(status: str) -> str:
    return f'<span class="kp-chip {CHIP.get(status, "")}">{escape(STATUS_LABELS[status])}</span>'


# ---------- result rendering ----------


def show_comparison(c: Comparison, where: str) -> None:
    letters = [d["letter"] for d in c.documents]
    names = {d["letter"]: d["label"] for d in c.documents}
    st.markdown(
        " ".join(f"{letter_html(d['letter'])}{escape(d['label'])}" for d in c.documents),
        unsafe_allow_html=True,
    )
    if c.similarity:
        cols = st.columns(min(3, len(c.similarity)))
        ids = {d["id"]: d["letter"] for d in c.documents}
        for col, pair in zip(cols * 3, c.similarity, strict=False):
            col.metric(
                f"Overall similarity {ids.get(pair['a'], '?')}-{ids.get(pair['b'], '?')}",
                f"{pair['value']:.2f}",
                help="Average meaning of all passages, compared without AI. 1.00 = same.",
            )
    if "citations_removed" in c.flags:
        st.warning(
            "The AI cited passages it was not given, or cited one document's passage for "
            "another. Those citations were removed; flagged topics need a closer look.",
            icon=":material/warning:",
        )
    if c.overview:
        st.markdown("**Overview**")
        st.markdown(md_cited(c.overview))

    header = "".join(f"<th>{letter_html(x)}</th>" for x in letters)
    rows = []
    for t in c.topics:
        marks = "".join(
            f"<td>{'Covered' if t.covered.get(x) else 'Not covered'}</td>" for x in letters
        )
        rows.append(f"<tr><td>{escape(t.topic)}</td><td>{status_chip(t.status)}</td>{marks}</tr>")
    st.markdown(
        f'<table class="kp-matrix"><tr><th>Topic</th><th>Status</th>{header}</tr>'
        f"{''.join(rows)}</table>",
        unsafe_allow_html=True,
    )

    for i, t in enumerate(c.topics):
        with st.container(border=True):
            st.markdown(
                f"<b>{escape(t.topic)}</b> &nbsp;{status_chip(t.status)}", unsafe_allow_html=True
            )
            if t.summary:
                st.markdown(md_cited(t.summary))
            cols = st.columns(len(letters))
            for col, x in zip(cols, letters, strict=True):
                col.markdown(
                    f"{letter_html(x)}<small>{escape(names[x])}</small>", unsafe_allow_html=True
                )
                col.markdown(md_cited(t.documents.get(x, "")) or "_No statement returned._")
            if t.flags:
                st.caption("Flagged: " + ", ".join(f.replace("_", " ") for f in t.flags))
            markers = sorted(
                {
                    int(m)
                    for text in [t.summary, *t.documents.values()]
                    for m in re.findall(r"\[S(\d+)\]", text or "")
                }
            )
            sources = [src for m in markers if (src := c.source(m))]
            if sources:
                with st.expander(f"Sources for this topic ({len(sources)})"):
                    terms = [w for w in t.topic.lower().split() if len(w) > 2]
                    for src in sources:
                        meta = (
                            f"[S{src.marker}] {letter_html(src.letter)}{escape(src.label)} · "
                            f"{src.page_word.title()} {src.page} · similarity {src.similarity:.2f}"
                        )
                        body = highlight_html(compact(src.text), terms)
                        st.markdown(
                            f'<div class="kp-passage-meta">{meta}</div>'
                            f'<div class="kp-passage">{body}</div>',
                            unsafe_allow_html=True,
                        )
                        if src.document_id in by_id and st.button(
                            f"Open {src.page_word} {src.page}",
                            key=f"{where}_cmp_{c.id}_{i}_{src.marker}",
                            icon=":material/open_in_new:",
                        ):
                            source_dialog(src.document_id, src.page, src.chunk_id, terms)

    e1, e2, _ = st.columns([1, 1, 3])
    e1.download_button(
        "Export Markdown",
        to_markdown(c),
        file_name="comparison.md",
        mime="text/markdown",
        icon=":material/download:",
        width="stretch",
        key=f"{where}_cmp_export_{c.id}",
    )
    if e2.button(
        "Delete", icon=":material/delete:", width="stretch", key=f"{where}_cmp_del_{c.id}"
    ):
        svc.delete(c.id)
        st.session_state.pop("kp_cmp", None)
        st.rerun()
    st.caption(
        f"Created {c.created_at} UTC · {c.model or 'no AI call needed'} · "
        f"{len(c.sources)} passages used"
    )


def show_wording_changes(a_id: str, b_id: str) -> None:
    a, b = by_id[a_id], by_id[b_id]
    try:
        with st.spinner("Comparing the text sentence by sentence..."):
            result = text_diff.diff_sentences(
                text_diff.document_sentences(docs.file_path(a), a.file_type),
                text_diff.document_sentences(docs.file_path(b), b.file_type),
            )
    except Exception:
        st.error("The files could not be read for comparison. They may have been moved.")
        return
    counts = {k: sum(c.kind == k for c in result.changes) for k in ("changed", "removed", "added")}
    m = st.columns(4)
    m[0].metric("Identical sentences", f"{100 * result.similarity:.0f}%")
    m[1].metric("Changed", counts["changed"])
    m[2].metric(f"Only in {LETTERS[0]}", counts["removed"])
    m[3].metric(f"Only in {LETTERS[1]}", counts["added"])
    if result.truncated:
        st.info(f"Only the first {text_diff.MAX_SENTENCES:,} sentences of each file were compared.")
    if not result.changes:
        st.success("The two documents contain the same sentences.")
        return
    kinds = st.pills(
        "Show",
        ["changed", "removed", "added"],
        selection_mode="multi",
        default=["changed", "removed", "added"],
        format_func=lambda k: {"changed": "Changed", "removed": "Only in A", "added": "Only in B"}[
            k
        ],
    )
    shown = [c for c in result.changes if c.kind in (kinds or [])]
    for ch in shown[:300]:
        if ch.kind == "changed":
            old, new = text_diff.word_diff_html(ch.old, ch.new)
        else:
            old = escape(ch.old) if ch.old else "<i>Not in this document</i>"
            new = escape(ch.new) if ch.new else "<i>Not in this document</i>"
        where_a = f"A · {a.page_word.title()} {ch.old_page}" if ch.old_page else "A"
        where_b = f"B · {b.page_word.title()} {ch.new_page}" if ch.new_page else "B"
        st.markdown(
            f'<div class="kp-change"><div><span class="kp-where">{where_a}</span>{old}</div>'
            f'<div><span class="kp-where">{where_b}</span>{new}</div></div>',
            unsafe_allow_html=True,
        )
    if len(shown) > 300:
        st.caption(f"Showing the first 300 of {len(shown):,} changes.")


# ---------- page ----------

saved = svc.list_saved()
tab_new, tab_saved = st.tabs(["New comparison", f"Saved comparisons ({len(saved)})"])

with tab_new:
    chosen = st.multiselect(
        "Documents (2 to 4)",
        list(labels),
        format_func=lambda d: labels[d],
        max_selections=4,
        placeholder="Choose documents",
    )
    if len(chosen) >= 2:
        st.markdown(
            " ".join(
                f"{letter_html(x)}{escape(labels[d])}"
                for x, d in zip(LETTERS, chosen, strict=False)
            ),
            unsafe_allow_html=True,
        )
    mode_options = ["Topics (AI)"] + (["Wording changes"] if len(chosen) == 2 else [])
    mode = st.segmented_control("Comparison", mode_options, default="Topics (AI)")

    if mode == "Wording changes" and len(chosen) == 2:
        show_wording_changes(chosen[0], chosen[1])
    elif mode == "Topics (AI)":
        if ai_error:
            st.warning(ai_error.message, icon=":material/key:")
        topics_text = st.text_area(
            "Topics to compare",
            key="kp_cmp_topics",
            placeholder="One per line, for example:\nannual leave\nremote work\nexpense claims",
            height=120,
        )
        c1, c2, _ = st.columns([1, 1, 2])
        suggest = c1.button(
            "Suggest topics",
            icon=":material/auto_awesome:",
            disabled=len(chosen) < 2 or ai_error is not None,
            width="stretch",
        )
        run = c2.button(
            "Compare",
            type="primary",
            icon=":material/compare_arrows:",
            disabled=len(chosen) < 2 or ai_error is not None,
            width="stretch",
        )
        if suggest:
            try:
                with st.spinner("Reading the start of each document..."):
                    st.session_state.kp_cmp_topics = "\n".join(svc.suggest_topics(chosen))
                st.rerun()
            except LLMError as exc:
                st.error(exc.message)
        if run:
            topics = parse_topics(topics_text)
            if not topics:
                st.warning("Add at least one topic, or press Suggest topics.")
            else:
                try:
                    with st.spinner(
                        f"Comparing {len(topics)} topics across {len(chosen)} documents..."
                    ):
                        result = svc.compare(chosen, topics)
                    st.session_state.kp_cmp = result.id
                    st.rerun()
                except LLMError as exc:
                    st.error(exc.message, icon=":material/error:")
                except ValueError as exc:
                    st.warning(str(exc))
        current = svc.get(st.session_state["kp_cmp"]) if st.session_state.get("kp_cmp") else None
        if current:
            st.divider()
            show_comparison(current, "new")

with tab_saved:
    if not saved:
        st.caption(
            "Comparisons you run are saved here, so you can reopen them without new AI calls."
        )
    else:
        pick = st.selectbox(
            "Saved comparison",
            [x.id for x in saved],
            format_func=lambda i: next(
                f"{x.title} · {x.created_at[:16]}" for x in saved if x.id == i
            ),
        )
        found = svc.get(pick)
        if found:
            show_comparison(found, "saved")

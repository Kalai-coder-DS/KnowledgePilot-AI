import re

import streamlit as st

from knowledgepilot.services import search_export
from knowledgepilot.services.retrieval import STRATEGY_LABELS, RetrievedPassage, SearchOutcome
from knowledgepilot.ui.components import (
    empty_state,
    explainer,
    highlight_html,
    query_terms,
    search_hit_html,
)
from knowledgepilot.ui.state import documents, retrieval, settings

st.title("Search")
explainer(
    what="Finds the passages in your documents whose meaning is closest to your question, "
    "and shows exactly where each one comes from. It does not write an answer.",
    why="It finds relevant text even when your words differ from the document's words, "
    "for example 'vacation' finds 'annual leave'.",
    how="Type a question or phrase. Optionally limit the search to a collection or to "
    "chosen documents, then open any result to see it on its page.",
    results="Similarity runs from 0 to 1; higher means closer in meaning, not proof that a "
    "passage is correct. Green scores are above the similarity threshold. If nothing reaches "
    "it, the page says so, and the Ask page will refuse to answer rather than guess.",
    advanced="Your question is turned into a vector with the same local model used for the "
    "passages. ChromaDB returns the nearest candidates (20 by default) using cosine "
    "similarity, and one method picks the final results: closest meaning; MMR, which "
    "skips near-duplicate passages so more distinct evidence fits; or a cross-encoder "
    "reranker that reads the question and each passage together.",
)

s = settings()
svc = documents()
indexed = svc.list_documents(statuses=["indexed"], sort="name")
if not indexed:
    empty_state(
        "Nothing to search yet",
        "Upload documents and wait until they show Indexed in the Library.",
    )
    st.page_link("views/upload.py", label="Go to Upload", icon=":material/upload_file:")
    st.stop()

pending = len(
    svc.list_documents(statuses=["uploaded", "extracting", "chunking", "processed", "embedding"])
)
if pending:
    st.caption(
        f"{pending} document{'s are' if pending != 1 else ' is'} still being indexed "
        "and will appear in results when ready."
    )

# ---------- query and options ----------

with st.form("kp_search_form", border=False):
    q_col, b_col = st.columns([6, 1], vertical_alignment="bottom")
    query = q_col.text_input(
        "Question or phrase",
        placeholder="e.g. How many days of annual leave do employees get?",
        max_chars=500,
    )
    submitted = b_col.form_submit_button(
        "Search", type="primary", icon=":material/search:", width="stretch"
    )
    with st.expander("Search options", icon=":material/tune:"):
        o1, o2 = st.columns(2)
        collections = svc.list_collections()
        coll_names = {c.id: c.name for c in collections}
        coll = o1.selectbox(
            "Collection",
            [None, *coll_names],
            format_func=lambda c: "All collections" if c is None else coll_names[c],
        )
        labels = {d.id: d.label for d in indexed}
        chosen_docs = o2.multiselect(
            "Only these documents",
            list(labels),
            format_func=lambda d: labels[d],
            placeholder="All indexed documents",
        )
        o3, o4 = st.columns(2)
        strategies = list(STRATEGY_LABELS)
        strategy = o3.selectbox(
            "Method",
            strategies,
            index=strategies.index(s.retrieval_strategy),
            format_func=STRATEGY_LABELS.get,
            help="Reranking downloads a second small model (about 90 MB) the first time.",
        )
        top_k = o4.slider("Results to show", 3, 10, s.top_k)

if submitted:
    if not query.strip():
        st.warning("Type a question or phrase first.")
    else:
        with st.spinner("Searching your documents..."):
            try:
                st.session_state.kp_search = retrieval().retrieve(
                    query,
                    top_k=top_k,
                    strategy=strategy,
                    document_ids=chosen_docs or None,
                    collection_id=coll,
                )
            except Exception:
                st.session_state.pop("kp_search", None)
                st.error(
                    "Search failed. If this is the first search, the embedding model may "
                    "still be downloading; check your internet connection and try again."
                )

outcome: SearchOutcome | None = st.session_state.get("kp_search")
if outcome is None:
    st.stop()


# ---------- results ----------


@st.dialog("Source", width="large")
def open_source(p: RetrievedPassage) -> None:
    doc = svc.get(p.document_id)
    if doc is None:
        st.error("This document has been deleted.")
        return
    st.caption(f"{doc.label} · {p.page_word.title()} {p.page}")
    terms = query_terms(outcome.query)
    try:
        if doc.file_type == "pdf":
            st.image(svc.preview_pdf_page(doc, p.page), width="stretch")
        else:
            with st.container(height=480):
                for c in svc.list_chunks(doc.id, p.page):
                    style = "" if c.id == p.chunk_id else ' style="opacity:0.6"'
                    st.markdown(
                        f'<div class="kp-passage"{style}>{highlight_html(c.text, terms)}</div>',
                        unsafe_allow_html=True,
                    )
            st.caption("The matching passage is shown at full strength.")
    except Exception:
        st.error("This file could not be previewed. It may have been moved or damaged.")


passages = outcome.passages
method = STRATEGY_LABELS.get(outcome.strategy, outcome.strategy)
for note in outcome.notes:
    st.info(note, icon=":material/info:")

if not passages:
    empty_state(
        "No passages found",
        "No indexed passage matched within this scope. Try all documents or other words.",
    )
    st.stop()

best = outcome.best_similarity or 0.0
if outcome.sufficient:
    verdict = (
        f"<b>Relevant evidence found.</b> Best similarity {best:.2f} is above the "
        f"threshold of {outcome.threshold:.2f}."
    )
else:
    verdict = (
        f"<b>Nothing is close enough.</b> Best similarity {best:.2f} is below the threshold of "
        f"{outcome.threshold:.2f}, so your documents probably do not cover this. "
        "The Ask page would say so instead of guessing."
    )
st.markdown(
    f'<div class="kp-evidence">{verdict}<br>{len(passages)} of {outcome.candidates} passages '
    f"considered · {method} · {outcome.duration_ms:,} ms</div>",
    unsafe_allow_html=True,
)

terms = query_terms(outcome.query)


def compact(text: str) -> str:
    """Collapse blank lines for display; the stored passage is unchanged."""
    return re.sub(r"\n\s*\n+", "\n", text).strip()


def show(items: list[RetrievedPassage]) -> None:
    for p in items:
        location = f"{p.page_word.title()} {p.page}" + (f" · {p.section}" if p.section else "")
        st.markdown(
            search_hit_html(
                p.rank,
                p.document_label,
                location,
                p.similarity,
                outcome.threshold,
                highlight_html(compact(p.text), terms),
                p.rerank_score,
            ),
            unsafe_allow_html=True,
        )
        if st.button(
            f"Open {p.page_word} {p.page}",
            key=f"open_{p.rank}_{p.chunk_id}",
            icon=":material/open_in_new:",
        ):
            open_source(p)


if outcome.sufficient:
    show(passages)
else:
    with st.expander("Show the closest passages anyway"):
        show(passages)

e1, e2, _ = st.columns([1, 1, 3])
e1.download_button(
    "Export Markdown",
    search_export.to_markdown(outcome),
    file_name="search-results.md",
    mime="text/markdown",
    icon=":material/download:",
    width="stretch",
)
e2.download_button(
    "Export CSV",
    search_export.to_csv(outcome),
    file_name="search-results.csv",
    mime="text/csv",
    icon=":material/table:",
    width="stretch",
)

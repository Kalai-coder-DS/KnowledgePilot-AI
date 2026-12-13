from html import escape

import streamlit as st

from knowledgepilot.services.documents import Document
from knowledgepilot.ui.components import (
    STATUS_LABELS,
    doc_card_html,
    empty_state,
    explainer,
    format_size,
)
from knowledgepilot.ui.state import documents, ingestion, retrieval, worker

st.title("Library")
explainer(
    what="Lists every document in your workspace with its type, status and details.",
    why="You can find documents quickly, check that they were processed, and remove ones "
    "you no longer need.",
    how="Search by name or title, filter by type, status or collection, then use the buttons "
    "on a card to view, reprocess or delete it.",
    results="'Queued', 'Extracting text' and 'Indexing for search' mean the file is still being "
    "prepared. 'Indexed' means its passages are searchable. 'Failed' shows the reason, and "
    "Redo tries again.",
    advanced="Each passage is about 800 characters with 150 characters of overlap with the "
    "previous one, and never crosses a page boundary, so every passage has an exact page "
    "number for citations. DOCX and TXT files have no printed pages, so they are divided into "
    "sections of about 3,000 characters instead.",
)

svc = documents()


def plural(n: int, word: str) -> str:
    return f"{n:,} {word}" + ("" if n == 1 else "s")


WORKING = {"uploaded", "extracting", "chunking", "processed", "embedding"}


@st.dialog("Document", width="large")
def view(doc: Document) -> None:
    st.caption(doc.display_name)
    unit = doc.page_word
    tab_page, tab_passages = st.tabs(["Original", "Pages and passages"])
    with tab_page:
        try:
            if doc.file_type == "pdf":
                pages = doc.page_count or 1
                page = st.number_input("Page", min_value=1, max_value=pages, value=1, step=1)
                st.image(svc.preview_pdf_page(doc, int(page)), width="stretch")
            else:
                text = svc.preview_text(doc)
                with st.container(height=420):
                    st.text(text or "No text to preview.")
                st.caption("Showing the beginning of the document.")
        except Exception:
            st.error("This file could not be previewed. It may have been moved or damaged.")
    with tab_passages:
        if doc.status == "failed":
            st.warning(
                "No passages: this document could not be processed. See the reason on its card."
            )
            return
        if doc.status not in ("processed", "indexed"):
            st.info("Passages appear here once the document has been processed.")
            return
        st.write(
            f"{plural(doc.chunk_count, 'passage')} from {plural(doc.page_count or 0, unit)} · "
            f"{plural(doc.word_count or 0, 'word')}"
        )
        pages = svc.pages_with_chunks(doc.id)
        choice = st.selectbox(
            f"Show {unit}",
            ["All"] + pages,
            format_func=lambda p: p if p == "All" else f"{unit.title()} {p}",
        )
        chunks = svc.list_chunks(doc.id, None if choice == "All" else int(choice))
        with st.container(height=460):
            for c in chunks[:200]:
                section = f" · {escape(c.section)}" if c.section else ""
                st.markdown(
                    f'<div class="kp-passage-meta">Passage {c.ordinal + 1} · '
                    f"{unit.title()} {c.page}{section} · {len(c.text)} characters</div>"
                    f'<div class="kp-passage">{escape(c.text)}</div>',
                    unsafe_allow_html=True,
                )
            if len(chunks) > 200:
                st.caption(f"Showing the first 200 of {len(chunks):,} passages. Pick a {unit}.")


@st.dialog("Delete document?")
def confirm_delete(doc: Document) -> None:
    st.write(f"**{doc.label}** will be removed from your library.")
    st.write(
        "This deletes the stored file and all of its data, including extracted text and "
        "passages. It cannot be undone. You can upload the file again later."
    )
    c1, c2 = st.columns(2)
    if c1.button("Delete", type="primary", width="stretch"):
        svc.delete(doc.id)
        st.session_state.kp_flash = f"Deleted {doc.label}."
        st.rerun()
    if c2.button("Cancel", width="stretch"):
        st.rerun()


if flash := st.session_state.pop("kp_flash", None):
    st.toast(flash, icon=":material/check_circle:")

total = svc.count()
if total == 0:
    empty_state(
        "Your library is empty",
        "Upload PDF, DOCX or TXT files and they will appear here.",
    )
    st.page_link("views/upload.py", label="Go to Upload", icon=":material/upload_file:")
    st.stop()

collections = svc.list_collections()
f1, f2, f3, f4, f5 = st.columns([3, 2, 2, 2, 1.4])
search = f1.text_input("Search", placeholder="Name or title", label_visibility="collapsed")
types = f2.multiselect(
    "Type", ["pdf", "docx", "txt"], placeholder="All types", label_visibility="collapsed"
)
statuses = f3.multiselect(
    "Status",
    list(STATUS_LABELS),
    format_func=lambda s: STATUS_LABELS[s][0],
    placeholder="All statuses",
    label_visibility="collapsed",
)
coll_choice = f4.selectbox(
    "Collection", ["All collections"] + [c.name for c in collections], label_visibility="collapsed"
)
sort = f5.selectbox(
    "Sort",
    ["newest", "oldest", "name"],
    label_visibility="collapsed",
    format_func=lambda s: {"newest": "Newest", "oldest": "Oldest", "name": "Name"}[s],
)
collection_id = next((c.id for c in collections if c.name == coll_choice), None)
filters = (search, tuple(types), tuple(statuses), collection_id, sort)

any_working = any(d.status in WORKING for d in svc.list_documents())


@st.fragment(run_every=2 if any_working else None)
def grid() -> None:
    docs = svc.list_documents(
        filters[0], list(filters[1]) or None, list(filters[2]) or None, filters[3], filters[4]
    )
    working_now = sum(d.status in WORKING for d in docs)
    note = f" · {working_now} processing" if working_now else ""
    st.caption(f"Showing {len(docs)} of {svc.count()} documents{note}")
    if not docs:
        empty_state("No matching documents", "Try a different search or clear the filters.")
        return
    if any_working and not working_now:
        st.rerun()  # processing finished: refresh once to stop polling

    cols = st.columns(3)
    for i, doc in enumerate(docs):
        with cols[i % 3], st.container(border=True):
            unit = doc.page_word
            if doc.page_count:
                pages = plural(doc.page_count, unit)
            else:
                pages = "pages counted after processing"
            meta = [
                f"Uploaded {doc.uploaded_at[:16]} UTC",
                f"{format_size(doc.size_bytes)} · {pages}",
            ]
            if doc.status == "indexed":
                meta.append(f"{plural(doc.chunk_count, 'passage')} indexed for search")
            elif doc.status == "processed":
                meta.append(
                    f"{plural(doc.chunk_count, 'passage')} · {plural(doc.word_count or 0, 'word')}"
                )
            if doc.collection_name:
                meta.append(f"Collection: {doc.collection_name}")
            if doc.title and doc.title != doc.display_name:
                meta.append(f"File: {doc.display_name}")
            st.markdown(
                doc_card_html(
                    doc.label,
                    doc.file_type,
                    doc.status,
                    meta,
                    doc.error_message,
                    list(doc.warnings),
                ),
                unsafe_allow_html=True,
            )
            if doc.status in WORKING:
                st.progress(min(max(doc.progress, 0.02), 1.0))
            b1, b2, b3 = st.columns(3)
            if b1.button("View", key=f"pv_{doc.id}", icon=":material/visibility:", width="stretch"):
                view(doc)
            if b2.button(
                "Redo",
                key=f"rp_{doc.id}",
                icon=":material/refresh:",
                width="stretch",
                disabled=doc.status in WORKING,
                help="Reprocess: extract the text and split it into passages again.",
            ):
                ingestion().reset_for_reprocess(doc.id)
                worker().notify()
                st.rerun()
            if b3.button(
                "Delete",
                key=f"del_{doc.id}",
                icon=":material/delete:",
                width="stretch",
                disabled=doc.status in WORKING - {"uploaded"},
            ):
                confirm_delete(doc)


with st.expander("Check the search index", icon=":material/manage_search:"):
    st.caption(
        "Type a question to see which passages the index finds closest in meaning. "
        "This is the retrieval step that answers will be built on in later phases."
    )
    q = st.text_input(
        "Test question", placeholder="e.g. How many days of annual leave?", key="kp_index_check"
    )
    if q.strip():
        try:
            with st.spinner("Searching..."):
                hits = retrieval().search(q, k=3)
        except Exception:
            hits = None
            st.error("The search index could not be queried. Check that documents are indexed.")
        if hits == []:
            st.info("No indexed passages yet. Upload documents and wait until they show Indexed.")
        for h in hits or []:
            st.markdown(
                f'<div class="kp-passage-meta">{escape(h.document_label)} · '
                f"{h.page_word.title()} {h.page} · similarity {h.similarity:.2f}</div>"
                f'<div class="kp-passage">{escape(h.text[:600])}</div>',
                unsafe_allow_html=True,
            )

grid()

import streamlit as st

from knowledgepilot.services.documents import Document
from knowledgepilot.ui.components import (
    STATUS_LABELS,
    doc_card_html,
    empty_state,
    explainer,
    format_size,
)
from knowledgepilot.ui.state import documents

st.title("Library")
explainer(
    what="Lists every document in your workspace with its type, status and details.",
    why="You can find documents quickly, check that they were processed, and remove ones "
    "you no longer need.",
    how="Search by name or title, filter by type, status or collection, then use the buttons "
    "on a card to preview or delete it.",
    results="'Waiting for processing' means the file is stored but not yet searchable. "
    "'Indexed' means it is ready for questions. 'Failed' shows the reason.",
)

svc = documents()


@st.dialog("Preview", width="large")
def preview(doc: Document) -> None:
    st.caption(doc.display_name)
    try:
        if doc.file_type == "pdf":
            pages = doc.page_count or 1
            page = st.number_input("Page", min_value=1, max_value=pages, value=1, step=1)
            st.image(svc.preview_pdf_page(doc, int(page)), width="stretch")
        else:
            text = svc.preview_text(doc)
            if text.strip():
                with st.container(height=420):
                    st.text(text)
                st.caption("Showing the beginning of the document.")
            else:
                st.info("No text to preview.")
    except Exception:
        st.error("This file could not be previewed. It may have been moved or damaged.")


@st.dialog("Delete document?")
def confirm_delete(doc: Document) -> None:
    st.write(f"**{doc.label}** will be removed from your library.")
    st.write(
        "This deletes the stored file and all of its data. It cannot be undone. "
        "You can upload the file again later."
    )
    c1, c2 = st.columns(2)
    if c1.button("Delete", type="primary", width="stretch"):
        svc.delete(doc.id)
        st.session_state.kp_flash = f"Deleted {doc.label}."
        st.rerun()
    if c2.button("Cancel", width="stretch"):
        st.rerun()


if flash := st.session_state.pop("kp_flash", None):
    st.toast(flash, icon=":material/delete:")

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
status_options = list(STATUS_LABELS)
statuses = f3.multiselect(
    "Status",
    status_options,
    format_func=lambda s: STATUS_LABELS[s][0],
    placeholder="All statuses",
    label_visibility="collapsed",
)
coll_names = ["All collections"] + [c.name for c in collections]
coll_choice = f4.selectbox("Collection", coll_names, label_visibility="collapsed")
sort = f5.selectbox(
    "Sort",
    ["newest", "oldest", "name"],
    label_visibility="collapsed",
    format_func=lambda s: {"newest": "Newest", "oldest": "Oldest", "name": "Name"}[s],
)
collection_id = next((c.id for c in collections if c.name == coll_choice), None)

docs = svc.list_documents(search, types or None, statuses or None, collection_id, sort)
st.caption(f"Showing {len(docs)} of {total} documents")

if not docs:
    empty_state("No matching documents", "Try a different search or clear the filters.")
    st.stop()

cols = st.columns(3)
for i, doc in enumerate(docs):
    with cols[i % 3], st.container(border=True):
        pages = f"{doc.page_count:,} pages" if doc.page_count else "Pages counted in Phase 4"
        meta = [
            f"Uploaded {doc.uploaded_at[:16]} UTC",
            f"{format_size(doc.size_bytes)} · {pages}",
            f"{doc.chunk_count:,} indexed passages",
        ]
        if doc.collection_name:
            meta.append(f"Collection: {doc.collection_name}")
        if doc.title and doc.title != doc.display_name:
            meta.append(f"File: {doc.display_name}")
        st.markdown(
            doc_card_html(doc.label, doc.file_type, doc.status, meta, doc.error_message),
            unsafe_allow_html=True,
        )
        b1, b2 = st.columns(2)
        if b1.button("Preview", key=f"pv_{doc.id}", icon=":material/visibility:", width="stretch"):
            preview(doc)
        if b2.button("Delete", key=f"del_{doc.id}", icon=":material/delete:", width="stretch"):
            confirm_delete(doc)

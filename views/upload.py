from html import escape

import streamlit as st

from knowledgepilot.ui.components import explainer, page_header
from knowledgepilot.ui.state import documents, settings, worker

page_header(
    "Upload",
    "Add PDF, Word or text files. They are checked, stored and indexed on this computer.",
)
explainer(
    what="Adds PDF, DOCX and TXT files to your document library.",
    why="Documents must be in your library before you can search them or ask questions.",
    how="Choose a collection if you like, drag files into the box, then press Add to library.",
    results="Each file is checked. Accepted files appear in the Library. Files that are "
    "duplicates or cannot be read are listed with the reason.",
    advanced="Files are checked by their actual contents, not only their name, so a renamed "
    "file is caught. Each file is stored under a fingerprint of its contents (SHA-256), "
    "which is also how duplicates are detected.",
)

s = settings()
svc = documents()

st.caption(
    f"Supported: PDF, DOCX, TXT · up to {s.max_file_mb} MB per file · up to "
    f"{s.max_pages:,} pages · up to {s.max_files_per_upload} files at a time · "
    f"library limit {s.max_documents} documents ({svc.count()} used)"
)

# Collection picker
collections = svc.list_collections()
NONE, NEW = "No collection", "+ New collection"
options = [NONE] + [c.name for c in collections] + [NEW]
choice = st.selectbox(
    "Collection (optional)",
    options,
    help="Collections group related documents, such as 'HR policies' or 'Thesis papers', "
    "so you can search just that group later.",
)
new_name = ""
if choice == NEW:
    new_name = st.text_input("New collection name", max_chars=60)

if "kp_uploader_key" not in st.session_state:
    st.session_state.kp_uploader_key = 0

files = st.file_uploader(
    "Drop files here",
    type=["pdf", "docx", "txt"],
    accept_multiple_files=True,
    key=f"uploader_{st.session_state.kp_uploader_key}",
)

if st.button("Add to library", type="primary", disabled=not files):
    if len(files) > s.max_files_per_upload:
        st.error(f"Please upload at most {s.max_files_per_upload} files at a time.")
    elif choice == NEW and not new_name.strip():
        st.error("Please enter a name for the new collection.")
    else:
        collection_id = None
        if choice == NEW:
            collection_id = svc.create_collection(new_name)
        elif choice != NONE:
            collection_id = next(c.id for c in collections if c.name == choice)
        outcomes = []
        bar = st.progress(0.0, text="Checking files...")
        for i, f in enumerate(files, start=1):
            bar.progress(i / len(files), text=f"Checking {i} of {len(files)}")
            outcomes.append(svc.add_upload(f.name, f.getvalue(), collection_id))
        bar.empty()
        if any(o.result == "added" for o in outcomes):
            worker().notify()  # start extracting text in the background
        st.session_state.kp_upload_outcomes = outcomes
        st.session_state.kp_uploader_key += 1
        st.rerun()

outcomes = st.session_state.get("kp_upload_outcomes")
if outcomes:
    added = sum(o.result == "added" for o in outcomes)
    st.subheader("Results")
    st.write(f"{added} of {len(outcomes)} files added.")
    icons = {"added": "Added", "duplicate": "Already in library", "rejected": "Not added"}
    for o in outcomes:
        st.markdown(
            f'<div class="kp-result {o.result}"><b>{escape(o.name)}</b> · '
            f"{icons[o.result]}<br><span>{escape(o.message)}</span></div>",
            unsafe_allow_html=True,
        )
    if added:
        st.info(
            "Added files are now being processed in the background: the text is read page by "
            "page and split into passages. You can follow the progress in the Library."
        )
        st.page_link("views/library.py", label="Open Library", icon=":material/folder_open:")

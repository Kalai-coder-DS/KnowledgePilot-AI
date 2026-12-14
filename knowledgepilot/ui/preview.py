"""The 'open this source on its page' dialog shared by Search and Ask."""

from __future__ import annotations

import streamlit as st

from knowledgepilot.ui.components import highlight_html
from knowledgepilot.ui.state import documents


@st.dialog("Source", width="large")
def source_dialog(document_id: str, page: int, chunk_id: str | None, terms: list[str]) -> None:
    svc = documents()
    doc = svc.get(document_id)
    if doc is None:
        st.error("This document has been deleted.")
        return
    st.caption(f"{doc.label} · {doc.page_word.title()} {page}")
    try:
        if doc.file_type == "pdf":
            st.image(svc.preview_pdf_page(doc, page), width="stretch")
        else:
            with st.container(height=480):
                for c in svc.list_chunks(doc.id, page):
                    style = "" if c.id == chunk_id else ' style="opacity:0.6"'
                    st.markdown(
                        f'<div class="kp-passage"{style}>{highlight_html(c.text, terms)}</div>',
                        unsafe_allow_html=True,
                    )
            st.caption("The matching passage is shown at full strength.")
    except Exception:
        st.error("This file could not be previewed. It may have been moved or damaged.")

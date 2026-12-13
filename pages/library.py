import streamlit as st

from knowledgepilot.ui.components import coming_in_phase, explainer

st.title("Library")
explainer(
    what="Lists every document with its status, pages and indexed passages.",
    why="You can find, preview, reprocess or delete documents in one place.",
    how="Search or filter the list, then open a document card for details.",
    results="A document marked Indexed is ready for questions. Failed documents show the reason.",
)
coming_in_phase(3, "Library")

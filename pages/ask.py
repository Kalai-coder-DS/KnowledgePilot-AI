import streamlit as st

from knowledgepilot.ui.components import coming_in_phase, explainer

st.title("Ask")
explainer(
    what="Answers your questions using only the passages found in your documents.",
    why="You get answers with page-level sources you can check, instead of unsupported claims.",
    how="Choose which documents to search, then type a question in plain language.",
    results=(
        "Numbers like [S1] point to source passages. "
        "If the documents do not contain the answer, the app says so."
    ),
)
coming_in_phase(7, "Ask")

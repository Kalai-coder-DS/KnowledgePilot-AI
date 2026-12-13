import streamlit as st

from knowledgepilot.ui.components import coming_in_phase, explainer

st.title("Search")
explainer(
    what="Finds passages whose meaning matches your query, without writing an answer.",
    why="It finds relevant text even when your words differ from the document's words.",
    how="Type a phrase or question and review the ranked passages.",
    results="Higher similarity means closer in meaning, not a guarantee of correctness.",
)
coming_in_phase(6, "Search")

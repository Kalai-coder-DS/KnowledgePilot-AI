import streamlit as st

from knowledgepilot.ui.components import coming_in_phase, explainer

st.title("Reports")
explainer(
    what="Exports answers, summaries and comparisons as PDF or DOCX.",
    why="You can share findings with sources included.",
    how="Choose what to include, preview it, and download.",
    results="Every report ends with a list of the sources it used.",
)
coming_in_phase(10, "Reports")

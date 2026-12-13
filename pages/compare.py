import streamlit as st

from knowledgepilot.ui.components import coming_in_phase, explainer

st.title("Compare")
explainer(
    what="Puts two to four documents side by side on a topic you choose.",
    why="You can spot agreements and conflicts between documents, with sources for both.",
    how="Pick the documents and a topic, then run the comparison.",
    results="Conflicts are shown with both sources rather than choosing one silently.",
)
coming_in_phase(9, "Compare")

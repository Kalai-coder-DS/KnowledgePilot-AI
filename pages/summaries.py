import streamlit as st

from knowledgepilot.ui.components import coming_in_phase, explainer

st.title("Summaries")
explainer(
    what="Creates short, detailed and section summaries, key points and terms.",
    why="You can understand long documents quickly and still check the original pages.",
    how="Pick a document and the kind of summary you want.",
    results="Each point carries page references so you can verify it.",
)
coming_in_phase(9, "Summaries")

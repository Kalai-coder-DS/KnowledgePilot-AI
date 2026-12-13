import streamlit as st

from knowledgepilot.ui.components import coming_in_phase, explainer

st.title("Upload")
explainer(
    what="Add PDF, DOCX and TXT files to your workspace.",
    why="Your documents become searchable once they are uploaded and indexed.",
    how="Drag files onto the upload area. You will see each file checked and processed.",
    results="Each file shows whether it was accepted, and why if it was not.",
)
coming_in_phase(3, "Upload")

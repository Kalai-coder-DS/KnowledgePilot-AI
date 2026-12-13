import streamlit as st

from knowledgepilot import APP_NAME, APP_TAGLINE
from knowledgepilot.services.analytics import workspace_stats
from knowledgepilot.ui.components import empty_state, explainer, hero, kpi_tile
from knowledgepilot.ui.state import db

hero(APP_NAME, APP_TAGLINE)
st.write("")

stats = workspace_stats(db())

cols = st.columns(4)
with cols[0]:
    kpi_tile(stats.total_documents, "Documents")
with cols[1]:
    kpi_tile(stats.indexed_chunks, "Indexed chunks")
with cols[2]:
    kpi_tile(stats.total_pages, "Pages processed")
with cols[3]:
    kpi_tile(stats.questions_asked, "Questions asked")

st.write("")
explainer(
    what="Shows the state of your document workspace using counts recorded by the app.",
    why="You can see at a glance what has been indexed and whether anything needs attention.",
    how="Upload documents first. These numbers update as documents are processed and questions "
    "are asked.",
    results="Every number is counted from your own data. Nothing on this page is estimated.",
)

if stats.total_documents == 0:
    empty_state(
        "Your workspace is empty",
        "Upload your first PDF, DOCX or TXT file and this dashboard will start to fill in.",
    )
    st.page_link("views/upload.py", label="Go to Upload", icon=":material/upload_file:")

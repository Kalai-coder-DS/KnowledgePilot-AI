"""KnowledgePilot AI entry point.

Run with:  streamlit run app.py
"""

from __future__ import annotations

import streamlit as st

from knowledgepilot import APP_NAME
from knowledgepilot.ui.state import db, settings, worker
from knowledgepilot.ui.theme import THEME_KEY, apply_theme

st.set_page_config(
    page_title=APP_NAME,
    page_icon=":material/travel_explore:",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Initialise storage once per session (creates data/ and runs migrations).
db()
worker()  # background processing; also recovers interrupted jobs

if THEME_KEY not in st.session_state:
    st.session_state[THEME_KEY] = "dark"
apply_theme()

pages = {
    "Workspace": [
        st.Page(
            "views/dashboard.py", title="Dashboard", icon=":material/space_dashboard:", default=True
        ),
        st.Page("views/upload.py", title="Upload", icon=":material/upload_file:"),
        st.Page("views/library.py", title="Library", icon=":material/folder_open:"),
    ],
    "Intelligence": [
        st.Page("views/ask.py", title="Ask", icon=":material/forum:"),
        st.Page("views/search.py", title="Search", icon=":material/manage_search:"),
        st.Page("views/compare.py", title="Compare", icon=":material/compare:"),
        st.Page("views/summaries.py", title="Summaries", icon=":material/summarize:"),
        st.Page("views/reports.py", title="Reports", icon=":material/description:"),
    ],
    "Help": [
        st.Page("views/learn.py", title="Learn", icon=":material/school:"),
        st.Page("views/settings.py", title="Settings", icon=":material/settings:"),
    ],
}

nav = st.navigation(pages, position="sidebar")

with st.sidebar:
    s = settings()
    if s.llm_provider == "mock":
        st.caption("AI: offline mock (test mode)")
    else:
        status = "key set" if s.llm_key_configured() else "no key yet"
        st.caption(f"AI: {s.llm_provider} · {s.llm_model} ({status})")
    dark = st.toggle("Dark theme", value=st.session_state[THEME_KEY] == "dark")
    wanted = "dark" if dark else "light"
    if wanted != st.session_state[THEME_KEY]:
        st.session_state[THEME_KEY] = wanted
        st.rerun()

nav.run()

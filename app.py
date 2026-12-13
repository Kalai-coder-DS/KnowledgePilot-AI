"""KnowledgePilot AI entry point.

Run with:  streamlit run app.py
"""

from __future__ import annotations

import streamlit as st

from knowledgepilot import APP_NAME
from knowledgepilot.ui.state import db, settings
from knowledgepilot.ui.theme import THEME_KEY, apply_theme

st.set_page_config(
    page_title=APP_NAME,
    page_icon=":material/travel_explore:",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Initialise storage once per session (creates data/ and runs migrations).
db()

if THEME_KEY not in st.session_state:
    st.session_state[THEME_KEY] = "dark"
apply_theme()

pages = {
    "Workspace": [
        st.Page(
            "pages/dashboard.py", title="Dashboard", icon=":material/space_dashboard:", default=True
        ),
        st.Page("pages/upload.py", title="Upload", icon=":material/upload_file:"),
        st.Page("pages/library.py", title="Library", icon=":material/folder_open:"),
    ],
    "Intelligence": [
        st.Page("pages/ask.py", title="Ask", icon=":material/forum:"),
        st.Page("pages/search.py", title="Search", icon=":material/manage_search:"),
        st.Page("pages/compare.py", title="Compare", icon=":material/compare:"),
        st.Page("pages/summaries.py", title="Summaries", icon=":material/summarize:"),
        st.Page("pages/reports.py", title="Reports", icon=":material/description:"),
    ],
    "Help": [
        st.Page("pages/learn.py", title="Learn", icon=":material/school:"),
        st.Page("pages/settings.py", title="Settings", icon=":material/settings:"),
    ],
}

nav = st.navigation(pages, position="sidebar")

with st.sidebar:
    s = settings()
    status = "key set" if s.llm_key_configured() else "no key yet"
    st.caption(f"LLM: {s.llm_provider} · {s.llm_model} ({status})")
    dark = st.toggle("Dark theme", value=st.session_state[THEME_KEY] == "dark")
    wanted = "dark" if dark else "light"
    if wanted != st.session_state[THEME_KEY]:
        st.session_state[THEME_KEY] = wanted
        st.rerun()

nav.run()

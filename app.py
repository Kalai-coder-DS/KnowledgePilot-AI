"""KnowledgePilot AI entry point.

Run with:  streamlit run app.py
"""

from __future__ import annotations

import time
from pathlib import Path

import streamlit as st

from knowledgepilot import APP_NAME, __version__
from knowledgepilot.db import get_pref, set_pref
from knowledgepilot.services.demo import access_code_ok
from knowledgepilot.ui.components import status_line_html
from knowledgepilot.ui.state import (
    apply_streamlit_secrets,
    db,
    seed_if_enabled,
    settings,
    worker,
)
from knowledgepilot.ui.theme import THEME_KEY, apply_theme

ASSETS = Path(__file__).parent / "knowledgepilot" / "ui" / "assets"

st.set_page_config(
    page_title=APP_NAME,
    page_icon=":material/travel_explore:",
    layout="wide",
    initial_sidebar_state="auto",  # open on desktop, collapsed on phones
)

apply_streamlit_secrets()  # Streamlit Cloud "Secrets" -> settings (no-op locally)

# Initialise storage once per session (creates data/ and runs migrations).
conn = db()
worker()  # background processing; also recovers interrupted jobs

if THEME_KEY not in st.session_state:
    # The last choice is remembered between visits; dark is the default.
    saved = get_pref(conn, "theme", "dark")
    st.session_state[THEME_KEY] = saved if saved in ("dark", "light") else "dark"
apply_theme()
theme = st.session_state[THEME_KEY]
st.logo(
    str(ASSETS / f"logo-{theme}.svg"),
    icon_image=str(ASSETS / f"icon-{theme}.svg"),
    size="large",
)


def access_gate() -> None:
    """With KP_ACCESS_CODE set, visitors must enter the code before using the app."""
    code = settings().access_code
    expected = code.get_secret_value() if code else ""
    if not expected or st.session_state.get("kp_access_ok"):
        return
    _, mid, _ = st.columns([1, 2, 1])
    with mid:
        st.title(APP_NAME, anchor=False)
        st.caption("This demo is protected by an access code.")
        with st.form("kp_access"):
            entered = st.text_input("Access code", type="password")
            if st.form_submit_button("Enter", type="primary"):
                if access_code_ok(entered, expected):
                    st.session_state.kp_access_ok = True
                    st.rerun()
                tries = st.session_state.get("kp_access_tries", 0) + 1
                st.session_state.kp_access_tries = tries
                time.sleep(min(5, tries))  # slows down guessing
                st.error("That code is not correct.")
    st.stop()


access_gate()
seed_if_enabled()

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
        line = status_line_html("AI: test mode", "Offline mock, not a real AI", "warn")
    elif s.llm_key_configured():
        backups = f" · {len(s.fallback_models)} backup" if s.fallback_models else ""
        line = status_line_html(f"AI: {s.llm_provider.title()}", f"{s.llm_model}{backups}", "ok")
    else:
        line = status_line_html("AI: not set up", "Add GEMINI_API_KEY to .env", "err")
    st.markdown(line, unsafe_allow_html=True)
    if s.daily_ai_limit > 0:
        from knowledgepilot.services.demo import ai_calls_today

        left = max(0, s.daily_ai_limit - ai_calls_today(conn))
        st.caption(f"AI requests left today: {left} of {s.daily_ai_limit}")
    st.write("")
    dark = st.toggle("Dark theme", value=st.session_state[THEME_KEY] == "dark")
    wanted = "dark" if dark else "light"
    if wanted != st.session_state[THEME_KEY]:
        st.session_state[THEME_KEY] = wanted
        if not s.demo_mode:  # in a shared demo, one visitor's choice is not saved for all
            set_pref(conn, "theme", wanted)
        st.rerun()
    st.markdown(
        f'<div class="kp-version">v{__version__} · files and index stored locally</div>',
        unsafe_allow_html=True,
    )

if s.demo_mode:
    st.info(
        "Public demo: try the sample documents or upload a non-private file. Uploads are "
        "visible to other visitors and are deleted when the app restarts.",
        icon=":material/public:",
    )

nav.run()

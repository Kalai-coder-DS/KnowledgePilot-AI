"""Reusable UI building blocks.

All text passed here is escaped before it is placed in HTML, so document
content or filenames can never inject markup.
"""

from __future__ import annotations

from html import escape

import streamlit as st


def hero(title: str, subtitle: str) -> None:
    st.title(title, anchor=False)
    st.markdown(f'<div class="kp-hero-sub">{escape(subtitle)}</div>', unsafe_allow_html=True)


def kpi_tile(value: int | str, label: str, help_text: str | None = None) -> None:
    shown = f"{value:,}" if isinstance(value, int) else str(value)
    st.markdown(
        f'<div class="kp-card"><div class="kp-kpi-value">{escape(shown)}</div>'
        f'<div class="kp-kpi-label">{escape(label)}</div></div>',
        unsafe_allow_html=True,
    )
    if help_text:
        st.caption(help_text)


def card(title: str, body: str) -> None:
    st.markdown(
        f'<div class="kp-card"><h4>{escape(title)}</h4><p>{escape(body)}</p></div>',
        unsafe_allow_html=True,
    )


def empty_state(title: str, body: str) -> None:
    st.markdown(
        f'<div class="kp-empty"><h3>{escape(title)}</h3><p>{escape(body)}</p></div>',
        unsafe_allow_html=True,
    )


def explainer(what: str, why: str, how: str, results: str, advanced: str | None = None) -> None:
    """The 'What is this?' panel shown on every page."""
    with st.expander("What is this page?", icon=":material/help:"):
        st.markdown(f"**What it does.** {what}")
        st.markdown(f"**Why it helps.** {why}")
        st.markdown(f"**How to use it.** {how}")
        st.markdown(f"**What the results mean.** {results}")
        if advanced:
            if st.toggle("Show advanced explanation", key=f"adv_{hash(what)}"):
                st.markdown(advanced)


def coming_in_phase(phase: int, feature: str) -> None:
    empty_state(
        f"{feature} arrives in Phase {phase}",
        "This page is part of the planned layout. It is not active yet, "
        "so nothing here is simulated.",
    )

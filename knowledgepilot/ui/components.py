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


STATUS_LABELS = {
    "uploaded": ("Queued", "warn"),
    "extracting": ("Extracting text", "warn"),
    "chunking": ("Splitting into passages", "warn"),
    "processed": ("Text ready", "info"),
    "embedding": ("Indexing for search", "warn"),
    "indexed": ("Indexed", "ok"),
    "failed": ("Failed", "err"),
}


def status_chip_html(status: str) -> str:
    label, kind = STATUS_LABELS.get(status, (status, ""))
    return f'<span class="kp-chip {kind}">{escape(label)}</span>'


def format_size(size_bytes: int) -> str:
    size = float(size_bytes)
    for unit in ("bytes", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{int(size)} {unit}" if unit == "bytes" else f"{size:.1f} {unit}"
        size /= 1024
    return f"{size_bytes} bytes"


def doc_card_html(
    title: str,
    file_type: str,
    status: str,
    meta_lines: list[str],
    error: str | None = None,
    warnings: list[str] | None = None,
) -> str:
    meta = "".join(f'<div class="kp-doc-meta">{escape(line)}</div>' for line in meta_lines)
    err = f'<div class="kp-doc-error">{escape(error)}</div>' if error else ""
    err += "".join(f'<div class="kp-doc-warn">{escape(w)}</div>' for w in warnings or [])
    return (
        '<div class="kp-doc">'
        f'<div class="kp-doc-top"><span class="kp-doc-type">{escape(file_type.upper())}</span>'
        f"{status_chip_html(status)}</div>"
        f'<div class="kp-doc-title" title="{escape(title)}">{escape(title)}</div>'
        f"{meta}{err}</div>"
    )

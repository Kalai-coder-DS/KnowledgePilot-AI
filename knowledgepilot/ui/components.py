"""Reusable UI building blocks.

All text passed here is escaped before it is placed in HTML, so document
content or filenames can never inject markup.
"""

from __future__ import annotations

import re
from html import escape

import streamlit as st


def hero(title: str, subtitle: str) -> None:
    st.title(title, anchor=False)
    st.markdown(f'<div class="kp-hero-sub">{escape(subtitle)}</div>', unsafe_allow_html=True)


def page_header(title: str, subtitle: str) -> None:
    """Page title with a one-line description, used at the top of every page."""
    st.title(title, anchor=False)
    st.markdown(f'<div class="kp-hero-sub">{escape(subtitle)}</div>', unsafe_allow_html=True)


def kv_table(rows: list[tuple[str, str]], hint: dict[str, str] | None = None) -> None:
    """A two-column label/value table in the app's card style."""
    hint = hint or {}
    body = "".join(
        f'<div class="kp-kv-row"><div class="kp-kv-key">{escape(k)}'
        + (f'<div class="kp-kv-hint">{escape(hint[k])}</div>' if k in hint else "")
        + f'</div><div class="kp-kv-val">{escape(v)}</div></div>'
        for k, v in rows
    )
    st.markdown(f'<div class="kp-card kp-kv">{body}</div>', unsafe_allow_html=True)


def status_line_html(label: str, detail: str, state: str) -> str:
    """Small status row with a coloured dot and a word, so state is never colour alone."""
    return (
        f'<div class="kp-status"><span class="kp-dot {escape(state)}"></span>'
        f"<span><b>{escape(label)}</b><br><small>{escape(detail)}</small></span></div>"
    )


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


_STOPWORDS = frozenset(
    "a an and are as at be by can do does for from how i in is it of on or our the this "
    "to was what when where which who why with you your".split()
)


def query_terms(query: str) -> list[str]:
    """Words worth highlighting: no stopwords, nothing shorter than 3 letters."""
    seen: list[str] = []
    for w in re.findall(r"[A-Za-z0-9][A-Za-z0-9'-]*", query.lower()):
        if len(w) >= 3 and w not in _STOPWORDS and w not in seen:
            seen.append(w)
    return seen


def compact(text: str) -> str:
    """Collapse blank lines for display; the stored passage is unchanged."""
    return re.sub(r"\n\s*\n+", "\n", text).strip()


def highlight_html(text: str, terms: list[str]) -> str:
    """Escape text and wrap query words in <mark>. Markup in the text is never trusted."""
    if not terms:
        return escape(text)
    pattern = re.compile(r"\b(" + "|".join(re.escape(t) for t in terms) + r")\w*", re.IGNORECASE)
    out, last = [], 0
    for m in pattern.finditer(text):
        out.append(escape(text[last : m.start()]))
        out.append(f"<mark>{escape(m.group(0))}</mark>")
        last = m.end()
    out.append(escape(text[last:]))
    return "".join(out)


def search_hit_html(
    rank: int,
    label: str,
    location: str,
    similarity: float,
    threshold: float,
    text_html: str,
    rerank_score: float | None = None,
) -> str:
    """One ranked result. ``text_html`` must already be escaped (see highlight_html)."""
    kind = "ok" if similarity >= threshold else "warn"
    rerank = (
        f'<span class="kp-chip info">rerank {rerank_score:.2f}</span>'
        if rerank_score is not None
        else ""
    )
    return (
        '<div class="kp-hit">'
        f'<div class="kp-hit-top"><span class="kp-hit-rank">{rank}</span>'
        f'<span class="kp-hit-doc">{escape(label)}</span>'
        f'<span class="kp-hit-loc">{escape(location)}</span>'
        f'<span class="kp-hit-chips"><span class="kp-chip {kind}">similarity '
        f"{similarity:.2f}</span>{rerank}</span></div>"
        f'<div class="kp-hit-text">{text_html}</div></div>'
    )


def md_cited(text: str) -> str:
    """Model text as Markdown: no LaTeX surprises, and [S#] markers shown as badges."""
    text = text.replace("$", "\\$")
    return re.sub(r"\[S(\d+)\]", r" :blue-background[S\1]", text)

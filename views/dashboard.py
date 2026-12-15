import streamlit as st

from knowledgepilot import APP_NAME, APP_TAGLINE
from knowledgepilot.services.analytics import (
    FLAG_LABELS,
    answer_stats,
    cited_scores,
    daily_activity,
    document_usage,
    file_type_counts,
    model_usage,
    processing_times,
    workspace_stats,
)
from knowledgepilot.ui import charts
from knowledgepilot.ui.components import empty_state, explainer, hero, kpi_tile
from knowledgepilot.ui.state import db, settings

hero(APP_NAME, APP_TAGLINE)
st.write("")

conn = db()
stats = workspace_stats(conn)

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
    what="Shows how your workspace is used: what has been indexed, how questions were "
    "answered, which documents the answers relied on, and how long things took.",
    why="You can see at a glance whether answers are grounded in your documents, which "
    "documents matter most, and whether anything is slow or failing.",
    how="Pick a period below. Hover over a bar for exact values, or open 'Show data' "
    "under a chart to see the numbers as a table.",
    results="Every number is counted from records the app saved while you used it. "
    "Nothing is estimated or sampled. Charts stay empty until there is real activity.",
    advanced="A 'grounded' answer is one where the AI answered from your documents instead "
    "of saying they don't cover the question. 'Citation coverage' is the share of grounded "
    "answers with at least one verified [S#] citation. Response time is measured from "
    "pressing Ask to the saved answer and only counts answers that called the AI.",
)

if stats.total_documents == 0 and stats.questions_asked == 0:
    empty_state(
        "Your workspace is empty",
        "Upload your first PDF, DOCX or TXT file and this dashboard will start to fill in.",
    )
    st.page_link("views/upload.py", label="Go to Upload", icon=":material/upload_file:")
    st.stop()

PERIODS = {"Last 7 days": 7, "Last 30 days": 30, "All time": None}
period_label = st.segmented_control(
    "Period", list(PERIODS), default="Last 30 days", key="kp_dash_period"
)
days = PERIODS[period_label or "Last 30 days"]

# ---- Answers ----------------------------------------------------------------
ans = answer_stats(conn, days)


def pct(value: float | None) -> str:
    return "–" if value is None else f"{value:.0%}"


def secs(ms: int | None) -> str:
    return "–" if ms is None else f"{ms / 1000:.1f}s"


st.subheader("Answers", anchor=False)
cols = st.columns(4)
with cols[0]:
    kpi_tile(ans.answers, "Answers given")
with cols[1]:
    kpi_tile(pct(ans.grounded_rate), "Answered from documents")
with cols[2]:
    kpi_tile(pct(ans.citation_coverage), "Answers with citations")
with cols[3]:
    kpi_tile(secs(ans.median_latency_ms), "Typical response time")

if ans.answers == 0:
    st.caption("No answers in this period yet. Ask a question on the Ask page to fill this in.")
else:
    st.caption(
        f"{ans.grounded} of {ans.answers} answers came from your documents; "
        f"{ans.insufficient} said the documents don't cover the question. "
        + (
            f"Response time: median {secs(ans.median_latency_ms)}, "
            f"90% of answers within {secs(ans.p90_latency_ms)}."
            if ans.latencies_ms
            else ""
        )
    )

# ---- Activity over time -------------------------------------------------------
st.write("")
st.subheader("Activity", anchor=False)
span = days or 30
activity = daily_activity(conn, span)
left, right = st.columns(2)
with left:
    st.markdown("**Questions per day**")
    if any(d.questions for d in activity):
        st.plotly_chart(
            charts.bar_by_day(
                [d.day for d in activity], [d.questions for d in activity], "questions"
            ),
            config=charts.CONFIG,
            width="stretch",
        )
    else:
        st.caption(f"No questions in the last {span} days.")
with right:
    st.markdown("**Files uploaded per day**")
    if any(d.uploads for d in activity):
        st.plotly_chart(
            charts.bar_by_day([d.day for d in activity], [d.uploads for d in activity], "files"),
            config=charts.CONFIG,
            width="stretch",
        )
    else:
        st.caption(f"No uploads in the last {span} days.")
if days is None:
    st.caption("Daily charts show the last 30 days, even when 'All time' is selected.")
with st.expander("Show data", icon=":material/table:"):
    st.dataframe(
        [
            {"Date": d.day.isoformat(), "Questions": d.questions, "Uploads": d.uploads}
            for d in activity
            if d.questions or d.uploads
        ],
        hide_index=True,
        width="stretch",
    )

# ---- Documents the answers used ------------------------------------------------
st.write("")
st.subheader("Most used documents", anchor=False)
usage = document_usage(conn, days)
if usage:
    st.caption("Number of answers that cited each document (top 10).")
    st.plotly_chart(
        charts.hbar([u.name for u in usage], [u.answers for u in usage], "answers"),
        config=charts.CONFIG,
        width="stretch",
    )
    with st.expander("Show data", icon=":material/table:"):
        st.dataframe(
            [
                {
                    "Document": u.name + (" (deleted)" if u.deleted else ""),
                    "Answers citing it": u.answers,
                    "Passages cited": u.passages,
                }
                for u in usage
            ],
            hide_index=True,
            width="stretch",
        )
else:
    st.caption("No cited answers in this period yet.")

# ---- Answer quality ---------------------------------------------------------------
st.write("")
st.subheader("Answer quality", anchor=False)
left, right = st.columns(2)
with left:
    st.markdown("**Response time**")
    if ans.latencies_ms:
        st.plotly_chart(
            charts.histogram([ms / 1000 for ms in ans.latencies_ms], "Seconds", bins=15),
            config=charts.CONFIG,
            width="stretch",
        )
    else:
        st.caption("No AI answers in this period yet.")
with right:
    st.markdown("**Relevance of cited passages**")
    scores = cited_scores(conn, days)
    if scores:
        threshold = settings().similarity_threshold
        st.plotly_chart(
            charts.histogram(
                scores,
                "Similarity score",
                bins=15,
                marker=threshold,
                marker_label=f"threshold {threshold:.2f}",
            ),
            config=charts.CONFIG,
            width="stretch",
        )
    else:
        st.caption("No cited passages in this period yet.")

flag_rows = [(FLAG_LABELS[k], v) for k, v in ans.flags.items() if v]
st.markdown("**Answers that needed attention**")
if flag_rows:
    st.plotly_chart(
        charts.hbar([r[0] for r in flag_rows], [r[1] for r in flag_rows], "answers"),
        config=charts.CONFIG,
        width="stretch",
    )
    st.caption(
        "These are safety checks working, not errors. For example, when no passage is "
        "relevant enough the app refuses instead of guessing."
    )
elif ans.answers:
    st.caption("None. Every answer in this period passed all checks.")
else:
    st.caption("No answers in this period yet.")

models = model_usage(conn, days)
if models:
    with st.expander("AI models used", icon=":material/smart_toy:"):
        st.dataframe(
            [{"Model": m, "Answers": n} for m, n in models], hide_index=True, width="stretch"
        )
        st.caption(
            "More than one model appears when the main model was busy or out of quota and "
            "a backup from KP_LLM_FALLBACK_MODELS answered instead."
        )

# ---- Documents and processing --------------------------------------------------------
st.write("")
st.subheader("Documents", anchor=False)
types = file_type_counts(conn)
rows = processing_times(conn)
left, right = st.columns([1, 2])
with left:
    st.markdown("**By file type**")
    if types:
        st.plotly_chart(
            charts.hbar([t for t, _ in types], [n for _, n in types], "documents"),
            config=charts.CONFIG,
            width="stretch",
        )
    if stats.failed_documents:
        st.warning(
            f"{stats.failed_documents} document(s) failed to process. See the Library for details.",
            icon=":material/error:",
        )
with right:
    st.markdown("**Processing time per document**")
    st.dataframe(
        [
            {
                "Document": r.name,
                "Type": r.file_type.upper(),
                "Pages": r.pages,
                "Chunks": r.chunks,
                "Extract (s)": r.process_s,
                "Embed + index (s)": r.index_s,
            }
            for r in rows
        ],
        hide_index=True,
        width="stretch",
        column_config={
            "Extract (s)": st.column_config.NumberColumn(format="%.1f"),
            "Embed + index (s)": st.column_config.NumberColumn(format="%.1f"),
        },
    )
    st.caption("Measured on this computer. An empty cell means that step has not run yet.")

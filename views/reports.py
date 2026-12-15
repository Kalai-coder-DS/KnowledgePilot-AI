import streamlit as st

from knowledgepilot.adapters import exporters
from knowledgepilot.services.reports import Choice, safe_filename
from knowledgepilot.ui.components import empty_state, explainer, page_header
from knowledgepilot.ui.state import reports

page_header(
    "Reports",
    "Combine saved answers, summaries and comparisons into a PDF, Word or Markdown report.",
)
explainer(
    what="Gathers saved answers, summaries and comparisons into one report, and exports it "
    "as PDF, Word (DOCX) or Markdown.",
    why="You can share findings with the sources included, so readers can check them.",
    how="Give the report a title, tick what to include, add your own notes if you like, "
    "then press Build report and download the format you need.",
    results="Reports only contain results you already saved; nothing new is generated. "
    "Each answer and comparison keeps its [S#] citations and a source list with the "
    "document, page and quoted passage.",
)

svc = reports()
choices = svc.choices()
total = sum(len(v) for v in choices.values())
if total == 0:
    empty_state(
        "Nothing to report yet",
        "Ask a question, create a summary or run a comparison first. They appear here.",
    )
    c1, c2, c3 = st.columns(3)
    c1.page_link("views/ask.py", label="Ask a question", icon=":material/forum:")
    c2.page_link("views/summaries.py", label="Summarise", icon=":material/summarize:")
    c3.page_link("views/compare.py", label="Compare", icon=":material/compare_arrows:")
    st.stop()

with st.form("kp_report"):
    t1, t2 = st.columns([2, 1])
    title = t1.text_input("Report title", value="KnowledgePilot AI report", max_chars=120)
    author = t2.text_input("Author (optional)", max_chars=80)

    def pick(kind: str, label: str) -> list[Choice]:
        options = choices[kind]
        if not options:
            st.caption(f"No saved {label.lower()} yet.")
            return []
        by_id = {c.id: c for c in options}
        ids = st.multiselect(label, list(by_id), format_func=lambda i: by_id[i].label)
        return [by_id[i] for i in ids]

    chosen = (
        pick("conversation", "Conversations")
        + pick("summary", "Summaries")
        + pick("comparison", "Comparisons")
    )
    notes = st.text_area(
        "Your notes (optional, placed first)",
        placeholder="Purpose of the report, conclusions, next steps...",
        height=110,
        max_chars=5000,
    )
    o1, o2 = st.columns(2)
    quotes = o1.checkbox("Quote the source passages", value=True)
    doc_list = o2.checkbox("Add a list of documents in the workspace")
    built = st.form_submit_button("Build report", type="primary", icon=":material/description:")

if built:
    try:
        report = svc.build(title, chosen, author, notes, doc_list, quotes)
        with st.spinner("Creating PDF, Word and Markdown files..."):
            st.session_state.kp_report_out = {
                "title": report.title,
                "sections": report.sections,
                "md": exporters.to_markdown(report),
                "docx": exporters.to_docx(report),
                "pdf": exporters.to_pdf(report),
                "unicode": exporters.find_font() is not None,
            }
    except ValueError as exc:
        st.warning(str(exc))

out = st.session_state.get("kp_report_out")
if out:
    st.success(
        f"Report ready: {out['sections']} section{'s' if out['sections'] != 1 else ''}.",
        icon=":material/check_circle:",
    )
    d1, d2, d3 = st.columns(3)
    for col, fmt, mime, label, icon in (
        (d1, "pdf", "application/pdf", "Download PDF", ":material/picture_as_pdf:"),
        (
            d2,
            "docx",
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            "Download Word",
            ":material/article:",
        ),
        (d3, "md", "text/markdown", "Download Markdown", ":material/code:"),
    ):
        if col.download_button(
            label,
            out[fmt],
            file_name=safe_filename(out["title"], fmt),
            mime=mime,
            icon=icon,
            width="stretch",
            key=f"dl_{fmt}",
        ):
            svc.record_export(fmt, out["sections"])
    if not out["unicode"]:
        st.caption("No Unicode font was found for the PDF, so some characters may show as '?'.")
    with st.expander("Preview", expanded=True), st.container(height=520):
        st.markdown(out["md"].replace("$", "\\$"))

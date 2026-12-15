from html import escape

import streamlit as st

from knowledgepilot.adapters.llm import LLMError
from knowledgepilot.services.summaries import LENGTHS, Item, Summary, to_markdown
from knowledgepilot.ui.components import empty_state, explainer, page_header
from knowledgepilot.ui.preview import source_dialog
from knowledgepilot.ui.state import documents, summaries

page_header(
    "Summaries",
    "Short, medium or detailed summaries of a document, with page references.",
)
explainer(
    what="Summarises a document, or a range of its pages, and lists its key points, main "
    "topics and key terms. Every item shows the pages it comes from.",
    why="You get the gist of a long document quickly and can check each point on its page.",
    how="Choose a document, a length and optionally a page range or a focus such as "
    "'risks' or 'deadlines', then press Summarise. Saved summaries open instantly.",
    results="Page numbers after each item are where the AI found it; open them to check. "
    "Summaries leave things out by design, so read the pages for anything important.",
    advanced="The text is re-read page by page from the stored file. Long documents are "
    "split into parts of about 3,000 tokens; each part is summarised with its page numbers "
    "and the parts are then combined. Code removes any page number that was not in the "
    "text the AI received. Results are saved and reused until the document is reprocessed.",
)

svc = summaries()
docs = documents()
ready = docs.list_documents(statuses=["processed", "embedding", "indexed"], sort="name")
if not ready:
    empty_state(
        "Nothing to summarise yet",
        "Upload a document and wait until its text is ready in the Library.",
    )
    st.page_link("views/upload.py", label="Go to Upload", icon=":material/upload_file:")
    st.stop()

by_id = {d.id: d for d in ready}


def page_badges(item: Item, word: str) -> str:
    if not item.pages:
        return " :orange-background[no page]"
    short = "p." if word == "page" else "s."
    return " " + " ".join(f":blue-background[{short} {p}]" for p in item.pages)


def md(text: str) -> str:
    return text.replace("$", "\\$")


def show_summary(s: Summary, where: str) -> None:
    unit = s.page_word
    span = f"{unit}s {s.first_page}-{s.last_page}"
    st.markdown(
        f"<b>{escape(s.label)}</b><br><small>{escape(s.length.title())} summary of {span}"
        + (f" · focus: {escape(s.focus)}" if s.focus else "")
        + f" · {s.parts} part{'s' if s.parts != 1 else ''}</small>",
        unsafe_allow_html=True,
    )
    if "pages_removed" in s.flags:
        st.warning(
            "The AI referred to pages it was not given. Those page numbers were removed.",
            icon=":material/warning:",
        )
    if "uncited_items" in s.flags:
        st.caption("Items marked 'no page' could not be tied to a page; check them with care.")

    t1, t2, t3, t4 = st.tabs(
        [
            "Summary",
            f"Key points ({len(s.key_points)})",
            f"Topics ({len(s.topics)})",
            f"Key terms ({len(s.key_terms)})",
        ]
    )
    with t1:
        st.markdown(" ".join(md(i.text) + page_badges(i, unit) for i in s.summary))
    with t2:
        st.markdown("\n".join(f"- {md(i.text)}{page_badges(i, unit)}" for i in s.key_points))
    with t3:
        if s.topics:
            st.markdown("\n".join(f"- **{md(i.text)}**{page_badges(i, unit)}" for i in s.topics))
        else:
            st.caption("No topics returned.")
    with t4:
        if s.key_terms:
            st.markdown(
                "\n".join(
                    f"- **{md(i.text)}**: {md(i.definition or '')}{page_badges(i, unit)}"
                    for i in s.key_terms
                )
            )
        else:
            st.caption("No key terms returned.")

    pages = s.cited_pages()
    c1, c2, c3, c4 = st.columns([2, 1, 1, 1], vertical_alignment="bottom")
    if pages and s.document_id in by_id:
        page = c1.selectbox(
            f"Check a cited {unit}",
            pages,
            format_func=lambda p: f"{unit.title()} {p}",
            key=f"{where}_page_{s.id}",
        )
        if c2.button("Open", icon=":material/open_in_new:", key=f"{where}_open_{s.id}"):
            source_dialog(s.document_id, int(page), None, [])
    c3.download_button(
        "Markdown",
        to_markdown(s),
        file_name="summary.md",
        mime="text/markdown",
        icon=":material/download:",
        key=f"{where}_md_{s.id}",
        width="stretch",
    )
    if c4.button("Delete", icon=":material/delete:", key=f"{where}_del_{s.id}", width="stretch"):
        svc.delete(s.id)
        st.session_state.pop("kp_sum", None)
        st.rerun()
    st.caption(f"Created {s.created_at} UTC with {s.model}")


saved = svc.list_saved()
tab_new, tab_saved = st.tabs(["Summarise", f"Saved summaries ({len(saved)})"])

with tab_new:
    shown_id = st.session_state.get("kp_sum")
    current = svc.get(shown_id) if shown_id else None
    # A finished summary is shown first, with the settings folded away below it, so the
    # result is in view instead of under the form.
    if current:
        if st.session_state.pop("kp_sum_ready", False):
            st.toast("Summary ready", icon=":material/check_circle:")
        show_summary(current, "new")
        st.write("")
    with st.expander(
        "Summarise another document or other pages" if current else "Summary settings",
        icon=":material/tune:",
        expanded=current is None,
    ):
        doc_id = st.selectbox(
            "Document", list(by_id), format_func=lambda d: by_id[d].label, key="kp_sum_doc"
        )
        doc = by_id[doc_id]
        unit = doc.page_word
        total = max(1, doc.page_count or 1)
        o1, o2 = st.columns([1, 2])
        length = o1.segmented_control(
            "Length", list(LENGTHS), default="medium", format_func=str.title, key="kp_sum_len"
        )
        if total > 1:
            first, last = o2.slider(
                f"{unit.title()}s", 1, total, (1, total), key=f"kp_sum_range_{doc_id}"
            )
        else:
            first, last = 1, 1
            o2.caption(f"This document has one {unit}.")
        focus = st.text_input(
            "Focus (optional)",
            placeholder="e.g. risks, deadlines, eligibility rules",
            max_chars=200,
            key="kp_sum_focus",
        )

        length = length or "medium"
        existing = svc.cached(doc_id, length, first, last, focus)
        if svc.provider is None:
            st.warning(
                "An AI key is needed for new summaries. Add GEMINI_API_KEY to .env and restart. "
                "Saved summaries still open.",
                icon=":material/key:",
            )
        b1, b2, _ = st.columns([1, 1, 2])
        label = "Show saved summary" if existing else "Summarise"
        go = b1.button(
            label,
            type="primary",
            icon=":material/summarize:",
            width="stretch",
            disabled=existing is None and svc.provider is None,
        )
        redo = existing is not None and b2.button(
            "Regenerate", icon=":material/refresh:", width="stretch", disabled=svc.provider is None
        )
        if existing and not (go or redo):
            st.caption(
                f"A saved summary with these settings exists (created {existing.created_at})."
            )

        if go and existing:
            st.session_state.kp_sum = existing.id
            st.rerun()  # show it above the settings, which then fold away
        elif go or redo:
            bar = st.progress(0.0, text="Reading the document...")

            def report(i: int, n: int) -> None:
                text = (
                    "Combining the parts..." if i == n and n > 1 else f"Summarising part {i} of {n}"
                )
                bar.progress(min(0.95, i / (n + 1)), text=text)

            try:
                result = svc.summarize(doc_id, length, first, last, focus, progress=report)
                st.session_state.kp_sum = result.id
                st.session_state.kp_sum_ready = True
                st.rerun()
            except LLMError as exc:
                bar.empty()
                st.error(exc.message, icon=":material/error:")
            except ValueError as exc:
                bar.empty()
                st.warning(str(exc))
            except Exception:
                bar.empty()
                st.error("The file could not be read for summarising. It may have been moved.")


with tab_saved:
    if not saved:
        st.caption("Summaries you create are saved here and open without new AI calls.")
    else:
        pick = st.selectbox(
            "Saved summary",
            [x.id for x in saved],
            format_func=lambda i: next(
                f"{x.label} · {x.length} · {x.pages} · {x.created_at[:16]}"
                for x in saved
                if x.id == i
            ),
        )
        found = svc.get(pick)
        if found:
            show_summary(found, "saved")

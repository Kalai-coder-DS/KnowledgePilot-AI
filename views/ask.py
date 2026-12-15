import re
from html import escape

import streamlit as st

from knowledgepilot.adapters.llm import LLMError
from knowledgepilot.services.answers import AnswerCitation, AnswerService, Message
from knowledgepilot.ui.components import (
    compact,
    empty_state,
    explainer,
    highlight_html,
    md_cited,
    page_header,
    query_terms,
)
from knowledgepilot.ui.preview import source_dialog
from knowledgepilot.ui.state import answers, db, documents, retrieval, settings

page_header(
    "Ask",
    "Ask questions in plain language and get answers that cite the exact pages they come from.",
)
explainer(
    what="Answers your questions using only passages found in your documents, and shows "
    "the exact document and page behind every statement.",
    why="You can check every claim against the source instead of trusting an unsupported "
    "answer. If your documents do not cover the question, the app says so.",
    how="Optionally choose which documents to use, then type a question. Follow-up "
    "questions such as 'and for part-time staff?' understand the earlier conversation.",
    results="Markers like [S1] point to the numbered sources under the answer; open one to "
    "see it on its page. 'Interpretation' is the AI's own reasoning and is not quoted from "
    "your documents. If sources disagree, both are shown with their citations.",
    advanced="Your question is rewritten into a standalone question when it is a follow-up, "
    "then the closest passages are retrieved as on the Search page. If none reaches the "
    "similarity threshold, no AI call is made. Otherwise up to five passages are numbered "
    "[S1] to [S5] and sent to the AI with instructions to answer only from them and cite "
    "each claim. Every citation in the reply is checked by code: markers that do not match a "
    "passage that was sent are removed and the answer is flagged.",
)

s = settings()
svc = documents()
indexed = svc.list_documents(statuses=["indexed"], sort="name")
if not indexed:
    empty_state(
        "Nothing to ask about yet",
        "Upload documents and wait until they show Indexed in the Library.",
    )
    st.page_link("views/upload.py", label="Go to Upload", icon=":material/upload_file:")
    st.stop()

try:
    service = answers()
    provider_error: LLMError | None = None
except LLMError as exc:
    service = AnswerService(db(), retrieval(), None, s)  # history stays readable
    provider_error = exc

if provider_error:
    st.warning(provider_error.message, icon=":material/key:")
elif s.llm_provider == "mock":
    st.info(
        "Test mode: the offline mock provider copies sentences from the sources. It is not "
        "a real AI answer. Set KP_LLM_PROVIDER=gemini in .env for real answers.",
        icon=":material/science:",
    )

# ---------- conversation picker ----------

conversations = service.list_conversations()
titles = {c.id: c.title for c in conversations}
current = st.session_state.get("kp_conv")
if current not in titles:
    current = None

c1, c2, c3 = st.columns([6, 1, 1], vertical_alignment="bottom")
options = [None, *titles]
choice = c1.selectbox(
    "Conversation",
    options,
    index=options.index(current),
    format_func=lambda c: "New conversation" if c is None else titles[c],
)
if choice != current:
    st.session_state.kp_conv = current = choice
if c2.button("New", icon=":material/add_comment:", width="stretch"):
    st.session_state.kp_conv = None
    st.rerun()


@st.dialog("Delete conversation?")
def confirm_delete(conversation_id: str) -> None:
    st.write(f"**{titles[conversation_id]}** and all of its answers will be deleted.")
    st.write("Your documents are not affected. This cannot be undone.")
    a, b = st.columns(2)
    if a.button("Delete", type="primary", width="stretch"):
        service.delete_conversation(conversation_id)
        st.session_state.kp_conv = None
        st.rerun()
    if b.button("Cancel", width="stretch"):
        st.rerun()


if current and c3.button("Delete", icon=":material/delete:", width="stretch"):
    confirm_delete(current)

# ---------- scope ----------

saved_scope = service.scope_of(current) if current else {}
labels = {d.id: d.label for d in indexed}
collections = {c.id: c.name for c in svc.list_collections()}
with st.expander("Which documents to use", icon=":material/filter_list:"):
    o1, o2 = st.columns(2)
    coll_options = [None, *collections]
    coll = o1.selectbox(
        "Collection",
        coll_options,
        index=coll_options.index(saved_scope.get("collection_id"))
        if saved_scope.get("collection_id") in coll_options
        else 0,
        format_func=lambda c: "All collections" if c is None else collections[c],
        key=f"ask_coll_{current}",
    )
    chosen = o2.multiselect(
        "Only these documents",
        list(labels),
        default=[d for d in (saved_scope.get("document_ids") or []) if d in labels],
        format_func=lambda d: labels[d],
        placeholder="All indexed documents",
        key=f"ask_docs_{current}",
    )

# ---------- rendering ----------


def source_label(c: AnswerCitation) -> str:
    where = f"{c.page_word.title()} {c.page}" if c.page else "page unknown"
    return f"[S{c.marker}] {c.label} · {where} · similarity {c.similarity:.2f}"


def show_source(c: AnswerCitation, terms: list[str], message_id: int) -> None:
    with st.expander(source_label(c)):
        if c.text is None:
            st.caption("This source was deleted after the answer was written.")
            return
        st.markdown(
            f'<div class="kp-passage">{highlight_html(compact(c.text), terms)}</div>',
            unsafe_allow_html=True,
        )
        if st.button(
            f"Open {c.page_word} {c.page}",
            key=f"src_{message_id}_{c.marker}",
            icon=":material/open_in_new:",
        ):
            source_dialog(c.document_id, c.page, c.chunk_id, terms)


def show_answer(m: Message, question: str) -> None:
    terms = query_terms(question)
    if m.insufficient:
        st.markdown(
            f'<div class="kp-evidence"><b>{escape(m.content)}</b></div>', unsafe_allow_html=True
        )
        if "below_threshold" in m.flags and m.citations:
            best = max(c.similarity for c in m.citations)
            st.caption(
                f"The closest passage had similarity {best:.2f}, below the threshold of "
                f"{s.similarity_threshold:.2f}, so no AI call was made."
            )
        elif "model_refused" in m.flags:
            st.caption("The AI read the closest passages and found no answer in them.")
        if m.citations:
            with st.expander("Closest passages found"):
                for c in m.citations:
                    show_source(c, terms, m.id)
        return

    st.markdown(md_cited(m.content))
    if m.interpretation:
        st.caption("Interpretation · the AI's own reasoning, not quoted from your documents")
        st.markdown(md_cited(m.interpretation))
    if "citations_removed" in m.flags:
        st.warning(
            "The AI cited a source that was not provided. That citation was removed; "
            "check the remaining statements against the sources.",
            icon=":material/warning:",
        )
    if "no_citations" in m.flags:
        st.warning(
            "This answer has no source markers, so it cannot be verified. Treat it with care.",
            icon=":material/warning:",
        )
    cited = m.cited_sources
    if cited:
        st.markdown("**Sources**")
        for c in cited:
            show_source(c, terms, m.id)
    unused = [c for c in m.citations if not c.cited]
    if unused:
        with st.expander(f"Also given to the AI but not cited ({len(unused)})"):
            for c in unused:
                show_source(c, terms, m.id)
    details = [m.model or "", f"{(m.latency_ms or 0) / 1000:.1f} s"]
    if m.rewritten_query:
        details.append(f"searched for: {m.rewritten_query}")
    st.caption(" · ".join(d for d in details if d))


def display_stream(chunks, sink: list[str]):
    """Show the streamed answer without the 'Answer:' label or the interpretation part."""
    buf, shown, ready = "", 0, False
    for piece in chunks:
        sink.append(piece)
        buf += piece
        if not ready and len(buf) < 16:
            continue
        ready = True
        text = re.sub(r"^\s*\**\s*answer\s*\**\s*:\s*\**", "", buf, flags=re.I)
        cut = re.search(r"\n\s*\**\s*interpretation\s*\**\s*:", text, re.I)
        if cut:
            text = text[: cut.start()]
        if len(text) > shown:
            yield text[shown:].replace("$", "\\$")
            shown = len(text)
    if not ready and buf:
        yield buf


history = service.messages(current) if current else []
last_question = ""
for m in history:
    with st.chat_message(m.role, avatar=":material/person:" if m.role == "user" else None):
        if m.role == "user":
            last_question = m.content
            st.markdown(m.content.replace("$", "\\$"))
        else:
            show_answer(m, last_question)

EXAMPLES = [
    "What are the main points of these documents?",
    "What dates, deadlines or time limits are mentioned?",
    "Which terms are defined, and what do they mean?",
    "What risks or limitations are described?",
]


def _pick_example() -> None:
    picked = st.session_state.get("kp_example")
    if picked:
        st.session_state.kp_pending_question = picked
    st.session_state.kp_example = None  # clear the chip so it can be picked again


if not history and provider_error is None:
    st.pills(
        "Not sure where to start? Pick a question:",
        EXAMPLES,
        key="kp_example",
        on_change=_pick_example,
    )

question = st.chat_input(
    "Ask a question about your documents", disabled=provider_error is not None, max_chars=1000
)
question = question or st.session_state.pop("kp_pending_question", None)
if question:
    with st.chat_message("user", avatar=":material/person:"):
        st.markdown(question.replace("$", "\\$"))
    with st.chat_message("assistant"):
        try:
            with st.status("Searching your documents...") as status:
                prepared = service.prepare(question, current, chosen or None, coll)
                if prepared.needs_model:
                    status.update(
                        label=f"Found {len(prepared.context)} relevant passages. Writing...",
                        state="complete",
                    )
                else:
                    status.update(label="No passage is close enough.", state="complete")
            raw: list[str] = []
            if prepared.needs_model:
                st.write_stream(display_stream(service.stream(prepared), raw))
            conv, _ = service.finalize(prepared, "".join(raw) if raw else None)
            st.session_state.kp_conv = conv
            st.rerun()
        except LLMError as exc:
            st.error(exc.message, icon=":material/error:")
            st.caption("Your question was not saved. Send it again to retry.")
        except Exception:
            st.error(
                "Something went wrong while answering. If this is the first question, the "
                "embedding model may still be downloading; try again in a moment.",
                icon=":material/error:",
            )

import streamlit as st

from knowledgepilot import __version__
from knowledgepilot.services.retrieval import STRATEGY_LABELS
from knowledgepilot.ui.components import explainer, kv_table, page_header
from knowledgepilot.ui.state import db, settings, vector_store

page_header(
    "Settings",
    "How the app is configured on this computer. Change values in your .env file.",
)
explainer(
    what="Shows how the app is configured.",
    why="You can confirm which AI provider and limits are in use.",
    how="Values come from your .env file. Edit that file and restart the app to change them.",
    results="API keys are never shown, only whether one is set.",
)

s = settings()

st.subheader("AI provider", anchor=False)
key_state = "Set (hidden)" if s.llm_key_configured() else "Missing"
provider = "Offline mock (test mode)" if s.llm_provider == "mock" else s.llm_provider.title()
ai_rows = [
    (
        "Provider",
        "Offline mock (test mode)" if s.llm_provider == "mock" else s.llm_provider.title(),
    ),
    ("Main model", s.llm_model),
    ("Backup models", ", ".join(s.fallback_models) or "None"),
    ("API key", key_state if s.llm_provider != "mock" else "Not needed"),
    ("Request timeout", f"{s.llm_timeout_s} seconds"),
]
kv_table(
    ai_rows,
    hint={
        "Backup models": "Tried in order when the main model is busy or out of daily quota.",
        "Main model": "KP_LLM_MODEL in .env",
    },
)
if not s.llm_key_configured():
    st.info(
        "No API key found. Copy `.env.example` to `.env` and add your key. "
        "Questions need a key; uploading and searching do not.",
        icon=":material/key:",
    )

st.subheader("Retrieval defaults", anchor=False)
st.caption(
    "Starting values from your .env file. Measure them on the evaluation set with "
    "`python scripts/evaluate_retrieval.py` (results go to docs/evaluation.md)."
)
kv_table(
    [
        ("Chunk size", f"{s.chunk_size} characters"),
        ("Chunk overlap", f"{s.chunk_overlap} characters"),
        ("Candidates retrieved", str(s.retrieval_candidates)),
        ("Passages sent to the AI (top-K)", str(s.top_k)),
        ("Similarity threshold", f"{s.similarity_threshold:.2f}"),
        ("Search method", STRATEGY_LABELS[s.retrieval_strategy]),
        ("MMR balance (closeness vs variety)", f"{s.mmr_lambda:.2f}"),
        ("Conversation turns remembered", str(s.conversation_turns)),
        ("Max context sent to the AI", f"{s.max_context_chars:,} characters"),
    ],
    hint={
        "Similarity threshold": "Below this, the app says it can't find the answer "
        "instead of calling the AI.",
    },
)

st.subheader("Search index", anchor=False)
st.caption(
    "Passages are converted into vectors (lists of numbers that describe meaning) by a model "
    "that runs on this computer. The vectors are stored in a local ChromaDB database."
)
try:
    vectors = vector_store().count()
except Exception:
    vectors = None
cached = (
    db()
    .execute("SELECT COUNT(*) FROM embedding_cache WHERE model = ?", (s.embedding_model,))
    .fetchone()[0]
)
kv_table(
    [
        ("Embedding model", s.embedding_model),
        ("Reranking model (optional)", s.reranker_model),
        ("Vectors stored", "Unavailable" if vectors is None else f"{vectors:,}"),
        ("Cached embeddings", f"{cached:,}"),
        ("Data folder", str(s.data_dir)),
    ],
    hint={
        "Cached embeddings": "Re-used when a document is reprocessed, so unchanged passages "
        "are not embedded again.",
    },
)

st.subheader("Limits", anchor=False)
kv_table(
    [
        ("Max file size", f"{s.max_file_mb} MB"),
        ("Max pages per file", f"{s.max_pages:,}"),
        ("Max documents", f"{s.max_documents:,}"),
        ("Max files per upload", str(s.max_files_per_upload)),
    ]
)
st.caption(f"KnowledgePilot AI v{__version__}")

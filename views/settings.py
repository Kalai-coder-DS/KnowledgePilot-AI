import streamlit as st

from knowledgepilot.services.retrieval import STRATEGY_LABELS
from knowledgepilot.ui.components import explainer
from knowledgepilot.ui.state import db, settings, vector_store

st.title("Settings")
explainer(
    what="Shows how the app is configured.",
    why="You can confirm which AI provider and limits are in use.",
    how="Values come from your .env file. Edit that file and restart the app to change them.",
    results="API keys are never shown, only whether one is set.",
)

s = settings()

st.subheader("AI provider")
c1, c2, c3 = st.columns(3)
c1.metric("Provider", s.llm_provider)
c2.metric("Model", s.llm_model)
c3.metric("API key", "Set" if s.llm_key_configured() else "Missing")
if not s.llm_key_configured():
    st.info(
        "No API key found. Copy `.env.example` to `.env` and add your key. "
        "Questions need a key; uploading and searching do not."
    )

st.subheader("Retrieval defaults")
st.caption(
    "Starting values from your .env file. Measure them on the evaluation set with "
    "`python scripts/evaluate_retrieval.py` (results go to docs/evaluation.md)."
)
st.table(
    {
        "Setting": [
            "Chunk size",
            "Chunk overlap",
            "Candidates retrieved",
            "Passages sent (top-K)",
            "Similarity threshold",
            "Search method",
            "MMR balance (closeness vs variety)",
            "Embedding model",
            "Reranking model (optional)",
        ],
        "Value": [
            f"{s.chunk_size} characters",
            f"{s.chunk_overlap} characters",
            str(s.retrieval_candidates),
            str(s.top_k),
            f"{s.similarity_threshold:.2f}",
            STRATEGY_LABELS[s.retrieval_strategy],
            f"{s.mmr_lambda:.2f}",
            s.embedding_model,
            s.reranker_model,
        ],
    }
)

st.subheader("Search index")
st.caption(
    "Passages are converted into vectors (lists of numbers that describe meaning) by a model "
    "that runs on this computer. The vectors are stored in a local ChromaDB database."
)
i1, i2, i3 = st.columns(3)
try:
    vectors = vector_store().count()
except Exception:
    vectors = None
cached = (
    db()
    .execute("SELECT COUNT(*) FROM embedding_cache WHERE model = ?", (s.embedding_model,))
    .fetchone()[0]
)
i1.metric("Embedding model", s.embedding_model.split("/")[-1])
i2.metric("Vectors stored", "Unavailable" if vectors is None else f"{vectors:,}")
i3.metric(
    "Cached embeddings",
    f"{cached:,}",
    help="Re-used when a document is reprocessed, so unchanged passages are not embedded again.",
)

st.subheader("Limits")
st.table(
    {
        "Limit": ["Max file size", "Max pages per file", "Max documents", "Max files per upload"],
        "Value": [
            f"{s.max_file_mb} MB",
            str(s.max_pages),
            str(s.max_documents),
            str(s.max_files_per_upload),
        ],
    }
)

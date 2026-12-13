# Architecture

The full Phase 1 design (problem statement, architecture, RAG workflow, database schema,
security, performance and evaluation strategy) was reviewed and approved before coding.

Summary:

- **Layers**: Streamlit pages -> services (no Streamlit imports) -> adapters -> storage.
- **Storage**: SQLite (`data/app.db`) is the source of truth for documents, pages, chunks,
  chats, citations and events. ChromaDB (`data/chroma/`) holds vectors keyed by `chunks.id`.
  Uploaded files are stored as `data/uploads/<sha256>.<ext>`.
- **Only network call**: the LLM provider (Google Gemini by default), which receives the
  question and up to 5 retrieved passages.

The schema lives in `knowledgepilot/migrations/001_initial.sql`.

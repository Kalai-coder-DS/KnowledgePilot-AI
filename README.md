# KnowledgePilot AI

**Intelligent Document Understanding & Research Assistant**
*Turn Your Documents Into an Intelligent Knowledge System.*

KnowledgePilot AI lets you upload PDF, DOCX and TXT documents, ask questions in plain
language, and get answers that cite the exact document and page they came from. When your
documents do not contain the answer, it says so instead of guessing.

> **Status: Phase 2 of 15 (project foundation).** The app shell, theme, configuration,
> database schema and tests are in place. Document upload arrives in Phase 3.
> Pages for later phases show a clear "arrives in Phase N" notice; nothing is simulated.

![Dashboard (dark theme)](docs/screenshots/phase2-dashboard-dark.png)

## How it works

1. **Read**: text is extracted page by page (PyMuPDF, python-docx).
2. **Split**: text is cut into page-aware passages (800 characters, 150 overlap by default).
3. **Understand**: each passage is embedded locally on CPU with `BAAI/bge-small-en-v1.5`.
4. **Find**: ChromaDB returns the passages closest in meaning to your question.
5. **Answer**: Google Gemini writes an answer using only those passages, with citations.

Only step 5 uses the internet. Uploading, indexing and searching stay on your computer.

## Tech stack

Python 3.11 · Streamlit · SQLite · ChromaDB · sentence-transformers · PyMuPDF ·
python-docx · Google Gemini (via a provider interface) · Plotly · fpdf2 · pytest · ruff

## Getting started (Windows)

Requires Python 3.11 and Git.

```powershell
py -3.11 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-dev.txt
copy .env.example .env      # then open .env and add your GEMINI_API_KEY
streamlit run app.py
```

Run the tests with `pytest` and the linter with `ruff check .`.

## Project structure

```
app.py                  Entry point and navigation
pages/                  One file per page (UI only)
knowledgepilot/
  config.py             Typed settings from .env
  db.py                 SQLite connection and migrations
  migrations/           Numbered SQL schema files
  services/             Business logic (analytics now; more each phase)
  adapters/             Extractors, embedder, vector store, LLM providers (later phases)
  ui/                   Theme, CSS and reusable components
  utils/                Logging with content redaction
tests/                  unit, integration, e2e (Streamlit AppTest)
docs/                   Architecture notes and screenshots
```

## Privacy and security

- API keys live only in `.env`, which Git ignores. `.env.example` holds placeholders.
- Runtime data (`data/`: database, vectors, uploaded files) is never committed.
- Logs record ids, counts and timings, never document text.
- This is a single-user local application. It does not claim enterprise-grade security.

## Roadmap

Phases 3 to 15 add upload and library, extraction and chunking, embeddings and vector
search, grounded Q&A with citations, chat, summaries and comparison, analytics and reports,
UI polish, evaluation, deployment and documentation.

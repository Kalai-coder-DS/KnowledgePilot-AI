# KnowledgePilot AI

**Intelligent Document Understanding & Research Assistant**
*Turn Your Documents Into an Intelligent Knowledge System.*

KnowledgePilot AI lets you upload PDF, DOCX and TXT documents, ask questions in plain
language, and get answers that cite the exact document and page they came from. When your
documents do not contain the answer, it says so instead of guessing.

> **Status: Phase 5 of 15 (embeddings and vector database).** Uploaded files are read,
> split into page-aware passages and indexed for search in the background, all on your own
> computer. The Library has a "Check the search index" box that shows which passages are
> closest in meaning to a question. Answers with citations arrive in Phase 7. Pages for
> later phases show a clear "arrives in Phase N" notice; nothing is simulated.

![Library](docs/screenshots/phase5-library.png)

## Features so far

- **Upload** several files at once, optionally into a named collection.
- **Validation** checks each file's real contents, not just its name: wrong or spoofed
  types, empty files, oversized files, damaged or password-protected PDFs, and DOCX
  zip bombs are rejected with a clear reason.
- **Duplicate detection** by SHA-256 fingerprint, so the same content is never stored twice.
- **Safe storage**: files are saved as `data/uploads/<sha256>.<ext>` through an atomic write;
  the uploaded filename is only shown, never used as a path.
- **Library** with search, filters (type, status, collection), sorting, document cards,
  page-by-page PDF preview, text preview for DOCX/TXT, and delete with confirmation.
- **Text extraction** per page (PyMuPDF for PDF, python-docx for DOCX including tables and
  headings, encoding detection for TXT). DOCX and TXT are split into ~3,000-character
  sections because they have no printed pages.
- **Cleaning**: Unicode normalisation, hyphenated line breaks re-joined, repeated headers
  and footers (such as "Page 3 of 10") removed.
- **Page-aware chunking**: passages of up to 800 characters with 150 overlap (configurable),
  split at paragraph, then sentence, then word boundaries, never crossing a page.
- **Local embeddings**: each passage is converted to a 384-number vector by
  `BAAI/bge-small-en-v1.5` on the CPU (downloaded once, about 130 MB). Nothing leaves your
  computer for this step.
- **Vector database**: vectors are stored in a local ChromaDB folder with the document,
  collection and page of each passage, so search can be limited to chosen documents.
- **Embedding cache**: passages that were already embedded are reused, so reprocessing
  is fast. Deleting a document removes its vectors and unused cache entries.
- **Model changes are safe**: documents indexed with a different model are re-indexed
  automatically.
- **Background processing** with live progress, scanned-PDF and empty-document detection,
  recovery of interrupted jobs, and one-click reprocessing.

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

Run the tests with `pytest` and the linter with `ruff check .`. Tests use an offline
word-hashing embedder, so they never download the model. To check the real embedding
model on your computer, run `python scripts/check_embeddings.py`.

## Project structure

```
app.py                  Entry point and navigation
views/                  One file per page (UI only)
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

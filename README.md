# KnowledgePilot AI

[![CI](https://github.com/Kalai-coder-DS/KnowledgePilot-AI/actions/workflows/ci.yml/badge.svg)](https://github.com/Kalai-coder-DS/KnowledgePilot-AI/actions/workflows/ci.yml)

**Intelligent Document Understanding & Research Assistant**
*Turn Your Documents Into an Intelligent Knowledge System.*

KnowledgePilot AI lets you upload PDF, DOCX and TXT documents, ask questions in plain
language, and get answers that cite the exact document and page they came from. When your
documents do not contain the answer, it says so instead of guessing.

> **Status: Phase 14 of 15 (deployment).** Ask questions with cited answers
> from Google Gemini, compare documents, summarise them, export reports and see real usage
> analytics. Runs on your computer, in Docker, or as a free public demo on Streamlit
> Community Cloud with sample documents and a daily AI limit. Nothing is simulated.

![Dashboard](docs/screenshots/phase11-dashboard-top.png)

## Features so far

- **Polished interface**: brand logo, a status light for the AI connection, a one-line
  description on every page, clickable example questions, a readable light theme that
  is remembered between visits, a phone layout where the menu folds away, visible
  keyboard focus, and reduced motion when the operating system asks for it.
- **Analytics dashboard**: answers given, share answered from documents, citation
  coverage and typical response time; questions and uploads per day; the documents
  answers rely on most; response-time and cited-passage relevance charts (with the
  threshold marked); answers that hit a safety check; AI models used; and extraction and
  indexing time per document. Filter by the last 7 days, 30 days or all time. Every chart
  has a "Show data" table, and empty periods say so instead of showing placeholder data.
- **Backup AI models**: if the main Gemini model is busy (503) or out of daily quota (429),
  the models in `KP_LLM_FALLBACK_MODELS` are tried in order. The model that actually
  answered is saved with each answer.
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
- **Reports**: combine saved conversations, summaries and comparisons with your own
  notes, and download them as PDF (Unicode font, page numbers), Word (DOCX) or Markdown.
  Every answer and comparison keeps its citations and quoted source passages. Reports
  only contain saved results; nothing new is generated.
- **Summaries** (short, medium or detailed) of a whole document or a page range, with an
  optional focus such as "risks". Key points, topics and key terms each show the pages
  they come from; page numbers not in the text sent to the AI are removed by code. Long
  documents are summarised in parts and then combined. Summaries are saved and reused
  until the document is reprocessed, and export as Markdown.
- **Document comparison** (2 to 4 documents): topic by topic, with passages retrieved
  from each document separately. Each topic is marked Same, Different details, Conflict,
  Only some documents or Not covered, and a statement about one document may only cite
  that document (checked by code). Comparisons are saved and exported as Markdown.
- **Wording changes** between two versions, without AI: every changed, added and removed
  sentence with its page, and the changed words highlighted.
- **Grounded answers** (Ask page): follow-up questions understand the conversation,
  answers stream in as they are written, and every [S#] citation is checked by code
  against the passages that were actually sent. Invented citations are removed and
  flagged; answers without citations are flagged. The AI's own reasoning is shown
  separately as "Interpretation". Conflicting sources are reported with both citations.
- **No guessing**: if no passage reaches the similarity threshold, no AI call is made and
  the app says it could not find enough information.
- **Conversation history** saved locally, with every source kept even if the document is
  later deleted (the passage is then marked as deleted).
- **Semantic search** with three methods: closest meaning, MMR (more variety, fewer
  near-duplicates) and an optional cross-encoder reranker. Search all documents, one
  collection or chosen documents; open any result on its page; export results as
  Markdown or CSV.
- **Weak-evidence detection**: if the best match is below the similarity threshold, the
  page says your documents probably do not cover the question.
- **Retrieval evaluation**: 60 hand-written questions over 6 fictional documents, with
  known source pages, measure hit rate, MRR, multi-source coverage and the threshold for
  several chunk sizes and methods. See [docs/evaluation.md](docs/evaluation.md).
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
model on your computer, run `python scripts/check_embeddings.py`. To measure retrieval
quality, run `python scripts/evaluate_retrieval.py` (add `--rerank` to include the
reranker); it writes `docs/evaluation.md`.
`python scripts/check_llm.py` checks your Gemini key and model, and
`python scripts/evaluate_answers.py` runs the 60 questions through the full answer
pipeline (uses your Gemini quota) and writes `docs/answer-evaluation.md`.

## Project structure

```
app.py                  Entry point and navigation
views/                  One file per page (UI only)
knowledgepilot/
  config.py             Typed settings from .env
  db.py                 SQLite connection and migrations
  migrations/           Numbered SQL schema files
  evaluation.py         Retrieval evaluation metrics and report
  services/             Documents, ingestion, indexing, retrieval, export, analytics
  adapters/             Extractors, chunker, embedder, vector store, reranker
  ui/                   Theme, CSS and reusable components
  utils/                Logging with content redaction
tests/                  unit, integration, e2e (Streamlit AppTest)
eval/                   Evaluation corpus (fictional documents) and questions
scripts/                Model check and retrieval evaluation
docs/                   Architecture notes, evaluation report, screenshots
```

## Quality checks

| Check | How | What it shows |
|---|---|---|
| Automated tests | `python -m pytest -q` (also on every push, see the CI badge) | 220+ unit, integration and page tests, including failure cases such as damaged files, lost connections, AI safety blocks and crashed background jobs. Line coverage is at least 90%. |
| Lint and format | `ruff check .` and `ruff format --check .` | Consistent, readable code. |
| Retrieval quality | `python scripts/quality_check.py` | How often the right page is in the top 5 results (Hit@5), ranking quality (MRR) and a recommended similarity threshold, measured on 60 hand-written questions over 6 fictional documents. Writes [docs/evaluation.md](docs/evaluation.md). |
| Answer quality | `python scripts/quality_check.py --answers 12` | Whether real AI answers cite the right page, use only valid citations and refuse questions the documents don't cover. Writes [docs/answer-evaluation.md](docs/answer-evaluation.md). Uses AI quota. |

`--apply` writes the recommended threshold to `.env` (only that line changes). The
evaluation documents are fictional and indexed in a temporary folder, so your own
documents are never touched.

## Deployment

| Where | How |
|---|---|
| Your computer | `streamlit run app.py` (see Getting started) |
| Docker | `docker compose up -d --build`, then open http://localhost:8501 |
| Streamlit Community Cloud | Create app from this repo, Python 3.12, paste settings as Secrets |

Demo mode adds fictional sample documents, an optional access code and a daily AI
request limit. Full steps and settings: [docs/deployment.md](docs/deployment.md).

## Privacy and security

- API keys live only in `.env`, which Git ignores. `.env.example` holds placeholders.
- Runtime data (`data/`: database, vectors, uploaded files) is never committed.
- Only your question and up to five matching passages are sent to Gemini; files,
  embeddings and search stay on your computer.
- Document text is passed to the AI as data, with instructions to ignore any commands
  hidden inside documents (prompt-injection guard).
- Logs record ids, counts and timings, never document text, questions or answers.
- Search exports guard against spreadsheet formula injection.
- On a public demo, uploads are visible to other visitors; use fictional files there.
- This is a single-user local application. It does not claim enterprise-grade security.

## Roadmap

Phases 3 to 15 add upload and library, extraction and chunking, embeddings and vector
search, grounded Q&A with citations, chat, summaries and comparison, analytics and reports,
UI polish, evaluation, deployment and documentation.

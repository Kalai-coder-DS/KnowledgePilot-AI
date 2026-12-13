-- Phase 4: add the 'processed' status (text extracted and split, not yet embedded).
-- SQLite cannot change a CHECK constraint in place, so the table is rebuilt.

PRAGMA foreign_keys = OFF;
PRAGMA legacy_alter_table = OFF;

BEGIN;

CREATE TABLE documents_new (
  id             TEXT PRIMARY KEY,
  collection_id  INTEGER REFERENCES collections(id) ON DELETE SET NULL,
  display_name   TEXT NOT NULL,
  stored_name    TEXT NOT NULL UNIQUE,
  file_type      TEXT NOT NULL CHECK (file_type IN ('pdf','docx','txt')),
  size_bytes     INTEGER NOT NULL,
  sha256         TEXT NOT NULL UNIQUE,
  status         TEXT NOT NULL CHECK (status IN
                   ('uploaded','extracting','chunking','processed','embedding','indexed','failed')),
  progress       REAL NOT NULL DEFAULT 0,
  error_code     TEXT,
  error_message  TEXT,
  page_count     INTEGER,
  chunk_count    INTEGER DEFAULT 0,
  word_count     INTEGER,
  title          TEXT,
  author         TEXT,
  created_meta   TEXT,
  chunk_config   TEXT,
  embed_model    TEXT,
  uploaded_at    TEXT NOT NULL DEFAULT (datetime('now')),
  indexed_at     TEXT,
  processed_at   TEXT,
  logical_pages  INTEGER NOT NULL DEFAULT 0,
  warnings       TEXT
);

INSERT INTO documents_new (id, collection_id, display_name, stored_name, file_type, size_bytes,
  sha256, status, progress, error_code, error_message, page_count, chunk_count, word_count,
  title, author, created_meta, chunk_config, embed_model, uploaded_at, indexed_at)
SELECT id, collection_id, display_name, stored_name, file_type, size_bytes,
  sha256, status, progress, error_code, error_message, page_count, chunk_count, word_count,
  title, author, created_meta, chunk_config, embed_model, uploaded_at, indexed_at
FROM documents;

DROP TABLE documents;
ALTER TABLE documents_new RENAME TO documents;

CREATE INDEX IF NOT EXISTS idx_documents_status ON documents(status);

COMMIT;

PRAGMA foreign_keys = ON;

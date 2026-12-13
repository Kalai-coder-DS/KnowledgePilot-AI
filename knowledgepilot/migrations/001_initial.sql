-- KnowledgePilot AI initial schema (Phase 1 design, section 7)

CREATE TABLE IF NOT EXISTS collections (
  id          INTEGER PRIMARY KEY,
  name        TEXT NOT NULL UNIQUE,
  description TEXT,
  created_at  TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS documents (
  id             TEXT PRIMARY KEY,
  collection_id  INTEGER REFERENCES collections(id) ON DELETE SET NULL,
  display_name   TEXT NOT NULL,
  stored_name    TEXT NOT NULL UNIQUE,
  file_type      TEXT NOT NULL CHECK (file_type IN ('pdf','docx','txt')),
  size_bytes     INTEGER NOT NULL,
  sha256         TEXT NOT NULL UNIQUE,
  status         TEXT NOT NULL CHECK (status IN
                   ('uploaded','extracting','chunking','embedding','indexed','failed')),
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
  indexed_at     TEXT
);

CREATE TABLE IF NOT EXISTS pages (
  id           INTEGER PRIMARY KEY,
  document_id  TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
  page_number  INTEGER NOT NULL,
  char_count   INTEGER NOT NULL,
  heading      TEXT,
  UNIQUE (document_id, page_number)
);

CREATE TABLE IF NOT EXISTS chunks (
  id            TEXT PRIMARY KEY,
  document_id   TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
  ordinal       INTEGER NOT NULL,
  page_start    INTEGER NOT NULL,
  page_end      INTEGER NOT NULL,
  section       TEXT,
  text          TEXT NOT NULL,
  char_count    INTEGER NOT NULL,
  content_hash  TEXT NOT NULL,
  UNIQUE (document_id, ordinal)
);

CREATE TABLE IF NOT EXISTS conversations (
  id          TEXT PRIMARY KEY,
  title       TEXT NOT NULL,
  scope_json  TEXT NOT NULL,
  created_at  TEXT NOT NULL DEFAULT (datetime('now')),
  updated_at  TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS messages (
  id               INTEGER PRIMARY KEY,
  conversation_id  TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
  role             TEXT NOT NULL CHECK (role IN ('user','assistant')),
  content          TEXT NOT NULL,
  rewritten_query  TEXT,
  insufficient     INTEGER NOT NULL DEFAULT 0,
  model            TEXT,
  latency_ms       INTEGER,
  created_at       TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS citations (
  id          INTEGER PRIMARY KEY,
  message_id  INTEGER NOT NULL REFERENCES messages(id) ON DELETE CASCADE,
  marker      TEXT NOT NULL,
  chunk_id    TEXT REFERENCES chunks(id) ON DELETE SET NULL,
  document_id TEXT,
  page_start  INTEGER,
  score       REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS artifacts (
  id            INTEGER PRIMARY KEY,
  kind          TEXT NOT NULL CHECK (kind IN ('summary','comparison','keypoints','topics','note')),
  document_ids  TEXT NOT NULL,
  params_json   TEXT,
  content       TEXT NOT NULL,
  created_at    TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS events (
  id           INTEGER PRIMARY KEY,
  type         TEXT NOT NULL,
  document_id  TEXT,
  duration_ms  INTEGER,
  value        REAL,
  created_at   TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS settings (
  key    TEXT PRIMARY KEY,
  value  TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_chunks_doc     ON chunks(document_id);
CREATE INDEX IF NOT EXISTS idx_messages_conv  ON messages(conversation_id);
CREATE INDEX IF NOT EXISTS idx_events_type    ON events(type, created_at);

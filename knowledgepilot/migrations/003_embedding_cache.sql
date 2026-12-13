-- Phase 5: cache embeddings by passage content, so unchanged passages are never
-- embedded twice (e.g. when a document is reprocessed). Vectors are float32 bytes.
CREATE TABLE IF NOT EXISTS embedding_cache (
  content_hash TEXT NOT NULL,
  model        TEXT NOT NULL,
  vector       BLOB NOT NULL,
  created_at   TEXT NOT NULL DEFAULT (datetime('now')),
  PRIMARY KEY (content_hash, model)
);

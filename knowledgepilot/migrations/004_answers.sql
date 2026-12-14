-- Phase 7: grounded answers. Keep the interpretation separate from the cited answer,
-- record quality flags, and store every passage that was given to the model
-- (cited = 1 when the answer actually cites it).
ALTER TABLE messages ADD COLUMN interpretation TEXT;
ALTER TABLE messages ADD COLUMN flags TEXT;  -- JSON list, e.g. ["citations_removed"]
ALTER TABLE citations ADD COLUMN cited INTEGER NOT NULL DEFAULT 1;
ALTER TABLE citations ADD COLUMN page_word TEXT NOT NULL DEFAULT 'page';
ALTER TABLE citations ADD COLUMN label TEXT;  -- document name at answer time
CREATE INDEX IF NOT EXISTS idx_citations_message ON citations(message_id);
CREATE INDEX IF NOT EXISTS idx_conversations_updated ON conversations(updated_at);

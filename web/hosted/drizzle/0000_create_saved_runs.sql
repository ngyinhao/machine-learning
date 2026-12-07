CREATE TABLE saved_runs (
  id TEXT NOT NULL,
  owner_id TEXT NOT NULL,
  name TEXT NOT NULL,
  environment TEXT NOT NULL,
  algorithm TEXT NOT NULL,
  episodes INTEGER NOT NULL,
  saved_at TEXT NOT NULL,
  archive_key TEXT NOT NULL UNIQUE,
  PRIMARY KEY (owner_id, id)
);

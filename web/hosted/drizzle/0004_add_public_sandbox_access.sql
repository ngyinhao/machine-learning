ALTER TABLE saved_runs ADD COLUMN sandbox_enabled INTEGER NOT NULL DEFAULT 0 CHECK (sandbox_enabled IN (0, 1));

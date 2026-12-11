CREATE UNIQUE INDEX saved_runs_public_id ON saved_runs (public_id) WHERE public_id IS NOT NULL;

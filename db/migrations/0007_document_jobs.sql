ALTER TABLE jobs
    ADD COLUMN document_idempotency_key TEXT UNIQUE;

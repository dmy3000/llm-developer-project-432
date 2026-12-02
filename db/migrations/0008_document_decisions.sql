ALTER TABLE jobs
    ADD COLUMN decision_id TEXT,
    ADD CONSTRAINT document_decision_is_terminal
        CHECK (decision_id IS NULL OR (workflow_id IS NOT NULL AND status IN ('approved', 'rejected')));

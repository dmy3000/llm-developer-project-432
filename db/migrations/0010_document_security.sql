ALTER TABLE jobs
    ADD COLUMN document_security JSONB
        CHECK (document_security IS NULL OR jsonb_typeof(document_security) = 'object');

ALTER TABLE llm_usage
    ADD COLUMN operation TEXT
        CHECK (operation IS NULL OR operation = 'injection_detector');

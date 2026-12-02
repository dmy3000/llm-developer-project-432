CREATE TABLE llm_usage (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    job_id TEXT,
    request_id TEXT,
    model TEXT NOT NULL,
    role TEXT NOT NULL CHECK (role IN ('main', 'aux', 'judge')),
    input_tokens BIGINT CHECK (input_tokens >= 0),
    output_tokens BIGINT CHECK (output_tokens >= 0),
    cost_usd NUMERIC CHECK (cost_usd >= 0),
    duration_ms BIGINT NOT NULL CHECK (duration_ms >= 0),
    outcome TEXT NOT NULL CHECK (outcome IN ('response', 'error')),
    created_at TIMESTAMPTZ NOT NULL,
    CHECK (cost_usd IS NULL OR (input_tokens IS NOT NULL AND output_tokens IS NOT NULL))
);

CREATE INDEX llm_usage_job_id_idx ON llm_usage (job_id);

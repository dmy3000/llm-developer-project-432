CREATE TABLE documents (
    id TEXT PRIMARY KEY,
    sha256 TEXT UNIQUE NOT NULL,
    filename TEXT NOT NULL,
    format TEXT NOT NULL CHECK (format IN ('pdf', 'docx', 'xlsx')),
    original BYTEA NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending'
        CHECK (status IN ('pending', 'processing', 'indexed', 'rejected', 'failed')),
    error TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    CHECK ((status IN ('rejected', 'failed')) = (error IS NOT NULL))
);

CREATE TABLE document_fragments (
    document_id TEXT NOT NULL REFERENCES documents(id),
    ordinal INTEGER NOT NULL CHECK (ordinal > 0),
    content TEXT NOT NULL CHECK (content <> ''),
    page INTEGER NOT NULL CHECK (page > 0),
    page_kind TEXT NOT NULL CHECK (page_kind IN ('physical', 'logical')),
    section TEXT NOT NULL CHECK (section <> ''),
    location JSONB NOT NULL,
    article TEXT,
    brand TEXT,
    PRIMARY KEY (document_id, ordinal)
);

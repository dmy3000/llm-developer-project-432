ALTER TABLE document_fragments
    ADD COLUMN embedding vector(384),
    ADD COLUMN embedding_model TEXT,
    ADD COLUMN search_vector tsvector
        GENERATED ALWAYS AS (to_tsvector('russian'::regconfig, content)) STORED,
    ADD CONSTRAINT document_fragments_embedding_version
        CHECK ((embedding IS NULL) = (embedding_model IS NULL));

CREATE INDEX document_fragments_embedding_hnsw ON document_fragments
    USING hnsw (embedding vector_cosine_ops);
CREATE INDEX document_fragments_search_gin ON document_fragments USING gin (search_vector);
CREATE INDEX document_fragments_article_idx ON document_fragments (upper(article));

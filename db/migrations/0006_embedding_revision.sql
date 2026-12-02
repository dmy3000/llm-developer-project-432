CREATE TABLE embedding_revision (
    singleton BOOLEAN PRIMARY KEY DEFAULT true CHECK (singleton),
    revision TEXT,
    activation BIGINT NOT NULL DEFAULT 0
);

INSERT INTO embedding_revision (revision)
SELECT CASE WHEN min(embedding_model) = max(embedding_model) THEN min(embedding_model) END
FROM document_fragments
WHERE embedding_model IS NOT NULL;

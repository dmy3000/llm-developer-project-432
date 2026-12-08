ALTER TABLE documents ADD COLUMN content_hash text, ADD COLUMN kind text;

UPDATE documents SET content_hash = sha256, kind = format;

ALTER TABLE documents
    ALTER COLUMN content_hash SET NOT NULL,
    ALTER COLUMN kind SET NOT NULL,
    ADD CONSTRAINT documents_source_aliases CHECK (content_hash = sha256 AND kind = format);

CREATE FUNCTION sync_document_source_aliases() RETURNS trigger
LANGUAGE plpgsql AS $$
BEGIN
    IF TG_OP = 'INSERT' THEN
        NEW.sha256 := coalesce(NEW.sha256, NEW.content_hash);
        NEW.content_hash := coalesce(NEW.content_hash, NEW.sha256);
        NEW.format := coalesce(NEW.format, NEW.kind);
        NEW.kind := coalesce(NEW.kind, NEW.format);
        IF NEW.original IS NULL AND NEW.status = 'indexed' THEN
            NEW.original := ''::bytea;
        END IF;
    ELSE
        IF NEW.sha256 IS DISTINCT FROM OLD.sha256 AND NEW.content_hash = OLD.content_hash THEN
            NEW.content_hash := NEW.sha256;
        ELSIF NEW.content_hash IS DISTINCT FROM OLD.content_hash AND NEW.sha256 = OLD.sha256 THEN
            NEW.sha256 := NEW.content_hash;
        END IF;
        IF NEW.format IS DISTINCT FROM OLD.format AND NEW.kind = OLD.kind THEN
            NEW.kind := NEW.format;
        ELSIF NEW.kind IS DISTINCT FROM OLD.kind AND NEW.format = OLD.format THEN
            NEW.format := NEW.kind;
        END IF;
    END IF;
    RETURN NEW;
END;
$$;

CREATE TRIGGER documents_source_aliases
    BEFORE INSERT OR UPDATE OF sha256, content_hash, format, kind ON documents
    FOR EACH ROW EXECUTE FUNCTION sync_document_source_aliases();

ALTER TABLE document_fragments
    ADD COLUMN external_chunk_id text CHECK (external_chunk_id <> ''),
    ADD COLUMN external_metadata jsonb CHECK (jsonb_typeof(external_metadata) = 'object'),
    ADD COLUMN embedding_768 vector(768);

CREATE UNIQUE INDEX document_fragments_chunk_id_idx ON document_fragments
    ((coalesce(external_chunk_id, document_id || ':' || ordinal)));
CREATE INDEX document_fragments_embedding_768_hnsw ON document_fragments
    USING hnsw (embedding_768 vector_cosine_ops);

CREATE VIEW chunks AS
SELECT coalesce(external_chunk_id, document_id || ':' || ordinal) AS id,
       document_id AS doc_id, ordinal - 1 AS ordinal, content AS text,
       jsonb_strip_nulls(jsonb_build_object(
           'doc_id', document_id, 'page', page, 'section', section, 'page_kind', page_kind,
           'location', location, 'articul', article, 'brand', brand
       )) || coalesce(external_metadata, '{}'::jsonb) AS metadata,
       embedding_768 AS embedding, search_vector AS tsv
FROM document_fragments;

CREATE FUNCTION insert_chunk() RETURNS trigger
LANGUAGE plpgsql AS $$
DECLARE
    kind_in_db text;
    metadata_out jsonb;
    content_page integer;
    content_section text;
BEGIN
    IF NEW.id IS NULL OR NEW.doc_id IS NULL OR NEW.ordinal IS NULL OR NEW.ordinal < 0 THEN
        RAISE EXCEPTION 'Обязательны id, doc_id и неотрицательный ordinal' USING ERRCODE = '23514';
    END IF;
    IF NEW.metadata IS NOT NULL AND jsonb_typeof(NEW.metadata) <> 'object' THEN
        RAISE EXCEPTION 'metadata должна быть JSON-объектом' USING ERRCODE = '23514';
    END IF;
    IF NEW.metadata ? 'doc_id' AND (NEW.metadata->>'doc_id') IS DISTINCT FROM NEW.doc_id THEN
        RAISE EXCEPTION 'doc_id в metadata расходится с документом фрагмента' USING ERRCODE = '23514';
    END IF;

    SELECT format INTO kind_in_db FROM documents WHERE id = NEW.doc_id;
    content_page := coalesce((NEW.metadata->>'page')::integer, 1);
    content_section := coalesce(nullif(NEW.metadata->>'section', ''), 'Основной текст');
    metadata_out := coalesce(NEW.metadata, '{}'::jsonb) - 'doc_id' - 'page' - 'section' - 'page_kind' - 'location';

    INSERT INTO document_fragments (
        document_id, ordinal, content, page, page_kind, section, location, article, brand,
        external_chunk_id, external_metadata, embedding_768
    ) VALUES (
        NEW.doc_id, NEW.ordinal + 1, NEW.text, content_page,
        CASE WHEN kind_in_db = 'pdf' THEN 'physical' ELSE 'logical' END,
        content_section, coalesce(NEW.metadata->'location', '{}'::jsonb),
        NEW.metadata->>'articul', NEW.metadata->>'brand', NEW.id, metadata_out, NEW.embedding
    );
    SELECT metadata, tsv INTO NEW.metadata, NEW.tsv FROM chunks WHERE id = NEW.id;
    RETURN NEW;
END;
$$;

CREATE TRIGGER chunks_insert INSTEAD OF INSERT ON chunks
    FOR EACH ROW EXECUTE FUNCTION insert_chunk();

CREATE VIEW llm_calls AS SELECT
    id, job_id, request_id, model, role, input_tokens, output_tokens,
    cost_usd, duration_ms, outcome, created_at, operation
FROM llm_usage;

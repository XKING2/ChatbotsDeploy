-- KanimChat: Knowledge Base schema V6 for Supabase PostgreSQL
-- Source: audited SQLite database data/Knowladge_base/knowledge_base.sqlite3
-- This file creates STRUCTURE ONLY. It does not copy any SQLite data.
-- Embedding BLOB columns are mapped to BYTEA to preserve their existing bytes.
-- KB timestamp columns remain TEXT to preserve the current SQLite representation.
-- Run once in the Supabase SQL Editor, after reviewing the complete script.

BEGIN;

CREATE SCHEMA IF NOT EXISTS kb;
COMMENT ON SCHEMA kb IS 'KanimChat Knowledge Base schema, migrated from SQLite schema V6';

-- ---------------------------------------------------------------------------
-- Core taxonomy and source documents
-- ---------------------------------------------------------------------------

CREATE TABLE kb.headings (
    heading_id TEXT PRIMARY KEY,
    heading_text TEXT NOT NULL,
    normalized_text TEXT NOT NULL UNIQUE,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    embedding_input_hash TEXT
);

CREATE TABLE kb.subheadings (
    subheading_id TEXT PRIMARY KEY,
    heading_id TEXT NOT NULL,
    subheading_text TEXT NOT NULL,
    normalized_text TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    embedding_input_hash TEXT,
    CONSTRAINT fk_subheadings_heading
        FOREIGN KEY (heading_id)
        REFERENCES kb.headings (heading_id)
        ON DELETE RESTRICT,
    CONSTRAINT uq_subheadings_heading_normalized
        UNIQUE (heading_id, normalized_text),
    CONSTRAINT uq_subheadings_id_heading
        UNIQUE (subheading_id, heading_id)
);

CREATE INDEX idx_subheadings_heading
    ON kb.subheadings (heading_id);

CREATE TABLE kb.documents (
    document_id TEXT PRIMARY KEY,
    original_filename TEXT NOT NULL,
    stored_filename TEXT NOT NULL,
    file_path TEXT NOT NULL,
    file_sha256 TEXT,
    file_size_bytes INTEGER,
    mime_type TEXT NOT NULL DEFAULT 'application/pdf',
    status TEXT NOT NULL DEFAULT 'ACTIVE',
    uploaded_by_id TEXT,
    uploaded_by_name TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    CONSTRAINT ck_documents_file_size
        CHECK (file_size_bytes IS NULL OR file_size_bytes >= 0),
    CONSTRAINT ck_documents_status
        CHECK (status IN ('ACTIVE', 'PROCESSING', 'FAILED', 'ARCHIVED'))
);

CREATE INDEX idx_documents_status
    ON kb.documents (status);
CREATE INDEX idx_documents_file_hash
    ON kb.documents (file_sha256);

CREATE TABLE kb.ingestion_batches (
    batch_id TEXT PRIMARY KEY,
    document_id TEXT,
    operation TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'PENDING',
    started_by_id TEXT,
    started_by_name TEXT NOT NULL,
    actor_type TEXT NOT NULL,
    started_at TEXT NOT NULL,
    finished_at TEXT,
    file_hash_before TEXT,
    file_hash_after TEXT,
    result_summary TEXT NOT NULL DEFAULT '{}',
    error_message TEXT,
    CONSTRAINT ck_ingestion_batches_operation
        CHECK (operation IN ('UPLOAD', 'UPDATE', 'REPROCESS', 'RESTORE')),
    CONSTRAINT ck_ingestion_batches_status
        CHECK (status IN ('PENDING', 'PROCESSING', 'SUCCEEDED', 'PARTIAL', 'FAILED')),
    CONSTRAINT ck_ingestion_batches_actor_type
        CHECK (actor_type IN ('ADMIN', 'SYSTEM')),
    CONSTRAINT fk_ingestion_batches_document
        FOREIGN KEY (document_id)
        REFERENCES kb.documents (document_id)
        ON DELETE SET NULL
);

CREATE INDEX idx_ingestion_batches_document
    ON kb.ingestion_batches (document_id);
CREATE INDEX idx_ingestion_batches_status
    ON kb.ingestion_batches (status);

-- ---------------------------------------------------------------------------
-- Document-to-heading and document-to-subheading occurrence mapping
-- ---------------------------------------------------------------------------

CREATE TABLE kb.document_headings (
    document_heading_id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL,
    heading_id TEXT NOT NULL,
    occurrence_no INTEGER NOT NULL DEFAULT 1,
    display_order INTEGER NOT NULL,
    page_start INTEGER,
    page_end INTEGER,
    created_at TEXT NOT NULL,
    CONSTRAINT ck_document_headings_occurrence
        CHECK (occurrence_no > 0),
    CONSTRAINT ck_document_headings_display_order
        CHECK (display_order > 0),
    CONSTRAINT ck_document_headings_page_start
        CHECK (page_start IS NULL OR page_start > 0),
    CONSTRAINT ck_document_headings_page_end
        CHECK (page_end IS NULL OR page_end > 0),
    CONSTRAINT fk_document_headings_document
        FOREIGN KEY (document_id)
        REFERENCES kb.documents (document_id)
        ON DELETE CASCADE,
    CONSTRAINT fk_document_headings_heading
        FOREIGN KEY (heading_id)
        REFERENCES kb.headings (heading_id)
        ON DELETE RESTRICT,
    CONSTRAINT uq_document_headings_document_order
        UNIQUE (document_id, display_order),
    CONSTRAINT uq_document_headings_occurrence
        UNIQUE (document_id, heading_id, occurrence_no),
    CONSTRAINT uq_document_headings_id_heading
        UNIQUE (document_heading_id, heading_id),
    CONSTRAINT ck_document_headings_page_range
        CHECK (page_start IS NULL OR page_end IS NULL OR page_end >= page_start)
);

CREATE INDEX idx_document_headings_document
    ON kb.document_headings (document_id);
CREATE INDEX idx_document_headings_heading
    ON kb.document_headings (heading_id);

CREATE TABLE kb.document_subheadings (
    document_subheading_id TEXT PRIMARY KEY,
    document_heading_id TEXT NOT NULL,
    subheading_id TEXT NOT NULL,
    heading_id TEXT NOT NULL,
    occurrence_no INTEGER NOT NULL DEFAULT 1,
    display_order INTEGER NOT NULL,
    page_start INTEGER,
    page_end INTEGER,
    created_at TEXT NOT NULL,
    CONSTRAINT ck_document_subheadings_occurrence
        CHECK (occurrence_no > 0),
    CONSTRAINT ck_document_subheadings_display_order
        CHECK (display_order > 0),
    CONSTRAINT ck_document_subheadings_page_start
        CHECK (page_start IS NULL OR page_start > 0),
    CONSTRAINT ck_document_subheadings_page_end
        CHECK (page_end IS NULL OR page_end > 0),
    CONSTRAINT fk_document_subheadings_document_heading
        FOREIGN KEY (document_heading_id, heading_id)
        REFERENCES kb.document_headings (document_heading_id, heading_id)
        ON DELETE CASCADE,
    CONSTRAINT fk_document_subheadings_subheading
        FOREIGN KEY (subheading_id, heading_id)
        REFERENCES kb.subheadings (subheading_id, heading_id)
        ON DELETE RESTRICT,
    CONSTRAINT uq_document_subheadings_parent_order
        UNIQUE (document_heading_id, display_order),
    CONSTRAINT uq_document_subheadings_occurrence
        UNIQUE (document_heading_id, subheading_id, occurrence_no),
    CONSTRAINT ck_document_subheadings_page_range
        CHECK (page_start IS NULL OR page_end IS NULL OR page_end >= page_start)
);

CREATE INDEX idx_document_subheadings_parent
    ON kb.document_subheadings (document_heading_id);
CREATE INDEX idx_document_subheadings_subheading
    ON kb.document_subheadings (subheading_id);

-- ---------------------------------------------------------------------------
-- Heading/subheading aliases
-- ---------------------------------------------------------------------------

CREATE TABLE kb.aliases (
    alias_id TEXT PRIMARY KEY,
    alias_scope TEXT NOT NULL,
    heading_id TEXT NOT NULL,
    subheading_id TEXT,
    alias_text TEXT NOT NULL,
    normalized_text TEXT NOT NULL,
    embedding_input_hash TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    display_order INTEGER NOT NULL DEFAULT 0,
    CONSTRAINT ck_aliases_scope
        CHECK (alias_scope IN ('HEADING', 'SUBHEADING')),
    CONSTRAINT ck_aliases_display_order
        CHECK (display_order >= 0),
    CONSTRAINT fk_aliases_heading
        FOREIGN KEY (heading_id)
        REFERENCES kb.headings (heading_id)
        ON DELETE CASCADE,
    CONSTRAINT fk_aliases_subheading_heading
        FOREIGN KEY (subheading_id, heading_id)
        REFERENCES kb.subheadings (subheading_id, heading_id)
        ON DELETE CASCADE,
    CONSTRAINT ck_aliases_scope_target
        CHECK (
            (alias_scope = 'HEADING' AND subheading_id IS NULL)
            OR
            (alias_scope = 'SUBHEADING' AND subheading_id IS NOT NULL)
        )
);

CREATE UNIQUE INDEX idx_aliases_heading_unique
    ON kb.aliases (heading_id, normalized_text)
    WHERE alias_scope = 'HEADING';
CREATE UNIQUE INDEX idx_aliases_subheading_unique
    ON kb.aliases (subheading_id, normalized_text)
    WHERE alias_scope = 'SUBHEADING';
CREATE INDEX idx_aliases_heading
    ON kb.aliases (heading_id, alias_scope);
CREATE INDEX idx_aliases_subheading
    ON kb.aliases (subheading_id)
    WHERE subheading_id IS NOT NULL;
CREATE UNIQUE INDEX idx_aliases_heading_display_order
    ON kb.aliases (heading_id, display_order)
    WHERE alias_scope = 'HEADING';
CREATE UNIQUE INDEX idx_aliases_subheading_display_order
    ON kb.aliases (subheading_id, display_order)
    WHERE alias_scope = 'SUBHEADING';

-- ---------------------------------------------------------------------------
-- Chunks and embedding storage
-- ---------------------------------------------------------------------------

CREATE TABLE kb.chunks (
    chunk_id TEXT PRIMARY KEY,
    document_subheading_id TEXT NOT NULL,
    chunk_index INTEGER NOT NULL,
    total_chunks INTEGER NOT NULL,
    display_text TEXT NOT NULL,
    retrieval_text TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    embedding_input_hash TEXT NOT NULL,
    page_start INTEGER,
    page_end INTEGER,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    CONSTRAINT ck_chunks_chunk_index
        CHECK (chunk_index > 0),
    CONSTRAINT ck_chunks_total_chunks
        CHECK (total_chunks > 0),
    CONSTRAINT ck_chunks_page_start
        CHECK (page_start IS NULL OR page_start > 0),
    CONSTRAINT ck_chunks_page_end
        CHECK (page_end IS NULL OR page_end > 0),
    CONSTRAINT fk_chunks_document_subheading
        FOREIGN KEY (document_subheading_id)
        REFERENCES kb.document_subheadings (document_subheading_id)
        ON DELETE CASCADE,
    CONSTRAINT uq_chunks_document_subheading_index
        UNIQUE (document_subheading_id, chunk_index),
    CONSTRAINT ck_chunks_page_range
        CHECK (page_start IS NULL OR page_end IS NULL OR page_end >= page_start)
);

CREATE INDEX idx_chunks_document_subheading
    ON kb.chunks (document_subheading_id);
CREATE INDEX idx_chunks_content_hash
    ON kb.chunks (content_hash);

CREATE TABLE kb.alias_embeddings (
    alias_id TEXT NOT NULL,
    embedding_model TEXT NOT NULL,
    task_type TEXT NOT NULL DEFAULT '',
    vector BYTEA NOT NULL,
    vector_dimension INTEGER NOT NULL,
    input_hash TEXT NOT NULL,
    created_at TEXT NOT NULL,
    CONSTRAINT pk_alias_embeddings
        PRIMARY KEY (alias_id, embedding_model, task_type),
    CONSTRAINT ck_alias_embeddings_vector_dimension
        CHECK (vector_dimension > 0),
    CONSTRAINT fk_alias_embeddings_alias
        FOREIGN KEY (alias_id)
        REFERENCES kb.aliases (alias_id)
        ON DELETE CASCADE
);

CREATE INDEX idx_alias_embeddings_model
    ON kb.alias_embeddings (embedding_model);

CREATE TABLE kb.heading_embeddings (
    heading_id TEXT NOT NULL,
    embedding_model TEXT NOT NULL,
    task_type TEXT NOT NULL DEFAULT '',
    vector BYTEA NOT NULL,
    vector_dimension INTEGER NOT NULL,
    input_hash TEXT NOT NULL,
    created_at TEXT NOT NULL,
    CONSTRAINT pk_heading_embeddings
        PRIMARY KEY (heading_id, embedding_model, task_type),
    CONSTRAINT ck_heading_embeddings_vector_dimension
        CHECK (vector_dimension > 0),
    CONSTRAINT fk_heading_embeddings_heading
        FOREIGN KEY (heading_id)
        REFERENCES kb.headings (heading_id)
        ON DELETE CASCADE
);

CREATE INDEX idx_heading_embeddings_model
    ON kb.heading_embeddings (embedding_model);

CREATE TABLE kb.subheading_embeddings (
    subheading_id TEXT NOT NULL,
    embedding_model TEXT NOT NULL,
    task_type TEXT NOT NULL DEFAULT '',
    vector BYTEA NOT NULL,
    vector_dimension INTEGER NOT NULL,
    input_hash TEXT NOT NULL,
    created_at TEXT NOT NULL,
    CONSTRAINT pk_subheading_embeddings
        PRIMARY KEY (subheading_id, embedding_model, task_type),
    CONSTRAINT ck_subheading_embeddings_vector_dimension
        CHECK (vector_dimension > 0),
    CONSTRAINT fk_subheading_embeddings_subheading
        FOREIGN KEY (subheading_id)
        REFERENCES kb.subheadings (subheading_id)
        ON DELETE CASCADE
);

CREATE INDEX idx_subheading_embeddings_model
    ON kb.subheading_embeddings (embedding_model);

CREATE TABLE kb.chunk_embeddings (
    chunk_id TEXT NOT NULL,
    embedding_model TEXT NOT NULL,
    task_type TEXT NOT NULL DEFAULT '',
    vector BYTEA NOT NULL,
    vector_dimension INTEGER NOT NULL,
    input_hash TEXT NOT NULL,
    created_at TEXT NOT NULL,
    CONSTRAINT pk_chunk_embeddings
        PRIMARY KEY (chunk_id, embedding_model, task_type),
    CONSTRAINT ck_chunk_embeddings_vector_dimension
        CHECK (vector_dimension > 0),
    CONSTRAINT fk_chunk_embeddings_chunk
        FOREIGN KEY (chunk_id)
        REFERENCES kb.chunks (chunk_id)
        ON DELETE CASCADE
);

CREATE INDEX idx_chunk_embeddings_model
    ON kb.chunk_embeddings (embedding_model);

-- ---------------------------------------------------------------------------
-- Audit log (append-only)
-- ---------------------------------------------------------------------------

CREATE TABLE kb.audit_logs (
    audit_id BIGINT GENERATED BY DEFAULT AS IDENTITY PRIMARY KEY,
    actor_id TEXT,
    actor_name TEXT NOT NULL,
    actor_type TEXT NOT NULL,
    action TEXT NOT NULL,
    entity_type TEXT NOT NULL,
    entity_id TEXT NOT NULL,
    document_id TEXT,
    batch_id TEXT,
    changed_fields TEXT NOT NULL DEFAULT '[]',
    old_values TEXT NOT NULL DEFAULT '{}',
    new_values TEXT NOT NULL DEFAULT '{}',
    description TEXT NOT NULL,
    created_at TEXT NOT NULL,
    CONSTRAINT ck_audit_logs_actor_type
        CHECK (actor_type IN ('ADMIN', 'SYSTEM')),
    CONSTRAINT ck_audit_logs_action
        CHECK (action IN (
            'CREATE', 'UPDATE', 'DELETE', 'RESTORE',
            'UPLOAD', 'PROCESS', 'REPROCESS', 'ARCHIVE'
        ))
    -- Deliberately no FK for document_id or batch_id, matching SQLite.
);

CREATE INDEX idx_audit_logs_created_at
    ON kb.audit_logs (created_at DESC);
CREATE INDEX idx_audit_logs_actor
    ON kb.audit_logs (actor_id, created_at DESC);
CREATE INDEX idx_audit_logs_entity
    ON kb.audit_logs (entity_type, entity_id, created_at DESC);
CREATE INDEX idx_audit_logs_document
    ON kb.audit_logs (document_id, created_at DESC);
CREATE INDEX idx_audit_logs_batch
    ON kb.audit_logs (batch_id);

CREATE OR REPLACE FUNCTION kb.reject_audit_log_mutation()
RETURNS trigger
LANGUAGE plpgsql
AS $$
BEGIN
    RAISE EXCEPTION 'audit_logs bersifat append-only dan tidak boleh diubah atau dihapus';
END;
$$;

CREATE TRIGGER trg_audit_logs_no_update_or_delete
    BEFORE UPDATE OR DELETE ON kb.audit_logs
    FOR EACH ROW
    EXECUTE FUNCTION kb.reject_audit_log_mutation();

CREATE TRIGGER trg_audit_logs_no_truncate
    BEFORE TRUNCATE ON kb.audit_logs
    FOR EACH STATEMENT
    EXECUTE FUNCTION kb.reject_audit_log_mutation();

-- ---------------------------------------------------------------------------
-- Knowledge gap and operational query monitoring
-- ---------------------------------------------------------------------------

CREATE TABLE kb.knowledge_gap_candidates (
    gap_id TEXT PRIMARY KEY,
    canonical_question TEXT NOT NULL,
    normalized_question TEXT NOT NULL,
    gap_type TEXT NOT NULL,
    domain_status TEXT NOT NULL,
    evidence_status TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'NEW',
    topic_hint TEXT,
    occurrence_count INTEGER NOT NULL DEFAULT 1,
    priority_score INTEGER NOT NULL DEFAULT 10,
    first_seen TEXT NOT NULL,
    last_seen TEXT NOT NULL,
    assigned_to_id TEXT,
    assigned_to_name TEXT,
    review_notes TEXT,
    resolution_type TEXT,
    resolved_at TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    CONSTRAINT ck_knowledge_gap_type
        CHECK (gap_type IN (
            'KNOWLEDGE_GAP', 'RETRIEVAL_GAP',
            'CHUNK_INTEGRITY_ISSUE', 'EVIDENCE_ANALYSIS_ISSUE',
            'DOMAIN_REVIEW'
        )),
    CONSTRAINT ck_knowledge_gap_domain_status
        CHECK (domain_status IN ('IN_DOMAIN', 'UNCERTAIN', 'OUT_OF_DOMAIN', 'UNKNOWN')),
    CONSTRAINT ck_knowledge_gap_evidence_status
        CHECK (evidence_status IN (
            'SUFFICIENT', 'PARTIAL', 'RELATED_CONTEXT_ONLY',
            'NO_RELEVANT_CONTEXT', 'NOT_EVALUATED'
        )),
    CONSTRAINT ck_knowledge_gap_status
        CHECK (status IN (
            'NEW', 'REVIEWING', 'READY_TO_UPDATE',
            'UPDATED_PENDING_VALIDATION', 'RESOLVED',
            'OUT_OF_SCOPE', 'DUPLICATE', 'REJECTED'
        )),
    CONSTRAINT ck_knowledge_gap_occurrence_count
        CHECK (occurrence_count > 0),
    CONSTRAINT ck_knowledge_gap_priority_score
        CHECK (priority_score BETWEEN 0 AND 100)
);

CREATE INDEX idx_knowledge_gap_status
    ON kb.knowledge_gap_candidates (status, last_seen DESC);
CREATE INDEX idx_knowledge_gap_type
    ON kb.knowledge_gap_candidates (gap_type, status);
CREATE INDEX idx_knowledge_gap_frequency
    ON kb.knowledge_gap_candidates (occurrence_count DESC, last_seen DESC);
CREATE UNIQUE INDEX idx_knowledge_gap_active_normalized
    ON kb.knowledge_gap_candidates (normalized_question)
    WHERE status IN ('NEW', 'REVIEWING', 'READY_TO_UPDATE', 'UPDATED_PENDING_VALIDATION');

CREATE TABLE kb.query_logs (
    query_log_id TEXT PRIMARY KEY,
    question_text TEXT NOT NULL,
    normalized_question TEXT NOT NULL,
    effective_question TEXT,
    session_hash TEXT,
    domain_status TEXT NOT NULL DEFAULT 'UNKNOWN',
    domain_confidence DOUBLE PRECISION,
    evidence_status TEXT NOT NULL DEFAULT 'NOT_EVALUATED',
    retrieval_status TEXT,
    query_scope TEXT,
    response_mode TEXT NOT NULL DEFAULT 'UNKNOWN',
    response_found INTEGER NOT NULL DEFAULT 0,
    candidate_id TEXT,
    selected_headings_json TEXT NOT NULL DEFAULT '[]',
    supported_aspects_json TEXT NOT NULL DEFAULT '[]',
    unsupported_aspects_json TEXT NOT NULL DEFAULT '[]',
    diagnostics_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    source_type TEXT NOT NULL DEFAULT 'LIVE_CHAT',
    source_run_id TEXT,
    source_case_id TEXT,
    source_category TEXT,
    source_language TEXT,
    retrieval_snapshot_json TEXT NOT NULL DEFAULT '{}',
    answer_text TEXT,
    CONSTRAINT ck_query_logs_domain_status
        CHECK (domain_status IN ('IN_DOMAIN', 'UNCERTAIN', 'OUT_OF_DOMAIN', 'UNKNOWN')),
    CONSTRAINT ck_query_logs_evidence_status
        CHECK (evidence_status IN (
            'SUFFICIENT', 'PARTIAL', 'RELATED_CONTEXT_ONLY',
            'NO_RELEVANT_CONTEXT', 'NOT_EVALUATED'
        )),
    CONSTRAINT ck_query_logs_response_found
        CHECK (response_found IN (0, 1)),
    CONSTRAINT ck_query_logs_source_type
        CHECK (source_type IN ('LIVE_CHAT', 'HALLUCINATION_EVALUATION')),
    CONSTRAINT fk_query_logs_candidate
        FOREIGN KEY (candidate_id)
        REFERENCES kb.knowledge_gap_candidates (gap_id)
        ON DELETE SET NULL
);

CREATE INDEX idx_query_logs_created
    ON kb.query_logs (created_at DESC);
CREATE INDEX idx_query_logs_domain
    ON kb.query_logs (domain_status, created_at DESC);
CREATE INDEX idx_query_logs_evidence
    ON kb.query_logs (evidence_status, created_at DESC);
CREATE INDEX idx_query_logs_candidate
    ON kb.query_logs (candidate_id, created_at DESC);
CREATE INDEX idx_query_logs_normalized
    ON kb.query_logs (normalized_question);
CREATE INDEX idx_query_logs_source_type_created
    ON kb.query_logs (source_type, created_at DESC);
CREATE INDEX idx_query_logs_source_run
    ON kb.query_logs (source_run_id, source_case_id);
CREATE INDEX idx_query_logs_source_category
    ON kb.query_logs (source_type, source_category, created_at DESC);

CREATE TABLE kb.knowledge_gap_evidence (
    evidence_id TEXT PRIMARY KEY,
    gap_id TEXT NOT NULL,
    query_log_id TEXT NOT NULL,
    snapshot_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    CONSTRAINT fk_knowledge_gap_evidence_gap
        FOREIGN KEY (gap_id)
        REFERENCES kb.knowledge_gap_candidates (gap_id)
        ON DELETE CASCADE,
    CONSTRAINT fk_knowledge_gap_evidence_query
        FOREIGN KEY (query_log_id)
        REFERENCES kb.query_logs (query_log_id)
        ON DELETE CASCADE,
    CONSTRAINT uq_knowledge_gap_evidence_gap_query
        UNIQUE (gap_id, query_log_id)
);

CREATE INDEX idx_knowledge_gap_evidence_gap
    ON kb.knowledge_gap_evidence (gap_id, created_at DESC);

CREATE TABLE kb.knowledge_gap_reviews (
    review_id BIGINT GENERATED BY DEFAULT AS IDENTITY PRIMARY KEY,
    gap_id TEXT NOT NULL,
    admin_id TEXT,
    admin_name TEXT NOT NULL,
    action TEXT NOT NULL,
    old_status TEXT,
    new_status TEXT,
    notes TEXT,
    created_at TEXT NOT NULL,
    CONSTRAINT fk_knowledge_gap_reviews_gap
        FOREIGN KEY (gap_id)
        REFERENCES kb.knowledge_gap_candidates (gap_id)
        ON DELETE CASCADE
);

CREATE INDEX idx_knowledge_gap_reviews_gap
    ON kb.knowledge_gap_reviews (gap_id, created_at DESC);

CREATE TABLE kb.question_review_queue (
    review_id TEXT PRIMARY KEY,
    query_log_id TEXT NOT NULL UNIQUE,
    review_type TEXT NOT NULL,
    reason_code TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'PENDING',
    admin_note TEXT,
    reviewed_by_id TEXT,
    reviewed_by_name TEXT,
    reviewed_at TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    CONSTRAINT ck_question_review_type
        CHECK (review_type IN ('UNCERTAIN', 'OUT_OF_DOMAIN')),
    CONSTRAINT ck_question_review_reason
        CHECK (reason_code IN (
            'DOMAIN_UNCERTAIN', 'OUT_OF_DOMAIN',
            'PARTIAL_EVIDENCE', 'RELATED_CONTEXT_ONLY',
            'NO_RELEVANT_CONTEXT', 'EVIDENCE_NOT_SUFFICIENT'
        )),
    CONSTRAINT ck_question_review_status
        CHECK (status IN ('PENDING', 'REVIEWING', 'DATA_ADDED', 'CANCELLED')),
    CONSTRAINT fk_question_review_query
        FOREIGN KEY (query_log_id)
        REFERENCES kb.query_logs (query_log_id)
        ON DELETE CASCADE
);

CREATE INDEX idx_question_review_status
    ON kb.question_review_queue (status, updated_at DESC);
CREATE INDEX idx_question_review_type
    ON kb.question_review_queue (review_type, status);
CREATE INDEX idx_question_review_created
    ON kb.question_review_queue (created_at DESC);

CREATE TABLE kb.answered_questions (
    answered_id TEXT PRIMARY KEY,
    query_log_id TEXT NOT NULL UNIQUE,
    created_at TEXT NOT NULL,
    CONSTRAINT fk_answered_questions_query
        FOREIGN KEY (query_log_id)
        REFERENCES kb.query_logs (query_log_id)
        ON DELETE CASCADE
);

CREATE INDEX idx_answered_questions_created
    ON kb.answered_questions (created_at DESC);

CREATE TABLE kb.document_upload_staging (
    staging_id TEXT PRIMARY KEY,
    gap_id TEXT,
    original_filename TEXT NOT NULL,
    stored_filename TEXT NOT NULL,
    file_path TEXT NOT NULL,
    file_sha256 TEXT NOT NULL,
    file_size_bytes INTEGER NOT NULL,
    status TEXT NOT NULL DEFAULT 'PENDING_REVIEW',
    uploaded_by_id TEXT,
    uploaded_by_name TEXT NOT NULL,
    reviewed_by_id TEXT,
    reviewed_by_name TEXT,
    review_note TEXT,
    ingestion_batch_id TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    CONSTRAINT ck_document_upload_staging_file_size
        CHECK (file_size_bytes > 0),
    CONSTRAINT ck_document_upload_staging_status
        CHECK (status IN ('PENDING_REVIEW', 'APPLYING', 'APPLIED', 'REJECTED', 'FAILED')),
    CONSTRAINT fk_document_upload_staging_gap
        FOREIGN KEY (gap_id)
        REFERENCES kb.knowledge_gap_candidates (gap_id)
        ON DELETE SET NULL
);

CREATE INDEX idx_document_staging_status
    ON kb.document_upload_staging (status, created_at DESC);
CREATE INDEX idx_document_staging_gap
    ON kb.document_upload_staging (gap_id, created_at DESC);
CREATE INDEX idx_document_staging_hash
    ON kb.document_upload_staging (file_sha256);

-- Security baseline: KB tables are accessed by the private Flask backend,
-- not directly by Supabase browser/anonymous roles.
ALTER TABLE kb.headings ENABLE ROW LEVEL SECURITY;
ALTER TABLE kb.subheadings ENABLE ROW LEVEL SECURITY;
ALTER TABLE kb.documents ENABLE ROW LEVEL SECURITY;
ALTER TABLE kb.ingestion_batches ENABLE ROW LEVEL SECURITY;
ALTER TABLE kb.document_headings ENABLE ROW LEVEL SECURITY;
ALTER TABLE kb.document_subheadings ENABLE ROW LEVEL SECURITY;
ALTER TABLE kb.aliases ENABLE ROW LEVEL SECURITY;
ALTER TABLE kb.chunks ENABLE ROW LEVEL SECURITY;
ALTER TABLE kb.alias_embeddings ENABLE ROW LEVEL SECURITY;
ALTER TABLE kb.heading_embeddings ENABLE ROW LEVEL SECURITY;
ALTER TABLE kb.subheading_embeddings ENABLE ROW LEVEL SECURITY;
ALTER TABLE kb.chunk_embeddings ENABLE ROW LEVEL SECURITY;
ALTER TABLE kb.audit_logs ENABLE ROW LEVEL SECURITY;
ALTER TABLE kb.knowledge_gap_candidates ENABLE ROW LEVEL SECURITY;
ALTER TABLE kb.query_logs ENABLE ROW LEVEL SECURITY;
ALTER TABLE kb.knowledge_gap_evidence ENABLE ROW LEVEL SECURITY;
ALTER TABLE kb.knowledge_gap_reviews ENABLE ROW LEVEL SECURITY;
ALTER TABLE kb.question_review_queue ENABLE ROW LEVEL SECURITY;
ALTER TABLE kb.answered_questions ENABLE ROW LEVEL SECURITY;
ALTER TABLE kb.document_upload_staging ENABLE ROW LEVEL SECURITY;

REVOKE ALL ON SCHEMA kb FROM anon, authenticated;
REVOKE ALL ON ALL TABLES IN SCHEMA kb FROM anon, authenticated;
REVOKE ALL ON ALL SEQUENCES IN SCHEMA kb FROM anon, authenticated;
ALTER DEFAULT PRIVILEGES IN SCHEMA kb
    REVOKE ALL ON TABLES FROM anon, authenticated;
ALTER DEFAULT PRIVILEGES IN SCHEMA kb
    REVOKE ALL ON SEQUENCES FROM anon, authenticated;
REVOKE ALL ON FUNCTION kb.reject_audit_log_mutation() FROM PUBLIC;

COMMIT;

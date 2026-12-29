"""Fondasi database Knowledge Base untuk chatbot Imigrasi.

SQLite dipakai untuk pengembangan lokal dan unit test. Pada Vercel, koneksi
Knowledge Base default diarahkan ke Supabase PostgreSQL melalui postgres_compat.
Schema PostgreSQL dikelola melalui migrasi terpisah; startup serverless tidak
menjalankan migrasi atau membuat database lokal.

Pemakaian:
    from database.knowladgebase.knowledge_base_db import connect
    conn = connect()
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

# Gunakan konfigurasi proyek sebagai satu-satunya sumber lokasi database.
# config.py berada di folder utama KanimChatbots dan menentukan DATA_DIR serta
# KNOWLEDGE_DB_PATH. Dengan begitu lokasi tidak bergantung pada posisi file ini.
from config import KNOWLEDGE_DB_PATH
from .postgres_compat import PostgreSQLConnection, connect_postgres, is_postgres_target

DB_PATH = Path(KNOWLEDGE_DB_PATH).expanduser()
SCHEMA_VERSION = 6


SCHEMA_SQL = r"""
CREATE TABLE IF NOT EXISTS documents (
    document_id       TEXT PRIMARY KEY,
    original_filename TEXT NOT NULL,
    stored_filename   TEXT NOT NULL,
    file_path         TEXT NOT NULL,
    file_sha256       TEXT,
    file_size_bytes   INTEGER CHECK (file_size_bytes IS NULL OR file_size_bytes >= 0),
    mime_type         TEXT NOT NULL DEFAULT 'application/pdf',
    status            TEXT NOT NULL DEFAULT 'ACTIVE'
                      CHECK (status IN ('ACTIVE', 'PROCESSING', 'FAILED', 'ARCHIVED')),
    uploaded_by_id    TEXT,
    uploaded_by_name  TEXT,
    created_at        TEXT NOT NULL,
    updated_at        TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_documents_status
    ON documents(status);
CREATE INDEX IF NOT EXISTS idx_documents_file_hash
    ON documents(file_sha256);


-- Master Heading: satu Heading dapat dipakai oleh beberapa dokumen PDF.
CREATE TABLE IF NOT EXISTS headings (
    heading_id      TEXT PRIMARY KEY,
    heading_text    TEXT NOT NULL,
    normalized_text TEXT NOT NULL UNIQUE,
    created_at      TEXT NOT NULL,
    updated_at      TEXT NOT NULL
);


-- Relasi/kemunculan Heading dalam satu PDF.
-- occurrence_no membedakan jika Heading yang sama muncul lebih dari sekali.
CREATE TABLE IF NOT EXISTS document_headings (
    document_heading_id TEXT PRIMARY KEY,
    document_id         TEXT NOT NULL,
    heading_id          TEXT NOT NULL,
    occurrence_no       INTEGER NOT NULL DEFAULT 1 CHECK (occurrence_no > 0),
    display_order       INTEGER NOT NULL CHECK (display_order > 0),
    page_start          INTEGER CHECK (page_start IS NULL OR page_start > 0),
    page_end            INTEGER CHECK (page_end IS NULL OR page_end > 0),
    created_at          TEXT NOT NULL,
    FOREIGN KEY (document_id) REFERENCES documents(document_id) ON DELETE CASCADE,
    FOREIGN KEY (heading_id) REFERENCES headings(heading_id) ON DELETE RESTRICT,
    UNIQUE (document_id, display_order),
    UNIQUE (document_id, heading_id, occurrence_no),
    UNIQUE (document_heading_id, heading_id),
    CHECK (page_start IS NULL OR page_end IS NULL OR page_end >= page_start)
);

CREATE INDEX IF NOT EXISTS idx_document_headings_document
    ON document_headings(document_id);
CREATE INDEX IF NOT EXISTS idx_document_headings_heading
    ON document_headings(heading_id);


-- Master Subheading terikat pada Heading induknya.
-- Nama "Persyaratan" di bawah dua Heading berbeda adalah dua record berbeda.
CREATE TABLE IF NOT EXISTS subheadings (
    subheading_id   TEXT PRIMARY KEY,
    heading_id      TEXT NOT NULL,
    subheading_text TEXT NOT NULL,
    normalized_text TEXT NOT NULL,
    created_at      TEXT NOT NULL,
    updated_at      TEXT NOT NULL,
    FOREIGN KEY (heading_id) REFERENCES headings(heading_id) ON DELETE RESTRICT,
    UNIQUE (heading_id, normalized_text),
    UNIQUE (subheading_id, heading_id)
);

CREATE INDEX IF NOT EXISTS idx_subheadings_heading
    ON subheadings(heading_id);


-- Relasi/kemunculan Subheading dalam Heading pada dokumen tertentu.
CREATE TABLE IF NOT EXISTS document_subheadings (
    document_subheading_id TEXT PRIMARY KEY,
    document_heading_id    TEXT NOT NULL,
    subheading_id          TEXT NOT NULL,
    heading_id             TEXT NOT NULL,
    occurrence_no          INTEGER NOT NULL DEFAULT 1 CHECK (occurrence_no > 0),
    display_order          INTEGER NOT NULL CHECK (display_order > 0),
    page_start             INTEGER CHECK (page_start IS NULL OR page_start > 0),
    page_end               INTEGER CHECK (page_end IS NULL OR page_end > 0),
    created_at             TEXT NOT NULL,
    FOREIGN KEY (document_heading_id, heading_id)
        REFERENCES document_headings(document_heading_id, heading_id) ON DELETE CASCADE,
    FOREIGN KEY (subheading_id, heading_id)
        REFERENCES subheadings(subheading_id, heading_id) ON DELETE RESTRICT,
    UNIQUE (document_heading_id, display_order),
    UNIQUE (document_heading_id, subheading_id, occurrence_no),
    CHECK (page_start IS NULL OR page_end IS NULL OR page_end >= page_start)
);

CREATE INDEX IF NOT EXISTS idx_document_subheadings_parent
    ON document_subheadings(document_heading_id);
CREATE INDEX IF NOT EXISTS idx_document_subheadings_subheading
    ON document_subheadings(subheading_id);


-- Teks setiap chunk disimpan terpisah per kemunculan Subheading dalam PDF.
CREATE TABLE IF NOT EXISTS chunks (
    chunk_id                TEXT PRIMARY KEY,
    document_subheading_id  TEXT NOT NULL,
    chunk_index             INTEGER NOT NULL CHECK (chunk_index > 0),
    total_chunks            INTEGER NOT NULL CHECK (total_chunks > 0),
    display_text            TEXT NOT NULL,
    retrieval_text          TEXT NOT NULL,
    content_hash            TEXT NOT NULL,
    embedding_input_hash    TEXT NOT NULL,
    page_start              INTEGER CHECK (page_start IS NULL OR page_start > 0),
    page_end                INTEGER CHECK (page_end IS NULL OR page_end > 0),
    created_at              TEXT NOT NULL,
    updated_at              TEXT NOT NULL,
    FOREIGN KEY (document_subheading_id)
        REFERENCES document_subheadings(document_subheading_id) ON DELETE CASCADE,
    UNIQUE (document_subheading_id, chunk_index),
    CHECK (page_start IS NULL OR page_end IS NULL OR page_end >= page_start)
);

CREATE INDEX IF NOT EXISTS idx_chunks_document_subheading
    ON chunks(document_subheading_id);
CREATE INDEX IF NOT EXISTS idx_chunks_content_hash
    ON chunks(content_hash);


-- Satu chunk dapat memiliki embedding dari model/tugas yang berbeda.
-- Vector disimpan sebagai BLOB float32; dimensi vector dicatat terpisah.
CREATE TABLE IF NOT EXISTS chunk_embeddings (
    chunk_id          TEXT NOT NULL,
    embedding_model   TEXT NOT NULL,
    task_type         TEXT NOT NULL DEFAULT '',
    vector            BLOB NOT NULL,
    vector_dimension  INTEGER NOT NULL CHECK (vector_dimension > 0),
    input_hash        TEXT NOT NULL,
    created_at        TEXT NOT NULL,
    PRIMARY KEY (chunk_id, embedding_model, task_type),
    FOREIGN KEY (chunk_id) REFERENCES chunks(chunk_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_chunk_embeddings_model
    ON chunk_embeddings(embedding_model);


-- Satu batch mewakili satu operasi upload/pemrosesan terhadap satu PDF.
CREATE TABLE IF NOT EXISTS ingestion_batches (
    batch_id          TEXT PRIMARY KEY,
    document_id       TEXT,
    operation         TEXT NOT NULL
                      CHECK (operation IN ('UPLOAD', 'UPDATE', 'REPROCESS', 'RESTORE')),
    status            TEXT NOT NULL DEFAULT 'PENDING'
                      CHECK (status IN ('PENDING', 'PROCESSING', 'SUCCEEDED', 'PARTIAL', 'FAILED')),
    started_by_id     TEXT,
    started_by_name   TEXT NOT NULL,
    actor_type        TEXT NOT NULL CHECK (actor_type IN ('ADMIN', 'SYSTEM')),
    started_at        TEXT NOT NULL,
    finished_at       TEXT,
    file_hash_before  TEXT,
    file_hash_after   TEXT,
    result_summary    TEXT NOT NULL DEFAULT '{}',
    error_message     TEXT,
    FOREIGN KEY (document_id) REFERENCES documents(document_id) ON DELETE SET NULL
);

CREATE INDEX IF NOT EXISTS idx_ingestion_batches_document
    ON ingestion_batches(document_id);
CREATE INDEX IF NOT EXISTS idx_ingestion_batches_status
    ON ingestion_batches(status);


-- Audit trail bersifat append-only: catatan lama tidak boleh diedit/dihapus.
-- actor_id disimpan sebagai TEXT karena tabel Admin aplikasi berada di database
-- aplikasi yang terpisah dan bisa menggunakan MySQL atau SQLite.
CREATE TABLE IF NOT EXISTS audit_logs (
    audit_id       INTEGER PRIMARY KEY AUTOINCREMENT,
    actor_id       TEXT,
    actor_name     TEXT NOT NULL,
    actor_type     TEXT NOT NULL CHECK (actor_type IN ('ADMIN', 'SYSTEM')),
    action         TEXT NOT NULL
                   CHECK (action IN (
                       'CREATE', 'UPDATE', 'DELETE', 'RESTORE',
                       'UPLOAD', 'PROCESS', 'REPROCESS', 'ARCHIVE'
                   )),
    entity_type    TEXT NOT NULL,
    entity_id      TEXT NOT NULL,
    document_id    TEXT,
    batch_id       TEXT,
    changed_fields TEXT NOT NULL DEFAULT '[]',
    old_values     TEXT NOT NULL DEFAULT '{}',
    new_values     TEXT NOT NULL DEFAULT '{}',
    description    TEXT NOT NULL,
    created_at     TEXT NOT NULL
    -- document_id dan batch_id sengaja tanpa FOREIGN KEY agar catatan audit
    -- tetap utuh ketika dokumen/batch sumber dihapus.
);

CREATE INDEX IF NOT EXISTS idx_audit_logs_created_at
    ON audit_logs(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_audit_logs_actor
    ON audit_logs(actor_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_audit_logs_entity
    ON audit_logs(entity_type, entity_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_audit_logs_document
    ON audit_logs(document_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_audit_logs_batch
    ON audit_logs(batch_id);

CREATE TRIGGER IF NOT EXISTS trg_audit_logs_no_update
BEFORE UPDATE ON audit_logs
BEGIN
    SELECT RAISE(ABORT, 'audit_logs bersifat append-only dan tidak boleh diubah');
END;

CREATE TRIGGER IF NOT EXISTS trg_audit_logs_no_delete
BEFORE DELETE ON audit_logs
BEGIN
    SELECT RAISE(ABORT, 'audit_logs bersifat append-only dan tidak boleh dihapus');
END;
"""


def utc_now() -> str:
    """Waktu UTC dalam ISO-8601 agar konsisten lintas server."""
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def connect(db_path: str | Path | None = None):
    """Membuka koneksi KB sesuai backend yang diaktifkan.

    SQLite tetap menjadi default dan tetap dipakai unit test yang memberikan
    path sementara. PostgreSQL hanya dipakai untuk path KB default ketika
    KB_DATABASE_BACKEND=postgres.
    """
    if is_postgres_target(db_path, DB_PATH):
        from config import KB_DATABASE_URL
        return connect_postgres(KB_DATABASE_URL)

    target = str(db_path or DB_PATH)
    if target != ":memory:":
        Path(target).expanduser().resolve().parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(target, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA busy_timeout = 30000")
    conn.execute("PRAGMA synchronous = FULL")
    if target != ":memory:":
        conn.execute("PRAGMA journal_mode = WAL")
    return conn


MIGRATION_V2_SQL = r"""
-- Versi 2: alias dan embedding metadata Heading/Subheading/Alias.
-- Kolom ini menyimpan hash input embedding terakhir yang dianggap berlaku.
ALTER TABLE headings ADD COLUMN embedding_input_hash TEXT;
ALTER TABLE subheadings ADD COLUMN embedding_input_hash TEXT;

CREATE TABLE IF NOT EXISTS aliases (
    alias_id              TEXT PRIMARY KEY,
    alias_scope           TEXT NOT NULL
                          CHECK (alias_scope IN ('HEADING', 'SUBHEADING')),
    heading_id            TEXT NOT NULL,
    subheading_id         TEXT,
    alias_text            TEXT NOT NULL,
    normalized_text       TEXT NOT NULL,
    embedding_input_hash  TEXT,
    created_at            TEXT NOT NULL,
    updated_at            TEXT NOT NULL,
    FOREIGN KEY (heading_id) REFERENCES headings(heading_id) ON DELETE CASCADE,
    FOREIGN KEY (subheading_id, heading_id)
        REFERENCES subheadings(subheading_id, heading_id) ON DELETE CASCADE,
    CHECK (
        (alias_scope = 'HEADING' AND subheading_id IS NULL) OR
        (alias_scope = 'SUBHEADING' AND subheading_id IS NOT NULL)
    )
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_aliases_heading_unique
    ON aliases(heading_id, normalized_text)
    WHERE alias_scope = 'HEADING';
CREATE UNIQUE INDEX IF NOT EXISTS idx_aliases_subheading_unique
    ON aliases(subheading_id, normalized_text)
    WHERE alias_scope = 'SUBHEADING';
CREATE INDEX IF NOT EXISTS idx_aliases_heading
    ON aliases(heading_id, alias_scope);
CREATE INDEX IF NOT EXISTS idx_aliases_subheading
    ON aliases(subheading_id) WHERE subheading_id IS NOT NULL;

CREATE TABLE IF NOT EXISTS heading_embeddings (
    heading_id       TEXT NOT NULL,
    embedding_model  TEXT NOT NULL,
    task_type        TEXT NOT NULL DEFAULT '',
    vector           BLOB NOT NULL,
    vector_dimension INTEGER NOT NULL CHECK (vector_dimension > 0),
    input_hash       TEXT NOT NULL,
    created_at       TEXT NOT NULL,
    PRIMARY KEY (heading_id, embedding_model, task_type),
    FOREIGN KEY (heading_id) REFERENCES headings(heading_id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_heading_embeddings_model
    ON heading_embeddings(embedding_model);

CREATE TABLE IF NOT EXISTS subheading_embeddings (
    subheading_id    TEXT NOT NULL,
    embedding_model  TEXT NOT NULL,
    task_type        TEXT NOT NULL DEFAULT '',
    vector           BLOB NOT NULL,
    vector_dimension INTEGER NOT NULL CHECK (vector_dimension > 0),
    input_hash       TEXT NOT NULL,
    created_at       TEXT NOT NULL,
    PRIMARY KEY (subheading_id, embedding_model, task_type),
    FOREIGN KEY (subheading_id) REFERENCES subheadings(subheading_id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_subheading_embeddings_model
    ON subheading_embeddings(embedding_model);

CREATE TABLE IF NOT EXISTS alias_embeddings (
    alias_id         TEXT NOT NULL,
    embedding_model  TEXT NOT NULL,
    task_type        TEXT NOT NULL DEFAULT '',
    vector           BLOB NOT NULL,
    vector_dimension INTEGER NOT NULL CHECK (vector_dimension > 0),
    input_hash       TEXT NOT NULL,
    created_at       TEXT NOT NULL,
    PRIMARY KEY (alias_id, embedding_model, task_type),
    FOREIGN KEY (alias_id) REFERENCES aliases(alias_id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_alias_embeddings_model
    ON alias_embeddings(embedding_model);
"""


MIGRATION_V3_SQL = r"""
-- Versi 3: simpan urutan alias secara eksplisit.
-- Backfill memakai urutan rowid karena diagnostik membuktikan bahwa urutan
-- penyisipan itulah yang dipakai ketika hash Heading lama dibuat.
ALTER TABLE aliases ADD COLUMN display_order INTEGER NOT NULL DEFAULT 0
    CHECK (display_order >= 0);

UPDATE aliases
SET display_order = (
    SELECT COUNT(*)
    FROM aliases AS previous
    WHERE previous.alias_scope = aliases.alias_scope
      AND previous.heading_id = aliases.heading_id
      AND previous.subheading_id IS aliases.subheading_id
      AND previous.rowid <= aliases.rowid
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_aliases_heading_display_order
    ON aliases(heading_id, display_order)
    WHERE alias_scope = 'HEADING';

CREATE UNIQUE INDEX IF NOT EXISTS idx_aliases_subheading_display_order
    ON aliases(subheading_id, display_order)
    WHERE alias_scope = 'SUBHEADING';
"""



MIGRATION_V4_SQL = r"""
-- Versi 4: pencatatan pertanyaan operasional dan Knowledge Gap Management.
-- Semua tabel tambahan berada di knowledge_base.sqlite3 yang sama.
CREATE TABLE IF NOT EXISTS knowledge_gap_candidates (
    gap_id                TEXT PRIMARY KEY,
    canonical_question    TEXT NOT NULL,
    normalized_question   TEXT NOT NULL,
    gap_type              TEXT NOT NULL
                          CHECK (gap_type IN (
                              'KNOWLEDGE_GAP', 'RETRIEVAL_GAP',
                              'CHUNK_INTEGRITY_ISSUE', 'EVIDENCE_ANALYSIS_ISSUE',
                              'DOMAIN_REVIEW'
                          )),
    domain_status         TEXT NOT NULL
                          CHECK (domain_status IN ('IN_DOMAIN', 'UNCERTAIN', 'OUT_OF_DOMAIN', 'UNKNOWN')),
    evidence_status       TEXT NOT NULL
                          CHECK (evidence_status IN (
                              'SUFFICIENT', 'PARTIAL', 'RELATED_CONTEXT_ONLY',
                              'NO_RELEVANT_CONTEXT', 'NOT_EVALUATED'
                          )),
    status                TEXT NOT NULL DEFAULT 'NEW'
                          CHECK (status IN (
                              'NEW', 'REVIEWING', 'READY_TO_UPDATE',
                              'UPDATED_PENDING_VALIDATION', 'RESOLVED',
                              'OUT_OF_SCOPE', 'DUPLICATE', 'REJECTED'
                          )),
    topic_hint            TEXT,
    occurrence_count      INTEGER NOT NULL DEFAULT 1 CHECK (occurrence_count > 0),
    priority_score        INTEGER NOT NULL DEFAULT 10 CHECK (priority_score BETWEEN 0 AND 100),
    first_seen            TEXT NOT NULL,
    last_seen             TEXT NOT NULL,
    assigned_to_id        TEXT,
    assigned_to_name      TEXT,
    review_notes          TEXT,
    resolution_type       TEXT,
    resolved_at           TEXT,
    created_at            TEXT NOT NULL,
    updated_at            TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_knowledge_gap_status
    ON knowledge_gap_candidates(status, last_seen DESC);
CREATE INDEX IF NOT EXISTS idx_knowledge_gap_type
    ON knowledge_gap_candidates(gap_type, status);
CREATE INDEX IF NOT EXISTS idx_knowledge_gap_frequency
    ON knowledge_gap_candidates(occurrence_count DESC, last_seen DESC);

CREATE UNIQUE INDEX IF NOT EXISTS idx_knowledge_gap_active_normalized
    ON knowledge_gap_candidates(normalized_question)
    WHERE status IN ('NEW', 'REVIEWING', 'READY_TO_UPDATE', 'UPDATED_PENDING_VALIDATION');

CREATE TABLE IF NOT EXISTS query_logs (
    query_log_id              TEXT PRIMARY KEY,
    question_text             TEXT NOT NULL,
    normalized_question       TEXT NOT NULL,
    effective_question        TEXT,
    session_hash              TEXT,
    domain_status             TEXT NOT NULL DEFAULT 'UNKNOWN'
                              CHECK (domain_status IN ('IN_DOMAIN', 'UNCERTAIN', 'OUT_OF_DOMAIN', 'UNKNOWN')),
    domain_confidence         REAL,
    evidence_status           TEXT NOT NULL DEFAULT 'NOT_EVALUATED'
                              CHECK (evidence_status IN (
                                  'SUFFICIENT', 'PARTIAL', 'RELATED_CONTEXT_ONLY',
                                  'NO_RELEVANT_CONTEXT', 'NOT_EVALUATED'
                              )),
    retrieval_status          TEXT,
    query_scope               TEXT,
    response_mode             TEXT NOT NULL DEFAULT 'UNKNOWN',
    response_found            INTEGER NOT NULL DEFAULT 0 CHECK (response_found IN (0, 1)),
    candidate_id              TEXT,
    selected_headings_json    TEXT NOT NULL DEFAULT '[]',
    supported_aspects_json    TEXT NOT NULL DEFAULT '[]',
    unsupported_aspects_json  TEXT NOT NULL DEFAULT '[]',
    diagnostics_json          TEXT NOT NULL DEFAULT '{}',
    created_at                TEXT NOT NULL,
    FOREIGN KEY (candidate_id) REFERENCES knowledge_gap_candidates(gap_id) ON DELETE SET NULL
);

CREATE INDEX IF NOT EXISTS idx_query_logs_created
    ON query_logs(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_query_logs_domain
    ON query_logs(domain_status, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_query_logs_evidence
    ON query_logs(evidence_status, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_query_logs_candidate
    ON query_logs(candidate_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_query_logs_normalized
    ON query_logs(normalized_question);

CREATE TABLE IF NOT EXISTS knowledge_gap_evidence (
    evidence_id      TEXT PRIMARY KEY,
    gap_id           TEXT NOT NULL,
    query_log_id     TEXT NOT NULL,
    snapshot_json    TEXT NOT NULL DEFAULT '{}',
    created_at       TEXT NOT NULL,
    FOREIGN KEY (gap_id) REFERENCES knowledge_gap_candidates(gap_id) ON DELETE CASCADE,
    FOREIGN KEY (query_log_id) REFERENCES query_logs(query_log_id) ON DELETE CASCADE,
    UNIQUE (gap_id, query_log_id)
);

CREATE INDEX IF NOT EXISTS idx_knowledge_gap_evidence_gap
    ON knowledge_gap_evidence(gap_id, created_at DESC);

CREATE TABLE IF NOT EXISTS knowledge_gap_reviews (
    review_id        INTEGER PRIMARY KEY AUTOINCREMENT,
    gap_id           TEXT NOT NULL,
    admin_id         TEXT,
    admin_name       TEXT NOT NULL,
    action           TEXT NOT NULL,
    old_status       TEXT,
    new_status       TEXT,
    notes            TEXT,
    created_at       TEXT NOT NULL,
    FOREIGN KEY (gap_id) REFERENCES knowledge_gap_candidates(gap_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_knowledge_gap_reviews_gap
    ON knowledge_gap_reviews(gap_id, created_at DESC);

CREATE TABLE IF NOT EXISTS document_upload_staging (
    staging_id           TEXT PRIMARY KEY,
    gap_id               TEXT,
    original_filename    TEXT NOT NULL,
    stored_filename      TEXT NOT NULL,
    file_path            TEXT NOT NULL,
    file_sha256          TEXT NOT NULL,
    file_size_bytes      INTEGER NOT NULL CHECK (file_size_bytes > 0),
    status               TEXT NOT NULL DEFAULT 'PENDING_REVIEW'
                         CHECK (status IN ('PENDING_REVIEW', 'APPLYING', 'APPLIED', 'REJECTED', 'FAILED')),
    uploaded_by_id       TEXT,
    uploaded_by_name     TEXT NOT NULL,
    reviewed_by_id       TEXT,
    reviewed_by_name     TEXT,
    review_note          TEXT,
    ingestion_batch_id   TEXT,
    created_at           TEXT NOT NULL,
    updated_at           TEXT NOT NULL,
    FOREIGN KEY (gap_id) REFERENCES knowledge_gap_candidates(gap_id) ON DELETE SET NULL
);

CREATE INDEX IF NOT EXISTS idx_document_staging_status
    ON document_upload_staging(status, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_document_staging_gap
    ON document_upload_staging(gap_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_document_staging_hash
    ON document_upload_staging(file_sha256);
"""


MIGRATION_V5_SQL = r"""
-- Versi 5: semua query menyimpan snapshot retrieval dan asal pencatatan.
-- LIVE_CHAT membedakan interaksi pengunjung dari pengujian benchmark.
ALTER TABLE query_logs ADD COLUMN source_type TEXT NOT NULL DEFAULT 'LIVE_CHAT'
    CHECK (source_type IN ('LIVE_CHAT', 'HALLUCINATION_EVALUATION'));
ALTER TABLE query_logs ADD COLUMN source_run_id TEXT;
ALTER TABLE query_logs ADD COLUMN source_case_id TEXT;
ALTER TABLE query_logs ADD COLUMN source_category TEXT;
ALTER TABLE query_logs ADD COLUMN source_language TEXT;
ALTER TABLE query_logs ADD COLUMN retrieval_snapshot_json TEXT NOT NULL DEFAULT '{}';

CREATE INDEX IF NOT EXISTS idx_query_logs_source_type_created
    ON query_logs(source_type, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_query_logs_source_run
    ON query_logs(source_run_id, source_case_id);
CREATE INDEX IF NOT EXISTS idx_query_logs_source_category
    ON query_logs(source_type, source_category, created_at DESC);
"""


MIGRATION_V6_SQL = r"""
-- Versi 6: alur admin disederhanakan menjadi dua daftar operasional.
-- query_logs tetap menjadi riwayat teknis, dua tabel berikut menjadi tampilan admin.
ALTER TABLE query_logs ADD COLUMN answer_text TEXT;

CREATE TABLE IF NOT EXISTS question_review_queue (
    review_id       TEXT PRIMARY KEY,
    query_log_id    TEXT NOT NULL UNIQUE,
    review_type     TEXT NOT NULL
                    CHECK (review_type IN ('UNCERTAIN', 'OUT_OF_DOMAIN')),
    reason_code     TEXT NOT NULL
                    CHECK (reason_code IN (
                        'DOMAIN_UNCERTAIN', 'OUT_OF_DOMAIN',
                        'PARTIAL_EVIDENCE', 'RELATED_CONTEXT_ONLY',
                        'NO_RELEVANT_CONTEXT', 'EVIDENCE_NOT_SUFFICIENT'
                    )),
    status          TEXT NOT NULL DEFAULT 'PENDING'
                    CHECK (status IN ('PENDING', 'REVIEWING', 'DATA_ADDED', 'CANCELLED')),
    admin_note      TEXT,
    reviewed_by_id  TEXT,
    reviewed_by_name TEXT,
    reviewed_at     TEXT,
    created_at      TEXT NOT NULL,
    updated_at      TEXT NOT NULL,
    FOREIGN KEY (query_log_id) REFERENCES query_logs(query_log_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_question_review_status
    ON question_review_queue(status, updated_at DESC);
CREATE INDEX IF NOT EXISTS idx_question_review_type
    ON question_review_queue(review_type, status);
CREATE INDEX IF NOT EXISTS idx_question_review_created
    ON question_review_queue(created_at DESC);

CREATE TABLE IF NOT EXISTS answered_questions (
    answered_id  TEXT PRIMARY KEY,
    query_log_id TEXT NOT NULL UNIQUE,
    created_at   TEXT NOT NULL,
    FOREIGN KEY (query_log_id) REFERENCES query_logs(query_log_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_answered_questions_created
    ON answered_questions(created_at DESC);

-- Backfill jawaban lama. Versi sebelumnya hanya menyimpan cuplikan jawaban 500 karakter.
UPDATE query_logs
SET answer_text = CASE
    WHEN json_valid(diagnostics_json)
    THEN json_extract(diagnostics_json, '$.answer_excerpt')
    ELSE NULL
END
WHERE answer_text IS NULL;

-- Daftar review menyatukan domain tidak pasti, out-of-domain, dan pertanyaan
-- dalam domain yang konteksnya ditemukan tetapi tidak mendukung jawaban spesifik.
INSERT OR IGNORE INTO question_review_queue (
    review_id, query_log_id, review_type, reason_code,
    status, created_at, updated_at
)
SELECT
    'REV-' || query_log_id,
    query_log_id,
    CASE WHEN domain_status = 'OUT_OF_DOMAIN'
         THEN 'OUT_OF_DOMAIN' ELSE 'UNCERTAIN' END,
    CASE
        WHEN domain_status = 'OUT_OF_DOMAIN' THEN 'OUT_OF_DOMAIN'
        WHEN domain_status = 'UNCERTAIN' THEN 'DOMAIN_UNCERTAIN'
        WHEN evidence_status = 'PARTIAL' THEN 'PARTIAL_EVIDENCE'
        WHEN evidence_status = 'RELATED_CONTEXT_ONLY' THEN 'RELATED_CONTEXT_ONLY'
        WHEN evidence_status = 'NO_RELEVANT_CONTEXT' THEN 'NO_RELEVANT_CONTEXT'
        ELSE 'EVIDENCE_NOT_SUFFICIENT'
    END,
    'PENDING', created_at, created_at
FROM query_logs
WHERE domain_status IN ('UNCERTAIN', 'OUT_OF_DOMAIN')
   OR (
        domain_status = 'IN_DOMAIN'
        AND evidence_status IN ('PARTIAL', 'RELATED_CONTEXT_ONLY', 'NO_RELEVANT_CONTEXT')
        AND retrieval_status NOT IN (
            'search_error', 'embedding_failed', 'understanding_error',
            'normalization_error', 'evidence_check_error', 'llm_unavailable',
            'error', 'empty_question', 'empty_query', 'chatbot_error', 'context_empty'
        )
   );

-- Hanya jawaban yang lolos Evidence Gate sebagai SUFFICIENT dan benar-benar
-- dihasilkan oleh LLM yang masuk daftar "Sudah Terjawab".
INSERT OR IGNORE INTO answered_questions (
    answered_id, query_log_id, created_at
)
SELECT 'ANS-' || query_log_id, query_log_id, created_at
FROM query_logs
WHERE domain_status = 'IN_DOMAIN'
  AND evidence_status = 'SUFFICIENT'
  AND response_mode = 'GENERATED'
  AND response_found = 1;
"""

def migrate_database(conn: sqlite3.Connection) -> int:
    """Migrasikan database secara berurutan dan atomik hingga schema terkini."""
    version = int(conn.execute("PRAGMA user_version").fetchone()[0])
    if version > SCHEMA_VERSION:
        raise RuntimeError(
            f"Schema database ({version}) lebih baru daripada aplikasi ({SCHEMA_VERSION})."
        )

    # Versi 0 berarti database baru atau schema lama yang belum diberi versi.
    if version == 0:
        conn.executescript(SCHEMA_SQL)
        conn.execute("PRAGMA user_version = 1")
        conn.commit()
        version = 1

    if version == 1:
        try:
            conn.executescript(
                "BEGIN IMMEDIATE;\n"
                + MIGRATION_V2_SQL
                + "\nPRAGMA user_version = 2;\nCOMMIT;"
            )
        except Exception:
            if conn.in_transaction:
                conn.rollback()
            raise
        version = 2

    if version == 2:
        try:
            conn.executescript(
                "BEGIN IMMEDIATE;\n"
                + MIGRATION_V3_SQL
                + "\nPRAGMA user_version = 3;\nCOMMIT;"
            )
        except Exception:
            if conn.in_transaction:
                conn.rollback()
            raise
        version = 3

    if version == 3:
        try:
            conn.executescript(
                "BEGIN IMMEDIATE;\n"
                + MIGRATION_V4_SQL
                + "\nPRAGMA user_version = 4;\nCOMMIT;"
            )
        except Exception:
            if conn.in_transaction:
                conn.rollback()
            raise
        version = 4

    if version == 4:
        try:
            conn.executescript(
                "BEGIN IMMEDIATE;\n"
                + MIGRATION_V5_SQL
                + "\nPRAGMA user_version = 5;\nCOMMIT;"
            )
        except Exception:
            if conn.in_transaction:
                conn.rollback()
            raise
        version = 5

    if version == 5:
        try:
            conn.executescript(
                "BEGIN IMMEDIATE;\n"
                + MIGRATION_V6_SQL
                + "\nPRAGMA user_version = 6;\nCOMMIT;"
            )
        except Exception:
            if conn.in_transaction:
                conn.rollback()
            raise
        version = 6

    return version



def create_schema_backup(db_path: str | Path) -> Path | None:
    """Buat backup konsisten sebelum migrasi schema pada database yang sudah ada."""
    raw_target = str(db_path)
    if raw_target == ":memory:":
        return None

    target = Path(raw_target).expanduser().resolve()
    if not target.is_file() or target.stat().st_size == 0:
        return None

    source = sqlite3.connect(str(target), timeout=30)
    try:
        version = int(source.execute("PRAGMA user_version").fetchone()[0])
        table_count = int(source.execute(
            "SELECT COUNT(*) FROM sqlite_master "
            "WHERE type='table' AND name NOT LIKE 'sqlite_%'"
        ).fetchone()[0])
        if version >= SCHEMA_VERSION or table_count == 0:
            return None

        backup_dir = target.parent / "backups"
        backup_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        backup_path = backup_dir / (
            f"{target.stem}.pre_schema_v{version}_to_v{SCHEMA_VERSION}_{timestamp}.sqlite3"
        )
        if backup_path.exists():
            raise FileExistsError(f"Backup schema sudah ada; tidak ditimpa: {backup_path}")

        destination = sqlite3.connect(str(backup_path), timeout=30)
        try:
            source.backup(destination)
            integrity = destination.execute("PRAGMA integrity_check").fetchone()[0]
            if integrity != "ok":
                raise RuntimeError(f"Backup schema gagal integrity_check: {integrity}")
        finally:
            destination.close()
        return backup_path
    finally:
        source.close()


def initialize_database(
    db_path: str | Path | None = None,
    *,
    backup_before_migration: bool = True,
) -> Path | str:
    """Membuat schema baru atau menaikkan database lama tanpa menghapus data."""
    if is_postgres_target(db_path, DB_PATH):
        conn = connect(db_path)
        try:
            actual = {
                str(row[0])
                for row in conn.execute(
                    "SELECT table_name FROM information_schema.tables "
                    "WHERE table_schema = ? AND table_type = 'BASE TABLE'",
                    ("kb",),
                ).fetchall()
            }
            required = {
                "documents", "headings", "document_headings", "subheadings",
                "document_subheadings", "chunks", "chunk_embeddings",
                "ingestion_batches", "audit_logs", "aliases",
                "heading_embeddings", "subheading_embeddings", "alias_embeddings",
                "knowledge_gap_candidates", "knowledge_gap_evidence",
                "knowledge_gap_reviews", "query_logs", "question_review_queue",
                "answered_questions", "document_upload_staging",
            }
            missing = sorted(required - actual)
            if missing:
                raise RuntimeError(
                    "Schema PostgreSQL kb belum lengkap. Tabel hilang: "
                    + ", ".join(missing)
                )
        finally:
            conn.close()
        return DB_PATH

    target = str(db_path or DB_PATH)
    if backup_before_migration:
        create_schema_backup(target)
    conn = connect(target)
    try:
        version = int(conn.execute("PRAGMA user_version").fetchone()[0])
        if version == 0:
            # CREATE IF NOT EXISTS menjaga kemungkinan schema lama dibuat
            # sebelum user_version sempat ditulis.
            conn.executescript(SCHEMA_SQL)
            conn.execute("PRAGMA user_version = 1")
            conn.commit()
        migrate_database(conn)
        conn.commit()
    finally:
        conn.close()
    return target if target == ":memory:" else Path(target)


@contextmanager
def transaction(conn: sqlite3.Connection) -> Iterator[sqlite3.Connection]:
    """Transaksi eksplisit; perubahan data dan audit log harus satu transaksi."""
    conn.execute("BEGIN" if getattr(conn, "is_postgres", False) else "BEGIN IMMEDIATE")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise


def write_audit_log(
    conn: sqlite3.Connection,
    *,
    actor_name: str,
    actor_type: str,
    action: str,
    entity_type: str,
    entity_id: str,
    description: str,
    actor_id: str | int | None = None,
    document_id: str | None = None,
    batch_id: str | None = None,
    changed_fields: list[str] | None = None,
    old_values: dict[str, Any] | None = None,
    new_values: dict[str, Any] | None = None,
) -> int:
    """Menambahkan satu catatan audit pada koneksi/transaksi yang sedang aktif.

    Fungsi ini tidak melakukan commit sendiri. Panggil di dalam transaksi yang
    sama dengan INSERT/UPDATE/DELETE data yang sedang dicatat.
    """
    actor_type = actor_type.upper().strip()
    action = action.upper().strip()
    if actor_type not in {"ADMIN", "SYSTEM"}:
        raise ValueError("actor_type harus ADMIN atau SYSTEM")
    if action not in {
        "CREATE", "UPDATE", "DELETE", "RESTORE",
        "UPLOAD", "PROCESS", "REPROCESS", "ARCHIVE",
    }:
        raise ValueError(f"action tidak dikenal: {action}")
    if not actor_name.strip():
        raise ValueError("actor_name wajib diisi")
    if not entity_type.strip() or not str(entity_id).strip():
        raise ValueError("entity_type dan entity_id wajib diisi")
    if not description.strip():
        raise ValueError("description wajib diisi")

    cursor = conn.execute(
        """INSERT INTO audit_logs (
               actor_id, actor_name, actor_type, action,
               entity_type, entity_id, document_id, batch_id,
               changed_fields, old_values, new_values,
               description, created_at
           ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
           RETURNING audit_id""",
        (
            None if actor_id is None else str(actor_id),
            actor_name.strip(),
            actor_type,
            action,
            entity_type.strip(),
            str(entity_id),
            document_id,
            batch_id,
            json.dumps(changed_fields or [], ensure_ascii=False),
            json.dumps(old_values or {}, ensure_ascii=False, default=str),
            json.dumps(new_values or {}, ensure_ascii=False, default=str),
            description.strip(),
            utc_now(),
        ),
    )
    inserted = cursor.fetchone()
    return int(inserted["audit_id"] if hasattr(inserted, "keys") else inserted[0])


if __name__ == "__main__":
    path = initialize_database()
    print(f"Database Knowledge Base siap: {path}")

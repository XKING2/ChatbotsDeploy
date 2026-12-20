"""Uji migrasi schema v1 -> v6 tanpa kehilangan data."""
from __future__ import annotations

import sqlite3
from contextlib import closing
import tempfile
from pathlib import Path

from .knowledge_base_db import SCHEMA_SQL, initialize_database, connect


def check(ok: bool, message: str) -> None:
    if not ok:
        raise AssertionError(message)
    print(f"[PASS] {message}")


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="kb_migration_test_") as temp:
        db_path = Path(temp) / "legacy_v1.sqlite3"
        conn = sqlite3.connect(db_path)
        try:
            conn.executescript(SCHEMA_SQL)
            conn.execute("PRAGMA user_version = 1")
            now = "2026-12-15T00:00:00+00:00"
            conn.execute(
                """INSERT INTO documents (
                    document_id, original_filename, stored_filename, file_path,
                    status, uploaded_by_name, created_at, updated_at
                ) VALUES (?, ?, ?, ?, 'ACTIVE', ?, ?, ?)""",
                ("DOC-LEGACY", "legacy.pdf", "legacy.pdf", "data/pdf/legacy.pdf", "Admin", now, now),
            )
            conn.execute(
                """INSERT INTO headings (
                    heading_id, heading_text, normalized_text, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?)""",
                ("HDG-LEGACY", "Heading Lama", "heading lama", now, now),
            )
            conn.execute(
                """INSERT INTO document_headings (
                    document_heading_id, document_id, heading_id,
                    occurrence_no, display_order, created_at
                ) VALUES (?, ?, ?, 1, 1, ?)""",
                ("DH-LEGACY", "DOC-LEGACY", "HDG-LEGACY", now),
            )
            conn.execute(
                """INSERT INTO subheadings (
                    subheading_id, heading_id, subheading_text, normalized_text,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?)""",
                ("SH-LEGACY", "HDG-LEGACY", "Persyaratan", "persyaratan", now, now),
            )
            conn.execute(
                """INSERT INTO document_subheadings (
                    document_subheading_id, document_heading_id, subheading_id,
                    heading_id, occurrence_no, display_order, created_at
                ) VALUES (?, ?, ?, ?, 1, 1, ?)""",
                ("DSH-LEGACY", "DH-LEGACY", "SH-LEGACY", "HDG-LEGACY", now),
            )
            conn.execute(
                """INSERT INTO chunks (
                    chunk_id, document_subheading_id, chunk_index, total_chunks,
                    display_text, retrieval_text, content_hash, embedding_input_hash,
                    created_at, updated_at
                ) VALUES (?, ?, 1, 1, ?, ?, ?, ?, ?, ?)""",
                ("CHK-LEGACY", "DSH-LEGACY", "Konten lama", "Retrieval lama",
                 "content-hash-old", "embedding-hash-old", now, now),
            )
            conn.execute(
                """INSERT INTO chunk_embeddings (
                    chunk_id, embedding_model, task_type, vector,
                    vector_dimension, input_hash, created_at
                ) VALUES (?, ?, ?, ?, 1, ?, ?)""",
                ("CHK-LEGACY", "legacy-model", "DOC", sqlite3.Binary(b"\x00\x00\x80?"), "embedding-hash-old", now),
            )
            conn.execute(
                """INSERT INTO ingestion_batches (
                    batch_id, document_id, operation, status, started_by_name,
                    actor_type, started_at, result_summary
                ) VALUES (?, ?, 'UPLOAD', 'SUCCEEDED', 'Admin', 'ADMIN', ?, '{}')""",
                ("BATCH-LEGACY", "DOC-LEGACY", now),
            )
            conn.execute(
                """INSERT INTO audit_logs (
                    actor_name, actor_type, action, entity_type, entity_id,
                    description, created_at
                ) VALUES ('Admin', 'ADMIN', 'CREATE', 'documents', 'DOC-LEGACY', 'Legacy row', ?)""",
                (now,),
            )
            conn.commit()
        finally:
            conn.close()

        # Naikkan schema melalui initializer yang sama dengan aplikasi.
        initialize_database(db_path)
        initialize_database(db_path)  # Idempotensi.

        with closing(connect(db_path)) as conn:
            version = conn.execute("PRAGMA user_version").fetchone()[0]
            counts = {
                name: conn.execute(f"SELECT COUNT(*) FROM {name}").fetchone()[0]
                for name in (
                    "documents", "headings", "document_headings", "subheadings",
                    "document_subheadings", "chunks", "chunk_embeddings",
                    "ingestion_batches", "audit_logs",
                )
            }
            new_tables = {
                row[0] for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                )
            }
            heading_columns = {row[1] for row in conn.execute("PRAGMA table_info(headings)")}
            subheading_columns = {row[1] for row in conn.execute("PRAGMA table_info(subheadings)")}
            query_columns = {row[1] for row in conn.execute("PRAGMA table_info(query_logs)")}
            query_columns = {row[1] for row in conn.execute("PRAGMA table_info(query_logs)")}
            integrity = conn.execute("PRAGMA integrity_check").fetchone()[0]
            fk_errors = conn.execute("PRAGMA foreign_key_check").fetchall()

        check(version == 6, "Schema v1 berhasil dimigrasikan menjadi versi 6.")
        check(all(value == 1 for value in counts.values()),
              "Data contoh dari kesembilan tabel v1 tetap terjaga setelah migrasi.")
        check({"aliases", "heading_embeddings", "subheading_embeddings", "alias_embeddings"}.issubset(new_tables),
              "Empat tabel baru Alias dan embedding metadata berhasil dibuat.")
        check({"query_logs", "knowledge_gap_candidates", "knowledge_gap_evidence",
               "knowledge_gap_reviews", "document_upload_staging"}.issubset(new_tables),
              "Lima tabel Knowledge Gap berhasil ditambahkan pada database yang sama.")
        check({"question_review_queue", "answered_questions"}.issubset(new_tables),
              "Dua tabel sederhana admin: pertanyaan review dan pertanyaan terjawab berhasil dibuat.")
        check("answer_text" in query_columns,
              "Jawaban lengkap chatbot memiliki kolom penyimpanan terpisah dari cuplikan diagnostik.")
        check("embedding_input_hash" in heading_columns and "embedding_input_hash" in subheading_columns,
              "Kolom hash input embedding ditambahkan pada master Heading/Subheading.")
        check({"source_type", "source_run_id", "source_case_id", "source_category",
               "source_language", "retrieval_snapshot_json"}.issubset(query_columns),
              "Query logs V5 menyimpan provenance dan retrieval snapshot untuk semua query.")
        check(integrity == "ok" and not fk_errors,
              "Integritas database dan Foreign Key tetap valid setelah migrasi.")
        print("\nSEMUA PENGUJIAN MIGRASI V1 -> V6 LULUS.")
        print("Database utama tidak digunakan.")


if __name__ == "__main__":
    main()

"""Pengujian perilaku skema Knowledge Base pada database sementara.

Jalankan dari folder utama proyek:
    python -m database.knowladgebase.test_knowledge_db

Pengujian TIDAK menyentuh database utama. File database sementara dibuat,
 diuji, lalu dihapus otomatis.
"""

from __future__ import annotations

import sqlite3
import tempfile
from pathlib import Path

from database.knowladgebase.knowledge_base_db import (
    connect,
    initialize_database,
    transaction,
    utc_now,
    write_audit_log,
)


def check(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)
    print(f"[PASS] {message}")


def run_tests() -> None:
    temp_dir = Path(tempfile.mkdtemp(prefix="kb_db_test_"))
    db_path = temp_dir / "knowledge_base_test.sqlite3"
    print("=" * 66)
    print("KNOWLEDGE BASE DATABASE BEHAVIOR TEST")
    print("Database uji:", db_path)
    print("Database utama tidak digunakan.")
    print("=" * 66)

    try:
        initialize_database(db_path)
        conn = connect(db_path)
        try:
            now = utc_now()

            # 1. Satu Heading dan Subheading digunakan oleh dua PDF.
            with transaction(conn):
                conn.execute(
                    """INSERT INTO documents (
                        document_id, original_filename, stored_filename,
                        file_path, file_sha256, file_size_bytes, mime_type,
                        status, uploaded_by_id, uploaded_by_name,
                        created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    ("DOC-001", "SOP_A.pdf", "doc001.pdf", "pdf/doc001.pdf",
                     "hash-a", 1000, "application/pdf", "ACTIVE", "12",
                     "Admin A", now, now),
                )
                conn.execute(
                    """INSERT INTO documents (
                        document_id, original_filename, stored_filename,
                        file_path, file_sha256, file_size_bytes, mime_type,
                        status, uploaded_by_id, uploaded_by_name,
                        created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    ("DOC-002", "SOP_B.pdf", "doc002.pdf", "pdf/doc002.pdf",
                     "hash-b", 2000, "application/pdf", "ACTIVE", "12",
                     "Admin A", now, now),
                )
                conn.execute(
                    """INSERT INTO headings (
                        heading_id, heading_text, normalized_text,
                        created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?)""",
                    ("H-001", "PERPANJANGAN IZIN TINGGAL", 
                     "perpanjangan izin tinggal", now, now),
                )
                conn.execute(
                    """INSERT INTO subheadings (
                        subheading_id, heading_id, subheading_text,
                        normalized_text, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?)""",
                    ("SH-001", "H-001", "Persyaratan", "persyaratan", now, now),
                )

                for doc_id, doc_heading_id, doc_subheading_id, order in (
                    ("DOC-001", "DH-001", "DSH-001", 1),
                    ("DOC-002", "DH-002", "DSH-002", 1),
                ):
                    conn.execute(
                        """INSERT INTO document_headings (
                            document_heading_id, document_id, heading_id,
                            occurrence_no, display_order, page_start,
                            page_end, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                        (doc_heading_id, doc_id, "H-001", 1, order, 1, 3, now),
                    )
                    conn.execute(
                        """INSERT INTO document_subheadings (
                            document_subheading_id, document_heading_id,
                            subheading_id, heading_id, occurrence_no,
                            display_order, page_start, page_end, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                        (doc_subheading_id, doc_heading_id, "SH-001", "H-001",
                         1, 1, 1, 2, now),
                    )

                for doc_id, doc_subheading_id, chunk_id in (
                    ("DOC-001", "DSH-001", "CHK-001"),
                    ("DOC-002", "DSH-002", "CHK-002"),
                ):
                    conn.execute(
                        """INSERT INTO chunks (
                            chunk_id, document_subheading_id, chunk_index,
                            total_chunks, display_text, retrieval_text,
                            content_hash, embedding_input_hash,
                            page_start, page_end, created_at, updated_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                        (chunk_id, doc_subheading_id, 1, 1,
                         f"Konten dari {doc_id}", f"Persyaratan | Konten {doc_id}",
                         f"content-{doc_id}", f"input-{doc_id}", 1, 2, now, now),
                    )
                    conn.execute(
                        """INSERT INTO chunk_embeddings (
                            chunk_id, embedding_model, task_type, vector,
                            vector_dimension, input_hash, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?)""",
                        (chunk_id, "test-model", "RETRIEVAL_DOCUMENT",
                         sqlite3.Binary(b"\x00\x00\x80?"), 1,
                         f"input-{doc_id}", now),
                    )

                    write_audit_log(
                        conn,
                        actor_id="12",
                        actor_name="Admin A",
                        actor_type="ADMIN",
                        action="CREATE",
                        entity_type="documents",
                        entity_id=doc_id,
                        document_id=doc_id,
                        description=f"Membuat dokumen {doc_id} pada pengujian.",
                        new_values={"document_id": doc_id},
                    )

            shared_counts = conn.execute(
                """SELECT
                    (SELECT COUNT(*) FROM headings WHERE heading_id='H-001'),
                    (SELECT COUNT(*) FROM subheadings WHERE subheading_id='SH-001'),
                    (SELECT COUNT(*) FROM document_headings WHERE heading_id='H-001'),
                    (SELECT COUNT(*) FROM document_subheadings WHERE subheading_id='SH-001'),
                    (SELECT COUNT(*) FROM chunks),
                    (SELECT COUNT(*) FROM chunk_embeddings)
                """
            ).fetchone()
            check(
                tuple(shared_counts) == (1, 1, 2, 2, 2, 2),
                "Satu Heading/Subheading dapat dipakai dua PDF, sementara chunk dan embedding tetap terpisah.",
            )

            # 2. Uji UPDATE: nilai sebelum/sesudah masuk ke audit.
            with transaction(conn):
                old = dict(conn.execute(
                    "SELECT original_filename, status FROM documents WHERE document_id=?",
                    ("DOC-002",),
                ).fetchone())
                conn.execute(
                    "UPDATE documents SET original_filename=?, updated_at=? WHERE document_id=?",
                    ("SOP_B_Revisi.pdf", utc_now(), "DOC-002"),
                )
                new = dict(conn.execute(
                    "SELECT original_filename, status FROM documents WHERE document_id=?",
                    ("DOC-002",),
                ).fetchone())
                write_audit_log(
                    conn,
                    actor_id="12",
                    actor_name="Admin A",
                    actor_type="ADMIN",
                    action="UPDATE",
                    entity_type="documents",
                    entity_id="DOC-002",
                    document_id="DOC-002",
                    changed_fields=["original_filename"],
                    old_values=old,
                    new_values=new,
                    description="Mengubah nama dokumen pada pengujian.",
                )

            audit_update = conn.execute(
                """SELECT changed_fields, old_values, new_values
                   FROM audit_logs
                   WHERE entity_id='DOC-002' AND action='UPDATE'
                   ORDER BY audit_id DESC LIMIT 1"""
            ).fetchone()
            check(
                audit_update is not None
                and '"original_filename"' in audit_update["changed_fields"]
                and "SOP_B.pdf" in audit_update["old_values"]
                and "SOP_B_Revisi.pdf" in audit_update["new_values"],
                "Audit UPDATE menyimpan kolom yang berubah dan nilai sebelum/sesudah.",
            )

            # 3. Uji rollback: bila penulisan audit gagal, UPDATE ikut dibatalkan.
            before_failed_update = conn.execute(
                "SELECT original_filename FROM documents WHERE document_id='DOC-002'"
            ).fetchone()[0]
            try:
                with transaction(conn):
                    conn.execute(
                        "UPDATE documents SET original_filename=? WHERE document_id='DOC-002'",
                        ("NAMA_YANG_TIDAK_JADI.pdf",),
                    )
                    write_audit_log(
                        conn,
                        actor_name="Admin A",
                        actor_type="INVALID_ACTOR",
                        action="UPDATE",
                        entity_type="documents",
                        entity_id="DOC-002",
                        description="Pengujian rollback.",
                    )
            except ValueError:
                pass
            after_failed_update = conn.execute(
                "SELECT original_filename FROM documents WHERE document_id='DOC-002'"
            ).fetchone()[0]
            check(
                before_failed_update == after_failed_update,
                "Jika pembuatan audit gagal, perubahan data ikut di-rollback.",
            )

            # 4. Buat batch lalu hapus satu dokumen; data turunannya cascade,
            #    batch tetap ada dengan document_id NULL, dan audit tidak hilang.
            with transaction(conn):
                conn.execute(
                    """INSERT INTO ingestion_batches (
                        batch_id, document_id, operation, status,
                        started_by_id, started_by_name, actor_type,
                        started_at, result_summary
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    ("BATCH-001", "DOC-001", "UPLOAD", "SUCCEEDED",
                     "12", "Admin A", "ADMIN", now, "{}"),
                )
                write_audit_log(
                    conn,
                    actor_id="12",
                    actor_name="Admin A",
                    actor_type="ADMIN",
                    action="DELETE",
                    entity_type="documents",
                    entity_id="DOC-001",
                    document_id="DOC-001",
                    batch_id="BATCH-001",
                    old_values={"original_filename": "SOP_A.pdf"},
                    description="Menghapus DOC-001 pada pengujian.",
                )
                conn.execute(
                    "DELETE FROM documents WHERE document_id='DOC-001'"
                )

            doc1_count = conn.execute(
                "SELECT COUNT(*) FROM documents WHERE document_id='DOC-001'"
            ).fetchone()[0]
            doc1_chunks = conn.execute(
                "SELECT COUNT(*) FROM chunks WHERE chunk_id='CHK-001'"
            ).fetchone()[0]
            doc2_chunks = conn.execute(
                "SELECT COUNT(*) FROM chunks WHERE chunk_id='CHK-002'"
            ).fetchone()[0]
            batch_doc = conn.execute(
                "SELECT document_id FROM ingestion_batches WHERE batch_id='BATCH-001'"
            ).fetchone()[0]
            delete_audit = conn.execute(
                """SELECT COUNT(*) FROM audit_logs
                   WHERE entity_id='DOC-001' AND action='DELETE'"""
            ).fetchone()[0]
            check(
                (doc1_count, doc1_chunks, doc2_chunks, batch_doc, delete_audit)
                == (0, 0, 1, None, 1),
                "Hapus satu PDF hanya menghapus turunannya; PDF lain, batch, dan audit tetap terjaga.",
            )

            # Master heading/subheading tetap ada karena dokumen kedua masih menggunakannya.
            master_counts = conn.execute(
                """SELECT
                    (SELECT COUNT(*) FROM headings WHERE heading_id='H-001'),
                    (SELECT COUNT(*) FROM subheadings WHERE subheading_id='SH-001')"""
            ).fetchone()
            check(
                tuple(master_counts) == (1, 1),
                "Master Heading dan Subheading tetap ada selama masih digunakan dokumen lain.",
            )

            # 5. Audit log append-only.
            update_blocked = delete_blocked = False
            try:
                conn.execute(
                    "UPDATE audit_logs SET description='diubah' WHERE audit_id=1"
                )
            except sqlite3.IntegrityError:
                update_blocked = True
            try:
                conn.execute("DELETE FROM audit_logs WHERE audit_id=1")
            except sqlite3.IntegrityError:
                delete_blocked = True
            conn.rollback()
            check(
                update_blocked and delete_blocked,
                "Trigger menolak UPDATE dan DELETE pada audit_logs.",
            )

            # 6. Pemeriksaan akhir.
            integrity = conn.execute("PRAGMA integrity_check").fetchone()[0]
            fk_errors = conn.execute("PRAGMA foreign_key_check").fetchall()
            check(integrity == "ok", "PRAGMA integrity_check = ok.")
            check(len(fk_errors) == 0, "PRAGMA foreign_key_check = 0 error.")

            print("\n" + "=" * 66)
            print("SEMUA PENGUJIAN PERILAKU DATABASE LULUS.")
            print("Database utama dan file PDF asli tidak diubah.")
            print("=" * 66)
        finally:
            conn.close()
    finally:
        # Hapus database sementara dan file pendamping WAL/SHM.
        for suffix in ("", "-wal", "-shm"):
            candidate = Path(str(db_path) + suffix)
            try:
                candidate.unlink(missing_ok=True)
            except OSError:
                pass
        try:
            temp_dir.rmdir()
        except OSError:
            pass


if __name__ == "__main__":
    run_tests()

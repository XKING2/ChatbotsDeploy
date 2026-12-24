"""Tes repository dokumen dan batch memakai database sementara.

Jalankan: python -m database.knowladgebase.test_knowledge_base_repository
"""
from __future__ import annotations

import sqlite3
import tempfile
from pathlib import Path

from .knowledge_base_db import connect, initialize_database
from .knowledge_base_repository import AuditActor, KnowledgeBaseRepository


def check(ok: bool, message: str) -> None:
    if not ok:
        raise AssertionError(message)
    print(f"[PASS] {message}")


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="kb_repo_test_") as temp:
        db_path = Path(temp) / "repo_test.sqlite3"
        initialize_database(db_path)
        repo = KnowledgeBaseRepository(db_path)
        admin = AuditActor(name="Admin Uji", actor_type="ADMIN", actor_id=123)
        system = AuditActor(name="Knowledge Base System", actor_type="SYSTEM")

        doc = repo.create_document(
            original_filename="SOP_Uji.pdf",
            stored_filename="doc-test.pdf",
            file_path="data/pdf/doc-test.pdf",
            file_sha256="hash-awal",
            file_size_bytes=2048,
            actor=admin,
        )
        doc_id = doc["document_id"]
        check(doc["original_filename"] == "SOP_Uji.pdf", "CREATE dokumen berhasil.")

        updated = repo.update_document(
            doc_id,
            changes={"original_filename": "SOP_Uji_Revisi.pdf", "file_sha256": "hash-baru"},
            actor=admin,
        )
        check(
            updated["original_filename"] == "SOP_Uji_Revisi.pdf"
            and updated["file_sha256"] == "hash-baru",
            "UPDATE dokumen berhasil.",
        )

        batch = repo.create_ingestion_batch(
            document_id=doc_id,
            operation="UPDATE",
            actor=admin,
            file_hash_before="hash-awal",
            file_hash_after="hash-baru",
        )
        batch_id = batch["batch_id"]
        finished = repo.finish_ingestion_batch(
            batch_id,
            status="SUCCEEDED",
            actor=system,
            result_summary={"documents": 1, "chunks_created": 12},
        )
        check(finished["status"] == "SUCCEEDED", "Batch selesai dan status tersimpan.")

        logs = repo.list_audit_logs(document_id=doc_id)
        update_log = next((x for x in logs if x["entity_type"] == "documents" and x["action"] == "UPDATE"), None)
        check(
            update_log is not None
            and update_log["old_values"]["original_filename"] == "SOP_Uji.pdf"
            and update_log["new_values"]["original_filename"] == "SOP_Uji_Revisi.pdf",
            "Audit UPDATE menyimpan pelaku dan nilai sebelum/sesudah.",
        )
        batch_logs = repo.list_audit_logs(entity_type="ingestion_batches")
        check(any(x["actor_type"] == "SYSTEM" for x in batch_logs), "Aktivitas otomatis tercatat sebagai SYSTEM.")

        archived = repo.archive_document(doc_id, actor=admin)
        check(archived["status"] == "ARCHIVED", "ARCHIVE dokumen tidak menghapus data.")

        deleted = repo.delete_document(doc_id, actor=admin, batch_id=batch_id)
        check(deleted["deleted"] and repo.get_document(doc_id) is None, "DELETE metadata dokumen berhasil.")
        check(repo.get_ingestion_batch(batch_id)["document_id"] is None, "Batch tetap ada setelah dokumen dihapus.")
        remaining_logs = repo.list_audit_logs(document_id=doc_id)
        check(any(x["action"] == "DELETE" for x in remaining_logs), "Audit DELETE tetap tersedia setelah dokumen dihapus.")

        conn = connect(db_path)
        try:
            blocked_update = blocked_delete = False
            try:
                conn.execute("UPDATE audit_logs SET description='x' WHERE audit_id=1")
            except sqlite3.IntegrityError:
                blocked_update = True
            try:
                conn.execute("DELETE FROM audit_logs WHERE audit_id=1")
            except sqlite3.IntegrityError:
                blocked_delete = True
            check(blocked_update and blocked_delete, "Audit log tetap append-only.")
            check(conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok", "integrity_check = ok.")
            check(not conn.execute("PRAGMA foreign_key_check").fetchall(), "foreign_key_check = 0 error.")
        finally:
            conn.close()

    print("\nSEMUA PENGUJIAN REPOSITORY LULUS.")
    print("Koneksi database uji sudah ditutup; folder sementara aman dibersihkan.")
    print("Database utama tidak diubah.")


if __name__ == "__main__":
    main()

"""Pengujian repository Heading/Subheading dengan database sementara.

Jalankan:
    python -m database.knowladgebase.test_knowledge_base_headings
"""
from __future__ import annotations

import json
import sqlite3
import tempfile
from contextlib import contextmanager
from pathlib import Path

from .knowledge_base_db import connect, initialize_database
from .knowledge_base_repository import AuditActor, KnowledgeBaseRepository


@contextmanager
def db_connection(db_path: Path):
    """Koneksi database uji yang selalu ditutup, termasuk pada Windows."""
    conn = connect(db_path)
    try:
        yield conn
    finally:
        conn.close()


def check(ok: bool, message: str) -> None:
    if not ok:
        raise AssertionError(message)
    print(f"[PASS] {message}")


def create_doc(repo: KnowledgeBaseRepository, name: str, actor: AuditActor) -> str:
    row = repo.create_document(
        original_filename=name,
        stored_filename=f"stored_{name}",
        file_path=f"data/pdf/stored_{name}",
        file_sha256=f"sha-{name}",
        file_size_bytes=100,
        actor=actor,
    )
    return row["document_id"]


def add_test_chunk(db_path: Path, document_subheading_id: str, chunk_id: str) -> None:
    now = "2026-12-15T00:00:00+00:00"
    with db_connection(db_path) as conn:
        conn.execute(
            """INSERT INTO chunks (
                   chunk_id, document_subheading_id, chunk_index, total_chunks,
                   display_text, retrieval_text, content_hash, embedding_input_hash,
                   page_start, page_end, created_at, updated_at
               ) VALUES (?, ?, 1, 1, ?, ?, ?, ?, 1, 1, ?, ?)""",
            (
                chunk_id, document_subheading_id, "Isi chunk uji", "Konteks chunk uji",
                f"content-{chunk_id}", f"input-{chunk_id}", now, now,
            ),
        )
        conn.execute(
            """INSERT INTO chunk_embeddings (
                   chunk_id, embedding_model, task_type, vector,
                   vector_dimension, input_hash, created_at
               ) VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (chunk_id, "model-uji", "RETRIEVAL_DOCUMENT", b"\\x00\\x00\\x80?", 1, f"input-{chunk_id}", now),
        )


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="kb_heading_test_") as temp:
        db_path = Path(temp) / "headings_test.sqlite3"
        initialize_database(db_path)
        repo = KnowledgeBaseRepository(db_path)
        admin = AuditActor(name="Admin Pengujian", actor_type="ADMIN", actor_id=99)

        doc_a = create_doc(repo, "Dokumen_A.pdf", admin)
        doc_b = create_doc(repo, "Dokumen_B.pdf", admin)
        doc_c = create_doc(repo, "Dokumen_C.pdf", admin)

        # Heading yang sama (case/whitespace berbeda) harus menggunakan master sama.
        head_a = repo.create_heading_occurrence(
            doc_a,
            "PERPANJANGAN VISA ON ARRIVAL (VOA)",
            display_order=1,
            page_start=1,
            page_end=5,
            actor=admin,
        )
        head_b = repo.create_heading_occurrence(
            doc_b,
            "  Perpanjangan   Visa On Arrival (VOA) ",
            display_order=1,
            page_start=3,
            page_end=7,
            actor=admin,
        )
        check(
            head_a["heading"]["heading_id"] == head_b["heading"]["heading_id"]
            and head_b["heading_reused"],
            "Master Heading yang sama digunakan bersama oleh dua PDF.",
        )
        check(
            head_a["document_heading"]["document_heading_id"]
            != head_b["document_heading"]["document_heading_id"],
            "Kemunculan Heading tiap PDF memiliki ID relasi sendiri.",
        )

        # Label subheading sama di bawah Heading yang sama direuse.
        sub_a = repo.create_subheading_occurrence(
            head_a["document_heading"]["document_heading_id"],
            "Persyaratan",
            display_order=1,
            page_start=2,
            page_end=3,
            actor=admin,
        )
        sub_b = repo.create_subheading_occurrence(
            head_b["document_heading"]["document_heading_id"],
            "PERSYARATAN",
            display_order=1,
            page_start=4,
            page_end=5,
            actor=admin,
        )
        check(
            sub_a["subheading"]["subheading_id"] == sub_b["subheading"]["subheading_id"]
            and sub_b["subheading_reused"],
            "Master Subheading yang sama pada Heading yang sama dipakai lintas PDF.",
        )
        check(
            sub_a["document_subheading"]["document_subheading_id"]
            != sub_b["document_subheading"]["document_subheading_id"],
            "Kemunculan Subheading per PDF tetap terpisah.",
        )

        # Heading berbeda boleh memiliki label Subheading yang sama sebagai master berbeda.
        other_heading = repo.create_heading_occurrence(
            doc_c,
            "PEMBUATAN KITAS BARU",
            display_order=1,
            page_start=1,
            page_end=4,
            actor=admin,
        )
        sub_c = repo.create_subheading_occurrence(
            other_heading["document_heading"]["document_heading_id"],
            "Persyaratan",
            display_order=1,
            page_start=2,
            page_end=3,
            actor=admin,
        )
        check(
            sub_c["subheading"]["subheading_id"] != sub_a["subheading"]["subheading_id"]
            and sub_c["subheading"]["heading_id"] != sub_a["subheading"]["heading_id"],
            "Label Subheading sama di bawah Heading berbeda menjadi master berbeda.",
        )

        # Occurrence berulang dihitung di bawah parent yang tepat.
        sub_a_second = repo.create_subheading_occurrence(
            head_a["document_heading"]["document_heading_id"],
            "Persyaratan",
            display_order=2,
            actor=admin,
        )
        check(
            sub_a_second["document_subheading"]["occurrence_no"] == 2,
            "Kemunculan Subheading berulang diberi occurrence_no berikutnya.",
        )

        # Perubahan master berdampak ke semua dokumen yang memakai master tersebut.
        renamed_heading = repo.rename_heading(
            head_a["heading"]["heading_id"],
            "Perpanjangan Visa on Arrival (VoA)",
            actor=admin,
        )
        check(
            renamed_heading["heading_text"] == "Perpanjangan Visa on Arrival (VoA)"
            and all(
                x["heading_text"] == renamed_heading["heading_text"]
                for x in repo.list_document_headings(doc_a) + repo.list_document_headings(doc_b)
            ),
            "Rename master Heading tercermin pada seluruh PDF yang menggunakannya.",
        )
        renamed_subheading = repo.rename_subheading(
            sub_a["subheading"]["subheading_id"],
            "Syarat dan Persyaratan",
            actor=admin,
        )
        check(
            renamed_subheading["subheading_text"] == "Syarat dan Persyaratan"
            and repo.list_document_subheadings(head_b["document_heading"]["document_heading_id"])[0]["subheading_text"]
            == "Syarat dan Persyaratan",
            "Rename master Subheading berlaku untuk semua kemunculannya di Heading induk.",
        )

        # Gagal karena urutan duplikat: master baru dan audit harus ikut rollback.
        with db_connection(db_path) as conn:
            before_master = conn.execute("SELECT COUNT(*) FROM headings").fetchone()[0]
            before_audit = conn.execute("SELECT COUNT(*) FROM audit_logs").fetchone()[0]
        failed = False
        try:
            repo.create_heading_occurrence(
                doc_a, "Heading yang Harus Di-rollback", display_order=1, actor=admin
            )
        except sqlite3.IntegrityError:
            failed = True
        with db_connection(db_path) as conn:
            after_master = conn.execute("SELECT COUNT(*) FROM headings").fetchone()[0]
            after_audit = conn.execute("SELECT COUNT(*) FROM audit_logs").fetchone()[0]
        check(
            failed and before_master == after_master and before_audit == after_audit,
            "Kegagalan membuat relasi me-rollback master dan audit dalam transaksi yang sama.",
        )

        # Tambahkan chunk/embedding pada satu PDF; menghapus occurrence tidak menyentuh PDF lain.
        sub_a_id = sub_a["document_subheading"]["document_subheading_id"]
        add_test_chunk(db_path, sub_a_id, "CHUNK-A-1")
        check(
            repo.delete_document_subheading_occurrence(sub_a_id, actor=admin)["deleted"],
            "Satu kemunculan Subheading dapat dihapus secara spesifik.",
        )
        with db_connection(db_path) as conn:
            check(
                conn.execute("SELECT COUNT(*) FROM chunks WHERE chunk_id='CHUNK-A-1'").fetchone()[0] == 0
                and conn.execute("SELECT COUNT(*) FROM chunk_embeddings WHERE chunk_id='CHUNK-A-1'").fetchone()[0] == 0,
                "Menghapus kemunculan Subheading ikut menghapus chunk dan embedding turunannya.",
            )
        check(
            len(repo.list_document_subheadings(head_b["document_heading"]["document_heading_id"])) == 1,
            "Menghapus kemunculan Subheading di PDF A tidak menghapus kemunculan PDF B.",
        )

        # Menghapus kemunculan Heading A harus mempertahankan master yang masih dipakai PDF B.
        result = repo.delete_document_heading_occurrence(
            head_a["document_heading"]["document_heading_id"], actor=admin
        )
        check(result["deleted"], "Kemunculan Heading satu dokumen dapat dihapus beserta turunannya.")
        with db_connection(db_path) as conn:
            check(
                conn.execute("SELECT COUNT(*) FROM headings WHERE heading_id=?", (head_a["heading"]["heading_id"],)).fetchone()[0] == 1
                and conn.execute("SELECT COUNT(*) FROM document_headings WHERE document_id=?", (doc_b,)).fetchone()[0] == 1,
                "Master Heading tetap ada selama masih dipakai PDF B.",
            )
            check(
                conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok",
                "integrity_check = ok.",
            )
            check(
                not conn.execute("PRAGMA foreign_key_check").fetchall(),
                "foreign_key_check = 0 error.",
            )

        heading_logs = repo.list_audit_logs(entity_type="headings")
        subheading_logs = repo.list_audit_logs(entity_type="subheadings")
        occurrence_delete_logs = repo.list_audit_logs(entity_type="document_headings")
        check(
            any(log["action"] == "UPDATE" and log["old_values"].get("heading_text") for log in heading_logs),
            "Audit rename Heading menyimpan nilai sebelum dan sesudah.",
        )
        check(
            any(log["action"] == "UPDATE" and log["old_values"].get("subheading_text") for log in subheading_logs),
            "Audit rename Subheading menyimpan nilai sebelum dan sesudah.",
        )
        check(
            any(log["action"] == "DELETE" for log in occurrence_delete_logs),
            "Audit penghapusan kemunculan Heading tercatat.",
        )

    print("\nSEMUA PENGUJIAN HEADING/SUBHEADING LULUS.")
    print("Database utama dan file PDF asli tidak diubah.")


if __name__ == "__main__":
    main()

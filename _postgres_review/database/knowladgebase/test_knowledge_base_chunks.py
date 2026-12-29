"""Pengujian chunks dan embeddings dengan database sementara.

Jalankan:
    python -m database.knowladgebase.test_knowledge_base_chunks
"""
from __future__ import annotations

import sqlite3
import tempfile
from contextlib import contextmanager
from pathlib import Path

from .knowledge_base_db import connect, initialize_database
from .knowledge_base_repository import AuditActor, KnowledgeBaseRepository


@contextmanager
def db_connection(db_path: Path):
    conn = connect(db_path)
    try:
        yield conn
    finally:
        conn.close()


def check(ok: bool, message: str) -> None:
    if not ok:
        raise AssertionError(message)
    print(f"[PASS] {message}")


def create_section(repo: KnowledgeBaseRepository, filename: str, actor: AuditActor):
    document = repo.create_document(
        original_filename=filename,
        stored_filename=f"stored_{filename}",
        file_path=f"data/pdf/stored_{filename}",
        file_sha256=f"sha-{filename}",
        file_size_bytes=100,
        actor=actor,
    )
    heading = repo.create_heading_occurrence(
        document["document_id"],
        "PERPANJANGAN VISA ON ARRIVAL (VOA)",
        display_order=1,
        page_start=1,
        page_end=5,
        actor=actor,
    )
    subheading = repo.create_subheading_occurrence(
        heading["document_heading"]["document_heading_id"],
        "Persyaratan",
        display_order=1,
        page_start=2,
        page_end=3,
        actor=actor,
    )
    return document["document_id"], subheading["document_subheading"]["document_subheading_id"]


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="kb_chunks_test_") as temp:
        db_path = Path(temp) / "chunks_test.sqlite3"
        initialize_database(db_path)
        repo = KnowledgeBaseRepository(db_path)
        admin = AuditActor(name="Admin Pengujian", actor_type="ADMIN", actor_id=101)
        system = AuditActor(name="Knowledge Base Worker", actor_type="SYSTEM")

        doc_a, sub_a = create_section(repo, "Dokumen_A.pdf", admin)
        doc_b, sub_b = create_section(repo, "Dokumen_B.pdf", admin)

        # 1) Isi dua PDF memakai label master sama, tetapi chunk tetap terpisah.
        result_a = repo.replace_chunks_for_subheading(
            sub_a,
            [
                {"chunk_index": 1, "display_text": "Syarat A bagian satu", "retrieval_text": "VOA | Persyaratan | Syarat A bagian satu", "page_start": 2, "page_end": 2},
                {"chunk_index": 2, "display_text": "Syarat A bagian dua", "retrieval_text": "VOA | Persyaratan | Syarat A bagian dua", "page_start": 2, "page_end": 3},
            ],
            actor=system,
        )
        result_b = repo.replace_chunks_for_subheading(
            sub_b,
            [{"chunk_index": 1, "display_text": "Syarat B", "retrieval_text": "VOA | Persyaratan | Syarat B", "page_start": 4, "page_end": 4}],
            actor=system,
        )
        check(
            result_a["created"] == 2 and result_b["created"] == 1
            and len(repo.list_chunks(sub_a)) == 2 and len(repo.list_chunks(sub_b)) == 1
            and repo.list_chunks(sub_a)[0]["display_text"] != repo.list_chunks(sub_b)[0]["display_text"],
            "Chunk dua PDF tersimpan terpisah meskipun Heading/Subheading sama.",
        )

        # 2) ID tetap stabil dan pengulangan konten identik tidak menulis audit baru.
        before_audit = len(repo.list_audit_logs(document_id=doc_a, limit=1000))
        same_result = repo.replace_chunks_for_subheading(
            sub_a,
            [
                {"chunk_index": 1, "display_text": "Syarat A bagian satu", "retrieval_text": "VOA | Persyaratan | Syarat A bagian satu", "page_start": 2, "page_end": 2},
                {"chunk_index": 2, "display_text": "Syarat A bagian dua", "retrieval_text": "VOA | Persyaratan | Syarat A bagian dua", "page_start": 2, "page_end": 3},
            ],
            actor=system,
        )
        after_audit = len(repo.list_audit_logs(document_id=doc_a, limit=1000))
        check(
            same_result["unchanged"] == 2
            and [x["chunk_id"] for x in same_result["chunks"]] == [x["chunk_id"] for x in result_a["chunks"]]
            and before_audit == after_audit,
            "Chunk mempertahankan ID dan konten identik tidak menghasilkan audit duplikat.",
        )

        # 3) Satu chunk dapat menyimpan beberapa model embedding.
        chunk_a1 = result_a["chunks"][0]
        save_result = repo.save_chunk_embeddings(
            [
                {"chunk_id": chunk_a1["chunk_id"], "embedding_model": "model-uji-a", "task_type": "RETRIEVAL_DOCUMENT", "vector": [0.1, 0.2, 0.3]},
                {"chunk_id": chunk_a1["chunk_id"], "embedding_model": "model-uji-b", "task_type": "RETRIEVAL_DOCUMENT", "vector": [0.4, 0.5]},
            ],
            actor=system,
        )
        vectors = repo.get_chunk_embeddings(chunk_a1["chunk_id"])
        check(
            save_result["created"] == 2 and len(vectors) == 2
            and vectors[0]["vector_dimension"] in {2, 3}
            and all(isinstance(value, float) for row in vectors for value in row["vector"]),
            "Beberapa model embedding dapat disimpan dan vector float32 dapat dibaca kembali.",
        )

        # 4) Input hash tidak cocok harus ditolak tanpa menambah record.
        with db_connection(db_path) as conn:
            embedding_count_before = conn.execute("SELECT COUNT(*) FROM chunk_embeddings").fetchone()[0]
        rejected = False
        try:
            repo.save_chunk_embedding(
                chunk_a1["chunk_id"], "model-uji-stale", [0.9, 0.8],
                actor=system, input_hash="hash-lama-yang-salah",
            )
        except ValueError:
            rejected = True
        with db_connection(db_path) as conn:
            embedding_count_after = conn.execute("SELECT COUNT(*) FROM chunk_embeddings").fetchone()[0]
        check(
            rejected and embedding_count_before == embedding_count_after,
            "Embedding dengan input_hash usang ditolak tanpa mengubah database.",
        )

        # 5) Perubahan retrieval_text dan hash menghapus embedding yang kini stale.
        changed = repo.replace_chunks_for_subheading(
            sub_a,
            [
                {"chunk_index": 1, "display_text": "Syarat A bagian satu", "retrieval_text": "VOA | Persyaratan | Syarat A bagian satu versi baru", "page_start": 2, "page_end": 2},
                {"chunk_index": 2, "display_text": "Syarat A bagian dua", "retrieval_text": "VOA | Persyaratan | Syarat A bagian dua", "page_start": 2, "page_end": 3},
            ],
            actor=system,
        )
        check(
            changed["updated"] == 1 and changed["deleted_embeddings"] == 2
            and repo.get_chunk_embeddings(chunk_a1["chunk_id"]) == [],
            "Perubahan embedding_input_hash menghapus embedding lama agar tidak stale.",
        )

        # 6) Menyimpan kembali embedding pada hash yang baru berhasil.
        new_chunk = repo.get_chunk(chunk_a1["chunk_id"])
        repo.save_chunk_embedding(
            chunk_a1["chunk_id"], "model-uji-a", [0.7, 0.8, 0.9],
            actor=system, input_hash=new_chunk["embedding_input_hash"],
        )
        check(
            len(repo.get_chunk_embeddings(chunk_a1["chunk_id"])) == 1,
            "Embedding baru dapat disimpan dengan input_hash chunk terkini.",
        )

        # 7) Chunk usang hanya dibersihkan dari satu kemunculan Subheading.
        stale_result = repo.replace_chunks_for_subheading(
            sub_a,
            [{"chunk_index": 1, "display_text": "Syarat A bagian satu versi baru", "retrieval_text": "VOA | Persyaratan | Syarat A bagian satu versi baru", "page_start": 2, "page_end": 2}],
            actor=system,
        )
        check(
            stale_result["deleted"] == 1
            and len(repo.list_chunks(sub_a)) == 1
            and len(repo.list_chunks(sub_b)) == 1
            and repo.list_chunks(sub_b)[0]["display_text"] == "Syarat B",
            "Sinkronisasi menghapus chunk usang hanya pada PDF A, tidak menyentuh PDF B.",
        )

        # 8) Daftar kosong aman ditolak kecuali caller menyatakan niat eksplisit.
        empty_rejected = False
        try:
            repo.replace_chunks_for_subheading(sub_a, [], actor=system)
        except ValueError:
            empty_rejected = True
        check(
            empty_rejected and len(repo.list_chunks(sub_a)) == 1,
            "Daftar kosong ditolak secara default untuk mencegah penghapusan tidak sengaja.",
        )

        # 9) Input tidak valid tidak menghasilkan partial write.
        before_count = len(repo.list_chunks(sub_a))
        before_audit = len(repo.list_audit_logs(document_id=doc_a, limit=1000))
        invalid_rejected = False
        try:
            repo.replace_chunks_for_subheading(
                sub_a,
                [
                    {"chunk_index": 1, "display_text": "Chunk valid", "retrieval_text": "retrieval valid"},
                    {"chunk_index": 1, "display_text": "Duplikat", "retrieval_text": "duplikat"},
                ],
                actor=system,
            )
        except ValueError:
            invalid_rejected = True
        after_audit = len(repo.list_audit_logs(document_id=doc_a, limit=1000))
        check(
            invalid_rejected and len(repo.list_chunks(sub_a)) == before_count and after_audit == before_audit,
            "Input batch tidak valid ditolak sebelum ada partial write atau audit.",
        )

        # 10) Delete chunk menghapus embedding dan mencatat kedua entity.
        target = repo.list_chunks(sub_a)[0]
        repo.save_chunk_embedding(
            target["chunk_id"], "model-delete-test", [0.2, 0.3], actor=system,
            input_hash=target["embedding_input_hash"],
        )
        deleted = repo.delete_chunk(target["chunk_id"], actor=admin)
        chunk_audit = repo.list_audit_logs(document_id=doc_a, entity_type="chunks", limit=1000)
        embedding_audit = repo.list_audit_logs(document_id=doc_a, entity_type="chunk_embeddings", limit=1000)
        check(
            deleted["deleted"] and deleted["deleted_embeddings"] == 2
            and repo.get_chunk(target["chunk_id"]) is None
            and any(x["entity_id"] == target["chunk_id"] for x in chunk_audit)
            and any(x["action"] == "DELETE" for x in embedding_audit),
            "Penghapusan chunk ikut menghapus embedding dan mencatat audit keduanya.",
        )

        # 11) Vector yang identik tidak menghasilkan audit UPDATE/CREATE berulang.
        check(
            len(repo.get_chunk_embeddings(chunk_a1["chunk_id"])) == 0,
            "Embedding yang sudah dihapus atau diinvalidasi tidak muncul kembali otomatis.",
        )

        with db_connection(db_path) as conn:
            integrity = conn.execute("PRAGMA integrity_check").fetchone()[0]
            fk_errors = conn.execute("PRAGMA foreign_key_check").fetchall()
            chunk_count = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
            embedding_count = conn.execute("SELECT COUNT(*) FROM chunk_embeddings").fetchone()[0]
        check(integrity == "ok", "PRAGMA integrity_check = ok.")
        check(not fk_errors, "PRAGMA foreign_key_check = 0 error.")
        print(f"[INFO] Sisa data uji: {chunk_count} chunk, {embedding_count} embedding.")
        print("\nSEMUA PENGUJIAN CHUNKS/EMBEDDINGS LULUS.")
        print("Database utama dan file PDF asli tidak diubah.")


if __name__ == "__main__":
    main()

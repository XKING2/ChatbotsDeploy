"""Pengujian integrasi ingestion SQLite menggunakan parser/embedding tiruan.
Tidak menghubungi Gemini, tidak memakai database utama, dan tidak mengubah PDF asli.
"""
from __future__ import annotations

import hashlib
import json
import tempfile
from pathlib import Path

from .ingestion_service import SQLiteKnowledgeBaseIngestionService
from .knowledge_base_db import connect, initialize_database
from .knowledge_base_repository import AuditActor


def _blocks(content: str):
    return [
        {"page": 1, "text": "Heading: Perpanjangan Izin Tinggal"},
        {"page": 1, "text": "Sub Heading: Persyaratan"},
        {"page": 1, "text": f"Content: {content}"},
    ]


def main() -> int:
    content_map: dict[str, str] = {}

    def parser_fn(path: str):
        name = Path(path).name
        if name == "broken.pdf":
            raise RuntimeError("parser test failure")
        return _blocks(content_map[name])

    def embedding_fn(texts, *, batch_size=20, task_type=None):
        vectors = []
        for text in texts:
            digest = hashlib.sha256(text.encode("utf-8")).digest()
            vectors.append([
                (digest[0] + 1) / 256.0,
                (digest[1] + 1) / 256.0,
                (digest[2] + 1) / 256.0,
                0.25,
            ])
        return vectors

    def heading_alias_fn(names):
        return {name: [f"layanan {name.lower()}"] for name in names}

    def subheading_alias_fn(items):
        return {
            f"{item['heading_id']}::{item['subheading_id']}": [
                f"syarat {item['heading'].lower()}"
            ]
            for item in items
        }

    with tempfile.TemporaryDirectory(prefix="kb_ingestion_test_") as temp:
        root = Path(temp)
        db_path = root / "knowledge_base_test.sqlite3"
        initialize_database(db_path)
        pdf_a = root / "document_a.pdf"
        pdf_b = root / "document_b.pdf"
        broken = root / "broken.pdf"
        pdf_a.write_bytes(b"fake pdf bytes A v1")
        pdf_b.write_bytes(b"fake pdf bytes B v1")
        broken.write_bytes(b"fake pdf bytes broken")
        content_map[pdf_a.name] = "Dokumen persyaratan PDF A berisi informasi A yang unik."
        content_map[pdf_b.name] = "Dokumen persyaratan PDF B berisi informasi B yang berbeda."

        service = SQLiteKnowledgeBaseIngestionService(
            db_path,
            parser_fn=parser_fn,
            preprocess_fn=lambda blocks: blocks,
            embedding_fn=embedding_fn,
            heading_alias_fn=heading_alias_fn,
            subheading_alias_fn=subheading_alias_fn,
            embedding_model="test-embedding-model",
        )
        actor = AuditActor(name="Admin Test", actor_type="ADMIN", actor_id=99)

        result_a = service.ingest_pdf(pdf_a, actor=actor)
        result_b = service.ingest_pdf(pdf_b, actor=actor)
        assert result_a["success"] and result_b["success"]

        conn = connect(db_path)
        try:
            assert conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0] == 2
            assert conn.execute("SELECT COUNT(*) FROM headings").fetchone()[0] == 1
            assert conn.execute("SELECT COUNT(*) FROM subheadings").fetchone()[0] == 1
            assert conn.execute("SELECT COUNT(*) FROM document_headings").fetchone()[0] == 2
            assert conn.execute("SELECT COUNT(*) FROM document_subheadings").fetchone()[0] == 2
            assert conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0] == 2
            assert conn.execute("SELECT COUNT(*) FROM chunk_embeddings").fetchone()[0] == 2
            assert conn.execute("SELECT COUNT(*) FROM aliases").fetchone()[0] == 2
            assert conn.execute("SELECT COUNT(*) FROM heading_embeddings").fetchone()[0] == 1
            assert conn.execute("SELECT COUNT(*) FROM subheading_embeddings").fetchone()[0] == 1
            assert conn.execute("SELECT COUNT(*) FROM alias_embeddings").fetchone()[0] == 2
            print("[PASS] Dua PDF dengan Heading/Subheading sama berbagi master, tetapi relasi/chunk tetap terpisah.")

            doc_a = conn.execute(
                "SELECT document_id FROM documents WHERE original_filename=?", (pdf_a.name,)
            ).fetchone()[0]
            doc_b = conn.execute(
                "SELECT document_id FROM documents WHERE original_filename=?", (pdf_b.name,)
            ).fetchone()[0]
            chunk_a = conn.execute(
                """SELECT c.chunk_id, c.retrieval_text FROM chunks c
                   JOIN document_subheadings ds ON ds.document_subheading_id=c.document_subheading_id
                   JOIN document_headings dh ON dh.document_heading_id=ds.document_heading_id
                   WHERE dh.document_id=?""", (doc_a,)
            ).fetchone()
            chunk_b = conn.execute(
                """SELECT c.chunk_id, c.retrieval_text FROM chunks c
                   JOIN document_subheadings ds ON ds.document_subheading_id=c.document_subheading_id
                   JOIN document_headings dh ON dh.document_heading_id=ds.document_heading_id
                   WHERE dh.document_id=?""", (doc_b,)
            ).fetchone()
            assert chunk_a["chunk_id"] != chunk_b["chunk_id"]
            assert "informasi A" in chunk_a["retrieval_text"]
            assert "informasi B" in chunk_b["retrieval_text"]
            print("[PASS] Isi chunk PDF A dan PDF B tersimpan terpisah.")
        finally:
            conn.close()

        # Reprocessing file yang sama: ID chunk stabil dan tidak menggandakan record.
        before_a = result_a["document_id"]
        result_a_again = service.ingest_pdf(pdf_a, actor=actor)
        assert result_a_again["document_id"] == before_a
        conn = connect(db_path)
        try:
            assert conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0] == 2
            assert conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0] == 2
            print("[PASS] Re-ingestion PDF yang sama tidak membuat dokumen/chunk duplikat.")
        finally:
            conn.close()

        # Update PDF A harus mempertahankan PDF B.
        pdf_a.write_bytes(b"fake pdf bytes A v2")
        content_map[pdf_a.name] = "Dokumen persyaratan PDF A versi dua dengan isi yang sudah diperbarui."
        update_a = service.ingest_pdf(pdf_a, actor=actor)
        assert update_a["operation"] == "UPDATE"
        conn = connect(db_path)
        try:
            doc_b = conn.execute(
                "SELECT document_id FROM documents WHERE original_filename=?", (pdf_b.name,)
            ).fetchone()[0]
            row_b = conn.execute(
                """SELECT c.retrieval_text FROM chunks c
                   JOIN document_subheadings ds ON ds.document_subheading_id=c.document_subheading_id
                   JOIN document_headings dh ON dh.document_heading_id=ds.document_heading_id
                   WHERE dh.document_id=?""", (doc_b,)
            ).fetchone()
            assert "informasi B" in row_b["retrieval_text"]
            assert conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0] == 2
            assert conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0] == 2
            print("[PASS] Update PDF A tidak menghapus atau mengubah chunk PDF B.")

            actor_rows = conn.execute(
                "SELECT COUNT(*) FROM audit_logs WHERE actor_id='99' AND actor_name='Admin Test'"
            ).fetchone()[0]
            assert actor_rows > 0
            doc_a = conn.execute(
                "SELECT document_id FROM documents WHERE original_filename=?", (pdf_a.name,)
            ).fetchone()[0]
            metadata_vector_audits = conn.execute(
                """SELECT COUNT(*) FROM audit_logs
                   WHERE document_id=? AND entity_type IN (
                     'heading_embeddings', 'subheading_embeddings', 'alias_embeddings'
                   )""",
                (doc_a,),
            ).fetchone()[0]
            assert metadata_vector_audits > 0
            assert conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
            assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
            print("[PASS] Audit mencatat pelaku Admin Test dan integritas database tetap valid.")
        finally:
            conn.close()

        # Gagal parsing harus menandai batch FAILED dan tidak membuat dokumen baru.
        try:
            service.ingest_pdf(broken, actor=actor)
            raise AssertionError("Ingestion broken.pdf seharusnya gagal.")
        except RuntimeError as error:
            assert "parser test failure" in str(error)
        conn = connect(db_path)
        try:
            assert conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0] == 2
            assert conn.execute(
                "SELECT COUNT(*) FROM ingestion_batches WHERE status='FAILED'"
            ).fetchone()[0] == 1
            print("[PASS] Kegagalan parsing tidak membuat dokumen parsial dan batch tercatat FAILED.")
        finally:
            conn.close()

        print("\nSEMUA PENGUJIAN INGESTION SERVICE LULUS.")
        print("Database utama dan PDF asli tidak digunakan.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

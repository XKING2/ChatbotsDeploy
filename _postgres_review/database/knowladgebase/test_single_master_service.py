from __future__ import annotations

import hashlib
import tempfile
import unittest
from pathlib import Path

from .knowledge_base_db import connect, initialize_database
from .knowledge_base_repository import AuditActor
from .ingestion_service import SQLiteKnowledgeBaseIngestionService
from .single_master_service import SingleMasterDocumentService


def blocks(pairs):
    result = []
    for heading, subheading, content in pairs:
        result.extend([
            {"page": 1, "text": f"Heading: {heading}"},
            {"page": 1, "text": f"Sub Heading: {subheading}"},
            {"page": 1, "text": f"Content: {content}"},
        ])
    return result


class SingleMasterServiceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="single_master_test_")
        self.root = Path(self.temp.name)
        self.db_path = self.root / "knowledge_base.sqlite3"
        initialize_database(self.db_path)
        self.master_pdf = self.root / "dataset_sop_kanim.pdf"
        self.patch_pdf = self.root / "partial_biaya.pdf"
        self.master_pdf.write_bytes(b"fake master pdf bytes")
        self.patch_pdf.write_bytes(b"fake update pdf bytes")
        self.actor = AuditActor(name="Unit Test", actor_type="SYSTEM")
        self.current_patch = ""  # controls fake PDF parsing

        def parser_fn(path: str):
            name = Path(path).name
            if name == "dataset_sop_kanim.pdf":
                return blocks([
                    ("PERPANJANGAN VISA ON ARRIVAL (VOA)", "Pengertian", "Visa on Arrival adalah izin kunjungan saat kedatangan."),
                    ("PERPANJANGAN VISA ON ARRIVAL (VOA)", "Persyaratan", "Pemohon harus membawa paspor yang sah."),
                ])
            if name == "partial_biaya.pdf":
                return blocks([
                    ("PERPANJANGAN VISA ON ARRIVAL (VOA)", "Biaya/Tarif", self.current_patch or "Tarif layanan sebesar Rp500.000."),
                ])
            raise RuntimeError("unknown test PDF")

        def embedding_fn(texts, *, batch_size=20, task_type=None):
            output = []
            for text in texts:
                digest = hashlib.sha256(text.encode("utf-8")).digest()
                output.append([(digest[0] + 1) / 256, (digest[1] + 1) / 256, 0.25, 0.5])
            return output

        def heading_alias_fn(names):
            return {name: ["layanan " + name.lower()] for name in names}

        def subheading_alias_fn(items):
            return {
                f"{item['heading_id']}::{item['subheading_id']}": ["info " + item["subheading"].lower()]
                for item in items
            }

        self.deps = {
            "parser_fn": parser_fn,
            "embedding_fn": embedding_fn,
            "heading_alias_fn": heading_alias_fn,
            "subheading_alias_fn": subheading_alias_fn,
            "embedding_model": "test-embedding-v1",
        }

    def tearDown(self):
        self.temp.cleanup()

    def _seed_master(self):
        service = SQLiteKnowledgeBaseIngestionService(db_path=self.db_path, **self.deps)
        service.ingest_pdf(self.master_pdf, actor=self.actor)

    def test_partial_update_changes_only_target_subheading_and_keeps_one_document(self):
        self._seed_master()
        conn = connect(self.db_path)
        try:
            before_docs = conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
            before = {
                row["subheading_text"]: row["display_text"]
                for row in conn.execute(
                    """SELECT s.subheading_text, c.display_text
                       FROM chunks c JOIN document_subheadings ds
                         ON ds.document_subheading_id=c.document_subheading_id
                       JOIN subheadings s ON s.subheading_id=ds.subheading_id"""
                )
            }
            self.assertEqual(before_docs, 1)
            self.assertIn("Persyaratan", before)
        finally:
            conn.close()

        self.current_patch = "Tarif terbaru untuk perpanjangan VoA adalah Rp600.000."
        service = SingleMasterDocumentService(db_path=self.db_path, **self.deps)
        result = service.partial_update_pdf(self.patch_pdf, actor=self.actor)
        self.assertTrue(result["success"])
        self.assertEqual(result["mode"], "PARTIAL_UPDATE")

        conn = connect(self.db_path)
        try:
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0], 1)
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM documents WHERE status='ACTIVE'").fetchone()[0], 1)
            rows = conn.execute(
                """SELECT s.subheading_text, c.display_text, c.chunk_id
                   FROM chunks c JOIN document_subheadings ds
                     ON ds.document_subheading_id=c.document_subheading_id
                   JOIN subheadings s ON s.subheading_id=ds.subheading_id"""
            ).fetchall()
            current = {row["subheading_text"]: row["display_text"] for row in rows}
            self.assertEqual(current["Persyaratan"], before["Persyaratan"])
            self.assertEqual(current["Pengertian"], before["Pengertian"])
            self.assertIn("Rp600.000", current["Biaya/Tarif"])
            self.assertEqual(len(rows), 3)
            batch = conn.execute(
                "SELECT operation, status, result_summary FROM ingestion_batches ORDER BY started_at DESC LIMIT 1"
            ).fetchone()
            self.assertEqual(batch["operation"], "UPDATE")
            self.assertEqual(batch["status"], "SUCCEEDED")
            self.assertIn("PARTIAL_UPDATE", batch["result_summary"])
            self.assertEqual(conn.execute("PRAGMA integrity_check").fetchone()[0], "ok")
            self.assertEqual(conn.execute("PRAGMA foreign_key_check").fetchall(), [])
        finally:
            conn.close()

        # A second update replaces only Biaya/Tarif and reuses its existing chunk slot.
        self.current_patch = "Tarif final adalah Rp700.000."
        result2 = service.partial_update_pdf(self.patch_pdf, actor=self.actor)
        conn = connect(self.db_path)
        try:
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0], 1)
            biaya = conn.execute(
                """SELECT c.display_text, c.chunk_id FROM chunks c
                   JOIN document_subheadings ds ON ds.document_subheading_id=c.document_subheading_id
                   JOIN subheadings s ON s.subheading_id=ds.subheading_id
                   WHERE s.subheading_text='Biaya/Tarif'"""
            ).fetchone()
            self.assertIn("Rp700.000", biaya["display_text"])
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0], 3)
            self.assertEqual(conn.execute(
                "SELECT COUNT(*) FROM chunk_embeddings WHERE chunk_id=?", (biaya["chunk_id"],)
            ).fetchone()[0], 1)
            self.assertEqual(conn.execute("PRAGMA integrity_check").fetchone()[0], "ok")
        finally:
            conn.close()


if __name__ == "__main__":
    unittest.main()

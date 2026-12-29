from __future__ import annotations

import sqlite3
import tempfile
import unittest
from pathlib import Path

from .consolidate_single_master import build_plan, consolidate
from .knowledge_base_db import initialize_database, connect


class SingleMasterConsolidationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="single_master_merge_test_")
        self.db = Path(self.temp.name) / "knowledge_base.sqlite3"
        initialize_database(self.db)
        now = "2026-12-16T00:00:00+00:00"
        conn = connect(self.db)
        try:
            docs = [
                ("DOC-MASTER", "dataset_sop_kanim.pdf"),
                ("DOC-UPDATE-1", "test update data.pdf"),
                ("DOC-UPDATE-2", "test update data2.pdf"),
            ]
            for doc_id, filename in docs:
                conn.execute(
                    """INSERT INTO documents (
                        document_id, original_filename, stored_filename, file_path,
                        file_sha256, file_size_bytes, mime_type, status,
                        uploaded_by_id, uploaded_by_name, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, 'application/pdf', 'ACTIVE', NULL, 'test', ?, ?)""",
                    (doc_id, filename, filename, str(self.temp.name + '/' + filename), "hash-"+doc_id, 100, now, now),
                )
            conn.execute(
                "INSERT INTO headings (heading_id, heading_text, normalized_text, embedding_input_hash, created_at, updated_at) VALUES (?, ?, ?, NULL, ?, ?)",
                ("HDG-VOA", "PERPANJANGAN VISA ON ARRIVAL (VOA)", "perpanjangan visa on arrival (voa)", now, now),
            )
            # Three consecutive occurrences in the master should collapse into one.
            main_subs = [
                ("SUB-PENGERTIAN", "Pengertian"),
                ("SUB-JANGKA", "Jangka Waktu Pelayanan"),
                ("SUB-PRODUK", "Produk Pelayanan"),
            ]
            for sid, label in main_subs + [("SUB-BIAYA", "Biaya/Tarif"), ("SUB-PROSEDUR", "Sistem Mekanisme dan Prosedur")]:
                conn.execute(
                    "INSERT INTO subheadings (subheading_id, heading_id, subheading_text, normalized_text, embedding_input_hash, created_at, updated_at) VALUES (?, ?, ?, ?, NULL, ?, ?)",
                    (sid, "HDG-VOA", label, label.casefold(), now, now),
                )
            main_dhs = [
                ("DH-1", "DOC-MASTER", 1, 1, 1, 2),
                ("DH-2", "DOC-MASTER", 2, 2, 2, 2),
                ("DH-3", "DOC-MASTER", 3, 3, 3, 4),
            ]
            for dhid, docid, occ, order, pstart, pend in main_dhs:
                conn.execute(
                    "INSERT INTO document_headings VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (dhid, docid, "HDG-VOA", occ, order, pstart, pend, now),
                )
            main_relations = [
                ("DS-1", "DH-1", "SUB-PENGERTIAN", 1, 1, 1, 1),
                ("DS-2", "DH-2", "SUB-JANGKA", 1, 1, 2, 2),
                ("DS-3", "DH-3", "SUB-PRODUK", 1, 1, 3, 3),
            ]
            for dsid, dhid, sid, occ, order, ps, pe in main_relations:
                conn.execute(
                    "INSERT INTO document_subheadings VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (dsid, dhid, sid, "HDG-VOA", occ, order, ps, pe, now),
                )
            # Update source documents have one section each with one chunk.
            child_rows = [
                ("DH-U1", "DOC-UPDATE-1", "DS-U1", "SUB-BIAYA", "CHK-U1", "Biaya update"),
                ("DH-U2", "DOC-UPDATE-2", "DS-U2", "SUB-PROSEDUR", "CHK-U2", "Prosedur update"),
            ]
            for dhid, docid, dsid, sid, chunkid, content in child_rows:
                conn.execute(
                    "INSERT INTO document_headings VALUES (?, ?, ?, 1, 1, 1, 1, ?)",
                    (dhid, docid, "HDG-VOA", now),
                )
                conn.execute(
                    "INSERT INTO document_subheadings VALUES (?, ?, ?, 'HDG-VOA', 1, 1, 1, 1, ?)",
                    (dsid, dhid, sid, now),
                )
                conn.execute(
                    """INSERT INTO chunks (
                        chunk_id, document_subheading_id, chunk_index, total_chunks,
                        display_text, retrieval_text, content_hash, embedding_input_hash,
                        page_start, page_end, created_at, updated_at
                    ) VALUES (?, ?, 1, 1, ?, ?, ?, ?, 1, 1, ?, ?)""",
                    (chunkid, dsid, content, "Dokumen: update\nInformasi:\n"+content,
                     "hash-"+chunkid, "embhash-"+chunkid, now, now),
                )
                conn.execute(
                    """INSERT INTO chunk_embeddings (
                        chunk_id, embedding_model, task_type, vector,
                        vector_dimension, input_hash, created_at
                    ) VALUES (?, 'test-model', '', ?, 2, ?, ?)""",
                    (chunkid, sqlite3.Binary(b'12345678'), "embhash-"+chunkid, now),
                )
            conn.commit()
        finally:
            conn.close()

    def tearDown(self):
        self.temp.cleanup()

    def test_unmatched_source_heading_aborts_without_deleting_source(self):
        conn = connect(self.db)
        try:
            now = "2026-12-16T00:00:00+00:00"
            conn.execute(
                "INSERT INTO headings (heading_id, heading_text, normalized_text, embedding_input_hash, created_at, updated_at) VALUES (?, ?, ?, NULL, ?, ?)",
                ("HDG-UNMAPPED", "HEADING YANG BELUM ADA", "heading yang belum ada", now, now),
            )
            conn.execute(
                "INSERT INTO document_headings VALUES (?, ?, ?, 1, 2, 1, 1, ?)",
                ("DH-UNMAPPED", "DOC-UPDATE-2", "HDG-UNMAPPED", now),
            )
            conn.commit()
        finally:
            conn.close()

        with self.assertRaisesRegex(RuntimeError, "tidak ditemukan pada dokumen induk"):
            build_plan(self.db)

        conn = connect(self.db)
        try:
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0], 3)
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0], 2)
            self.assertEqual(conn.execute("PRAGMA integrity_check").fetchone()[0], "ok")
            self.assertEqual(conn.execute("PRAGMA foreign_key_check").fetchall(), [])
        finally:
            conn.close()

    def test_dry_run_and_consolidation_keep_all_content_and_embeddings(self):
        plan = build_plan(self.db)
        self.assertEqual(plan["total_subheadings_to_move"], 2)
        self.assertEqual(plan["total_chunks_to_move"], 2)
        conn = connect(self.db)
        try:
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0], 3)
        finally:
            conn.close()

        result = consolidate(self.db)
        self.assertTrue(result["success"])
        conn = connect(self.db)
        try:
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0], 1)
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM documents WHERE status='ACTIVE'").fetchone()[0], 1)
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM document_headings WHERE document_id='DOC-MASTER'").fetchone()[0], 1)
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM document_subheadings").fetchone()[0], 5)
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0], 2)
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM chunk_embeddings").fetchone()[0], 2)
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM ingestion_batches WHERE document_id IS NULL").fetchone()[0], 0)
            moved = conn.execute(
                """SELECT ds.page_start, ds.page_end, c.page_start AS chunk_page_start,
                          c.page_end AS chunk_page_end
                   FROM document_subheadings ds JOIN chunks c
                     ON c.document_subheading_id=ds.document_subheading_id
                   WHERE c.chunk_id IN ('CHK-U1','CHK-U2')"""
            ).fetchall()
            self.assertEqual(len(moved), 2)
            self.assertTrue(all(row["page_start"] is None and row["page_end"] is None for row in moved))
            self.assertTrue(all(row["chunk_page_start"] is None and row["chunk_page_end"] is None for row in moved))
            self.assertEqual(conn.execute("PRAGMA integrity_check").fetchone()[0], "ok")
            self.assertEqual(conn.execute("PRAGMA foreign_key_check").fetchall(), [])
        finally:
            conn.close()


if __name__ == "__main__":
    unittest.main()

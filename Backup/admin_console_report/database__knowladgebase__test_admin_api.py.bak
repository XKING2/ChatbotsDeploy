"""Deterministic tests for the SQLite V2 admin API.

The Chunk edit endpoint now creates and stores a replacement embedding before
committing edited text. These tests mock the embedding service so they never
consume Gemini quota or depend on network/API availability.
"""
from __future__ import annotations

import hashlib
import sqlite3
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from flask import Flask
from flask_login import LoginManager, UserMixin

from database.knowladgebase.knowledge_base_db import initialize_database
from database.knowladgebase import admin_api


class _Admin(UserMixin):
    id = 7
    email = "admin@test.local"


class AdminKnowledgeBaseApiTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temp.name) / "knowledge_base.sqlite3"
        initialize_database(self.db_path)
        self._old_db_path = admin_api.DB_PATH
        admin_api.DB_PATH = self.db_path

        conn = sqlite3.connect(self.db_path)
        try:
            conn.execute("PRAGMA foreign_keys=ON")
            conn.execute(
                """INSERT INTO documents (
                    document_id, original_filename, stored_filename, file_path,
                    file_sha256, file_size_bytes, mime_type, status,
                    uploaded_by_id, uploaded_by_name, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                ("DOC-1", "sample.pdf", "sample.pdf", "data/pdf/sample.pdf",
                 None, 100, "application/pdf", "ACTIVE", "7", "admin@test.local",
                 "2026-12-16T00:00:00+00:00", "2026-12-16T00:00:00+00:00"),
            )
            conn.execute(
                """INSERT INTO headings
                   (heading_id, heading_text, normalized_text, created_at, updated_at)
                   VALUES ('HDG-1', 'Layanan KITAS', 'layanan kitas', 'now', 'now')"""
            )
            conn.execute(
                """INSERT INTO document_headings
                   (document_heading_id, document_id, heading_id, occurrence_no,
                    display_order, page_start, page_end, created_at)
                   VALUES ('DOC-HDG-1', 'DOC-1', 'HDG-1', 1, 1, 1, 5, 'now')"""
            )
            conn.execute(
                """INSERT INTO subheadings
                   (subheading_id, heading_id, subheading_text, normalized_text,
                    created_at, updated_at)
                   VALUES ('SUB-1', 'HDG-1', 'Persyaratan', 'persyaratan', 'now', 'now')"""
            )
            conn.execute(
                """INSERT INTO document_subheadings
                   (document_subheading_id, document_heading_id, subheading_id,
                    heading_id, occurrence_no, display_order, page_start, page_end, created_at)
                   VALUES ('DOC-SUB-1', 'DOC-HDG-1', 'SUB-1', 'HDG-1', 1, 1, 2, 3, 'now')"""
            )
            retrieval = (
                "Dokumen: sample.pdf\nKategori: Layanan Imigrasi\n"
                "Heading: Layanan KITAS\nSubheading: Persyaratan\n\n"
                "Informasi:\nSyarat lama."
            )
            raw_hash = hashlib.sha256(retrieval.encode("utf-8")).hexdigest()
            conn.execute(
                """INSERT INTO chunks
                   (chunk_id, document_subheading_id, chunk_index, total_chunks,
                    display_text, retrieval_text, content_hash, embedding_input_hash,
                    page_start, page_end, created_at, updated_at)
                   VALUES (?, ?, 1, 1, ?, ?, ?, ?, 2, 3, 'now', 'now')""",
                ("CHK-1", "DOC-SUB-1", "Syarat lama.", retrieval, raw_hash, raw_hash),
            )
            # Seed a deliberately old-model embedding. The edit must invalidate it
            # and store one new vector for the edited retrieval_text.
            conn.execute(
                """INSERT INTO chunk_embeddings
                   (chunk_id, embedding_model, task_type, vector, vector_dimension,
                    input_hash, created_at)
                   VALUES (?, ?, '', ?, 2, ?, 'now')""",
                ("CHK-1", "legacy-model", sqlite3.Binary(struct.pack("<2f", 0.1, 0.2)), raw_hash),
            )
            conn.commit()
        finally:
            conn.close()

        self.app = Flask(__name__)
        self.app.secret_key = "unit-test-secret"
        login = LoginManager(self.app)
        login.user_loader(lambda _user_id: _Admin())
        self.app.register_blueprint(admin_api.admin_kb_bp)
        self.client = self.app.test_client()
        with self.client.session_transaction() as session:
            session["_user_id"] = "7"
            session["_fresh"] = True

    def tearDown(self):
        admin_api.DB_PATH = self._old_db_path
        self.temp.cleanup()

    def test_summary_and_document_tree(self):
        summary = self.client.get("/admin/api/knowledge-base/summary")
        self.assertEqual(summary.status_code, 200)
        self.assertEqual(summary.json["counts"]["chunks"], 1)
        self.assertEqual(summary.json["counts"]["documents"], 1)

        tree = self.client.get("/admin/api/knowledge-base/documents/DOC-1/tree")
        self.assertEqual(tree.status_code, 200)
        self.assertEqual(tree.json["headings"][0]["heading_text"], "Layanan KITAS")
        self.assertEqual(tree.json["headings"][0]["subheadings"][0]["chunk_count"], 1)

    def test_update_chunk_replaces_old_embedding_and_writes_audit(self):
        new_vector = struct.pack("<3f", 0.25, -0.5, 0.75)
        with (
            patch.object(admin_api, "_get_active_embedding_model", return_value="test-embedding-v1"),
            patch.object(
                admin_api,
                "_create_embedding_vector",
                return_value=("test-embedding-v1", "", new_vector, 3),
            ) as create_vector,
        ):
            response = self.client.put(
                "/admin/api/knowledge-base/chunks/CHK-1",
                json={"display_text": "Syarat terbaru."},
            )

        self.assertEqual(response.status_code, 200, response.json)
        self.assertEqual(response.json["invalidated_embeddings"], 1)
        self.assertTrue(response.json["embedding_created"])
        self.assertEqual(response.json["embedding_model"], "test-embedding-v1")
        self.assertEqual(response.json["vector_dimension"], 3)
        create_vector.assert_called_once()

        conn = sqlite3.connect(self.db_path)
        try:
            chunk = conn.execute(
                "SELECT display_text, retrieval_text, embedding_input_hash "
                "FROM chunks WHERE chunk_id='CHK-1'"
            ).fetchone()
            embeddings = conn.execute(
                """SELECT embedding_model, task_type, vector, vector_dimension, input_hash
                   FROM chunk_embeddings WHERE chunk_id='CHK-1'"""
            ).fetchall()
            chunk_audit_count = conn.execute(
                "SELECT COUNT(*) FROM audit_logs WHERE entity_type='chunks' AND entity_id='CHK-1'"
            ).fetchone()[0]
            vector_audit = conn.execute(
                """SELECT action, entity_id FROM audit_logs
                   WHERE entity_type='chunk_embeddings' AND entity_id LIKE 'CHK-1::%'
                   ORDER BY audit_id"""
            ).fetchall()

            self.assertEqual(chunk[0], "Syarat terbaru.")
            self.assertTrue(chunk[1].endswith("Informasi:\nSyarat terbaru."))
            expected_hash = hashlib.sha256(chunk[1].encode("utf-8")).hexdigest()
            self.assertEqual(chunk[2], expected_hash)

            # Correct new behavior: old vector removed, current vector inserted.
            self.assertEqual(len(embeddings), 1)
            self.assertEqual(embeddings[0][0], "test-embedding-v1")
            self.assertEqual(embeddings[0][1], "")
            self.assertEqual(embeddings[0][2], new_vector)
            self.assertEqual(embeddings[0][3], 3)
            self.assertEqual(embeddings[0][4], expected_hash)

            self.assertEqual(chunk_audit_count, 1)
            actions = [(row[0], row[1]) for row in vector_audit]
            self.assertIn(("DELETE", "CHK-1::legacy-model::"), actions)
            self.assertIn(("CREATE", "CHK-1::test-embedding-v1::"), actions)
        finally:
            conn.close()

    def test_embedding_failure_keeps_old_chunk_and_embedding(self):
        with (
            patch.object(admin_api, "_get_active_embedding_model", return_value="test-embedding-v1"),
            patch.object(
                admin_api,
                "_create_embedding_vector",
                side_effect=RuntimeError("simulated embedding failure"),
            ),
        ):
            response = self.client.put(
                "/admin/api/knowledge-base/chunks/CHK-1",
                json={"display_text": "Teks yang gagal disimpan."},
            )

        self.assertEqual(response.status_code, 503)
        conn = sqlite3.connect(self.db_path)
        try:
            display_text = conn.execute(
                "SELECT display_text FROM chunks WHERE chunk_id='CHK-1'"
            ).fetchone()[0]
            old_embedding = conn.execute(
                """SELECT COUNT(*) FROM chunk_embeddings
                   WHERE chunk_id='CHK-1' AND embedding_model='legacy-model'"""
            ).fetchone()[0]
            self.assertEqual(display_text, "Syarat lama.")
            self.assertEqual(old_embedding, 1)
        finally:
            conn.close()

    def test_empty_chunk_update_is_rejected(self):
        response = self.client.put(
            "/admin/api/knowledge-base/chunks/CHK-1",
            json={"display_text": "   "},
        )
        self.assertEqual(response.status_code, 400)


if __name__ == "__main__":
    unittest.main(verbosity=2)

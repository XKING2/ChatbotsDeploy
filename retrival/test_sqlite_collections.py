from __future__ import annotations

import struct
import tempfile
import unittest
from pathlib import Path

from database.knowladgebase.knowledge_base_db import connect, initialize_database, utc_now
from retrival.sqlite_collections import SQLiteChunkCollection, SQLiteHeadingCollection


MODEL = "test-embedding-model"


def blob(vector):
    return struct.pack(f"<{len(vector)}f", *vector)


class SQLiteCollectionsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temp.name) / "knowledge_base.sqlite3"
        initialize_database(self.db_path)
        self.conn = connect(self.db_path)
        now = utc_now()

        self.conn.execute(
            """INSERT INTO documents (
                document_id, original_filename, stored_filename, file_path,
                file_sha256, file_size_bytes, mime_type, status,
                uploaded_by_id, uploaded_by_name, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            ("DOC1", "master.pdf", "master.pdf", "master.pdf", "sha", 10,
             "application/pdf", "ACTIVE", None, "test", now, now),
        )

        self._add_heading("H1", "Layanan A", "DH1", 1, "S1", "Biaya/Tarif", "DS1", 1)
        self._add_heading("H2", "Layanan B", "DH2", 2, "S2", "Persyaratan", "DS2", 2)
        self._add_chunk("C1", "DS1", "retrieval text biaya", [1.0, 0.0, 0.0], "hash-c1")
        self._add_chunk("C2", "DS2", "retrieval text syarat", [0.0, 1.0, 0.0], "hash-c2", input_hash="stale-c2")
        # C2 has a valid legacy vector but its active-model vector has a stale hash.
        # Because C1 has an active-model vector, the snapshot must not fall back to
        # a legacy vector for C2: one collection snapshot must use one model only.
        self.conn.execute(
            """INSERT INTO chunk_embeddings (
                chunk_id, embedding_model, task_type, vector,
                vector_dimension, input_hash, created_at
            ) VALUES ('C2', 'LEGACY_CHROMA_UNVERIFIED', '', ?, 3, 'hash-c2', ?)""",
            (blob([0.0, 1.0, 0.0]), now),
        )
        self.conn.commit()

    def tearDown(self):
        self.conn.close()
        self.temp.cleanup()

    def _add_heading(self, hid, heading, dhid, order, sid, subheading, dsid, page):
        now = utc_now()
        h_hash = f"hash-{hid}"
        s_hash = f"hash-{sid}"
        self.conn.execute(
            """INSERT INTO headings (
                heading_id, heading_text, normalized_text, embedding_input_hash,
                created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?)""",
            (hid, heading, heading.casefold(), h_hash, now, now),
        )
        self.conn.execute(
            """INSERT INTO document_headings (
                document_heading_id, document_id, heading_id, occurrence_no,
                display_order, page_start, page_end, created_at
            ) VALUES (?, 'DOC1', ?, 1, ?, ?, ?, ?)""",
            (dhid, hid, order, page, page, now),
        )
        self.conn.execute(
            """INSERT INTO subheadings (
                subheading_id, heading_id, subheading_text, normalized_text,
                embedding_input_hash, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (sid, hid, subheading, subheading.casefold(), s_hash, now, now),
        )
        self.conn.execute(
            """INSERT INTO document_subheadings (
                document_subheading_id, document_heading_id, subheading_id,
                heading_id, occurrence_no, display_order, page_start, page_end,
                created_at
            ) VALUES (?, ?, ?, ?, 1, 1, ?, ?, ?)""",
            (dsid, dhid, sid, hid, page, page, now),
        )
        self.conn.execute(
            """INSERT INTO heading_embeddings (
                heading_id, embedding_model, task_type, vector,
                vector_dimension, input_hash, created_at
            ) VALUES (?, ?, '', ?, 3, ?, ?)""",
            (hid, MODEL, blob([1.0, 0.0, 0.0]), h_hash, now),
        )
        self.conn.execute(
            """INSERT INTO subheading_embeddings (
                subheading_id, embedding_model, task_type, vector,
                vector_dimension, input_hash, created_at
            ) VALUES (?, ?, '', ?, 3, ?, ?)""",
            (sid, MODEL, blob([1.0, 0.0, 0.0]), s_hash, now),
        )
        if hid == "H1":
            self.conn.execute(
                """INSERT INTO aliases (
                    alias_id, alias_scope, heading_id, subheading_id,
                    alias_text, normalized_text, embedding_input_hash,
                    created_at, updated_at
                ) VALUES ('A1', 'HEADING', 'H1', NULL, 'VoA', 'voa', 'hash-A1', ?, ?)""",
                (now, now),
            )
            self.conn.execute(
                """INSERT INTO alias_embeddings (
                    alias_id, embedding_model, task_type, vector,
                    vector_dimension, input_hash, created_at
                ) VALUES ('A1', ?, '', ?, 3, 'hash-A1', ?)""",
                (MODEL, blob([1.0, 0.0, 0.0]), now),
            )

    def _add_chunk(self, chunk_id, dsid, text, vector, content_hash, input_hash=None, chunk_index=1, total_chunks=1):
        now = utc_now()
        current_hash = input_hash or content_hash
        self.conn.execute(
            """INSERT INTO chunks (
                chunk_id, document_subheading_id, chunk_index, total_chunks,
                display_text, retrieval_text, content_hash, embedding_input_hash,
                page_start, page_end, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1, 1, ?, ?)""",
            (chunk_id, dsid, chunk_index, total_chunks, text, text, content_hash, content_hash, now, now),
        )
        # A stale input_hash must not be exposed to semantic search.
        self.conn.execute(
            """INSERT INTO chunk_embeddings (
                chunk_id, embedding_model, task_type, vector,
                vector_dimension, input_hash, created_at
            ) VALUES (?, ?, '', ?, 3, ?, ?)""",
            (chunk_id, MODEL, blob(vector), current_hash, now),
        )

    def test_metadata_collection_exposes_heading_alias_and_subheading_vectors(self):
        collection = SQLiteHeadingCollection(self.db_path, embedding_model=MODEL, include_legacy=False)
        data = collection.get(include=["documents", "metadatas", "embeddings"])
        record_types = [metadata["type"] for metadata in data["metadatas"]]
        self.assertIn("heading", record_types)
        self.assertIn("alias", record_types)
        self.assertIn("subheading", record_types)
        self.assertEqual(len(data["ids"]), len(data["embeddings"]))
        self.assertTrue(all(vector is not None for vector in data["embeddings"]))

    def test_chunk_query_ranks_by_cosine_and_respects_heading_filter(self):
        collection = SQLiteChunkCollection(self.db_path, embedding_model=MODEL, include_legacy=True)
        self.assertEqual(collection.count(), 1)  # C2 legacy vector is deliberately not mixed in.
        self.assertEqual(collection.diagnostics()["embedding_models"], [MODEL])
        self.assertEqual(collection.diagnostics()["selected_embedding_model"], MODEL)
        response = collection.query(
            query_embeddings=[[1.0, 0.0, 0.0]],
            n_results=10,
            where={"heading_id": "H1"},
            include=["documents", "metadatas", "distances"],
        )
        self.assertEqual(response["ids"][0], ["C1"])
        self.assertAlmostEqual(response["distances"][0][0], 0.0, places=6)

    def test_cache_refreshes_after_committed_admin_style_write(self):
        collection = SQLiteChunkCollection(self.db_path, embedding_model=MODEL, include_legacy=False)
        self.assertEqual(collection.count(), 1)
        self._add_chunk("C3", "DS1", "new biaya content", [0.9, 0.1, 0.0], "hash-c3", chunk_index=2, total_chunks=2)
        self.conn.commit()
        self.assertTrue(collection.refresh_if_changed())
        self.assertEqual(collection.count(), 2)

    def test_dimension_mismatch_fails_explicitly(self):
        collection = SQLiteChunkCollection(self.db_path, embedding_model=MODEL, include_legacy=False)
        with self.assertRaisesRegex(ValueError, "Dimensi query embedding tidak cocok"):
            collection.query(query_embeddings=[[1.0, 0.0]], n_results=3)

    def test_multiple_active_documents_are_rejected(self):
        now = utc_now()
        self.conn.execute(
            """INSERT INTO documents (
                document_id, original_filename, stored_filename, file_path,
                file_sha256, file_size_bytes, mime_type, status,
                uploaded_by_id, uploaded_by_name, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            ("DOC2", "second.pdf", "second.pdf", "second.pdf", "sha2", 10,
             "application/pdf", "ACTIVE", None, "test", now, now),
        )
        self.conn.commit()
        collection = SQLiteChunkCollection(self.db_path, embedding_model=MODEL, include_legacy=False)
        with self.assertRaisesRegex(RuntimeError, "satu dokumen induk aktif"):
            collection.count()


if __name__ == "__main__":
    unittest.main(verbosity=2)

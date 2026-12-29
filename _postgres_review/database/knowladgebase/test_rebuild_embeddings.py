from __future__ import annotations

import hashlib
import struct
import tempfile
import unittest
from pathlib import Path

from database.heading_builder import build_heading_embedding_text, build_subheading_embedding_text
from database.heading_prompt import build_heading_description, build_heading_examples
from database.knowladgebase.knowledge_base_db import connect, initialize_database, utc_now
from database.knowladgebase.rebuild_embeddings import (
    discover_missing_jobs,
    save_vector_batch,
)


MODEL = "models/gemini-embedding-2"


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class RebuildEmbeddingsTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temp_dir.name) / "knowledge_base.sqlite3"
        initialize_database(self.db_path)
        self._seed_database()

    def tearDown(self):
        self.temp_dir.cleanup()

    def _seed_database(self):
        now = utc_now()
        heading = "PEMBUATAN PASPOR"
        subheading = "Persyaratan"
        heading_alias = "Paspor Baru"
        subheading_alias = "Dokumen Persyaratan"

        heading_input = build_heading_embedding_text(
            heading=heading,
            aliases=[heading_alias],
            subheadings=[subheading],
        )
        description = build_heading_description(subheading, heading)
        examples = build_heading_examples(subheading, heading)
        subheading_input = build_subheading_embedding_text(
            heading=heading,
            subheading=subheading,
            description=description,
            examples=examples,
        )
        alias_heading_input = f"Layanan:\n{heading}\n\nNama lain:\n{heading_alias}"
        alias_subheading_input = (
            f"Layanan:\n{heading}\n\n"
            f"Subheading:\n{subheading}\n\n"
            f"Alias subheading:\n{subheading_alias}"
        )
        retrieval_text = "Dokumen: SOP\nKategori: Layanan Imigrasi\nHeading: PEMBUATAN PASPOR\nSubheading: Persyaratan\n\nInformasi:\nKTP dan Kartu Keluarga."

        conn = connect(self.db_path)
        try:
            conn.execute(
                """INSERT INTO documents (
                       document_id, original_filename, stored_filename, file_path,
                       status, created_at, updated_at
                   ) VALUES (?, ?, ?, ?, 'ACTIVE', ?, ?)""",
                ("DOC1", "sop.pdf", "sop.pdf", "sop.pdf", now, now),
            )
            conn.execute(
                """INSERT INTO headings (
                       heading_id, heading_text, normalized_text,
                       embedding_input_hash, created_at, updated_at
                   ) VALUES (?, ?, ?, ?, ?, ?)""",
                ("H001", heading, "pembuatan paspor", _hash(heading_input), now, now),
            )
            conn.execute(
                """INSERT INTO document_headings (
                       document_heading_id, document_id, heading_id,
                       occurrence_no, display_order, created_at
                   ) VALUES (?, ?, ?, 1, 1, ?)""",
                ("DH001", "DOC1", "H001", now),
            )
            conn.execute(
                """INSERT INTO subheadings (
                       subheading_id, heading_id, subheading_text, normalized_text,
                       embedding_input_hash, created_at, updated_at
                   ) VALUES (?, ?, ?, ?, ?, ?, ?)""",
                ("S001", "H001", subheading, "persyaratan", _hash(subheading_input), now, now),
            )
            conn.execute(
                """INSERT INTO document_subheadings (
                       document_subheading_id, document_heading_id, subheading_id,
                       heading_id, occurrence_no, display_order, created_at
                   ) VALUES (?, ?, ?, ?, 1, 1, ?)""",
                ("DS001", "DH001", "S001", "H001", now),
            )
            conn.execute(
                """INSERT INTO chunks (
                       chunk_id, document_subheading_id, chunk_index, total_chunks,
                       display_text, retrieval_text, content_hash, embedding_input_hash,
                       created_at, updated_at
                   ) VALUES (?, ?, 1, 1, ?, ?, ?, ?, ?, ?)""",
                (
                    "C001", "DS001", "KTP dan Kartu Keluarga.", retrieval_text,
                    _hash("KTP dan Kartu Keluarga."), _hash(retrieval_text), now, now,
                ),
            )
            conn.execute(
                """INSERT INTO aliases (
                       alias_id, alias_scope, heading_id, subheading_id,
                       alias_text, normalized_text, embedding_input_hash,
                       created_at, updated_at
                   ) VALUES (?, 'HEADING', ?, NULL, ?, ?, ?, ?, ?)""",
                ("A001", "H001", heading_alias, "paspor baru", _hash(alias_heading_input), now, now),
            )
            conn.execute(
                """INSERT INTO aliases (
                       alias_id, alias_scope, heading_id, subheading_id,
                       alias_text, normalized_text, embedding_input_hash,
                       created_at, updated_at
                   ) VALUES (?, 'SUBHEADING', ?, ?, ?, ?, ?, ?, ?)""",
                (
                    "A002", "H001", "S001", subheading_alias, "dokumen persyaratan",
                    _hash(alias_subheading_input), now, now,
                ),
            )
            conn.commit()
        finally:
            conn.close()

    def test_discovers_missing_chunk_and_metadata_vectors(self):
        conn = connect(self.db_path)
        try:
            jobs = discover_missing_jobs(conn, model=MODEL)
        finally:
            conn.close()

        counts = {}
        for job in jobs:
            counts[job["entity_type"]] = counts.get(job["entity_type"], 0) + 1

        self.assertEqual(len(jobs), 5)
        self.assertEqual(counts, {
            "CHUNK": 1,
            "HEADING": 1,
            "SUBHEADING": 1,
            "ALIAS": 2,
        })

    def test_reuses_valid_current_model_vector(self):
        conn = connect(self.db_path)
        try:
            heading = conn.execute(
                "SELECT embedding_input_hash FROM headings WHERE heading_id='H001'"
            ).fetchone()
            conn.execute(
                """INSERT INTO heading_embeddings (
                       heading_id, embedding_model, task_type, vector,
                       vector_dimension, input_hash, created_at
                   ) VALUES (?, ?, '', ?, 2, ?, ?)""",
                ("H001", MODEL, struct.pack("<2f", 0.25, -0.5), heading["embedding_input_hash"], utc_now()),
            )
            conn.commit()
            jobs = discover_missing_jobs(conn, model=MODEL)
        finally:
            conn.close()

        self.assertNotIn(
            ("HEADING", "H001"),
            {(job["entity_type"], job["entity_id"]) for job in jobs},
        )
        self.assertEqual(len(jobs), 4)

    def test_hash_mismatch_aborts_before_any_embedding_write(self):
        conn = connect(self.db_path)
        try:
            conn.execute(
                "UPDATE chunks SET embedding_input_hash='stale-hash' WHERE chunk_id='C001'"
            )
            conn.commit()
            with self.assertRaisesRegex(RuntimeError, "Hash input CHUNK C001 tidak cocok"):
                discover_missing_jobs(conn, model=MODEL)
            self.assertEqual(
                conn.execute("SELECT COUNT(*) FROM chunk_embeddings").fetchone()[0],
                0,
            )
        finally:
            conn.close()

    def test_saves_vector_and_audit_record(self):
        conn = connect(self.db_path)
        try:
            jobs = discover_missing_jobs(conn, model=MODEL, target="chunk")
        finally:
            conn.close()

        saved, changed = save_vector_batch(
            self.db_path,
            jobs=jobs,
            vectors=[[0.25, -0.5]],
            model=MODEL,
        )
        self.assertEqual((saved, changed), (1, 0))

        conn = connect(self.db_path)
        try:
            row = conn.execute(
                """SELECT embedding_model, vector_dimension, input_hash
                   FROM chunk_embeddings WHERE chunk_id='C001'"""
            ).fetchone()
            self.assertEqual(row["embedding_model"], MODEL)
            self.assertEqual(row["vector_dimension"], 2)
            self.assertEqual(
                conn.execute(
                    "SELECT COUNT(*) FROM audit_logs WHERE entity_type='chunk_embeddings'"
                ).fetchone()[0],
                1,
            )
        finally:
            conn.close()


if __name__ == "__main__":
    unittest.main()

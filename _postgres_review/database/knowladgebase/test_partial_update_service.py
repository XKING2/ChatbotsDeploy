"""Regression tests for SQLite single-master partial PDF updates.

The test uses temporary files, a temporary SQLite database, and stubbed parser,
alias generators, and embeddings. It never calls Gemini or modifies production data.
"""
from __future__ import annotations

import hashlib
import tempfile
import unittest
from pathlib import Path

from database.knowladgebase.knowledge_base_db import connect
from database.knowladgebase.knowledge_base_repository import AuditActor
from database.knowladgebase.single_master_service import SingleMasterDocumentService


def _blocks(subheading: str, content: str) -> list[dict[str, object]]:
    return [
        {"page": 1, "text": "Heading: Izin Tinggal Terbatas"},
        {"page": 1, "text": f"Sub Heading: {subheading}"},
        {"page": 1, "text": f"Content: {content}"},
    ]


class PartialUpdateAliasDisplayOrderTests(unittest.TestCase):
    def test_partial_update_saves_new_subheading_alias_and_preserves_other_section(self):
        with tempfile.TemporaryDirectory(prefix="kb_partial_alias_test_") as temp:
            root = Path(temp)
            db_path = root / "knowledge_base_test.sqlite3"
            master_pdf = root / "dataset_sop_kanim.pdf"
            update_pdf = root / "new_izin_bekerja_paruh_waktu.pdf"
            master_pdf.write_bytes(b"temporary master PDF fixture")
            update_pdf.write_bytes(b"temporary partial update PDF fixture")

            parsed_by_name = {
                master_pdf.name: _blocks(
                    "Persyaratan",
                    "Persyaratan awal izin tinggal terbatas yang harus disiapkan pemohon.",
                ),
                update_pdf.name: _blocks(
                    "Izin Bekerja Paruh Waktu",
                    "Ketentuan izin bekerja paruh waktu bagi pemegang izin tinggal.",
                ),
            }

            def parser_fn(path: str):
                name = Path(path).name
                if name not in parsed_by_name:
                    raise AssertionError(f"Fixture parser tidak mengenali file: {name}")
                return [dict(block) for block in parsed_by_name[name]]

            def embedding_fn(texts, *, batch_size=20, task_type=None):
                vectors = []
                for value in texts:
                    digest = hashlib.sha256(value.encode("utf-8")).digest()
                    vectors.append([
                        (digest[0] + 1) / 256.0,
                        (digest[1] + 1) / 256.0,
                        (digest[2] + 1) / 256.0,
                        0.25,
                    ])
                return vectors

            def heading_alias_fn(names):
                return {
                    name: [f"nama lain {name.casefold()}"]
                    for name in names
                }

            def subheading_alias_fn(items):
                return {
                    f"{item['heading_id']}::{item['subheading_id']}": [
                        f"alias {item['subheading'].casefold()}"
                    ]
                    for item in items
                }

            service = SingleMasterDocumentService(
                db_path,
                parser_fn=parser_fn,
                preprocess_fn=lambda blocks: blocks,
                embedding_fn=embedding_fn,
                heading_alias_fn=heading_alias_fn,
                subheading_alias_fn=subheading_alias_fn,
                embedding_model="test-embedding-model",
                master_filename="dataset_sop_kanim.pdf",
            )
            actor = AuditActor(
                name="Admin Partial Update Test",
                actor_type="ADMIN",
                actor_id=77,
            )

            master_result = service.ingest_pdf(master_pdf, actor=actor)
            self.assertTrue(master_result["success"])

            conn = connect(db_path)
            try:
                old_chunk = conn.execute(
                    "SELECT chunk_id FROM chunks WHERE display_text LIKE '%Persyaratan awal%'"
                ).fetchone()
                self.assertIsNotNone(old_chunk)
                original_chunk_id = old_chunk["chunk_id"]
            finally:
                conn.close()

            result = service.partial_update_pdf(update_pdf, actor=actor)
            self.assertTrue(result["success"])
            self.assertEqual(result["mode"], "PARTIAL_UPDATE")

            conn = connect(db_path)
            try:
                self.assertEqual(
                    conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0],
                    1,
                    "Partial update tidak boleh membuat dokumen induk baru.",
                )
                self.assertEqual(
                    conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0],
                    2,
                    "Chunk lama harus dipertahankan dan chunk target baru harus ditambahkan.",
                )

                new_aliases = conn.execute(
                    """SELECT a.alias_text, a.display_order
                       FROM aliases AS a
                       JOIN subheadings AS s ON s.subheading_id = a.subheading_id
                       WHERE a.alias_scope='SUBHEADING'
                         AND s.subheading_text='Izin Bekerja Paruh Waktu'
                       ORDER BY a.display_order, a.alias_id"""
                ).fetchall()
                self.assertEqual(len(new_aliases), 1)
                self.assertEqual(new_aliases[0]["display_order"], 1)
                self.assertEqual(
                    new_aliases[0]["alias_text"],
                    "alias izin bekerja paruh waktu",
                )

                preserved_chunk = conn.execute(
                    "SELECT chunk_id FROM chunks WHERE display_text LIKE '%Persyaratan awal%'"
                ).fetchone()
                self.assertIsNotNone(preserved_chunk)
                self.assertEqual(preserved_chunk["chunk_id"], original_chunk_id)

                self.assertEqual(conn.execute("PRAGMA integrity_check").fetchone()[0], "ok")
                self.assertEqual(conn.execute("PRAGMA foreign_key_check").fetchall(), [])
            finally:
                conn.close()


if __name__ == "__main__":
    unittest.main()

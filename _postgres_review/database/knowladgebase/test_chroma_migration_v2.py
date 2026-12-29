"""Focused tests for Chroma -> SQLite V2 migration mapping.

Run after copying the patch into the project:
  python -m unittest database.knowladgebase.test_chroma_migration_v2 -v
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

import numpy as np

from database.knowladgebase.migrate_chroma_to_sqlite_v2 import (
    FILES,
    _sha256_file,
    import_into_sqlite,
)


class ChromaMigrationV2Tests(unittest.TestCase):
    def _write_export(self, export_dir: Path) -> None:
        export_dir.mkdir(parents=True, exist_ok=True)
        source_ids = ("src_pdf_a", "src_pdf_b")
        heading_id = "head_voa"
        subheading_id = "sub_voa_fee"
        heading_text = "Visa on Arrival (VOA)"
        subheading_text = "Biaya / Tarif"
        document_name = "Knowledge Base Kantor Imigrasi"
        category = "Layanan Imigrasi"

        chunk_rows = []
        chunk_vectors = []
        for index, source_id in enumerate(source_ids, start=1):
            source_file = f"Dataset_{index}.pdf"
            retrieval_text = (
                f"Dokumen: {document_name}\nKategori: {category}\n"
                f"Heading: {heading_text}\nSubheading: {subheading_text}\n\n"
                f"Informasi:\nBiaya layanan VOA adalah Rp500.000."
            )
            chunk_id = f"{source_id}::{subheading_id}_o1_c1"
            chunk_rows.append({
                "id": chunk_id,
                "document": retrieval_text,
                "metadata": {
                    "type": "chunk",
                    "source_id": source_id,
                    "source_file": source_file,
                    "document": document_name,
                    "category": category,
                    "section_id": 1,
                    "heading_id": heading_id,
                    "heading": heading_text,
                    "subheading_id": subheading_id,
                    "subheading": subheading_text,
                    "subheading_occurrence": 1,
                    "content_chunk_id": chunk_id,
                    "content_hash": hashlib.sha256(retrieval_text.encode()).hexdigest(),
                    "page_start": index + 1,
                    "page_end": index + 1,
                    "chunk_index": 1,
                    "total_chunks": 1,
                },
            })
            chunk_vectors.append([0.1 * index, 0.2, 0.3])

        metadata_rows = [
            {
                "id": heading_id,
                "document": "Layanan:\n" + heading_text + "\nNama lain:\nVOA",
                "metadata": {
                    "type": "heading", "heading_id": heading_id,
                    "heading": heading_text, "content_hash": "heading-hash",
                },
            },
            {
                "id": subheading_id,
                "document": "Heading: " + heading_text + "\nSubheading: " + subheading_text,
                "metadata": {
                    "type": "subheading", "heading_id": heading_id,
                    "heading": heading_text, "subheading_id": subheading_id,
                    "subheading": subheading_text, "content_hash": "subheading-hash",
                },
            },
            {
                "id": "head_voa::alias::abc123",
                "document": "Layanan:\n" + heading_text + "\n\nNama lain:\nVOA",
                "metadata": {
                    "type": "alias", "heading_id": heading_id,
                    "alias_id": "head_voa::alias::abc123", "alias": "VOA",
                    "alias_scope": "heading", "heading": heading_text,
                },
            },
        ]
        metadata_vectors = [[0.4, 0.5, 0.6], [0.3, 0.4, 0.5], [0.2, 0.4, 0.6]]

        (export_dir / FILES["chunks_jsonl"]).write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in chunk_rows),
            encoding="utf-8",
        )
        np.save(export_dir / FILES["chunks_vectors"], np.asarray(chunk_vectors, dtype="<f4"), allow_pickle=False)
        (export_dir / FILES["metadata_jsonl"]).write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in metadata_rows),
            encoding="utf-8",
        )
        np.save(export_dir / FILES["metadata_vectors"], np.asarray(metadata_vectors, dtype="<f4"), allow_pickle=False)

        files = {}
        for filename in FILES.values():
            path = export_dir / filename
            files[filename] = {"size_bytes": path.stat().st_size, "sha256": _sha256_file(path)}
        (export_dir / "export_manifest.json").write_text(json.dumps({
            "export_version": 1,
            "generation": "test-generation",
            "counts": {"chunks": len(chunk_rows), "metadata": len(metadata_rows)},
            "dimensions": {"chunks": 3, "metadata": 3},
            "files": files,
        }, indent=2), encoding="utf-8")

    def test_shared_heading_does_not_mix_pdf_chunks(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            export_dir = root / "export"
            db_path = root / "knowledge_base.sqlite3"
            self._write_export(export_dir)

            report = import_into_sqlite(
                export_dir, db_path,
                embedding_model="LEGACY_CHROMA_UNVERIFIED",
            )

            self.assertEqual(report["actual_counts"]["documents"], 2)
            self.assertEqual(report["actual_counts"]["headings"], 1)
            self.assertEqual(report["actual_counts"]["subheadings"], 1)
            self.assertEqual(report["actual_counts"]["document_headings"], 2)
            self.assertEqual(report["actual_counts"]["document_subheadings"], 2)
            self.assertEqual(report["actual_counts"]["chunks"], 2)
            self.assertEqual(report["actual_counts"]["chunk_embeddings"], 2)
            self.assertEqual(report["actual_counts"]["aliases"], 1)
            self.assertEqual(report["integrity_check"], "ok")
            self.assertEqual(report["foreign_key_errors"], 0)

            with closing(sqlite3.connect(db_path)) as conn:
                per_doc = conn.execute(
                    """SELECT dh.document_id, COUNT(c.chunk_id)
                       FROM document_headings dh
                       JOIN document_subheadings ds ON ds.document_heading_id = dh.document_heading_id
                       JOIN chunks c ON c.document_subheading_id = ds.document_subheading_id
                       GROUP BY dh.document_id ORDER BY dh.document_id"""
                ).fetchall()
                self.assertEqual(len(per_doc), 2)
                self.assertEqual([row[1] for row in per_doc], [1, 1])

    def test_existing_nonempty_database_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            export_dir = root / "export"
            db_path = root / "knowledge_base.sqlite3"
            self._write_export(export_dir)
            from database.knowladgebase.knowledge_base_db import initialize_database
            initialize_database(db_path)
            with closing(sqlite3.connect(db_path)) as conn:
                conn.execute(
                    "INSERT INTO documents (document_id, original_filename, stored_filename, file_path, status, uploaded_by_name, created_at, updated_at) VALUES ('existing', 'existing.pdf', 'existing.pdf', 'existing.pdf', 'ACTIVE', 'test', 'now', 'now')"
                )
                conn.commit()
            with self.assertRaisesRegex(RuntimeError, "sudah berisi data"):
                import_into_sqlite(export_dir, db_path)


if __name__ == "__main__":
    unittest.main()

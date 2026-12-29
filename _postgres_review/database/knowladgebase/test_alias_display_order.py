"""Regression tests for persistent alias ordering in Knowledge Base schema V3."""
from __future__ import annotations

import sqlite3
import tempfile
import unittest
from pathlib import Path

from database.hashing import compute_hash
from database.heading_builder import build_heading_embedding_text
from .knowledge_base_db import (
    MIGRATION_V2_SQL,
    SCHEMA_SQL,
    SCHEMA_VERSION,
    connect,
    initialize_database,
)


class AliasDisplayOrderMigrationTests(unittest.TestCase):
    def _create_v2_database(self, db_path: Path) -> tuple[str, list[str], list[str]]:
        conn = connect(db_path)
        try:
            conn.executescript(SCHEMA_SQL)
            conn.execute("PRAGMA user_version = 1")
            conn.commit()
            conn.executescript(
                "BEGIN IMMEDIATE;\n"
                + MIGRATION_V2_SQL
                + "\nPRAGMA user_version = 2;\nCOMMIT;"
            )

            heading_id = "head_test_alias_order"
            subheading_id = "sub_test_alias_order"
            heading_text = "PERPANJANGAN IZIN TINGGAL KUNJUNGAN"
            heading_aliases = [
                "perpanjang ITK",
                "extend visit visa",
                "perpanjang visa kunjungan",
            ]
            subheading_aliases = ["visit permit meaning", "pengertian ITK"]
            subheading_names = ["Pengertian", "Persyaratan"]
            expected_hash = compute_hash(
                build_heading_embedding_text(
                    heading_text,
                    aliases=heading_aliases,
                    subheadings=subheading_names,
                )
            )
            now = "2026-12-20T00:00:00+00:00"

            conn.execute(
                """INSERT INTO headings (
                       heading_id, heading_text, normalized_text,
                       created_at, updated_at, embedding_input_hash
                   ) VALUES (?, ?, ?, ?, ?, ?)""",
                (
                    heading_id, heading_text, heading_text.casefold(),
                    now, now, expected_hash,
                ),
            )
            conn.execute(
                """INSERT INTO subheadings (
                       subheading_id, heading_id, subheading_text, normalized_text,
                       created_at, updated_at, embedding_input_hash
                   ) VALUES (?, ?, ?, ?, ?, ?, NULL)""",
                (
                    subheading_id, heading_id, "Pengertian",
                    "pengertian", now, now,
                ),
            )

            # Interleave inserts to prove that order is partitioned by alias parent.
            aliases_to_insert = [
                ("head-1", "HEADING", None, heading_aliases[0]),
                ("sub-1", "SUBHEADING", subheading_id, subheading_aliases[0]),
                ("head-2", "HEADING", None, heading_aliases[1]),
                ("sub-2", "SUBHEADING", subheading_id, subheading_aliases[1]),
                ("head-3", "HEADING", None, heading_aliases[2]),
            ]
            for alias_id, scope, parent_subheading_id, alias_text in aliases_to_insert:
                conn.execute(
                    """INSERT INTO aliases (
                           alias_id, alias_scope, heading_id, subheading_id,
                           alias_text, normalized_text, embedding_input_hash,
                           created_at, updated_at
                       ) VALUES (?, ?, ?, ?, ?, ?, NULL, ?, ?)""",
                    (
                        alias_id, scope, heading_id, parent_subheading_id,
                        alias_text, alias_text.casefold(), now, now,
                    ),
                )
            conn.commit()
            return expected_hash, heading_aliases, subheading_aliases
        finally:
            conn.close()

    def test_migration_preserves_alias_order_and_creates_backup(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            db_path = Path(temporary_directory) / "knowledge_base.sqlite3"
            expected_hash, heading_aliases, subheading_aliases = self._create_v2_database(db_path)

            initialize_database(db_path)

            conn = connect(db_path)
            try:
                self.assertEqual(
                    int(conn.execute("PRAGMA user_version").fetchone()[0]),
                    SCHEMA_VERSION,
                )

                heading_rows = conn.execute(
                    """SELECT alias_text, display_order FROM aliases
                       WHERE heading_id=? AND alias_scope='HEADING'
                       ORDER BY display_order, alias_id""",
                    ("head_test_alias_order",),
                ).fetchall()
                self.assertEqual([row["alias_text"] for row in heading_rows], heading_aliases)
                self.assertEqual([row["display_order"] for row in heading_rows], [1, 2, 3])

                subheading_rows = conn.execute(
                    """SELECT alias_text, display_order FROM aliases
                       WHERE subheading_id=? AND alias_scope='SUBHEADING'
                       ORDER BY display_order, alias_id""",
                    ("sub_test_alias_order",),
                ).fetchall()
                self.assertEqual(
                    [row["alias_text"] for row in subheading_rows],
                    subheading_aliases,
                )
                self.assertEqual([row["display_order"] for row in subheading_rows], [1, 2])

                stored_heading = conn.execute(
                    "SELECT heading_text, embedding_input_hash FROM headings WHERE heading_id=?",
                    ("head_test_alias_order",),
                ).fetchone()
                reconstructed_hash = compute_hash(
                    build_heading_embedding_text(
                        stored_heading["heading_text"],
                        aliases=[row["alias_text"] for row in heading_rows],
                        subheadings=["Pengertian", "Persyaratan"],
                    )
                )
                self.assertEqual(reconstructed_hash, expected_hash)
                self.assertEqual(stored_heading["embedding_input_hash"], expected_hash)
                self.assertEqual(conn.execute("PRAGMA foreign_key_check").fetchall(), [])

                with self.assertRaises(sqlite3.IntegrityError):
                    conn.execute(
                        """INSERT INTO aliases (
                               alias_id, alias_scope, heading_id, subheading_id,
                               alias_text, normalized_text, display_order,
                               embedding_input_hash, created_at, updated_at
                           ) VALUES (?, 'HEADING', ?, NULL, ?, ?, 1, NULL, ?, ?)""",
                        (
                            "head-duplicate-order", "head_test_alias_order",
                            "duplicate alias", "duplicate alias",
                            "2026-12-20T00:00:00+00:00",
                            "2026-12-20T00:00:00+00:00",
                        ),
                    )
                conn.rollback()
            finally:
                conn.close()

            backup_files = list((db_path.parent / "backups").glob("*.sqlite3"))
            self.assertEqual(len(backup_files), 1)
            backup = sqlite3.connect(str(backup_files[0]))
            try:
                self.assertEqual(
                    int(backup.execute("PRAGMA user_version").fetchone()[0]),
                    2,
                )
                old_columns = {
                    row[1] for row in backup.execute("PRAGMA table_info(aliases)")
                }
                self.assertNotIn("display_order", old_columns)
                self.assertEqual(backup.execute("PRAGMA integrity_check").fetchone()[0], "ok")
            finally:
                backup.close()

            # Reopening an already migrated database is idempotent and does not
            # create an additional pre-migration backup.
            initialize_database(db_path)
            self.assertEqual(len(list((db_path.parent / "backups").glob("*.sqlite3"))), 1)


if __name__ == "__main__":
    unittest.main()

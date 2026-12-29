"""Safe CLI migration for the SQLite Knowledge Base schema through V6.

Run from the project root:
    python -m database.knowladgebase.migration_v6

V6 introduces a simple admin workflow: question_review_queue and answered_questions.
Legacy Knowledge Gap tables are retained to preserve historical data.
"""
from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path

from config import KNOWLEDGE_DB_PATH
from .knowledge_base_db import (
    SCHEMA_VERSION,
    create_schema_backup,
    initialize_database,
)


def main() -> int:
    db_path = Path(KNOWLEDGE_DB_PATH).expanduser().resolve()
    db_path.parent.mkdir(parents=True, exist_ok=True)

    previous_version = 0
    if db_path.exists() and db_path.stat().st_size > 0:
        with closing(sqlite3.connect(db_path)) as source:
            previous_version = int(source.execute("PRAGMA user_version").fetchone()[0])

    backup_path = create_schema_backup(db_path)

    print("=" * 72)
    print("KNOWLEDGE BASE SCHEMA MIGRATION")
    print("Database:", db_path)
    print("Schema sebelumnya:", previous_version)
    print("Backup:", backup_path or "tidak diperlukan")
    print("=" * 72)

    result = initialize_database(db_path, backup_before_migration=False)
    with closing(sqlite3.connect(db_path)) as conn:
        version = int(conn.execute("PRAGMA user_version").fetchone()[0])
        integrity = conn.execute("PRAGMA integrity_check").fetchone()[0]
        fk_errors = conn.execute("PRAGMA foreign_key_check").fetchall()
        tables = {
            row[0] for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            )
        }
        review_count = conn.execute("SELECT COUNT(*) FROM question_review_queue").fetchone()[0]
        answered_count = conn.execute("SELECT COUNT(*) FROM answered_questions").fetchone()[0]
        answer_column = any(
            row[1] == "answer_text" for row in conn.execute("PRAGMA table_info(query_logs)")
        )

    print("Database siap:", result)
    print("Schema sekarang:", version)
    print("Jumlah tabel:", len(tables))
    print("Kolom jawaban lengkap:", "OK" if answer_column else "MISSING")
    print("Tabel question_review_queue:", "OK" if "question_review_queue" in tables else "MISSING")
    print("Tabel answered_questions:", "OK" if "answered_questions" in tables else "MISSING")
    print("Pertanyaan perlu ditinjau (hasil backfill):", review_count)
    print("Pertanyaan sudah terjawab (hasil backfill):", answered_count)
    print("Integrity check:", integrity)
    print("Foreign key errors:", len(fk_errors))

    if version != SCHEMA_VERSION or not answer_column:
        raise RuntimeError("Schema V6 belum lengkap.")
    if integrity != "ok" or fk_errors:
        raise RuntimeError("Pemeriksaan integritas database gagal.")
    print(f"MIGRASI V{SCHEMA_VERSION} BERHASIL.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

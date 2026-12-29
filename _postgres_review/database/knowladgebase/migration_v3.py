"""Legacy-compatible schema migration CLI.

For the current schema V4, prefer:
    python -m database.knowladgebase.migration_v4

This earlier module is retained for existing operator scripts. It delegates to
initialize_database(), which upgrades sequentially to the current SCHEMA_VERSION.
An existing database is backed up before its schema is upgraded.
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

    print("=" * 68)
    print("KNOWLEDGE BASE SCHEMA MIGRATION")
    print("Database:", db_path)
    print("Schema sebelumnya:", previous_version)
    if backup_path:
        print("Backup:", backup_path)
    else:
        print("Backup: tidak diperlukan (database baru atau schema sudah terkini)")
    print("=" * 68)

    result = initialize_database(db_path, backup_before_migration=False)
    with closing(sqlite3.connect(db_path)) as conn:
        version = int(conn.execute("PRAGMA user_version").fetchone()[0])
        integrity = conn.execute("PRAGMA integrity_check").fetchone()[0]
        fk_errors = conn.execute("PRAGMA foreign_key_check").fetchall()
        tables = [
            row[0] for row in conn.execute(
                "SELECT name FROM sqlite_master "
                "WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
            )
        ]

    print("Database siap:", result)
    print("Schema sekarang:", version)
    print("Jumlah tabel:", len(tables))
    print("Integrity check:", integrity)
    print("Foreign key errors:", len(fk_errors))
    if version != SCHEMA_VERSION or integrity != "ok" or fk_errors:
        raise RuntimeError(
            "Migrasi belum memenuhi pemeriksaan akhir; jangan lanjut ke ingestion."
        )
    print(f"MIGRASI V{SCHEMA_VERSION} BERHASIL.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

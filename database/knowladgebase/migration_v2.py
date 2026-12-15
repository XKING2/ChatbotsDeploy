"""CLI aman untuk migrasi Knowledge Base schema v1 ke v2.

Jalankan dari root proyek:
    python -m database.knowladgebase.migration_v2

Jika database v1 sudah ada, file backup dibuat sebelum migrasi.
"""
from __future__ import annotations

import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path

from config import KNOWLEDGE_DB_PATH
from .knowledge_base_db import initialize_database


def main() -> int:
    db_path = Path(KNOWLEDGE_DB_PATH).expanduser().resolve()
    db_path.parent.mkdir(parents=True, exist_ok=True)

    previous_version = 0
    backup_path: Path | None = None
    if db_path.exists() and db_path.stat().st_size > 0:
        with closing(sqlite3.connect(db_path)) as source:
            previous_version = int(source.execute("PRAGMA user_version").fetchone()[0])
            table_count = source.execute(
                "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            ).fetchone()[0]
            if previous_version < 2 and table_count:
                backup_dir = db_path.parent / "backups"
                backup_dir.mkdir(parents=True, exist_ok=True)
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                backup_path = backup_dir / f"knowledge_base_v{previous_version}_backup_{timestamp}.sqlite3"
                with closing(sqlite3.connect(backup_path)) as destination:
                    source.backup(destination)
                    integrity = destination.execute("PRAGMA integrity_check").fetchone()[0]
                    if integrity != "ok":
                        raise RuntimeError(f"Backup gagal divalidasi: {integrity}")

    print("=" * 66)
    print("KNOWLEDGE BASE SCHEMA MIGRATION")
    print("Database:", db_path)
    print("Schema sebelumnya:", previous_version)
    if backup_path:
        print("Backup:", backup_path)
    print("=" * 66)

    result = initialize_database(db_path)
    with closing(sqlite3.connect(db_path)) as conn:
        version = int(conn.execute("PRAGMA user_version").fetchone()[0])
        integrity = conn.execute("PRAGMA integrity_check").fetchone()[0]
        fk_errors = conn.execute("PRAGMA foreign_key_check").fetchall()
        tables = [
            row[0] for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
            )
        ]

    print("Database siap:", result)
    print("Schema sekarang:", version)
    print("Jumlah tabel:", len(tables))
    print("Integrity check:", integrity)
    print("Foreign key errors:", len(fk_errors))
    if version != 2 or integrity != "ok" or fk_errors:
        raise RuntimeError("Migrasi belum memenuhi pemeriksaan akhir; jangan lanjut ke ingestion.")
    print("MIGRASI V2 BERHASIL.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

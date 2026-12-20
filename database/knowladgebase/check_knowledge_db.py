"""Pemeriksaan struktur dan integritas database Knowledge Base.

Jalankan dari folder utama proyek:
    python -m database.knowladgebase.check_knowledge_db
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

from config import KNOWLEDGE_DB_PATH

EXPECTED_TABLES = {
    "documents",
    "headings",
    "document_headings",
    "subheadings",
    "document_subheadings",
    "chunks",
    "chunk_embeddings",
    "aliases",
    "heading_embeddings",
    "subheading_embeddings",
    "alias_embeddings",
    "ingestion_batches",
    "audit_logs",
    "query_logs",
    "knowledge_gap_candidates",
    "knowledge_gap_evidence",
    "knowledge_gap_reviews",
    "document_upload_staging",
    "question_review_queue",
    "answered_questions",
}
EXPECTED_TRIGGERS = {
    "trg_audit_logs_no_update",
    "trg_audit_logs_no_delete",
}


def main() -> int:
    db_path = Path(KNOWLEDGE_DB_PATH)
    print("=" * 60)
    print("KNOWLEDGE BASE DATABASE VALIDATION")
    print("=" * 60)
    print(f"\nDatabase path: {db_path}")

    if not db_path.exists():
        print("\n[FAILED] Database tidak ditemukan.")
        return 1

    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")

        tables = {
            row["name"]
            for row in conn.execute(
                "SELECT name FROM sqlite_master "
                "WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            )
        }
        triggers = {
            row["name"]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='trigger'"
            )
        }
        integrity = conn.execute("PRAGMA integrity_check").fetchone()[0]
        fk_errors = conn.execute("PRAGMA foreign_key_check").fetchall()
        schema_version = conn.execute("PRAGMA user_version").fetchone()[0]
        query_columns = {
            row["name"] for row in conn.execute("PRAGMA table_info(query_logs)")
        }
        required_query_columns = {"answer_text"}
        query_columns = {
            row["name"] for row in conn.execute("PRAGMA table_info(query_logs)")
        }
        required_query_columns = {
            "source_type", "source_run_id", "source_case_id",
            "source_category", "source_language", "retrieval_snapshot_json",
        }

        print("\n[1] TABLE VALIDATION")
        for name in sorted(EXPECTED_TABLES):
            print(f"  [{'OK' if name in tables else 'MISSING'}] {name}")
        print(f"  Total tabel ditemukan: {len(tables)}")

        print("\n[2] AUDIT TRIGGER VALIDATION")
        for name in sorted(EXPECTED_TRIGGERS):
            print(f"  [{'OK' if name in triggers else 'MISSING'}] {name}")

        print("\n[3] DATABASE INTEGRITY")
        print(f"  integrity_check: {integrity}")
        print(f"  foreign_key_check errors: {len(fk_errors)}")
        print(f"  schema version: {schema_version}")
        print("  query_logs V6 answer_text:", "OK" if required_query_columns.issubset(query_columns) else "MISSING")
        missing_query_columns = sorted(required_query_columns - query_columns)
        print("  query_logs V5 fields:", "OK" if not missing_query_columns else f"MISSING {missing_query_columns}")

        print("\n[4] RECORD COUNTS")
        for name in sorted(EXPECTED_TABLES & tables):
            count = conn.execute(f'SELECT COUNT(*) FROM "{name}"').fetchone()[0]
            print(f"  {name}: {count}")

    passed = (
        EXPECTED_TABLES.issubset(tables)
        and EXPECTED_TRIGGERS.issubset(triggers)
        and integrity == "ok"
        and len(fk_errors) == 0
        and schema_version == 6
        and required_query_columns.issubset(query_columns)
        and required_query_columns.issubset(query_columns)
    )
    print("\n" + "=" * 60)
    print("DATABASE STRUCTURE: " + ("PASSED" if passed else "NEEDS REVIEW"))
    print("=" * 60)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

"""Periksa database Knowledge Base tertentu, termasuk database uji ingestion.

Contoh:
  python -m database.knowladgebase.check_ingestion_db data/Knowladge_base/test_ingestion.sqlite3
"""
from __future__ import annotations

import argparse
import sqlite3
from contextlib import closing
from pathlib import Path

EXPECTED_TABLES = {
    "documents", "headings", "document_headings", "subheadings",
    "document_subheadings", "chunks", "chunk_embeddings", "aliases",
    "heading_embeddings", "subheading_embeddings", "alias_embeddings",
    "ingestion_batches", "audit_logs", "query_logs",
    "knowledge_gap_candidates", "knowledge_gap_evidence",
    "knowledge_gap_reviews", "document_upload_staging",
    "question_review_queue",
    "answered_questions",
}


def main() -> int:
    parser = argparse.ArgumentParser(description="Validasi database SQLite Knowledge Base.")
    parser.add_argument("db_path", help="Path file SQLite yang akan diperiksa.")
    args = parser.parse_args()
    path = Path(args.db_path).expanduser().resolve()
    print("=" * 64)
    print("KNOWLEDGE BASE INGESTION DATABASE CHECK")
    print("Database:", path)
    if not path.is_file():
        print("[FAILED] File database tidak ditemukan.")
        return 1

    with closing(sqlite3.connect(path)) as conn:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON")
        tables = {
            row[0] for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            )
        }
        integrity = conn.execute("PRAGMA integrity_check").fetchone()[0]
        fk_errors = conn.execute("PRAGMA foreign_key_check").fetchall()
        version = conn.execute("PRAGMA user_version").fetchone()[0]
        query_columns = {row[1] for row in conn.execute("PRAGMA table_info(query_logs)")}
        required_query_columns = {"answer_text"}
        query_columns = {row[1] for row in conn.execute("PRAGMA table_info(query_logs)")}
        required_query_columns = {
            "source_type", "source_run_id", "source_case_id",
            "source_category", "source_language", "retrieval_snapshot_json",
        }
        print(f"Schema version: {version}")
        print(f"Tables found: {len(tables)} / {len(EXPECTED_TABLES)}")
        for table in sorted(EXPECTED_TABLES):
            print(f"  [{'OK' if table in tables else 'MISSING'}] {table}")
        print("V5 query capture columns:", "OK" if required_query_columns.issubset(query_columns) else "MISSING")
        print("query_logs V6 answer_text:", "OK" if required_query_columns.issubset(query_columns) else "MISSING")
        print("Integrity:", integrity)
        print("Foreign-key errors:", len(fk_errors))
        print("\nRecord counts:")
        for table in sorted(EXPECTED_TABLES & tables):
            count = conn.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0]
            print(f"  {table}: {count}")

    passed = EXPECTED_TABLES.issubset(tables) and version == 6 and required_query_columns.issubset(query_columns) and integrity == "ok" and not fk_errors
    print("\n" + "=" * 64)
    print("DATABASE CHECK: " + ("PASSED" if passed else "NEEDS REVIEW"))
    print("=" * 64)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

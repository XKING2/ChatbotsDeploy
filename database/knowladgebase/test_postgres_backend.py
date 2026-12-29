"""Read-only smoke test for the KanimChat PostgreSQL Knowledge Base backend.

Run with KB_DATABASE_BACKEND=postgres and APP_DATABASE_URL configured locally.
No rows, schema objects, or embedding vectors are modified.
"""
from __future__ import annotations

import sys

import config
from database.knowladgebase.knowledge_base_db import DB_PATH, connect, initialize_database
from retrival.sqlite_collections import SQLiteChunkCollection, SQLiteHeadingCollection

EXPECTED = {
    "alias_embeddings": 2901,
    "aliases": 2758,
    "answered_questions": 0,
    "audit_logs": 7303,
    "chunk_embeddings": 334,
    "chunks": 334,
    "document_headings": 17,
    "document_subheadings": 285,
    "document_upload_staging": 0,
    "documents": 1,
    "heading_embeddings": 17,
    "headings": 17,
    "ingestion_batches": 7,
    "knowledge_gap_candidates": 0,
    "knowledge_gap_evidence": 0,
    "knowledge_gap_reviews": 0,
    "query_logs": 0,
    "question_review_queue": 0,
    "subheading_embeddings": 298,
    "subheadings": 282,
}
VECTOR_TABLES = (
    "alias_embeddings",
    "heading_embeddings",
    "subheading_embeddings",
    "chunk_embeddings",
)


def main() -> int:
    if config.KB_DATABASE_BACKEND not in {"postgres", "postgresql", "supabase"}:
        print("ERROR: Set KB_DATABASE_BACKEND=postgres in .env first.")
        return 2
    if not config.KB_DATABASE_URL:
        print("ERROR: KB_DATABASE_URL/APP_DATABASE_URL is missing.")
        return 2

    print("=== KANIMCHAT KNOWLEDGE BASE POSTGRES READ-ONLY CHECK ===")
    initialize_database(DB_PATH)

    conn = connect(DB_PATH)
    try:
        schema = conn.execute("SELECT current_schema()").fetchone()[0]
        server = conn.execute("SELECT version()").fetchone()[0]
        print("Current schema:", schema)
        print("Server:", server.splitlines()[0])

        failed = []
        print("\n=== TABLE COUNT CHECK ===")
        for table, expected in EXPECTED.items():
            actual = int(conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
            status = "MATCH" if actual == expected else "MISMATCH"
            print(f"kb.{table}: {actual} (expected {expected}) [{status}]")
            if actual != expected:
                failed.append(f"count:{table}")

        print("\n=== EMBEDDING BYTE / DIMENSION CHECK ===")
        for table in VECTOR_TABLES:
            invalid = int(conn.execute(
                f"SELECT COUNT(*) FROM {table} "
                "WHERE octet_length(vector) <> vector_dimension * 4"
            ).fetchone()[0])
            status = "PASS" if invalid == 0 else "FAIL"
            print(f"{table}: invalid vectors={invalid} [{status}]")
            if invalid:
                failed.append(f"vector:{table}")

        # Exercise the SQL dialect adapter without mutating any data.
        conn.execute(
            "SELECT alias_id FROM aliases WHERE alias_text LIKE ? "
            "ORDER BY alias_text COLLATE NOCASE LIMIT ?",
            ("%visa%", 1),
        ).fetchall()
        conn.execute(
            "SELECT COUNT(*) FROM query_logs WHERE date(created_at)=date('now')"
        ).fetchone()
        print("\nSQL compatibility probes: PASS")
    finally:
        conn.close()

    print("\n=== RETRIEVAL COLLECTION CHECK ===")
    headings = SQLiteHeadingCollection()
    chunks = SQLiteChunkCollection()
    heading_diag = headings.diagnostics()
    chunk_diag = chunks.diagnostics()
    print("Heading metadata records:", heading_diag.get("metadata_records"))
    print("Heading records with valid embeddings:", heading_diag.get("metadata_with_valid_embeddings"))
    print("Searchable chunks:", chunk_diag.get("searchable_chunks"))
    print("Chunk records with missing/stale embeddings:", chunk_diag.get("missing_or_stale_embeddings"))
    print("Embedding models (heading):", heading_diag.get("embedding_models"))
    print("Embedding models (chunk):", chunk_diag.get("embedding_models"))

    if heading_diag.get("metadata_records", 0) == 0 or chunk_diag.get("total_chunks", 0) == 0:
        failed.append("retrieval:empty")

    if failed:
        print("\nRESULT: FAIL", ", ".join(failed))
        return 1
    print("\nRESULT: PASS — PostgreSQL KB connection, row counts, vector bytes, and retrieval snapshots are readable.")
    print("READ ONLY: no rows or schema objects were modified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

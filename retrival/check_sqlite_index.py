"""Read-only health check for the SQLite retrieval index.

Run from project root:
    python -m retrival.check_sqlite_index
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from config import KNOWLEDGE_DB_PATH
from database.knowladgebase.knowledge_base_db import connect
from retrival.sqlite_collections import SQLiteChunkCollection, SQLiteHeadingCollection


def main() -> int:
    if not Path(KNOWLEDGE_DB_PATH).is_file():
        print(f"Database Knowledge Base tidak ditemukan: {KNOWLEDGE_DB_PATH}", file=sys.stderr)
        return 2

    conn = connect(KNOWLEDGE_DB_PATH)
    try:
        active_documents = [dict(row) for row in conn.execute(
            "SELECT document_id, original_filename, status FROM documents WHERE status='ACTIVE' ORDER BY original_filename"
        ).fetchall()]
        integrity = conn.execute("PRAGMA integrity_check").fetchone()[0]
        foreign_key_errors = len(conn.execute("PRAGMA foreign_key_check").fetchall())
        table_counts = {}
        for table in (
            "documents", "headings", "document_headings", "subheadings",
            "document_subheadings", "chunks", "chunk_embeddings", "aliases",
            "heading_embeddings", "subheading_embeddings", "alias_embeddings",
        ):
            table_counts[table] = int(conn.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0])
    finally:
        conn.close()

    headings = SQLiteHeadingCollection()
    chunks = SQLiteChunkCollection()
    heading_diagnostics = headings.diagnostics()
    chunk_diagnostics = chunks.diagnostics()
    report = {
        "database": str(KNOWLEDGE_DB_PATH),
        "active_documents": active_documents,
        "active_document_count": len(active_documents),
        "table_counts": table_counts,
        "metadata_index": heading_diagnostics,
        "chunk_index": chunk_diagnostics,
        "integrity_check": integrity,
        "foreign_key_errors": foreign_key_errors,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))

    ok = (
        len(active_documents) == 1
        and integrity == "ok"
        and foreign_key_errors == 0
        and chunk_diagnostics["searchable_chunks"] > 0
        and chunk_diagnostics["missing_or_stale_embeddings"] == 0
        and heading_diagnostics["metadata_with_valid_embeddings"] > 0
        and heading_diagnostics["metadata_missing_or_stale_embeddings"] == 0
        and chunk_diagnostics["vector_dimensions"]
    )
    print("\nSQLITE RETRIEVAL INDEX:", "PASS" if ok else "CHECK REQUIRED")
    if chunk_diagnostics["missing_or_stale_embeddings"]:
        print(
            "PERHATIAN:", chunk_diagnostics["missing_or_stale_embeddings"],
            "Chunk belum memiliki embedding valid dan tidak akan ikut pencarian semantic."
        )
    if heading_diagnostics["metadata_missing_or_stale_embeddings"]:
        print(
            "PERHATIAN:", heading_diagnostics["metadata_missing_or_stale_embeddings"],
            "metadata Heading/Subheading/Alias belum memiliki embedding valid."
        )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

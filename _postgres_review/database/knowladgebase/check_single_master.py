"""Read-only validation for Single Master Document mode."""
from __future__ import annotations

import json
import sys

from .knowledge_base_db import DB_PATH, connect


def main() -> int:
    conn = connect(DB_PATH)
    try:
        documents = [dict(row) for row in conn.execute(
            "SELECT document_id, original_filename, status, file_path FROM documents ORDER BY original_filename"
        )]
        active = [row for row in documents if row["status"] == "ACTIVE"]
        duplicate_headings = [dict(row) for row in conn.execute(
            """SELECT dh.heading_id, h.heading_text, COUNT(*) AS occurrences
               FROM document_headings dh
               JOIN headings h ON h.heading_id=dh.heading_id
               JOIN documents d ON d.document_id=dh.document_id
               WHERE d.status='ACTIVE'
               GROUP BY dh.document_id, dh.heading_id
               HAVING COUNT(*) > 1"""
        )]
        counts = {}
        for table in (
            "documents", "headings", "document_headings", "subheadings",
            "document_subheadings", "chunks", "chunk_embeddings", "aliases",
            "heading_embeddings", "subheading_embeddings", "alias_embeddings",
            "ingestion_batches", "audit_logs",
        ):
            counts[table] = conn.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0]
        integrity = conn.execute("PRAGMA integrity_check").fetchone()[0]
        foreign_key_errors = conn.execute("PRAGMA foreign_key_check").fetchall()
        result = {
            "database": str(DB_PATH),
            "documents": documents,
            "active_document_count": len(active),
            "table_counts": counts,
            "duplicate_heading_occurrences": duplicate_headings,
            "integrity_check": integrity,
            "foreign_key_errors": len(foreign_key_errors),
        }
        print(json.dumps(result, ensure_ascii=False, indent=2))
        ok = len(active) == 1 and integrity == "ok" and not foreign_key_errors and not duplicate_headings
        print("\nSINGLE MASTER: " + ("PASS" if ok else "CHECK FAILED"))
        return 0 if ok else 1
    finally:
        conn.close()


if __name__ == "__main__":
    raise SystemExit(main())

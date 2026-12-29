#!/usr/bin/env python
"""Read-only cold/warm startup profiler for KanimChat PostgreSQL retrieval."""
from __future__ import annotations

import time
from pathlib import Path

TARGET = Path("retrival/sqlite_collections.py")


def elapsed(start: float) -> float:
    return time.perf_counter() - start


def profile_collection(label: str, collection, reader_name: str) -> None:
    print(f"\n{'=' * 72}\n{label}\n{'=' * 72}")

    original_signature = collection._db_signature

    def timed_signature():
        start = time.perf_counter()
        result = original_signature()
        print(f"[TIME] database signature: {elapsed(start):.3f}s")
        return result

    collection._db_signature = timed_signature

    original_reader = getattr(collection, reader_name)

    def timed_reader(*args, **kwargs):
        start = time.perf_counter()
        result = original_reader(*args, **kwargs)
        duration = elapsed(start)
        if reader_name == "_read_vectors":
            table = args[1] if len(args) > 1 else "unknown"
            print(
                f"[TIME] vector table={table}: {duration:.3f}s "
                f"| vectors_loaded={len(result):,}"
            )
        else:
            print(
                f"[TIME] chunk vector read: {duration:.3f}s "
                f"| vectors_loaded={len(result):,}"
            )
        return result

    setattr(collection, reader_name, timed_reader)

    original_choose = collection._choose_embedding_model

    def timed_choose(conn, specs):
        start = time.perf_counter()
        result = original_choose(conn, specs)
        print(
            f"[TIME] choose embedding model: {elapsed(start):.3f}s "
            f"| selected={result or 'none'}"
        )
        return result

    collection._choose_embedding_model = timed_choose

    try:
        start = time.perf_counter()
        collection.refresh_if_changed()
        cold = elapsed(start)
        print(f"[RESULT] cold snapshot build: {cold:.3f}s")

        snapshot = collection._snapshot
        if label.startswith("HEADING"):
            vectors = snapshot.get("embeddings", [])
            vector_count = sum(item is not None for item in vectors)
            vector_bytes = sum(
                int(getattr(item, "nbytes", 0))
                for item in vectors if item is not None
            )
            print(
                f"[DATA] metadata_records={len(snapshot.get('ids', [])):,} "
                f"| valid_vectors={vector_count:,} "
                f"| in_memory_vector_bytes={vector_bytes:,}"
            )
        else:
            rows = snapshot.get("rows", [])
            matrix = snapshot.get("matrix")
            matrix_bytes = int(getattr(matrix, "nbytes", 0))
            print(
                f"[DATA] total_chunks={snapshot.get('total_chunks', 0):,} "
                f"| searchable_chunks={len(rows):,} "
                f"| matrix_bytes={matrix_bytes:,}"
            )

        start = time.perf_counter()
        collection.refresh_if_changed()
        warm = elapsed(start)
        print(f"[RESULT] warm signature/cache check: {warm:.3f}s")
    except Exception as exc:
        print(f"[FAIL] {label}: {type(exc).__name__}: {exc}")
        raise


def main() -> int:
    if not TARGET.is_file():
        print("[FAIL] Jalankan script dari root project KanimChat.")
        return 2

    source = TARGET.read_text(encoding="utf-8-sig")
    optimized = (
        "RETRIEVAL_VECTOR_READ_BATCH_SIZE" in source
        and "SELECT {id_column} AS entity_id, input_hash" in source
        and "WHERE {id_column} IN ({placeholders})" in source
    )

    print("KANIMCHAT — READ-ONLY RETRIEVAL STARTUP PROFILER")
    print("Database writes : NONE")
    print("Migrations      : NONE")
    print("Gemini API      : NOT CALLED")
    print("Patch batch-ID : " + ("DETECTED" if optimized else "NOT DETECTED"))
    print("Note            : measures cold snapshot construction and warm check.")

    from retrival.sqlite_collections import (
        SQLiteChunkCollection,
        SQLiteHeadingCollection,
    )

    total_start = time.perf_counter()

    heading = SQLiteHeadingCollection()
    profile_collection("HEADING / SUBHEADING / ALIAS", heading, "_read_vectors")

    chunks = SQLiteChunkCollection()
    profile_collection("CHUNK", chunks, "_read_chunk_vectors")

    print(f"\n{'=' * 72}")
    print(f"[RESULT] total profiler runtime: {elapsed(total_start):.3f}s")
    print("[INFO] Profiling selesai. Tidak ada query write atau API Gemini.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception:
        print(
            "\n[INFO] Jika muncul statement_timeout, bagian [TIME] terakhir "
            "menunjukkan tahap yang sedang lambat."
        )
        raise

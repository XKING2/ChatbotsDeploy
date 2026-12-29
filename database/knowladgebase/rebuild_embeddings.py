"""Safely rebuild missing Gemini embeddings in the active SQLite Knowledge Base.

The command is read-only by default. Use --apply to create current-model vectors.
Legacy vectors are preserved; this tool never relabels or deletes them.

Examples:
    python -m database.knowladgebase.rebuild_embeddings
    python -m database.knowladgebase.rebuild_embeddings --target chunk --limit 10 --apply
    python -m database.knowladgebase.rebuild_embeddings --apply
"""
from __future__ import annotations

import argparse
import hashlib
import math
import sqlite3
import struct
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from config import KNOWLEDGE_DB_PATH
from database.embedding import create_embeddings_batch, get_active_route
from database.heading_builder import (
    build_heading_embedding_text,
    build_subheading_embedding_text,
)
from database.heading_prompt import build_heading_description, build_heading_examples
from .knowledge_base_db import connect, transaction, utc_now, write_audit_log
from .postgres_compat import is_postgres_target


TASK_TYPE = ""
ACTOR_NAME = "SQLite Embedding Rebuild"
BATCH_SIZE = 20

VECTOR_SPECS = {
    "CHUNK": ("chunks", "chunk_id", "chunk_embeddings", "chunk_id"),
    "HEADING": ("headings", "heading_id", "heading_embeddings", "heading_id"),
    "SUBHEADING": ("subheadings", "subheading_id", "subheading_embeddings", "subheading_id"),
    "ALIAS": ("aliases", "alias_id", "alias_embeddings", "alias_id"),
}


def _hash_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _pack_vector(vector: list[float]) -> tuple[bytes, int]:
    values = [float(value) for value in vector]
    if not values or not all(math.isfinite(value) for value in values):
        raise ValueError("Vector kosong atau mengandung NaN/Infinity.")
    return struct.pack(f"<{len(values)}f", *values), len(values)


def _valid_vector(blob: bytes | memoryview, dimension: int) -> bool:
    raw = bytes(blob)
    if dimension < 1 or len(raw) != dimension * 4:
        return False
    try:
        values = struct.unpack(f"<{dimension}f", raw)
    except struct.error:
        return False
    return all(math.isfinite(value) for value in values)


def _active_document(conn: sqlite3.Connection) -> dict[str, Any]:
    rows = conn.execute(
        """SELECT document_id, original_filename, file_path
           FROM documents WHERE status='ACTIVE'
           ORDER BY original_filename"""
    ).fetchall()
    if len(rows) != 1:
        raise RuntimeError(
            "Rebuild embedding memerlukan tepat satu dokumen ACTIVE; "
            f"ditemukan {len(rows)}."
        )
    return dict(rows[0])


def _append_job(
    conn: sqlite3.Connection,
    jobs: list[dict[str, Any]],
    *,
    entity_type: str,
    entity_id: str,
    input_text: str,
    expected_hash: str | None,
    document_id: str,
    model: str,
) -> None:
    if not isinstance(input_text, str) or not input_text.strip():
        raise RuntimeError(f"Teks embedding kosong: {entity_type} {entity_id}.")
    actual_hash = _hash_text(input_text)
    if not expected_hash or actual_hash != str(expected_hash):
        raise RuntimeError(
            f"Hash input {entity_type} {entity_id} tidak cocok dengan teks "
            "representasi yang direkonstruksi. Tidak ada vector yang ditulis. "
            "Periksa versi builder/metadata sebelum melanjutkan."
        )

    master_table, master_id, vector_table, vector_id = VECTOR_SPECS[entity_type]
    row = conn.execute(
        f"""SELECT vector, vector_dimension, input_hash
            FROM {vector_table}
            WHERE {vector_id}=? AND embedding_model=? AND task_type=?""",
        (entity_id, model, TASK_TYPE),
    ).fetchone()

    if (
        row is not None
        and row["input_hash"] == expected_hash
        and _valid_vector(row["vector"], int(row["vector_dimension"]))
    ):
        return

    jobs.append({
        "entity_type": entity_type,
        "entity_id": str(entity_id),
        "master_table": master_table,
        "master_id": master_id,
        "vector_table": vector_table,
        "vector_id": vector_id,
        "input_text": input_text,
        "input_hash": str(expected_hash),
        "document_id": document_id,
    })


def discover_missing_jobs(
    conn: sqlite3.Connection,
    *,
    model: str,
    target: str = "all",
) -> list[dict[str, Any]]:
    """Reconstruct exact ingestion text, verify hashes, and list missing model vectors."""
    document = _active_document(conn)
    document_id = str(document["document_id"])
    jobs: list[dict[str, Any]] = []

    if target in {"all", "chunk"}:
        chunk_rows = conn.execute(
            """SELECT c.chunk_id, c.retrieval_text, c.embedding_input_hash
               FROM chunks c
               JOIN document_subheadings ds
                 ON ds.document_subheading_id=c.document_subheading_id
               JOIN document_headings dh
                 ON dh.document_heading_id=ds.document_heading_id
               JOIN documents d ON d.document_id=dh.document_id
               WHERE d.document_id=? AND d.status='ACTIVE'
               ORDER BY dh.display_order, ds.display_order, c.chunk_index""",
            (document_id,),
        ).fetchall()
        for row in chunk_rows:
            _append_job(
                conn, jobs,
                entity_type="CHUNK",
                entity_id=str(row["chunk_id"]),
                input_text=str(row["retrieval_text"] or ""),
                expected_hash=row["embedding_input_hash"],
                document_id=document_id,
                model=model,
            )

    if target in {"all", "metadata"}:
        heading_rows = conn.execute(
            """SELECT h.heading_id, h.heading_text, h.embedding_input_hash
               FROM headings h
               JOIN document_headings dh ON dh.heading_id=h.heading_id
               WHERE dh.document_id=?
               GROUP BY h.heading_id
               ORDER BY MIN(dh.display_order), h.heading_text""",
            (document_id,),
        ).fetchall()

        # Match collect_headings(): preserve first section order and deduplicate
        # repeated Subheading master IDs under each Heading.
        subheading_rows = conn.execute(
            """SELECT s.subheading_id, s.heading_id, s.subheading_text
               FROM document_headings dh
               JOIN document_subheadings ds
                 ON ds.document_heading_id=dh.document_heading_id
               JOIN subheadings s ON s.subheading_id=ds.subheading_id
               WHERE dh.document_id=?
               ORDER BY dh.display_order, ds.display_order""",
            (document_id,),
        ).fetchall()
        subheadings_by_heading: dict[str, list[str]] = defaultdict(list)
        seen_subheadings: dict[str, set[str]] = defaultdict(set)
        for row in subheading_rows:
            heading_id = str(row["heading_id"])
            subheading_id = str(row["subheading_id"])
            if subheading_id in seen_subheadings[heading_id]:
                continue
            seen_subheadings[heading_id].add(subheading_id)
            subheadings_by_heading[heading_id].append(str(row["subheading_text"]))

        heading_aliases: dict[str, list[str]] = {}
        for row in heading_rows:
            heading_id = str(row["heading_id"])
            aliases = [
                str(item["alias_text"])
                for item in conn.execute(
                    """SELECT alias_text FROM aliases
                       WHERE heading_id=? AND alias_scope='HEADING'
                       ORDER BY display_order, alias_id""",
                    (heading_id,),
                ).fetchall()
            ]
            heading_aliases[heading_id] = aliases
            input_text = build_heading_embedding_text(
                heading=str(row["heading_text"]),
                aliases=aliases,
                subheadings=subheadings_by_heading.get(heading_id, []),
            )
            _append_job(
                conn, jobs,
                entity_type="HEADING",
                entity_id=heading_id,
                input_text=input_text,
                expected_hash=row["embedding_input_hash"],
                document_id=document_id,
                model=model,
            )

        # Current active Subheading masters.
        active_subheadings: dict[str, dict[str, Any]] = {}
        for row in subheading_rows:
            subheading_id = str(row["subheading_id"])
            if subheading_id not in active_subheadings:
                active_subheadings[subheading_id] = dict(row)

        for subheading_id, row in active_subheadings.items():
            heading_id = str(row["heading_id"])
            heading = conn.execute(
                "SELECT heading_text FROM headings WHERE heading_id=?",
                (heading_id,),
            ).fetchone()
            if heading is None:
                raise RuntimeError(f"Heading induk tidak ditemukan: {heading_id}.")
            heading_text = str(heading["heading_text"])
            subheading_text = str(row["subheading_text"])
            description = build_heading_description(subheading_text, heading_text)
            examples = build_heading_examples(subheading_text, heading_text)
            input_text = build_subheading_embedding_text(
                heading=heading_text,
                subheading=subheading_text,
                description=description,
                examples=examples,
            )
            stored_hash = conn.execute(
                "SELECT embedding_input_hash FROM subheadings WHERE subheading_id=?",
                (subheading_id,),
            ).fetchone()["embedding_input_hash"]
            _append_job(
                conn, jobs,
                entity_type="SUBHEADING",
                entity_id=subheading_id,
                input_text=input_text,
                expected_hash=stored_hash,
                document_id=document_id,
                model=model,
            )

        # Alias records used by the active document only.
        alias_rows = conn.execute(
            """SELECT a.alias_id, a.alias_scope, a.heading_id, a.subheading_id,
                      a.alias_text, a.embedding_input_hash,
                      h.heading_text, s.subheading_text
               FROM aliases a
               JOIN headings h ON h.heading_id=a.heading_id
               LEFT JOIN subheadings s ON s.subheading_id=a.subheading_id
               WHERE (
                   (a.alias_scope='HEADING' AND EXISTS (
                       SELECT 1 FROM document_headings dh
                       WHERE dh.heading_id=a.heading_id AND dh.document_id=?
                   ))
                   OR
                   (a.alias_scope='SUBHEADING' AND EXISTS (
                       SELECT 1 FROM document_subheadings ds
                       JOIN document_headings dh
                         ON dh.document_heading_id=ds.document_heading_id
                       WHERE ds.subheading_id=a.subheading_id AND dh.document_id=?
                   ))
               )
               ORDER BY a.alias_scope, a.heading_id, a.subheading_id, a.display_order, a.alias_id""",
            (document_id, document_id),
        ).fetchall()

        for row in alias_rows:
            heading_text = str(row["heading_text"] or "")
            alias_text = str(row["alias_text"] or "")
            if row["alias_scope"] == "HEADING":
                input_text = f"Layanan:\n{heading_text}\n\nNama lain:\n{alias_text}"
            elif row["alias_scope"] == "SUBHEADING":
                subheading_text = str(row["subheading_text"] or "")
                input_text = (
                    f"Layanan:\n{heading_text}\n\n"
                    f"Subheading:\n{subheading_text}\n\n"
                    f"Alias subheading:\n{alias_text}"
                )
            else:
                raise RuntimeError(
                    f"alias_scope tidak dikenal untuk alias {row['alias_id']}."
                )
            _append_job(
                conn, jobs,
                entity_type="ALIAS",
                entity_id=str(row["alias_id"]),
                input_text=input_text,
                expected_hash=row["embedding_input_hash"],
                document_id=document_id,
                model=model,
            )

    return jobs


def create_backup(db_path: Path, backup_path: Path | None = None) -> Path:
    """Create a consistent SQLite backup before any write operation."""
    db_path = db_path.expanduser().resolve()
    if not db_path.is_file():
        raise FileNotFoundError(f"Database tidak ditemukan: {db_path}.")
    if backup_path is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_path = db_path.with_name(f"{db_path.stem}.pre_embedding_rebuild_{stamp}.sqlite3")
    backup_path = backup_path.expanduser().resolve()
    if backup_path == db_path:
        raise ValueError("Path backup tidak boleh sama dengan file database sumber.")
    if backup_path.exists():
        raise FileExistsError(f"File backup sudah ada; tidak ditimpa: {backup_path}.")
    backup_path.parent.mkdir(parents=True, exist_ok=True)

    source = sqlite3.connect(db_path.as_uri() + "?mode=ro", uri=True)
    destination = sqlite3.connect(str(backup_path))
    try:
        source.backup(destination)
        integrity = destination.execute("PRAGMA integrity_check").fetchone()[0]
        if integrity != "ok":
            raise RuntimeError(f"Backup SQLite tidak lolos integrity_check: {integrity}.")
    finally:
        destination.close()
        source.close()
    return backup_path


def _snapshot_vector(row: sqlite3.Row | None, entity_id: str) -> dict[str, Any]:
    if row is None:
        return {}
    blob = bytes(row["vector"])
    return {
        "entity_id": entity_id,
        "embedding_model": row["embedding_model"],
        "task_type": row["task_type"],
        "vector_dimension": row["vector_dimension"],
        "input_hash": row["input_hash"],
        "vector_sha256": hashlib.sha256(blob).hexdigest(),
        "created_at": row["created_at"],
    }


def save_vector_batch(
    db_path: Path,
    *,
    jobs: list[dict[str, Any]],
    vectors: list[list[float] | None],
    model: str,
) -> tuple[int, int]:
    """Save valid vectors with per-record audit logs after rechecking source hashes."""
    saved = skipped_changed = 0
    conn = connect(db_path)
    try:
        with transaction(conn):
            for job, vector in zip(jobs, vectors):
                if vector is None:
                    continue
                blob, dimension = _pack_vector(vector)
                current = conn.execute(
                    f"SELECT embedding_input_hash FROM {job['master_table']} "
                    f"WHERE {job['master_id']}=?",
                    (job["entity_id"],),
                ).fetchone()
                if current is None or current["embedding_input_hash"] != job["input_hash"]:
                    skipped_changed += 1
                    continue

                old = conn.execute(
                    f"""SELECT * FROM {job['vector_table']}
                        WHERE {job['vector_id']}=? AND embedding_model=? AND task_type=?""",
                    (job["entity_id"], model, TASK_TYPE),
                ).fetchone()
                if (
                    old is not None
                    and old["input_hash"] == job["input_hash"]
                    and _valid_vector(old["vector"], int(old["vector_dimension"]))
                ):
                    continue

                old_snapshot = _snapshot_vector(old, job["entity_id"])
                now = utc_now()
                conn.execute(
                    f"""INSERT INTO {job['vector_table']} (
                            {job['vector_id']}, embedding_model, task_type, vector,
                            vector_dimension, input_hash, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT({job['vector_id']}, embedding_model, task_type)
                        DO UPDATE SET vector=excluded.vector,
                                      vector_dimension=excluded.vector_dimension,
                                      input_hash=excluded.input_hash,
                                      created_at=excluded.created_at""",
                    (job["entity_id"], model, TASK_TYPE, blob, dimension, job["input_hash"], now),
                )
                new_snapshot = {
                    "entity_id": job["entity_id"],
                    "embedding_model": model,
                    "task_type": TASK_TYPE,
                    "vector_dimension": dimension,
                    "input_hash": job["input_hash"],
                    "vector_sha256": hashlib.sha256(blob).hexdigest(),
                    "created_at": now,
                }
                action = "CREATE" if old is None else "UPDATE"
                write_audit_log(
                    conn,
                    actor_name=ACTOR_NAME,
                    actor_type="SYSTEM",
                    action=action,
                    entity_type=job["vector_table"],
                    entity_id=f"{job['entity_id']}::{model}::{TASK_TYPE}",
                    document_id=job["document_id"],
                    changed_fields=list(new_snapshot),
                    old_values=old_snapshot,
                    new_values=new_snapshot,
                    description=(
                        f"Membangun ulang embedding {job['entity_type']} "
                        f"{job['entity_id']} menggunakan {model}."
                    ),
                )
                saved += 1
    finally:
        conn.close()
    return saved, skipped_changed


def run(args: argparse.Namespace) -> int:
    db_path = Path(args.db_path).expanduser().resolve()
    postgres_backend = is_postgres_target(db_path, KNOWLEDGE_DB_PATH)
    if not postgres_backend and not db_path.is_file():
        raise FileNotFoundError(f"Database tidak ditemukan: {db_path}.")
    if args.batch_size < 1 or args.batch_size > 100:
        raise ValueError("--batch-size harus berada pada rentang 1 sampai 100.")
    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit harus minimal 1.")
    if args.max_wait < 1:
        raise ValueError("--max-wait harus minimal 1 detik.")

    route = get_active_route()
    model = route.get("model") if isinstance(route, dict) else getattr(route, "model", None)
    if not isinstance(model, str) or not model.strip():
        raise RuntimeError("Model embedding aktif tidak ditemukan pada konfigurasi Gemini.")
    model = model.strip()

    conn = connect(db_path)
    try:
        jobs = discover_missing_jobs(conn, model=model, target=args.target)
    finally:
        conn.close()

    if args.limit is not None:
        jobs = jobs[:args.limit]

    counts: dict[str, int] = defaultdict(int)
    for job in jobs:
        counts[job["entity_type"]] += 1

    print("=" * 72)
    print("SQLITE KNOWLEDGE BASE — EMBEDDING BACKFILL")
    print("=" * 72)
    print(f"Database       : {db_path}")
    print(f"Model aktif    : {model}")
    print(f"Task type      : {TASK_TYPE!r}")
    print(f"Mode           : {'APPLY' if args.apply else 'DRY RUN'}")
    print(f"Target         : {args.target}")
    print(f"Embedding hilang: {len(jobs)}")
    for entity_type in ("CHUNK", "HEADING", "SUBHEADING", "ALIAS"):
        print(f"  {entity_type:<12}: {counts.get(entity_type, 0)}")

    if not jobs:
        print("\nTidak ada embedding aktif yang perlu dibuat ulang.")
        return 0

    if not args.apply:
        print("\nDRY RUN: tidak ada request Gemini dan tidak ada perubahan database.")
        print("Jalankan ulang dengan --apply setelah memeriksa jumlah target.")
        return 0

    if postgres_backend:
        raise RuntimeError(
            "Mode --apply untuk PostgreSQL belum diaktifkan: fungsi backup saat ini "
            "hanya membuat backup file SQLite. Jangan lanjutkan rebuild vector pada "
            "Supabase sebelum strategi backup PostgreSQL disiapkan."
        )

    backup = create_backup(db_path, Path(args.backup_path) if args.backup_path else None)
    print(f"\nBackup         : {backup}")
    print("Vector legacy tidak dihapus atau diubah.")
    print("Mulai pembuatan embedding...")

    total_saved = total_conflicts = total_failed = 0
    for start in range(0, len(jobs), args.batch_size):
        batch = jobs[start:start + args.batch_size]
        texts = [job["input_text"] for job in batch]
        vectors = create_embeddings_batch(
            texts,
            batch_size=args.batch_size,
            task_type=None,
            allow_partial=True,
            max_wait=args.max_wait,
        )
        if vectors is None or len(vectors) != len(batch):
            raise RuntimeError(
                "Layanan embedding tidak mengembalikan jumlah vector yang sesuai; "
                "batch ini tidak disimpan."
            )

        saved, conflicts = save_vector_batch(
            db_path, jobs=batch, vectors=vectors, model=model
        )
        failed = sum(vector is None for vector in vectors)
        total_saved += saved
        total_conflicts += conflicts
        total_failed += failed
        print(
            f"Progress {min(start + len(batch), len(jobs))}/{len(jobs)} | "
            f"tersimpan={saved} | gagal API={failed} | berubah saat proses={conflicts}"
        )

        if failed or conflicts:
            print(
                "\nProses dihentikan agar tidak mengulang request yang gagal. "
                "Jalankan kembali setelah memperbaiki kuota/API atau data; "
                "vector yang sudah valid akan dilewati."
            )
            break

    print("\nRINGKASAN BACKFILL")
    print(f"Vector baru/diperbarui : {total_saved}")
    print(f"Gagal dari API         : {total_failed}")
    print(f"Input berubah          : {total_conflicts}")
    print(f"Backup                 : {backup}")
    print("Jalankan python -m retrival.check_sqlite_index untuk verifikasi.")
    return 0 if total_failed == 0 and total_conflicts == 0 and total_saved == len(jobs) else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Bangun ulang embedding Gemini untuk data aktif SQLite tanpa mengubah teks/struktur."
    )
    parser.add_argument("--db-path", default=str(KNOWLEDGE_DB_PATH))
    parser.add_argument("--target", choices=("all", "chunk", "metadata"), default="all")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max-wait", type=int, default=75)
    parser.add_argument("--backup-path", default=None)
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Kirim request Gemini dan simpan vector. Tanpa flag ini, hanya dry-run.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    try:
        return run(args)
    except KeyboardInterrupt:
        print("\nDibatalkan oleh pengguna. Vector yang sudah tersimpan tetap valid; jalankan ulang untuk melanjutkan.")
        return 130
    except Exception as error:
        print(f"\n[EMBEDDING BACKFILL FAILED] {type(error).__name__}: {error}")
        raise


if __name__ == "__main__":
    raise SystemExit(main())

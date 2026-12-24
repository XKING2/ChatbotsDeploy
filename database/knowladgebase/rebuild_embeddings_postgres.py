"""Rebuild stale/missing Knowledge Base embeddings directly in Supabase PostgreSQL.

Safe defaults:
- Dry-run unless --apply is provided.
- Reads active document content from Supabase schema `kb`.
- Reconstructs input text using the same builders as the KanimChat ingestion code.
- Regenerates only missing/stale/invalid vectors by default.
- Does not delete embedding rows. It UPSERTs only the current model + task_type key.
- Before writing, creates a point-in-time backup in the separate `kb_backup` schema.
- Updates source embedding_input_hash only when --repair-master-hashes is supplied
  and the canonical reconstructed input hash differs from the stored hash.
- Writes audit_logs entries for source-hash repairs and embedding changes.

Run from the KanimChat project root:
    python -m database.knowladgebase.rebuild_embeddings_postgres
    python -m database.knowladgebase.rebuild_embeddings_postgres --target chunk
    python -m database.knowladgebase.rebuild_embeddings_postgres --apply
    python -m database.knowladgebase.rebuild_embeddings_postgres --apply --repair-master-hashes

To regenerate every active vector even if it already matches:
    python -m database.knowladgebase.rebuild_embeddings_postgres --apply --force-all

The application and all ingestion/admin writers MUST be stopped while this script runs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import struct
import sys
from collections import defaultdict
from datetime import datetime, timezone
from typing import Any

from config import KB_DATABASE_BACKEND, KB_DATABASE_URL, APP_DATABASE_URL, EMBEDDING_MODEL_1
from database.embedding import create_embeddings_batch, get_active_route
from database.heading_builder import (
    build_heading_embedding_text,
    build_subheading_embedding_text,
)
from database.heading_prompt import build_heading_description, build_heading_examples

TASK_TYPE = ""
ACTOR_NAME = "Supabase PostgreSQL Embedding Rebuild"
BATCH_SIZE = 20

# All identifiers are static constants; never accept SQL identifiers from CLI input.
ENTITY_SPECS = {
    "CHUNK": {
        "master_table": "chunks",
        "id_column": "chunk_id",
        "vector_table": "chunk_embeddings",
    },
    "HEADING": {
        "master_table": "headings",
        "id_column": "heading_id",
        "vector_table": "heading_embeddings",
    },
    "SUBHEADING": {
        "master_table": "subheadings",
        "id_column": "subheading_id",
        "vector_table": "subheading_embeddings",
    },
    "ALIAS": {
        "master_table": "aliases",
        "id_column": "alias_id",
        "vector_table": "alias_embeddings",
    },
}

BACKUP_TABLES = (
    "chunk_embeddings",
    "heading_embeddings",
    "subheading_embeddings",
    "alias_embeddings",
    "chunks",
    "headings",
    "subheadings",
    "aliases",
)


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _pack_vector(vector: list[float]) -> tuple[bytes, int]:
    values = [float(value) for value in vector]
    if not values:
        raise ValueError("Embedding kosong.")
    if not all(math.isfinite(value) for value in values):
        raise ValueError("Embedding berisi NaN atau Infinity.")
    return struct.pack(f"<{len(values)}f", *values), len(values)


def _valid_vector(blob: bytes | memoryview | None, dimension: int | None) -> bool:
    if blob is None or dimension is None:
        return False
    raw = bytes(blob)
    dim = int(dimension)
    if dim < 1 or len(raw) != dim * 4:
        return False
    try:
        values = struct.unpack(f"<{dim}f", raw)
    except struct.error:
        return False
    return all(math.isfinite(value) for value in values)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str)


def _dsn() -> str:
    value = (KB_DATABASE_URL or APP_DATABASE_URL or "").strip()
    if not value:
        raise RuntimeError(
            "KB_DATABASE_URL/APP_DATABASE_URL kosong. Atur koneksi Supabase di .env."
        )
    if value.startswith("postgresql+psycopg://"):
        value = "postgresql://" + value[len("postgresql+psycopg://"):]
    elif value.startswith("postgres://"):
        value = "postgresql://" + value[len("postgres://"):]
    if not value.startswith("postgresql://"):
        raise RuntimeError("URL database bukan PostgreSQL. Script ini hanya boleh menulis ke Supabase PostgreSQL.")
    return value


def _connect():
    try:
        import psycopg
        from psycopg.rows import dict_row
    except ImportError as exc:
        raise RuntimeError('Driver psycopg belum terpasang. Jalankan: python -m pip install "psycopg[binary]>=3.2.1"') from exc

    conn = psycopg.connect(_dsn(), connect_timeout=20, row_factory=dict_row)
    try:
        conn.execute("SET search_path TO kb, public")
        conn.commit()
    except Exception:
        conn.close()
        raise
    return conn


def _active_document(conn) -> dict[str, Any]:
    rows = conn.execute(
        """SELECT document_id, original_filename, file_path
           FROM kb.documents
           WHERE status = 'ACTIVE'
           ORDER BY original_filename, document_id"""
    ).fetchall()
    if len(rows) != 1:
        raise RuntimeError(
            "Rebuild saat ini mengharuskan tepat satu dokumen ACTIVE, "
            f"tetapi ditemukan {len(rows)}. Tidak ada data yang diubah."
        )
    return dict(rows[0])


def _append_job(
    jobs: list[dict[str, Any]],
    *,
    entity_type: str,
    entity_id: str,
    input_text: str,
    stored_master_hash: str | None,
    document_id: str,
    model: str,
    conn,
    force_all: bool,
) -> None:
    if not isinstance(input_text, str) or not input_text.strip():
        raise RuntimeError(f"Teks input embedding kosong: {entity_type} {entity_id}.")

    spec = ENTITY_SPECS[entity_type]
    canonical_hash = _sha256_text(input_text)
    vector_row = conn.execute(
        f"""SELECT vector, vector_dimension, input_hash, created_at
            FROM kb.{spec['vector_table']}
            WHERE {spec['id_column']} = %s
              AND embedding_model = %s
              AND task_type = %s""",
        (entity_id, model, TASK_TYPE),
    ).fetchone()

    vector_is_current = (
        vector_row is not None
        and str(vector_row["input_hash"] or "") == canonical_hash
        and _valid_vector(vector_row["vector"], vector_row["vector_dimension"])
        and str(stored_master_hash or "") == canonical_hash
    )

    if vector_is_current and not force_all:
        return

    if str(stored_master_hash or "") != canonical_hash:
        hash_state = "MASTER_HASH_MISMATCH"
    elif vector_row is None:
        hash_state = "VECTOR_MISSING"
    elif str(vector_row["input_hash"] or "") != canonical_hash:
        hash_state = "VECTOR_HASH_STALE"
    elif not _valid_vector(vector_row["vector"], vector_row["vector_dimension"]):
        hash_state = "VECTOR_BYTES_INVALID"
    else:
        hash_state = "FORCE_ALL"

    jobs.append({
        "entity_type": entity_type,
        "entity_id": str(entity_id),
        "master_table": spec["master_table"],
        "id_column": spec["id_column"],
        "vector_table": spec["vector_table"],
        "input_text": input_text,
        "canonical_hash": canonical_hash,
        "stored_master_hash": stored_master_hash,
        "document_id": document_id,
        "old_vector": vector_row,
        "reason": hash_state,
    })


def discover_jobs(conn, *, model: str, target: str, force_all: bool) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, int]]:
    """Reconstruct canonical input strings from Supabase KB rows and find stale vectors."""
    document = _active_document(conn)
    document_id = str(document["document_id"])
    jobs: list[dict[str, Any]] = []
    active_counts: dict[str, int] = defaultdict(int)

    if target in {"all", "chunk"}:
        rows = conn.execute(
            """SELECT c.chunk_id, c.retrieval_text, c.embedding_input_hash
               FROM kb.chunks c
               JOIN kb.document_subheadings ds
                 ON ds.document_subheading_id = c.document_subheading_id
               JOIN kb.document_headings dh
                 ON dh.document_heading_id = ds.document_heading_id
               JOIN kb.documents d ON d.document_id = dh.document_id
               WHERE d.document_id = %s AND d.status = 'ACTIVE'
               ORDER BY dh.display_order, ds.display_order, c.chunk_index""",
            (document_id,),
        ).fetchall()
        for row in rows:
            active_counts["CHUNK"] += 1
            _append_job(
                jobs, entity_type="CHUNK", entity_id=str(row["chunk_id"]),
                input_text=str(row["retrieval_text"] or ""),
                stored_master_hash=row["embedding_input_hash"],
                document_id=document_id, model=model, conn=conn, force_all=force_all,
            )

    if target in {"all", "metadata"}:
        heading_rows = conn.execute(
            """SELECT h.heading_id, h.heading_text, h.embedding_input_hash,
                      MIN(dh.display_order) AS first_display_order
               FROM kb.headings h
               JOIN kb.document_headings dh ON dh.heading_id = h.heading_id
               JOIN kb.documents d ON d.document_id = dh.document_id
               WHERE d.document_id = %s AND d.status = 'ACTIVE'
               GROUP BY h.heading_id, h.heading_text, h.embedding_input_hash
               ORDER BY MIN(dh.display_order), h.heading_text""",
            (document_id,),
        ).fetchall()

        subheading_rows = conn.execute(
            """SELECT s.subheading_id, s.heading_id, s.subheading_text
               FROM kb.document_headings dh
               JOIN kb.documents d ON d.document_id = dh.document_id
               JOIN kb.document_subheadings ds
                 ON ds.document_heading_id = dh.document_heading_id
               JOIN kb.subheadings s ON s.subheading_id = ds.subheading_id
               WHERE dh.document_id = %s AND d.status = 'ACTIVE'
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

        for row in heading_rows:
            heading_id = str(row["heading_id"])
            aliases = [
                str(item["alias_text"])
                for item in conn.execute(
                    """SELECT alias_text FROM kb.aliases
                       WHERE heading_id = %s AND alias_scope = 'HEADING'
                       ORDER BY display_order, alias_id""",
                    (heading_id,),
                ).fetchall()
            ]
            input_text = build_heading_embedding_text(
                heading=str(row["heading_text"]),
                aliases=aliases,
                subheadings=subheadings_by_heading.get(heading_id, []),
            )
            active_counts["HEADING"] += 1
            _append_job(
                jobs, entity_type="HEADING", entity_id=heading_id,
                input_text=input_text,
                stored_master_hash=row["embedding_input_hash"],
                document_id=document_id, model=model, conn=conn, force_all=force_all,
            )

        active_subheadings: dict[str, dict[str, Any]] = {}
        for row in subheading_rows:
            subheading_id = str(row["subheading_id"])
            active_subheadings.setdefault(subheading_id, dict(row))

        for subheading_id, row in active_subheadings.items():
            heading_id = str(row["heading_id"])
            heading = conn.execute(
                "SELECT heading_text FROM kb.headings WHERE heading_id = %s",
                (heading_id,),
            ).fetchone()
            if heading is None:
                raise RuntimeError(f"Heading induk tidak ditemukan untuk subheading {subheading_id}.")
            heading_text = str(heading["heading_text"])
            subheading_text = str(row["subheading_text"])
            input_text = build_subheading_embedding_text(
                heading=heading_text,
                subheading=subheading_text,
                description=build_heading_description(subheading_text, heading_text),
                examples=build_heading_examples(subheading_text, heading_text),
            )
            master = conn.execute(
                "SELECT embedding_input_hash FROM kb.subheadings WHERE subheading_id = %s",
                (subheading_id,),
            ).fetchone()
            active_counts["SUBHEADING"] += 1
            _append_job(
                jobs, entity_type="SUBHEADING", entity_id=subheading_id,
                input_text=input_text,
                stored_master_hash=master["embedding_input_hash"] if master else None,
                document_id=document_id, model=model, conn=conn, force_all=force_all,
            )

        alias_rows = conn.execute(
            """SELECT a.alias_id, a.alias_scope, a.heading_id, a.subheading_id,
                      a.alias_text, a.embedding_input_hash,
                      h.heading_text, s.subheading_text
               FROM kb.aliases a
               JOIN kb.headings h ON h.heading_id = a.heading_id
               LEFT JOIN kb.subheadings s ON s.subheading_id = a.subheading_id
               WHERE (
                   (a.alias_scope = 'HEADING' AND EXISTS (
                       SELECT 1 FROM kb.document_headings dh
                       JOIN kb.documents d ON d.document_id = dh.document_id
                       WHERE dh.heading_id = a.heading_id
                         AND dh.document_id = %s AND d.status = 'ACTIVE'
                   ))
                   OR
                   (a.alias_scope = 'SUBHEADING' AND EXISTS (
                       SELECT 1 FROM kb.document_subheadings ds
                       JOIN kb.document_headings dh
                         ON dh.document_heading_id = ds.document_heading_id
                       JOIN kb.documents d ON d.document_id = dh.document_id
                       WHERE ds.subheading_id = a.subheading_id
                         AND dh.document_id = %s AND d.status = 'ACTIVE'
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
                raise RuntimeError(f"alias_scope tidak dikenal: {row['alias_scope']}.")

            active_counts["ALIAS"] += 1
            _append_job(
                jobs, entity_type="ALIAS", entity_id=str(row["alias_id"]),
                input_text=input_text,
                stored_master_hash=row["embedding_input_hash"],
                document_id=document_id, model=model, conn=conn, force_all=force_all,
            )

    return document, jobs, dict(active_counts)


def summarize_jobs(jobs: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = defaultdict(int)
    for job in jobs:
        counts[job["entity_type"]] += 1
    return dict(counts)


def _backup_supabase(conn) -> dict[str, str]:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    backups: dict[str, str] = {}
    with conn.transaction():
        conn.execute("CREATE SCHEMA IF NOT EXISTS kb_backup")
        conn.execute("REVOKE ALL ON SCHEMA kb_backup FROM PUBLIC")
        for table in BACKUP_TABLES:
            backup_name = f"embedding_rebuild_{stamp}_{table}"
            conn.execute(
                f'CREATE TABLE kb_backup."{backup_name}" AS SELECT * FROM kb."{table}"'
            )
            backups[table] = f"kb_backup.{backup_name}"
    return backups


def _write_audit(conn, *, action: str, entity_type: str, entity_id: str,
                 document_id: str, changed_fields: list[str],
                 old_values: dict[str, Any], new_values: dict[str, Any],
                 description: str) -> None:
    conn.execute(
        """INSERT INTO kb.audit_logs (
               actor_id, actor_name, actor_type, action,
               entity_type, entity_id, document_id, batch_id,
               changed_fields, old_values, new_values,
               description, created_at
           ) VALUES (%s, %s, 'SYSTEM', %s, %s, %s, %s, NULL, %s, %s, %s, %s, %s)""",
        (
            None, ACTOR_NAME, action, entity_type, entity_id, document_id,
            _json(changed_fields), _json(old_values), _json(new_values),
            description, _utc_now(),
        ),
    )


def _snapshot_vector(row: dict[str, Any] | None) -> dict[str, Any]:
    if row is None:
        return {}
    raw = bytes(row["vector"])
    return {
        "embedding_model": row["embedding_model"],
        "task_type": row["task_type"],
        "vector_dimension": row["vector_dimension"],
        "input_hash": row["input_hash"],
        "vector_sha256": hashlib.sha256(raw).hexdigest(),
        "created_at": row["created_at"],
    }


def _persist_batch(conn, *, batch: list[dict[str, Any]], vectors: list[list[float] | None],
                   model: str, dimension_guard: dict[str, int | None]) -> tuple[int, int, int]:
    saved = failed = conflicts = 0
    with conn.transaction():
        for job, vector in zip(batch, vectors):
            if vector is None:
                failed += 1
                continue

            blob, dimension = _pack_vector(vector)
            if dimension_guard["value"] is None:
                dimension_guard["value"] = dimension
            elif dimension_guard["value"] != dimension:
                raise RuntimeError(
                    f"Dimensi embedding berubah: {dimension}, sebelumnya {dimension_guard['value']}. "
                    "Batch dibatalkan."
                )

            # Lock master row and reject concurrent content/hash changes.
            master = conn.execute(
                f"""SELECT embedding_input_hash
                    FROM kb.{job['master_table']}
                    WHERE {job['id_column']} = %s
                    FOR UPDATE""",
                (job["entity_id"],),
            ).fetchone()
            if master is None or master["embedding_input_hash"] != job["stored_master_hash"]:
                conflicts += 1
                continue

            now = _utc_now()
            if str(master["embedding_input_hash"] or "") != job["canonical_hash"]:
                if not job.get("repair_master_hashes"):
                    raise RuntimeError(
                        f"Master hash {job['entity_type']} {job['entity_id']} berbeda dari hash teks. "
                        "Jalankan dengan --repair-master-hashes setelah memeriksa dry-run."
                    )
                conn.execute(
                    f"""UPDATE kb.{job['master_table']}
                        SET embedding_input_hash = %s, updated_at = %s
                        WHERE {job['id_column']} = %s""",
                    (job["canonical_hash"], now, job["entity_id"]),
                )
                _write_audit(
                    conn,
                    action="UPDATE",
                    entity_type=job["master_table"],
                    entity_id=job["entity_id"],
                    document_id=job["document_id"],
                    changed_fields=["embedding_input_hash"],
                    old_values={"embedding_input_hash": master["embedding_input_hash"]},
                    new_values={"embedding_input_hash": job["canonical_hash"]},
                    description=(
                        f"Memperbaiki hash input embedding {job['entity_type']} "
                        "berdasarkan teks representasi kanonis saat rebuild PostgreSQL."
                    ),
                )

            old = conn.execute(
                f"""SELECT * FROM kb.{job['vector_table']}
                    WHERE {job['id_column']} = %s
                      AND embedding_model = %s
                      AND task_type = %s
                    FOR UPDATE""",
                (job["entity_id"], model, TASK_TYPE),
            ).fetchone()
            conn.execute(
                f"""INSERT INTO kb.{job['vector_table']} (
                        {job['id_column']}, embedding_model, task_type,
                        vector, vector_dimension, input_hash, created_at
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT ({job['id_column']}, embedding_model, task_type)
                    DO UPDATE SET
                        vector = EXCLUDED.vector,
                        vector_dimension = EXCLUDED.vector_dimension,
                        input_hash = EXCLUDED.input_hash,
                        created_at = EXCLUDED.created_at""",
                (
                    job["entity_id"], model, TASK_TYPE, blob, dimension,
                    job["canonical_hash"], now,
                ),
            )

            new_snapshot = {
                "embedding_model": model,
                "task_type": TASK_TYPE,
                "vector_dimension": dimension,
                "input_hash": job["canonical_hash"],
                "vector_sha256": hashlib.sha256(blob).hexdigest(),
                "created_at": now,
            }
            action = "CREATE" if old is None else "UPDATE"
            _write_audit(
                conn,
                action=action,
                entity_type=job["vector_table"],
                entity_id=f"{job['entity_id']}::{model}::{TASK_TYPE}",
                document_id=job["document_id"],
                changed_fields=list(new_snapshot.keys()),
                old_values=_snapshot_vector(old),
                new_values=new_snapshot,
                description=(
                    f"Rebuild embedding {job['entity_type']} {job['entity_id']} "
                    f"menggunakan {model} melalui PostgreSQL."
                ),
            )
            saved += 1

    return saved, failed, conflicts


def _postcheck(conn, *, document_id: str, model: str, target: str) -> dict[str, dict[str, int]]:
    specs = {
        "CHUNK": ("chunks", "chunk_id", "chunk_embeddings"),
        "HEADING": ("headings", "heading_id", "heading_embeddings"),
        "SUBHEADING": ("subheadings", "subheading_id", "subheading_embeddings"),
        "ALIAS": ("aliases", "alias_id", "alias_embeddings"),
    }
    results: dict[str, dict[str, int]] = {}
    for entity_type, (master, id_col, vector_table) in specs.items():
        if target == "chunk" and entity_type != "CHUNK":
            continue
        if target == "metadata" and entity_type == "CHUNK":
            continue
        if entity_type == "CHUNK":
            active_sql = """SELECT DISTINCT m.chunk_id, m.embedding_input_hash
                FROM kb.chunks m
                JOIN kb.document_subheadings ds ON ds.document_subheading_id=m.document_subheading_id
                JOIN kb.document_headings dh ON dh.document_heading_id=ds.document_heading_id
                JOIN kb.documents d ON d.document_id=dh.document_id
                WHERE d.document_id=%s AND d.status='ACTIVE'"""
        elif entity_type == "HEADING":
            active_sql = """SELECT DISTINCT m.heading_id, m.embedding_input_hash
                FROM kb.headings m
                JOIN kb.document_headings dh ON dh.heading_id=m.heading_id
                JOIN kb.documents d ON d.document_id=dh.document_id
                WHERE d.document_id=%s AND d.status='ACTIVE'"""
        elif entity_type == "SUBHEADING":
            active_sql = """SELECT DISTINCT m.subheading_id, m.embedding_input_hash
                FROM kb.subheadings m
                JOIN kb.document_subheadings ds ON ds.subheading_id=m.subheading_id
                JOIN kb.document_headings dh ON dh.document_heading_id=ds.document_heading_id
                JOIN kb.documents d ON d.document_id=dh.document_id
                WHERE d.document_id=%s AND d.status='ACTIVE'"""
        else:
            active_sql = """SELECT DISTINCT m.alias_id, m.embedding_input_hash
                FROM kb.aliases m
                WHERE (
                    (m.alias_scope='HEADING' AND EXISTS (
                        SELECT 1 FROM kb.document_headings dh
                        JOIN kb.documents d ON d.document_id=dh.document_id
                        WHERE dh.heading_id=m.heading_id AND d.document_id=%s AND d.status='ACTIVE'
                    )) OR
                    (m.alias_scope='SUBHEADING' AND EXISTS (
                        SELECT 1 FROM kb.document_subheadings ds
                        JOIN kb.document_headings dh ON dh.document_heading_id=ds.document_heading_id
                        JOIN kb.documents d ON d.document_id=dh.document_id
                        WHERE ds.subheading_id=m.subheading_id AND d.document_id=%s AND d.status='ACTIVE'
                    ))
                )"""
        params = (document_id, document_id) if entity_type == "ALIAS" else (document_id,)
        active_rows = conn.execute(active_sql, params).fetchall()
        valid = 0
        for item in active_rows:
            row = conn.execute(
                f"""SELECT vector, vector_dimension, input_hash
                    FROM kb.{vector_table}
                    WHERE {id_col}=%s AND embedding_model=%s AND task_type=%s""",
                (item[id_col], model, TASK_TYPE),
            ).fetchone()
            if (
                row is not None
                and row["input_hash"] == item["embedding_input_hash"]
                and _valid_vector(row["vector"], row["vector_dimension"])
            ):
                valid += 1
        results[entity_type] = {"active": len(active_rows), "valid": valid, "missing_or_stale": len(active_rows) - valid}
    return results


def run(args: argparse.Namespace) -> int:
    backend = str(KB_DATABASE_BACKEND or "").strip().lower()
    if backend not in {"postgres", "postgresql", "supabase"}:
        raise RuntimeError(
            "KB_DATABASE_BACKEND belum 'postgres'. Pastikan .env memilih PostgreSQL "
            "sebelum menjalankan script ini."
        )
    if not EMBEDDING_MODEL_1:
        raise RuntimeError("EMBEDDING_MODEL_1 belum diatur di .env.")
    if args.batch_size < 1 or args.batch_size > 100:
        raise ValueError("--batch-size harus 1 sampai 100.")
    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit harus minimal 1.")
    if args.max_wait < 1:
        raise ValueError("--max-wait harus minimal 1 detik.")

    # database.embedding.get_active_route() currently returns the raw route
    # configuration dictionary from EMBEDDING_ROUTES, not a Route instance.
    # Support both shapes to remain compatible with the embedding module.
    route_config = get_active_route()
    if isinstance(route_config, dict):
        model = route_config.get("model")
        route_name = route_config.get("name") or "Primary"
        route_api_key = str(route_config.get("api_key") or "").strip()
    else:
        model = getattr(route_config, "model", None)
        route_name = getattr(route_config, "name", "Primary")
        route_api_key = str(getattr(route_config, "api_key", "") or "").strip()

    if not model:
        raise RuntimeError(
            "Model embedding belum dikonfigurasi. Periksa EMBEDDING_MODEL_1 di .env. "
            "Catatan: LLM_MODEL adalah model generatif/chat dan bukan model embedding."
        )
    if not route_api_key:
        raise RuntimeError(
            "API key untuk route embedding utama kosong. Atur GEMINI_API_KEY_1 "
            "atau GEMINI_API_KEY di .env. Nilai API key tidak akan ditampilkan."
        )

    model = str(model).strip()
    configured_model = str(EMBEDDING_MODEL_1 or "").strip()
    if not configured_model:
        raise RuntimeError("EMBEDDING_MODEL_1 belum diatur di .env.")
    if model != configured_model:
        raise RuntimeError(
            f"Model route aktif ({model}) berbeda dari EMBEDDING_MODEL_1 ({configured_model}). "
            "Samakan konfigurasi sebelum rebuild."
        )

    # Force a real Gemini request; do not reuse potentially stale local cache vectors.
    import database.embedding as embedding_module
    embedding_module.USE_CACHE = False
    embedding_module._cache = None

    conn = _connect()
    try:
        server = conn.execute("SELECT current_database() AS db, current_user AS usr, version() AS version").fetchone()
        document, jobs, active_counts = discover_jobs(
            conn, model=model, target=args.target, force_all=args.force_all
        )
        if args.limit is not None:
            jobs = jobs[:args.limit]

        print("=" * 76)
        print("KANIMCHAT — SUPABASE POSTGRESQL EMBEDDING REBUILD")
        print("=" * 76)
        print(f"Database        : {server['db']}")
        print(f"User            : {server['usr']}")
        print(f"Server          : {server['version'].splitlines()[0]}")
        print(f"Active document : {document['original_filename']} ({document['document_id']})")
        print(f"Embedding route : {route_name}")
        print(f"Embedding model : {model}")
        print("Embedding API key: configured (value hidden)")
        print(f"Task type       : {TASK_TYPE!r}")
        print(f"Target          : {args.target}")
        print(f"Mode            : {'APPLY' if args.apply else 'DRY RUN'}")
        print(f"Force all       : {args.force_all}")
        print("\nACTIVE ENTITY COUNTS")
        for key in ("CHUNK", "HEADING", "SUBHEADING", "ALIAS"):
            if key in active_counts:
                print(f"  {key:<12}: {active_counts[key]}")
        print(f"\nVectors to rebuild: {len(jobs)}")
        job_counts = summarize_jobs(jobs)
        for key in ("CHUNK", "HEADING", "SUBHEADING", "ALIAS"):
            if key in active_counts:
                print(f"  {key:<12}: {job_counts.get(key, 0)}")
        reasons: dict[str, int] = defaultdict(int)
        master_hash_mismatches = 0
        for job in jobs:
            reasons[job["reason"]] += 1
            if job["reason"] == "MASTER_HASH_MISMATCH":
                master_hash_mismatches += 1
        print("\nREBUILD REASONS")
        for key in sorted(reasons):
            print(f"  {key:<24}: {reasons[key]}")
        print(f"  {'MASTER HASH MISMATCH':<24}: {master_hash_mismatches}")
        if master_hash_mismatches:
            print("\nMASTER HASH MISMATCH SAMPLES (max 10)")
            shown = 0
            for job in jobs:
                if job["reason"] != "MASTER_HASH_MISMATCH":
                    continue
                old_hash = str(job["stored_master_hash"] or "<NULL>")
                print(
                    f"  {job['entity_type']} {job['entity_id']} | "
                    f"stored={old_hash[:16]} | canonical={job['canonical_hash'][:16]}"
                )
                shown += 1
                if shown >= 10:
                    break

        if args.limit is not None:
            print(f"\nLIMIT: hanya {len(jobs)} job pertama yang diproses dalam urutan deterministik.")

        if not jobs:
            print("\nTidak ada vector aktif yang hilang/stale/invalid untuk model dan task ini.")
            return 0

        for job in jobs:
            job["repair_master_hashes"] = bool(args.repair_master_hashes)

        if not args.apply:
            print("\nDRY RUN: belum ada request Gemini dan belum ada perubahan Supabase.")
            print("Periksa jumlah target. Jalankan dengan --apply untuk mulai re-embedding.")
            if master_hash_mismatches:
                print("PERHATIAN: ada master hash berbeda dari teks kanonis.")
                print("Jika teks representasi yang dibangun memang benar, gunakan --repair-master-hashes saat apply.")
            return 0

        if master_hash_mismatches and not args.repair_master_hashes:
            raise RuntimeError(
                f"Ditemukan {master_hash_mismatches} master hash yang berbeda dari teks kanonis. "
                "Untuk mencegah vector diberi hash yang salah, proses dihentikan. "
                "Periksa dry-run lalu jalankan ulang dengan --repair-master-hashes hanya jika "
                "teks canonical dari builder memang sudah benar."
            )

        # Finish the discovery read transaction before creating durable backups.
        conn.commit()
        print("\nSebelum request Gemini, membuat backup 8 tabel sumber/vector di schema kb_backup...")
        backups = _backup_supabase(conn)
        for table, backup_name in backups.items():
            print(f"  {table:<24} -> {backup_name}")

        total_saved = total_failed = total_conflicts = 0
        dimension_guard: dict[str, int | None] = {"value": None}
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
                    "Jumlah response embedding tidak sesuai dengan jumlah teks. "
                    "Batch ini tidak ditulis. Backup Supabase sudah tersedia."
                )

            # Validate every non-null vector before opening the write transaction.
            for vector in vectors:
                if vector is not None:
                    _pack_vector(vector)
                    if dimension_guard["value"] is None:
                        dimension_guard["value"] = len(vector)
                    elif dimension_guard["value"] != len(vector):
                        raise RuntimeError(
                            f"Dimensi embedding berubah: {len(vector)}, "
                            f"sebelumnya {dimension_guard['value']}. Batch tidak ditulis."
                        )

            saved, failed, conflicts = _persist_batch(
                conn,
                batch=batch,
                vectors=vectors,
                model=model,
                dimension_guard=dimension_guard,
            )
            total_saved += saved
            total_failed += failed
            total_conflicts += conflicts
            print(
                f"Progress {min(start + len(batch), len(jobs))}/{len(jobs)} | "
                f"updated={saved} | API_failed={failed} | concurrent_conflicts={conflicts}"
            )
            if failed or conflicts:
                print("Batch berikutnya dihentikan. Jalankan ulang dry-run untuk melihat sisa vector yang perlu dibuat.")
                break

        print("\nPOST-REBUILD VALIDATION")
        post = _postcheck(conn, document_id=str(document["document_id"]), model=model, target=args.target)
        all_clean = True
        for entity_type, stats in post.items():
            print(
                f"{entity_type:<12}: active={stats['active']} | valid={stats['valid']} | "
                f"missing/stale={stats['missing_or_stale']}"
            )
            if stats["missing_or_stale"]:
                all_clean = False

        print("\nSUMMARY")
        print(f"Vectors inserted/updated : {total_saved}")
        print(f"API failures              : {total_failed}")
        print(f"Concurrent conflicts      : {total_conflicts}")
        print(f"Embedding dimension       : {dimension_guard['value']}")
        print("Backup schema             : kb_backup")
        print("Backup tables             : 8")
        if all_clean and total_failed == 0 and total_conflicts == 0:
            print("RESULT: PASS — all active vectors for selected target/model/task are valid.")
            return 0
        print("RESULT: INCOMPLETE — some active vectors still need attention; rerun dry-run.")
        return 1
    finally:
        conn.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Rebuild stale/missing KanimChat Knowledge Base embeddings directly in Supabase PostgreSQL."
    )
    parser.add_argument("--target", choices=("all", "chunk", "metadata"), default="all")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max-wait", type=int, default=75)
    parser.add_argument("--force-all", action="store_true", help="Regenerate every active vector, including already-valid ones.")
    parser.add_argument("--repair-master-hashes", action="store_true", help="Update master embedding_input_hash to the hash of canonical rebuilt input text; audited and backed up.")
    parser.add_argument("--apply", action="store_true", help="Send Gemini requests and write new vectors to Supabase. Without this flag, dry-run only.")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.repair_master_hashes and not args.apply:
        raise SystemExit("--repair-master-hashes hanya boleh digunakan bersama --apply.")
    if args.force_all and not args.apply:
        print("INFO: --force-all akan membangun ulang seluruh vector saat --apply digunakan.")
    if args.apply:
        print("\nPERINGATAN: mode APPLY akan mengubah vector dan, jika diminta, hash input di Supabase.")
        print("Pastikan Flask, ingestion, dan proses admin yang menulis Knowledge Base sudah dihentikan.")
        confirmation = input("Ketik REBUILD ACTIVE EMBEDDINGS IN SUPABASE untuk melanjutkan: ").strip()
        if confirmation != "REBUILD ACTIVE EMBEDDINGS IN SUPABASE":
            print("Konfirmasi tidak cocok. Tidak ada perubahan yang dilakukan.")
            return 2
    try:
        return run(args)
    except KeyboardInterrupt:
        print("\nDibatalkan. Batch yang sudah selesai tetap tersimpan dan backup tetap tersedia.")
        return 130
    except Exception as exc:
        print(f"\n[POSTGRES EMBEDDING REBUILD FAILED] {type(exc).__name__}: {exc}")
        raise


if __name__ == "__main__":
    raise SystemExit(main())

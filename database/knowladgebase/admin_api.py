"""Flask API for the Knowledge Base admin workspace.

The active data backend is selected by knowledge_base_db: local SQLite for
local development/tests and Supabase PostgreSQL on Vercel. Partial PDF updates
are uploaded to Supabase Storage and applied transactionally to the master KB.
Read operations expose documents, Heading/Subheading trees, chunks and audit logs.
"""
from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
import tempfile
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

from flask import Blueprint, jsonify, request
from werkzeug.utils import secure_filename
from flask_login import current_user, login_required

from database.hashing import compute_hash
from .knowledge_base_db import DB_PATH, connect, transaction, utc_now, write_audit_log
from .knowledge_base_repository import AuditActor
from .single_master_service import SingleMasterDocumentService
from .supabase_storage import SupabaseStorage, SupabaseStorageError
from .ingestion_service import _pack_vector
from .console_report import ConsoleReporter

logger = logging.getLogger(__name__)


def _terminal_log(scope: str, message: str, **details: Any) -> None:
    timestamp = datetime.now().astimezone().strftime("%H:%M:%S")
    extra = " | ".join(f"{key}={value}" for key, value in details.items() if value is not None)
    suffix = f" | {extra}" if extra else ""
    print(f"[{timestamp}] [KB][ADMIN][{scope}] {message}{suffix}", flush=True)


admin_kb_bp = Blueprint(
    "admin_kb",
    __name__,
    url_prefix="/admin/api/knowledge-base",
)


def _actor() -> AuditActor:
    return AuditActor(
        name=(getattr(current_user, "email", None) or "Admin").strip(),
        actor_type="ADMIN",
        actor_id=getattr(current_user, "id", None),
    )


def _error(message: str, status: int = 400):
    return jsonify({"success": False, "message": message}), status


def _connect():
    return connect(DB_PATH)


def _safe_int(value: Any, default: int, minimum: int, maximum: int) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError):
        return default
    return max(minimum, min(maximum, number))


@admin_kb_bp.get("/summary")
@login_required
def summary():
    conn = _connect()
    try:
        counts = {}
        for table in (
            "documents", "headings", "document_headings", "subheadings",
            "document_subheadings", "chunks", "chunk_embeddings", "aliases",
            "heading_embeddings", "subheading_embeddings", "alias_embeddings",
            "ingestion_batches", "audit_logs",
        ):
            counts[table] = conn.execute(
                f'SELECT COUNT(*) FROM "{table}"'
            ).fetchone()[0]

        is_postgres = bool(getattr(conn, "is_postgres", False))

        if is_postgres:
            metadata = conn.execute(
                """SELECT
                       current_database() AS database_name,
                       current_schema() AS schema_name,
                       COALESCE((
                           SELECT SUM(pg_total_relation_size(c.oid))
                           FROM pg_class c
                           JOIN pg_namespace n ON n.oid = c.relnamespace
                           WHERE n.nspname = current_schema()
                             AND c.relkind IN ('r', 'm')
                       ), 0) AS database_size_bytes"""
            ).fetchone()

            database_name = metadata["database_name"]
            database_schema = metadata["schema_name"]
            database_label = f"{database_name}.{database_schema}"
            database_type = "postgresql"
            size_scope = "schema"
            db_bytes = int(metadata["database_size_bytes"] or 0)

        else:
            database_label = str(DB_PATH)
            database_name = None
            database_schema = None
            database_type = "sqlite"
            size_scope = "database_file"
            db_bytes = DB_PATH.stat().st_size if DB_PATH.exists() else 0

        size_value = float(db_bytes)
        size_unit = "B"

        for unit in ("KB", "MB", "GB", "TB"):
            if size_value < 1024:
                break
            size_value /= 1024
            size_unit = unit

        size_label = f"{size_value:.2f} {size_unit}"

        recent = conn.execute(
            """SELECT audit_id, actor_name, action, entity_type, description, created_at
               FROM audit_logs ORDER BY audit_id DESC LIMIT 5"""
        ).fetchall()

        return jsonify({
            "success": True,
            "database": database_label,
            "database_type": database_type,
            "database_name": database_name,
            "database_schema": database_schema,
            "database_size_bytes": db_bytes,
            "database_size_label": size_label,
            "database_size_scope": size_scope,
            "counts": counts,
            "recent_activity": [dict(row) for row in recent],
        })

    except Exception:
        logger.exception("Gagal membaca ringkasan Knowledge Base.")
        return _error("Gagal membaca ringkasan Knowledge Base.", 500)

    finally:
        conn.close()


@admin_kb_bp.get("/documents")
@login_required
def documents():
    conn = _connect()
    try:
        rows = conn.execute(
            """SELECT d.document_id, d.original_filename, d.stored_filename,
                      d.file_path, d.file_sha256, d.file_size_bytes, d.status,
                      d.created_at, d.updated_at,
                      COUNT(DISTINCT dh.document_heading_id) AS heading_occurrences,
                      COUNT(DISTINCT ds.document_subheading_id) AS subheading_occurrences,
                      COUNT(DISTINCT c.chunk_id) AS chunk_count
               FROM documents d
               LEFT JOIN document_headings dh ON dh.document_id = d.document_id
               LEFT JOIN document_subheadings ds
                 ON ds.document_heading_id = dh.document_heading_id
               LEFT JOIN chunks c ON c.document_subheading_id = ds.document_subheading_id
               WHERE d.status='ACTIVE'
               GROUP BY d.document_id
               ORDER BY d.created_at DESC, d.original_filename COLLATE NOCASE"""
        ).fetchall()
        return jsonify({"success": True, "documents": [dict(row) for row in rows]})
    except Exception:
        return _error("Gagal mengambil daftar dokumen.", 500)
    finally:
        conn.close()


@admin_kb_bp.get("/documents/<document_id>/tree")
@login_required
def document_tree(document_id: str):
    conn = _connect()
    try:
        document = conn.execute(
            "SELECT document_id, original_filename, file_path, status FROM documents WHERE document_id=?",
            (document_id,),
        ).fetchone()
        if document is None:
            return _error("Dokumen tidak ditemukan.", 404)

        heading_rows = conn.execute(
            """SELECT dh.document_heading_id, dh.heading_id, dh.occurrence_no,
                      dh.display_order, dh.page_start, dh.page_end, h.heading_text
               FROM document_headings dh
               JOIN headings h ON h.heading_id = dh.heading_id
               WHERE dh.document_id=?
               ORDER BY dh.display_order, dh.occurrence_no""",
            (document_id,),
        ).fetchall()
        tree = []
        for heading in heading_rows:
            sub_rows = conn.execute(
                """SELECT ds.document_subheading_id, ds.subheading_id,
                          ds.occurrence_no, ds.display_order, ds.page_start, ds.page_end,
                          s.subheading_text,
                          COUNT(c.chunk_id) AS chunk_count
                   FROM document_subheadings ds
                   JOIN subheadings s ON s.subheading_id=ds.subheading_id
                   LEFT JOIN chunks c ON c.document_subheading_id=ds.document_subheading_id
                   WHERE ds.document_heading_id=?
                   GROUP BY
                       ds.document_subheading_id,
                       ds.subheading_id,
                       ds.occurrence_no,
                       ds.display_order,
                       ds.page_start,
                       ds.page_end,
                       s.subheading_text
                   ORDER BY ds.display_order, ds.occurrence_no""",
                (heading["document_heading_id"],),
            ).fetchall()
            tree.append({
                **dict(heading),
                "subheadings": [dict(row) for row in sub_rows],
            })
        return jsonify({
            "success": True,
            "document": dict(document),
            "headings": tree,
        })
    except Exception:
        return _error("Gagal membaca struktur dokumen.", 500)
    finally:
        conn.close()


@admin_kb_bp.get("/chunks")
@login_required
def chunks():
    document_id = request.args.get("document_id", "").strip()
    document_subheading_id = request.args.get("document_subheading_id", "").strip()
    query = request.args.get("q", "").strip()
    limit = _safe_int(request.args.get("limit"), 50, 1, 200)
    offset = _safe_int(request.args.get("offset"), 0, 0, 1000000)

    clauses: list[str] = []
    params: list[Any] = []
    if document_id:
        clauses.append("dh.document_id=?")
        params.append(document_id)
    if document_subheading_id:
        clauses.append("ds.document_subheading_id=?")
        params.append(document_subheading_id)
    if query:
        clauses.append("(c.display_text LIKE ? OR c.retrieval_text LIKE ? OR h.heading_text LIKE ? OR s.subheading_text LIKE ? OR d.original_filename LIKE ?)")
        like = f"%{query}%"
        params.extend([like] * 5)

    where_sql = " WHERE " + " AND ".join(clauses) if clauses else ""
    base = """FROM chunks c
              JOIN document_subheadings ds ON ds.document_subheading_id=c.document_subheading_id
              JOIN document_headings dh ON dh.document_heading_id=ds.document_heading_id
              JOIN documents d ON d.document_id=dh.document_id
              JOIN headings h ON h.heading_id=dh.heading_id
              JOIN subheadings s ON s.subheading_id=ds.subheading_id"""
    conn = _connect()
    try:
        total = conn.execute("SELECT COUNT(*) " + base + where_sql, params).fetchone()[0]
        rows = conn.execute(
            """SELECT c.chunk_id, c.chunk_index, c.total_chunks, c.display_text,
                      c.retrieval_text, c.content_hash, c.embedding_input_hash,
                      c.page_start, c.page_end, c.updated_at,
                      d.document_id, d.original_filename,
                      dh.document_heading_id, h.heading_id, h.heading_text,
                      ds.document_subheading_id, s.subheading_id, s.subheading_text,
                      (SELECT COUNT(*) FROM chunk_embeddings ce WHERE ce.chunk_id=c.chunk_id
                        AND ce.input_hash=c.embedding_input_hash) AS embedding_count
               """ + base + where_sql + " ORDER BY d.original_filename, dh.display_order, ds.display_order, c.chunk_index LIMIT ? OFFSET ?",
            params + [limit, offset],
        ).fetchall()
        return jsonify({
            "success": True,
            "total": total,
            "limit": limit,
            "offset": offset,
            "chunks": [dict(row) for row in rows],
        })
    except Exception:
        return _error("Gagal mengambil data chunk.", 500)
    finally:
        conn.close()


def _get_active_embedding_model() -> str:
    """Return the model configured as the active embedding route."""
    from database.embedding import get_active_route

    route = get_active_route()
    if isinstance(route, dict):
        model = route.get("model")
    else:
        model = getattr(route, "model", None)
    if not isinstance(model, str) or not model.strip():
        raise RuntimeError("Model embedding aktif tidak ditemukan pada konfigurasi route.")
    return model.strip()


def _create_embedding_vector(retrieval_text: str) -> tuple[str, str, bytes, int]:
    """Create one vector for the exact retrieval text and return its DB payload."""
    from database.embedding import create_embeddings_batch

    model = _get_active_embedding_model()
    vectors = create_embeddings_batch(
        [retrieval_text],
        batch_size=1,
        task_type=None,
    )
    if vectors is None or len(vectors) != 1 or vectors[0] is None:
        raise RuntimeError(
            "Layanan embedding tidak mengembalikan vector. Periksa kuota/API key "
            "Gemini dan coba ulang; isi Chunk belum diubah."
        )
    blob, dimension = _pack_vector(vectors[0])
    return model, "", blob, dimension


def _embedding_snapshot(row: sqlite3.Row | dict[str, Any]) -> dict[str, Any]:
    vector_blob = row["vector"]
    return {
        "chunk_id": row["chunk_id"],
        "embedding_model": row["embedding_model"],
        "task_type": row["task_type"],
        "vector_dimension": row["vector_dimension"],
        "input_hash": row["input_hash"],
        "vector_sha256": hashlib.sha256(vector_blob).hexdigest(),
        "created_at": row["created_at"],
    }


def _delete_stale_embeddings(
    conn: sqlite3.Connection,
    *,
    chunk_id: str,
    document_id: str,
    expected_hash: str,
    actor: AuditActor,
) -> int:
    """Remove only embeddings built from outdated text, with audit history."""
    rows = conn.execute(
        "SELECT * FROM chunk_embeddings WHERE chunk_id=? AND input_hash<>?",
        (chunk_id, expected_hash),
    ).fetchall()
    for row in rows:
        snapshot = _embedding_snapshot(row)
        write_audit_log(
            conn,
            actor_id=actor.actor_id,
            actor_name=actor.name,
            actor_type=actor.actor_type,
            action="DELETE",
            entity_type="chunk_embeddings",
            entity_id=f"{chunk_id}::{row['embedding_model']}::{row['task_type']}",
            document_id=document_id,
            changed_fields=list(snapshot),
            old_values=snapshot,
            new_values={},
            description=(
                f"Menghapus embedding usang untuk chunk {chunk_id}; "
                "input_hash tidak lagi cocok dengan retrieval_text."
            ),
        )
    if rows:
        conn.execute(
            "DELETE FROM chunk_embeddings WHERE chunk_id=? AND input_hash<>?",
            (chunk_id, expected_hash),
        )
    return len(rows)


def _insert_chunk_embedding(
    conn: sqlite3.Connection,
    *,
    chunk_id: str,
    document_id: str,
    model: str,
    task_type: str,
    vector_blob: bytes,
    dimension: int,
    input_hash: str,
    actor: AuditActor,
) -> None:
    now = utc_now()
    conn.execute(
        """INSERT INTO chunk_embeddings (
               chunk_id, embedding_model, task_type, vector,
               vector_dimension, input_hash, created_at
           ) VALUES (?, ?, ?, ?, ?, ?, ?)""",
        (chunk_id, model, task_type, vector_blob, dimension, input_hash, now),
    )
    snapshot = {
        "chunk_id": chunk_id,
        "embedding_model": model,
        "task_type": task_type,
        "vector_dimension": dimension,
        "input_hash": input_hash,
        "vector_sha256": hashlib.sha256(vector_blob).hexdigest(),
        "created_at": now,
    }
    write_audit_log(
        conn,
        actor_id=actor.actor_id,
        actor_name=actor.name,
        actor_type=actor.actor_type,
        action="CREATE",
        entity_type="chunk_embeddings",
        entity_id=f"{chunk_id}::{model}::{task_type}",
        document_id=document_id,
        changed_fields=list(snapshot),
        old_values={},
        new_values=snapshot,
        description=f"Menyimpan embedding baru untuk chunk {chunk_id}.",
    )


def _load_chunk_for_embedding(conn: sqlite3.Connection, chunk_id: str):
    return conn.execute(
        """SELECT c.*, dh.document_id, d.original_filename,
                  h.heading_text, s.subheading_text
           FROM chunks c
           JOIN document_subheadings ds ON ds.document_subheading_id=c.document_subheading_id
           JOIN document_headings dh ON dh.document_heading_id=ds.document_heading_id
           JOIN documents d ON d.document_id=dh.document_id
           JOIN headings h ON h.heading_id=dh.heading_id
           JOIN subheadings s ON s.subheading_id=ds.subheading_id
           WHERE c.chunk_id=?""",
        (chunk_id,),
    ).fetchone()


@admin_kb_bp.put("/chunks/<chunk_id>")
@login_required
def update_chunk(chunk_id: str):
    """Edit satu Chunk; embedding dibuat lebih dulu, lalu teks/vector dikomit bersama."""
    report = ConsoleReporter("ADMIN | PERBAIKAN CHUNK")
    stage = "VALIDASI INPUT DAN TARGET"
    payload = request.get_json(silent=True) or {}
    display_text = payload.get("display_text")
    if not isinstance(display_text, str) or not display_text.strip():
        error = ValueError("Isi chunk tidak boleh kosong.")
        report.fail(stage, error)
        return _error(str(error))
    display_text = display_text.strip()
    if len(display_text) > 100000:
        error = ValueError("Isi chunk terlalu panjang (maksimal 100.000 karakter).")
        report.fail(stage, error)
        return _error(str(error), 413)

    conn = _connect()
    try:
        initial = _load_chunk_for_embedding(conn, chunk_id)
        if initial is None:
            report.fail(stage, LookupError("Chunk tidak ditemukan."))
            return _error("Chunk tidak ditemukan.", 404)
        initial_snapshot = dict(initial)
        embedding_rows = conn.execute(
            "SELECT COUNT(*) FROM chunk_embeddings WHERE chunk_id=?", (chunk_id,)
        ).fetchone()[0]
    finally:
        conn.close()

    old_display = initial_snapshot["display_text"]
    changed_text = old_display != display_text
    marker = "Informasi:\n"
    if changed_text:
        if marker not in initial_snapshot["retrieval_text"]:
            report.fail("PENYUSUNAN RETRIEVAL TEXT", ValueError("Penanda 'Informasi:' tidak ditemukan."))
            return _error(
                "Retrieval text chunk ini tidak memiliki penanda 'Informasi:'; "
                "perubahan dibatalkan agar konteks tidak rusak.",
                409,
            )
        retrieval_prefix = initial_snapshot["retrieval_text"].split(marker, 1)[0]
        retrieval_text = retrieval_prefix + marker + display_text
        content_hash = compute_hash(retrieval_text)
        embedding_input_hash = hashlib.sha256(retrieval_text.encode("utf-8")).hexdigest()
    else:
        retrieval_text = initial_snapshot["retrieval_text"]
        content_hash = initial_snapshot["content_hash"]
        embedding_input_hash = initial_snapshot["embedding_input_hash"]

    report.header({
        "Dokumen": initial_snapshot["original_filename"],
        "Heading": initial_snapshot["heading_text"],
        "Subheading": initial_snapshot["subheading_text"],
        "Chunk": f"{initial_snapshot['chunk_index']}/{initial_snapshot['total_chunks']}",
        "Chunk ID": chunk_id,
    })
    report.step(1, 5, "IDENTIFIKASI TARGET", "OK", details={
        "Jumlah embedding lama": embedding_rows,
        "Panjang teks lama": f"{len(old_display):,} karakter",
    })
    report.step(2, 5, "PEMERIKSAAN PERUBAHAN", "UPDATE" if changed_text else "TETAP", details={
        "Teks berubah": changed_text,
        "Panjang teks baru": f"{len(display_text):,} karakter",
        "Panjang retrieval text": f"{len(retrieval_text):,} karakter",
        "Embedding input hash": embedding_input_hash[:16],
    })

    actor = _actor()
    try:
        stage = "PEMBUATAN EMBEDDING"
        model = _get_active_embedding_model()
        check_conn = _connect()
        try:
            existing = check_conn.execute(
                """SELECT 1 FROM chunk_embeddings
                   WHERE chunk_id=? AND embedding_model=? AND task_type=? AND input_hash=?""",
                (chunk_id, model, "", embedding_input_hash),
            ).fetchone()
        finally:
            check_conn.close()

        if not changed_text and existing is not None:
            report.step(3, 5, "EMBEDDING", "SUDAH VALID", details={
                "Model": model,
                "Tindakan": "Tidak ada pembuatan vector baru",
            })
            report.step(4, 5, "DATABASE SQLITE", "TIDAK DIPERLUKAN")
            report.step(5, 5, "AUDIT DAN VERIFIKASI", "TIDAK ADA PERUBAHAN")
            report.finish("TIDAK ADA PERUBAHAN", details={"Chunk ID": chunk_id})
            return jsonify({
                "success": True,
                "unchanged": True,
                "embedding_created": False,
                "message": "Isi Chunk dan embedding sudah sesuai; tidak ada perubahan.",
            })

        embed_started = report.mark()
        vector_model, task_type, vector_blob, dimension = _create_embedding_vector(retrieval_text)
        if vector_model != model:
            raise RuntimeError("Model embedding aktif berubah saat proses berjalan. Silakan ulangi.")
        report.step(3, 5, "PEMBUATAN EMBEDDING", "BERHASIL", details={
            "Provider": "Gemini Embedding",
            "Model": vector_model,
            "Dimensi vector": dimension,
            "Ukuran vector": f"{len(vector_blob):,} byte",
        }, started_at=embed_started)

        stage = "TRANSAKSI SQLITE"
        save_started = report.mark()
        invalidated_count = 0
        old_embeddings = []
        conn = _connect()
        try:
            with transaction(conn):
                row = _load_chunk_for_embedding(conn, chunk_id)
                if row is None:
                    raise LookupError("Chunk tidak ditemukan ketika akan disimpan.")
                if (
                    row["embedding_input_hash"] != initial_snapshot["embedding_input_hash"]
                    or row["display_text"] != old_display
                ):
                    raise RuntimeError("Chunk berubah oleh proses lain. Muat ulang data sebelum menyimpan kembali.")

                current_valid = conn.execute(
                    """SELECT 1 FROM chunk_embeddings
                       WHERE chunk_id=? AND embedding_model=? AND task_type=? AND input_hash=?""",
                    (chunk_id, vector_model, task_type, embedding_input_hash),
                ).fetchone()
                now = utc_now()
                if changed_text:
                    old_values = {
                        "display_text": row["display_text"],
                        "retrieval_text": row["retrieval_text"],
                        "content_hash": row["content_hash"],
                        "embedding_input_hash": row["embedding_input_hash"],
                    }
                    new_values = {
                        "display_text": display_text,
                        "retrieval_text": retrieval_text,
                        "content_hash": content_hash,
                        "embedding_input_hash": embedding_input_hash,
                    }
                    old_embeddings = conn.execute(
                        "SELECT * FROM chunk_embeddings WHERE chunk_id=?", (chunk_id,)
                    ).fetchall()
                    for embedding in old_embeddings:
                        snapshot = _embedding_snapshot(embedding)
                        write_audit_log(
                            conn,
                            actor_id=actor.actor_id,
                            actor_name=actor.name,
                            actor_type=actor.actor_type,
                            action="DELETE",
                            entity_type="chunk_embeddings",
                            entity_id=f"{chunk_id}::{embedding['embedding_model']}::{embedding['task_type']}",
                            document_id=row["document_id"],
                            changed_fields=list(snapshot),
                            old_values=snapshot,
                            new_values={},
                            description=f"Menginvalidasi embedding chunk {chunk_id} karena isi chunk diubah.",
                        )
                    if old_embeddings:
                        conn.execute("DELETE FROM chunk_embeddings WHERE chunk_id=?", (chunk_id,))
                    current_valid = None
                    conn.execute(
                        """UPDATE chunks SET display_text=?, retrieval_text=?, content_hash=?,
                               embedding_input_hash=?, updated_at=? WHERE chunk_id=?""",
                        (display_text, retrieval_text, content_hash, embedding_input_hash, now, chunk_id),
                    )
                    write_audit_log(
                        conn,
                        actor_id=actor.actor_id,
                        actor_name=actor.name,
                        actor_type=actor.actor_type,
                        action="UPDATE",
                        entity_type="chunks",
                        entity_id=chunk_id,
                        document_id=row["document_id"],
                        changed_fields=list(new_values),
                        old_values=old_values,
                        new_values=new_values,
                        description=(
                            f"Admin memperbaiki chunk {row['chunk_index']}/{row['total_chunks']} "
                            f"pada {row['original_filename']} > {row['heading_text']} > {row['subheading_text']}."
                        ),
                    )
                else:
                    _delete_stale_embeddings(
                        conn,
                        chunk_id=chunk_id,
                        document_id=row["document_id"],
                        expected_hash=embedding_input_hash,
                        actor=actor,
                    )

                if current_valid is None:
                    _insert_chunk_embedding(
                        conn,
                        chunk_id=chunk_id,
                        document_id=row["document_id"],
                        model=vector_model,
                        task_type=task_type,
                        vector_blob=vector_blob,
                        dimension=dimension,
                        input_hash=embedding_input_hash,
                        actor=actor,
                    )

                saved = conn.execute(
                    """SELECT COUNT(*) FROM chunk_embeddings
                       WHERE chunk_id=? AND embedding_model=? AND task_type=? AND input_hash=?""",
                    (chunk_id, vector_model, task_type, embedding_input_hash),
                ).fetchone()[0]
                if saved != 1:
                    raise RuntimeError("Verifikasi embedding di dalam transaksi gagal.")
                invalidated_count = len(old_embeddings)
        finally:
            conn.close()

        report.step(4, 5, "PENYIMPANAN SQLITE", "COMMIT", details={
            "Teks Chunk": "Diperbarui" if changed_text else "Tidak berubah",
            "Embedding lama diinvalidasi": invalidated_count,
            "Embedding baru disimpan": 1,
            "Transaksi": "COMMIT berhasil",
        }, started_at=save_started)
        report.step(5, 5, "AUDIT DAN VERIFIKASI", "OK", details={
            "Audit perubahan Chunk": "Tersimpan",
            "Audit embedding": "Tersimpan",
            "Input hash": "Cocok dengan retrieval text terbaru",
        })
        embedding_created = current_valid is None
        report.finish("EDIT CHUNK BERHASIL", details={
            "Dokumen": initial_snapshot["original_filename"],
            "Bagian": f"{initial_snapshot['heading_text']} > {initial_snapshot['subheading_text']}",
            "Chunk": f"{initial_snapshot['chunk_index']}/{initial_snapshot['total_chunks']}",
            "Model embedding": vector_model,
            "Dimensi": dimension,
        })
    except Exception as error:
        logger.exception("Gagal memperbarui Chunk %s", chunk_id)
        report.fail(stage, error, rolled_back=(stage == "TRANSAKSI SQLITE"))
        return _error(
            f"Gagal menyimpan perubahan Chunk. Data lama dipertahankan. Detail: {error}",
            503 if stage == "PEMBUATAN EMBEDDING" else 500,
        )

    return jsonify({
        "success": True,
        "unchanged": not changed_text,
        "embedding_created": embedding_created,
        "embedding_model": vector_model,
        "vector_dimension": dimension,
        "invalidated_embeddings": invalidated_count,
        "message": (
            "Chunk berhasil diperbarui dan embedding baru berhasil dibuat."
            if changed_text else
            "Isi Chunk tidak berubah; embedding yang hilang berhasil dibuat ulang."
        ),
    })

@admin_kb_bp.post("/chunks/<chunk_id>/rebuild-embedding")
@login_required
def rebuild_chunk_embedding(chunk_id: str):
    """Create a missing/current embedding for a saved Chunk without editing text."""
    conn = _connect()
    try:
        row = _load_chunk_for_embedding(conn, chunk_id)
        if row is None:
            return _error("Chunk tidak ditemukan.", 404)
        snapshot = dict(row)
    finally:
        conn.close()

    actor = _actor()
    try:
        model = _get_active_embedding_model()
        conn = _connect()
        try:
            existing = conn.execute(
                """SELECT 1 FROM chunk_embeddings
                   WHERE chunk_id=? AND embedding_model=? AND task_type=? AND input_hash=?""",
                (chunk_id, model, "", snapshot["embedding_input_hash"]),
            ).fetchone()
        finally:
            conn.close()
        if existing is not None:
            return jsonify({
                "success": True,
                "embedding_created": False,
                "message": "Embedding untuk teks Chunk terbaru sudah tersedia.",
            })
        vector_model, task_type, vector_blob, dimension = _create_embedding_vector(
            snapshot["retrieval_text"]
        )
        if vector_model != model:
            raise RuntimeError("Model embedding aktif berubah saat proses berjalan. Silakan ulangi.")
    except Exception as error:
        logger.exception("Gagal membuat ulang embedding untuk chunk %s", chunk_id)
        return _error(f"Embedding gagal dibuat. Detail: {error}", 503)

    conn = _connect()
    try:
        with transaction(conn):
            current = _load_chunk_for_embedding(conn, chunk_id)
            if current is None:
                return _error("Chunk tidak ditemukan.", 404)
            if current["embedding_input_hash"] != snapshot["embedding_input_hash"]:
                return _error(
                    "Isi Chunk berubah selama proses embedding. Muat ulang dan coba lagi.",
                    409,
                )
            _delete_stale_embeddings(
                conn,
                chunk_id=chunk_id,
                document_id=current["document_id"],
                expected_hash=current["embedding_input_hash"],
                actor=actor,
            )
            existing = conn.execute(
                """SELECT 1 FROM chunk_embeddings
                   WHERE chunk_id=? AND embedding_model=? AND task_type=? AND input_hash=?""",
                (chunk_id, vector_model, task_type, current["embedding_input_hash"]),
            ).fetchone()
            if existing is None:
                _insert_chunk_embedding(
                    conn,
                    chunk_id=chunk_id,
                    document_id=current["document_id"],
                    model=vector_model,
                    task_type=task_type,
                    vector_blob=vector_blob,
                    dimension=dimension,
                    input_hash=current["embedding_input_hash"],
                    actor=actor,
                )
    except sqlite3.IntegrityError as error:
        return _error(f"Penyimpanan embedding ditolak oleh database: {error}", 409)
    except Exception:
        logger.exception("Gagal menyimpan embedding untuk chunk %s", chunk_id)
        return _error("Embedding berhasil diminta tetapi gagal disimpan ke SQLite. Periksa log.", 500)
    finally:
        conn.close()

    return jsonify({
        "success": True,
        "embedding_created": existing is None,
        "embedding_model": vector_model,
        "vector_dimension": dimension,
        "message": "Embedding Chunk berhasil dibuat dan disimpan ke SQLite.",
    })


@admin_kb_bp.get("/audit-logs")
@login_required
def audit_logs():
    """Return human-readable content history with per-Chunk content versions."""
    limit = _safe_int(request.args.get("limit"), 50, 1, 200)
    offset = _safe_int(request.args.get("offset"), 0, 0, 1000000)
    visible_entities = (
        "chunks", "documents", "document_headings", "document_subheadings",
        "headings", "subheadings", "single_master_partial_update",
    )
    placeholders = ",".join("?" for _ in visible_entities)

    def parse_json(value, fallback):
        try:
            parsed = json.loads(value or "")
            return parsed if isinstance(parsed, type(fallback)) else fallback
        except (TypeError, ValueError, json.JSONDecodeError):
            return fallback

    conn = _connect()
    try:
        total = conn.execute(
            f"SELECT COUNT(*) FROM audit_logs WHERE entity_type IN ({placeholders})",
            visible_entities,
        ).fetchone()[0]
        rows = conn.execute(
            f"""SELECT al.audit_id, al.actor_name, al.actor_type, al.action,
                       al.entity_type, al.entity_id, al.document_id,
                       al.old_values, al.new_values, al.changed_fields,
                       al.description, al.created_at,
                       d.original_filename AS document_name,
                       h.heading_text, s.subheading_text,
                       c.chunk_index, c.total_chunks
                FROM audit_logs al
                LEFT JOIN documents d ON d.document_id=al.document_id
                LEFT JOIN chunks c
                  ON al.entity_type='chunks' AND c.chunk_id=al.entity_id
                LEFT JOIN document_subheadings ds
                  ON ds.document_subheading_id=c.document_subheading_id
                LEFT JOIN document_headings dh
                  ON dh.document_heading_id=ds.document_heading_id
                LEFT JOIN headings h ON h.heading_id=dh.heading_id
                LEFT JOIN subheadings s ON s.subheading_id=ds.subheading_id
                WHERE al.entity_type IN ({placeholders})
                ORDER BY al.audit_id DESC LIMIT ? OFFSET ?""",
            (*visible_entities, limit, offset),
        ).fetchall()

        logs = [dict(row) for row in rows]
        chunk_ids = sorted({
            str(row["entity_id"]) for row in logs
            if row["entity_type"] == "chunks" and row["entity_id"]
        })

        # Version means content revision of one Chunk. Initial content is V1;
        # only a real display/retrieval text change increments the version.
        versions_by_audit = {}
        if chunk_ids:
            marks = ",".join("?" for _ in chunk_ids)
            history = conn.execute(
                f"""SELECT audit_id, entity_id, action, changed_fields, old_values, new_values
                    FROM audit_logs
                    WHERE entity_type='chunks' AND entity_id IN ({marks})
                      AND action IN ('CREATE','UPDATE','DELETE')
                    ORDER BY audit_id ASC""",
                chunk_ids,
            ).fetchall()
            current_versions = {}
            deleted_chunks = set()
            for item in history:
                chunk_id = str(item["entity_id"])
                action = str(item["action"]).upper()
                current = current_versions.get(chunk_id, 1)
                old_values = parse_json(item["old_values"], {})
                new_values = parse_json(item["new_values"], {})
                if action == "CREATE":
                    if chunk_id in deleted_chunks:
                        current += 1
                    else:
                        current = max(1, current)
                    current_versions[chunk_id] = current
                    deleted_chunks.discard(chunk_id)
                    versions_by_audit[item["audit_id"]] = {
                        "version_from": None,
                        "version_to": current,
                        "version_label": f"V{current} (awal)",
                        "content_changed": False,
                    }
                elif action == "UPDATE":
                    changed_content = any(
                        old_values.get(field) != new_values.get(field)
                        for field in ("display_text", "retrieval_text")
                        if field in old_values or field in new_values
                    )
                    if changed_content:
                        next_version = current + 1
                        versions_by_audit[item["audit_id"]] = {
                            "version_from": current,
                            "version_to": next_version,
                            "version_label": f"V{current} → V{next_version}",
                            "content_changed": True,
                        }
                        current = next_version
                    else:
                        versions_by_audit[item["audit_id"]] = {
                            "version_from": current,
                            "version_to": current,
                            "version_label": f"V{current} (metadata)",
                            "content_changed": False,
                        }
                    current_versions[chunk_id] = current
                elif action == "DELETE":
                    versions_by_audit[item["audit_id"]] = {
                        "version_from": current,
                        "version_to": None,
                        "version_label": f"V{current} → dihapus",
                        "content_changed": False,
                    }
                    deleted_chunks.add(chunk_id)

        friendly_actions = {
            "CREATE": "Data ditambahkan",
            "UPDATE": "Data diperbarui",
            "DELETE": "Data dihapus",
            "RESTORE": "Data dipulihkan",
            "UPLOAD": "Dokumen diunggah",
            "PROCESS": "Dokumen diproses",
            "REPROCESS": "Dokumen diproses ulang",
            "ARCHIVE": "Dokumen diarsipkan",
        }
        entity_names = {
            "documents": "Dokumen",
            "document_headings": "Heading pada dokumen",
            "document_subheadings": "Subheading pada dokumen",
            "headings": "Heading",
            "subheadings": "Subheading",
            "single_master_partial_update": "Pembaruan dokumen",
        }

        for log in logs:
            old_values = parse_json(log.get("old_values"), {})
            new_values = parse_json(log.get("new_values"), {})
            log["old_text"] = old_values.get("display_text")
            log["new_text"] = new_values.get("display_text")
            log["document_name"] = log.get("document_name") or "Knowledge Base"
            if log["entity_type"] == "chunks":
                version = versions_by_audit.get(log["audit_id"], {})
                log.update(version)
                action = str(log["action"]).upper()
                if action == "CREATE":
                    log["action_label"] = "Chunk ditambahkan"
                    log["change_summary"] = "Chunk baru ditambahkan ke Knowledge Base."
                elif action == "UPDATE" and version.get("content_changed"):
                    log["action_label"] = "Isi Chunk diperbarui"
                    log["change_summary"] = "Teks Chunk mengalami perubahan."
                elif action == "UPDATE":
                    log["action_label"] = "Informasi Chunk diperbarui"
                    log["change_summary"] = "Informasi pendukung Chunk diperbarui; isi teks tetap."
                else:
                    log["action_label"] = "Chunk dihapus"
                    log["change_summary"] = "Chunk dihapus dari Knowledge Base."
                log["chunk_index"] = log.get("chunk_index") or old_values.get("chunk_index") or new_values.get("chunk_index")
                log["total_chunks"] = log.get("total_chunks") or old_values.get("total_chunks") or new_values.get("total_chunks")
            else:
                log["action_label"] = f"{entity_names.get(log['entity_type'], 'Data Knowledge Base')} — {friendly_actions.get(str(log['action']).upper(), str(log['action']))}"
                log["change_summary"] = log.get("description") or "Perubahan data tersimpan."
                log["version_label"] = "—"

            # Keep internal identifiers and serialized JSON out of the browser payload.
            for key in ("entity_id", "old_values", "new_values", "changed_fields"):
                log.pop(key, None)

        return jsonify({"success": True, "total": total, "logs": logs})
    except Exception:
        logger.exception("Gagal mengambil riwayat perubahan Knowledge Base.")
        return _error("Gagal mengambil riwayat perubahan.", 500)
    finally:
        conn.close()


@admin_kb_bp.post("/partial-update/upload-url")
@login_required
def create_partial_upload():
    """Issue a one-object signed token; PDF bytes never pass through Flask."""
    payload = request.get_json(silent=True) or {}
    filename = secure_filename(str(payload.get("filename") or ""))
    if not filename or Path(filename).suffix.casefold() != ".pdf":
        return _error("File update harus berformat PDF.")
    try:
        file_size = int(payload.get("file_size_bytes", 0))
    except (TypeError, ValueError):
        return _error("Ukuran file tidak valid.")
    if file_size <= 0:
        return _error("File PDF kosong.")
    if file_size > 50 * 1024 * 1024:
        return _error("Ukuran PDF update maksimal 50 MB.", 413)

    upload_id = uuid.uuid4().hex
    object_path = f"partial-updates/{upload_id}.pdf"
    try:
        signed = SupabaseStorage().create_signed_upload_url(object_path)
        return jsonify({
            "success": True,
            "upload_id": upload_id,
            "filename": filename,
            "endpoint": signed["endpoint"],
            "upload_token": signed["token"],
            "publishable_key": signed["publishable_key"],
            "bucket_name": signed["bucket_name"],
            "object_path": signed["object_path"],
        })
    except SupabaseStorageError as error:
        logger.exception("Gagal membuat signed upload URL untuk partial update.")
        return _error(str(error), 503)


@admin_kb_bp.post("/partial-update")
@login_required
def partial_update():
    """Download a completed Storage upload to /tmp and apply the PDF patch."""
    payload = request.get_json(silent=True) or {}
    upload_id = str(payload.get("upload_id") or "").strip().lower()
    filename = secure_filename(str(payload.get("filename") or ""))
    try:
        expected_size = int(payload.get("file_size_bytes", 0))
    except (TypeError, ValueError):
        return _error("Ukuran file tidak valid.")
    if len(upload_id) != 32 or any(ch not in "0123456789abcdef" for ch in upload_id):
        return _error("ID upload tidak valid.")
    if not filename or Path(filename).suffix.casefold() != ".pdf":
        return _error("File update harus berformat PDF.")
    if expected_size <= 0 or expected_size > 50 * 1024 * 1024:
        return _error("Ukuran PDF update harus lebih dari 0 byte dan maksimal 50 MB.", 413)

    object_path = f"partial-updates/{upload_id}.pdf"
    started = time.perf_counter()
    _terminal_log(
        "PDF UPDATE", "Upload Storage selesai; memulai validasi dan ingestion.",
        filename=filename, actor=getattr(current_user, "email", "Admin"),
    )
    try:
        storage = SupabaseStorage()
        try:
            with tempfile.TemporaryDirectory(prefix="kanim-kb-partial-") as temp_dir:
                temp_path = Path(temp_dir) / filename
                storage.download_to_file(object_path, temp_path)
                size = temp_path.stat().st_size
                if size != expected_size:
                    return _error("Ukuran PDF di Storage tidak cocok dengan file yang dipilih.", 409)
                if size <= 0 or size > 50 * 1024 * 1024:
                    return _error("Ukuran PDF update tidak valid.", 413)
                with temp_path.open("rb") as handle:
                    if handle.read(5) != b"%PDF-":
                        return _error("Isi file tidak memiliki signature PDF yang valid.")
                _terminal_log(
                    "PDF UPDATE", "PDF terverifikasi dan siap diproses di direktori sementara.",
                    filename=filename, size_mb=f"{size / (1024 * 1024):.2f}",
                    stored_as_temporary=True,
                )
                service = SingleMasterDocumentService(db_path=DB_PATH)
                result = service.partial_update_pdf(temp_path, actor=_actor())
        finally:
            # Partial-update PDFs are transient inputs, not a document archive.
            try:
                storage.delete_object(object_path)
            except SupabaseStorageError as cleanup_error:
                logger.warning("Gagal membersihkan PDF partial update di Storage: %s", cleanup_error)

        summary = result.get("summary") or {}
        _terminal_log(
            "PDF UPDATE", "Request selesai dengan status berhasil.",
            batch_id=result.get("batch_id"),
            chunks_created=summary.get("chunks_created", 0),
            chunks_updated=summary.get("chunks_updated", 0),
            chunks_unchanged=summary.get("chunks_unchanged", 0),
            elapsed_seconds=f"{time.perf_counter() - started:.2f}",
        )
        return jsonify({
            "success": True,
            "message": (
                "PDF update berhasil diterapkan ke dokumen induk. "
                "Bagian lain tetap dipertahankan dan tidak ada dokumen baru dibuat."
            ),
            "result": result,
        })
    except SupabaseStorageError as error:
        logger.exception("Supabase Storage gagal saat memproses partial update.")
        return _error(str(error), 503)
    except (FileNotFoundError, LookupError, ValueError, RuntimeError) as error:
        _terminal_log(
            "PDF UPDATE", "Request gagal dan tidak dinyatakan berhasil.",
            error=f"{type(error).__name__}: {error}",
            elapsed_seconds=f"{time.perf_counter() - started:.2f}",
        )
        return _error(str(error), 409 if isinstance(error, RuntimeError) else 400)
    except Exception as error:
        logger.exception("Gagal memperbarui Knowledge Base melalui PDF partial update.")
        _terminal_log(
            "PDF UPDATE", "Kesalahan tak terduga saat partial update.",
            error=f"{type(error).__name__}: {error}",
            elapsed_seconds=f"{time.perf_counter() - started:.2f}",
        )
        return _error("Gagal memperbarui Knowledge Base. Periksa log aplikasi.", 500)

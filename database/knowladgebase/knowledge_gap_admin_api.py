"""Admin API for query intelligence, knowledge gaps and reviewed PDF staging."""
from __future__ import annotations

import hashlib
import json
import logging
import re
import tempfile
import uuid
from pathlib import Path
from typing import Any

from flask import Blueprint, current_app, jsonify, request
from flask_login import current_user, login_required
from werkzeug.utils import secure_filename

from .knowledge_base_db import DB_PATH, connect, transaction, utc_now, write_audit_log
from .knowledge_base_repository import AuditActor
from .knowledge_gap_service import ACTIVE_STATUSES
from .single_master_service import SingleMasterDocumentService
from .supabase_storage import (
    SupabaseStorage, SupabaseStorageError, make_storage_uri, parse_storage_uri,
)

logger = logging.getLogger(__name__)

knowledge_gap_bp = Blueprint(
    "knowledge_gap_admin",
    __name__,
    url_prefix="/admin/api/knowledge-gaps",
)

CANDIDATE_STATUSES = {
    "NEW", "REVIEWING", "READY_TO_UPDATE", "UPDATED_PENDING_VALIDATION",
    "RESOLVED", "OUT_OF_SCOPE", "DUPLICATE", "REJECTED",
}
GAP_TYPES = {
    "KNOWLEDGE_GAP", "RETRIEVAL_GAP", "CHUNK_INTEGRITY_ISSUE",
    "EVIDENCE_ANALYSIS_ISSUE", "DOMAIN_REVIEW",
}
STAGING_STATUSES = {"PENDING_REVIEW", "APPLYING", "APPLIED", "REJECTED", "FAILED"}
MAX_PDF_BYTES = 50 * 1024 * 1024


def _actor() -> AuditActor:
    return AuditActor(
        name=(getattr(current_user, "email", None) or "Admin").strip(),
        actor_type="ADMIN",
        actor_id=getattr(current_user, "id", None),
    )


def _error(message: str, status: int = 400):
    return jsonify({"success": False, "message": message}), status


def _safe_int(value: Any, default: int, minimum: int, maximum: int) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError):
        return default
    return max(minimum, min(maximum, number))


def _parse_json(value: str | None, fallback: Any):
    try:
        result = json.loads(value or "")
        return result
    except (TypeError, ValueError, json.JSONDecodeError):
        return fallback


@knowledge_gap_bp.get("/summary")
@login_required
def summary():
    conn = connect(DB_PATH)
    try:
        counts = {
            "total_queries": conn.execute("SELECT COUNT(*) FROM query_logs").fetchone()[0],
            "today_queries": conn.execute(
                "SELECT COUNT(*) FROM query_logs WHERE date(created_at)=date('now')"
            ).fetchone()[0],
            "total_candidates": conn.execute(
                "SELECT COUNT(*) FROM knowledge_gap_candidates"
            ).fetchone()[0],
            "open_candidates": conn.execute(
                """SELECT COUNT(*) FROM knowledge_gap_candidates
                   WHERE status IN ('NEW','REVIEWING','READY_TO_UPDATE','UPDATED_PENDING_VALIDATION')"""
            ).fetchone()[0],
            "knowledge_gaps": conn.execute(
                """SELECT COUNT(*) FROM knowledge_gap_candidates
                   WHERE gap_type='KNOWLEDGE_GAP' AND status NOT IN ('RESOLVED','REJECTED','DUPLICATE','OUT_OF_SCOPE')"""
            ).fetchone()[0],
            "retrieval_gaps": conn.execute(
                """SELECT COUNT(*) FROM knowledge_gap_candidates
                   WHERE gap_type='RETRIEVAL_GAP' AND status NOT IN ('RESOLVED','REJECTED','DUPLICATE','OUT_OF_SCOPE')"""
            ).fetchone()[0],
            "domain_reviews": conn.execute(
                """SELECT COUNT(*) FROM knowledge_gap_candidates
                   WHERE gap_type='DOMAIN_REVIEW' AND status NOT IN ('RESOLVED','REJECTED','DUPLICATE','OUT_OF_SCOPE')"""
            ).fetchone()[0],
            "pending_uploads": conn.execute(
                "SELECT COUNT(*) FROM document_upload_staging WHERE status='PENDING_REVIEW'"
            ).fetchone()[0],
        }
        domains = {
            row["domain_status"]: row["total"]
            for row in conn.execute(
                "SELECT domain_status, COUNT(*) AS total FROM query_logs GROUP BY domain_status"
            ).fetchall()
        }
        evidence = {
            row["evidence_status"]: row["total"]
            for row in conn.execute(
                "SELECT evidence_status, COUNT(*) AS total FROM query_logs GROUP BY evidence_status"
            ).fetchall()
        }
        return jsonify({
            "success": True,
            "database": str(DB_PATH),
            "counts": counts,
            "domain_distribution": domains,
            "evidence_distribution": evidence,
        })
    except Exception:
        logger.exception("Gagal memuat Knowledge Gap summary.")
        return _error("Gagal memuat ringkasan Knowledge Gap.", 500)
    finally:
        conn.close()


@knowledge_gap_bp.get("/queries")
@login_required
def query_logs():
    """Browse captured live/evaluation questions with their retrieval snapshots."""
    limit = _safe_int(request.args.get("limit"), 25, 1, 100)
    offset = _safe_int(request.args.get("offset"), 0, 0, 1_000_000)
    source_type = request.args.get("source_type", "").strip().upper()
    run_id = request.args.get("run_id", "").strip()
    category = request.args.get("category", "").strip().upper()
    query_text = request.args.get("q", "").strip()

    if source_type and source_type not in {"LIVE_CHAT", "HALLUCINATION_EVALUATION"}:
        return _error("Filter source_type tidak dikenal.")
    if category and category not in {"K1", "K2", "K3"}:
        return _error("Filter kategori tidak dikenal.")

    clauses: list[str] = []
    params: list[Any] = []
    if source_type:
        clauses.append("source_type=?")
        params.append(source_type)
    if run_id:
        clauses.append("source_run_id=?")
        params.append(run_id)
    if category:
        clauses.append("source_category=?")
        params.append(category)
    if query_text:
        clauses.append("(question_text LIKE ? OR source_case_id LIKE ?)")
        params.extend([f"%{query_text}%", f"%{query_text}%"])
    where_sql = " WHERE " + " AND ".join(clauses) if clauses else ""

    conn = connect(DB_PATH)
    try:
        total = conn.execute(
            "SELECT COUNT(*) FROM query_logs" + where_sql, params
        ).fetchone()[0]
        rows = conn.execute(
            """SELECT query_log_id, question_text, effective_question,
                      domain_status, domain_confidence, evidence_status,
                      retrieval_status, query_scope, response_mode, response_found,
                      candidate_id, source_type, source_run_id, source_case_id,
                      source_category, source_language, selected_headings_json,
                      supported_aspects_json, unsupported_aspects_json,
                      diagnostics_json, retrieval_snapshot_json, created_at
               FROM query_logs""" + where_sql +
            " ORDER BY created_at DESC LIMIT ? OFFSET ?",
            params + [limit, offset],
        ).fetchall()
        items = []
        for row in rows:
            item = dict(row)
            for key, fallback in (
                ("selected_headings_json", []),
                ("supported_aspects_json", []),
                ("unsupported_aspects_json", []),
                ("diagnostics_json", {}),
                ("retrieval_snapshot_json", {}),
            ):
                item[key.removesuffix("_json")] = _parse_json(item.pop(key), fallback)
            items.append(item)
        return jsonify({
            "success": True,
            "total": total,
            "limit": limit,
            "offset": offset,
            "queries": items,
        })
    except Exception:
        logger.exception("Gagal mengambil query logs.")
        return _error("Gagal mengambil query logs.", 500)
    finally:
        conn.close()


@knowledge_gap_bp.get("/candidates")
@login_required
def candidates():
    limit = _safe_int(request.args.get("limit"), 25, 1, 100)
    offset = _safe_int(request.args.get("offset"), 0, 0, 1_000_000)
    status_filter = request.args.get("status", "").strip().upper()
    type_filter = request.args.get("type", "").strip().upper()
    query_text = request.args.get("q", "").strip()

    if status_filter and status_filter not in CANDIDATE_STATUSES:
        return _error("Filter status kandidat tidak dikenal.")
    if type_filter and type_filter not in GAP_TYPES:
        return _error("Filter jenis gap tidak dikenal.")

    clauses: list[str] = []
    params: list[Any] = []
    if status_filter:
        clauses.append("g.status=?")
        params.append(status_filter)
    if type_filter:
        clauses.append("g.gap_type=?")
        params.append(type_filter)
    if query_text:
        clauses.append("(g.canonical_question LIKE ? OR g.topic_hint LIKE ?)")
        params.extend([f"%{query_text}%", f"%{query_text}%"])
    where_sql = " WHERE " + " AND ".join(clauses) if clauses else ""

    conn = connect(DB_PATH)
    try:
        total = conn.execute(
            "SELECT COUNT(*) FROM knowledge_gap_candidates g" + where_sql, params
        ).fetchone()[0]
        rows = conn.execute(
            """SELECT g.*,
                      (SELECT COUNT(*) FROM query_logs q WHERE q.candidate_id=g.gap_id) AS query_log_count,
                      (SELECT COUNT(*) FROM document_upload_staging s WHERE s.gap_id=g.gap_id) AS staged_document_count
               FROM knowledge_gap_candidates g""" + where_sql +
            " ORDER BY CASE g.status WHEN 'NEW' THEN 0 WHEN 'REVIEWING' THEN 1 "
            "WHEN 'READY_TO_UPDATE' THEN 2 WHEN 'UPDATED_PENDING_VALIDATION' THEN 3 ELSE 4 END, "
            "g.priority_score DESC, g.last_seen DESC LIMIT ? OFFSET ?",
            params + [limit, offset],
        ).fetchall()
        return jsonify({
            "success": True,
            "total": total,
            "limit": limit,
            "offset": offset,
            "candidates": [dict(row) for row in rows],
        })
    except Exception:
        logger.exception("Gagal mengambil kandidat Knowledge Gap.")
        return _error("Gagal mengambil kandidat Knowledge Gap.", 500)
    finally:
        conn.close()


@knowledge_gap_bp.get("/candidates/<gap_id>")
@login_required
def candidate_detail(gap_id: str):
    conn = connect(DB_PATH)
    try:
        row = conn.execute(
            "SELECT * FROM knowledge_gap_candidates WHERE gap_id=?", (gap_id,)
        ).fetchone()
        if row is None:
            return _error("Kandidat Knowledge Gap tidak ditemukan.", 404)

        queries = conn.execute(
            """SELECT query_log_id, question_text, effective_question, domain_status,
                      evidence_status, retrieval_status, query_scope, response_mode,
                      response_found, source_type, source_run_id, source_case_id,
                      source_category, source_language, selected_headings_json,
                      supported_aspects_json, unsupported_aspects_json, diagnostics_json,
                      retrieval_snapshot_json, created_at
               FROM query_logs WHERE candidate_id=?
               ORDER BY created_at DESC LIMIT 50""",
            (gap_id,),
        ).fetchall()
        evidence_rows = conn.execute(
            """SELECT evidence_id, query_log_id, snapshot_json, created_at
               FROM knowledge_gap_evidence WHERE gap_id=?
               ORDER BY created_at DESC LIMIT 50""",
            (gap_id,),
        ).fetchall()
        reviews = conn.execute(
            """SELECT review_id, admin_name, action, old_status, new_status,
                      notes, created_at
               FROM knowledge_gap_reviews WHERE gap_id=?
               ORDER BY created_at DESC LIMIT 30""",
            (gap_id,),
        ).fetchall()
        staged = conn.execute(
            """SELECT staging_id, original_filename, file_sha256, file_size_bytes,
                      status, uploaded_by_name, reviewed_by_name, review_note,
                      ingestion_batch_id, created_at, updated_at
               FROM document_upload_staging WHERE gap_id=?
               ORDER BY created_at DESC""",
            (gap_id,),
        ).fetchall()

        query_items = []
        for item in queries:
            data = dict(item)
            for key, fallback in (
                ("selected_headings_json", []),
                ("supported_aspects_json", []),
                ("unsupported_aspects_json", []),
                ("diagnostics_json", {}),
                ("retrieval_snapshot_json", {}),
            ):
                parsed = _parse_json(data.pop(key), fallback)
                data[key.removesuffix("_json")] = parsed
            query_items.append(data)

        evidence_items = []
        for item in evidence_rows:
            data = dict(item)
            data["snapshot"] = _parse_json(data.pop("snapshot_json"), {})
            evidence_items.append(data)

        return jsonify({
            "success": True,
            "candidate": dict(row),
            "queries": query_items,
            "evidence": evidence_items,
            "reviews": [dict(item) for item in reviews],
            "staged_documents": [dict(item) for item in staged],
        })
    except Exception:
        logger.exception("Gagal membaca detail kandidat %s.", gap_id)
        return _error("Gagal membaca detail kandidat.", 500)
    finally:
        conn.close()


@knowledge_gap_bp.post("/candidates/<gap_id>/review")
@login_required
def review_candidate(gap_id: str):
    payload = request.get_json(silent=True) or {}
    status = str(payload.get("status") or "").strip().upper()
    gap_type = str(payload.get("gap_type") or "").strip().upper()
    notes = str(payload.get("notes") or "").strip()
    resolution_type = str(payload.get("resolution_type") or "").strip().upper() or None
    assigned = bool(payload.get("assign_to_me", False))
    if status and status not in CANDIDATE_STATUSES:
        return _error("Status review tidak valid.")
    if gap_type and gap_type not in GAP_TYPES:
        return _error("Jenis gap tidak valid.")
    if status == "RESOLVED" and not resolution_type:
        return _error("Jenis penyelesaian wajib diisi sebelum kandidat ditandai selesai.")
    if len(notes) > 5000:
        return _error("Catatan review maksimal 5.000 karakter.")

    actor = _actor()
    conn = connect(DB_PATH)
    try:
        with transaction(conn):
            current = conn.execute(
                "SELECT * FROM knowledge_gap_candidates WHERE gap_id=?", (gap_id,)
            ).fetchone()
            if current is None:
                return _error("Kandidat Knowledge Gap tidak ditemukan.", 404)
            old_status = current["status"]
            new_status = status or old_status
            new_type = gap_type or current["gap_type"]
            now = utc_now()
            assigned_id = str(actor.actor_id) if assigned and actor.actor_id is not None else current["assigned_to_id"]
            assigned_name = actor.name if assigned else current["assigned_to_name"]
            conn.execute(
                """UPDATE knowledge_gap_candidates
                   SET status=?, gap_type=?, review_notes=?,
                       resolution_type=CASE WHEN ?='RESOLVED' THEN COALESCE(?, resolution_type) ELSE NULL END,
                       resolved_at=CASE WHEN ?='RESOLVED' THEN ? ELSE NULL END,
                       assigned_to_id=?, assigned_to_name=?, updated_at=?
                   WHERE gap_id=?""",
                (
                    new_status, new_type, notes or current["review_notes"],
                    new_status, resolution_type, new_status, now,
                    assigned_id, assigned_name, now, gap_id,
                ),
            )
            conn.execute(
                """INSERT INTO knowledge_gap_reviews (
                    gap_id, admin_id, admin_name, action, old_status,
                    new_status, notes, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    gap_id, str(actor.actor_id) if actor.actor_id is not None else None,
                    actor.name, "REVIEW", old_status, new_status, notes or None, now,
                ),
            )
            updated = conn.execute(
                "SELECT * FROM knowledge_gap_candidates WHERE gap_id=?", (gap_id,)
            ).fetchone()
            write_audit_log(
                conn,
                actor_id=actor.actor_id, actor_name=actor.name, actor_type="ADMIN",
                action="UPDATE", entity_type="knowledge_gap_candidates",
                entity_id=gap_id, changed_fields=[
                    "status", "gap_type", "review_notes", "resolution_type",
                    "assigned_to_id", "assigned_to_name",
                ],
                old_values={
                    "status": old_status, "gap_type": current["gap_type"],
                    "review_notes": current["review_notes"],
                    "resolution_type": current["resolution_type"],
                    "assigned_to_id": current["assigned_to_id"],
                    "assigned_to_name": current["assigned_to_name"],
                },
                new_values={
                    "status": new_status, "gap_type": new_type,
                    "review_notes": updated["review_notes"],
                    "resolution_type": updated["resolution_type"],
                    "assigned_to_id": updated["assigned_to_id"],
                    "assigned_to_name": updated["assigned_to_name"],
                },
                description=f"Admin meninjau kandidat Knowledge Gap {gap_id}: {old_status} -> {new_status}.",
            )
        return jsonify({"success": True, "candidate": dict(updated)})
    except Exception:
        logger.exception("Gagal menyimpan review kandidat %s.", gap_id)
        return _error("Gagal menyimpan hasil review kandidat.", 500)
    finally:
        conn.close()


@knowledge_gap_bp.get("/staged-documents")
@login_required
def staged_documents():
    status_filter = request.args.get("status", "").strip().upper()
    gap_id = request.args.get("gap_id", "").strip()
    if status_filter and status_filter not in STAGING_STATUSES:
        return _error("Filter status dokumen staging tidak dikenal.")
    clauses: list[str] = []
    params: list[Any] = []
    if status_filter:
        clauses.append("s.status=?")
        params.append(status_filter)
    if gap_id:
        clauses.append("s.gap_id=?")
        params.append(gap_id)
    where_sql = " WHERE " + " AND ".join(clauses) if clauses else ""
    conn = connect(DB_PATH)
    try:
        rows = conn.execute(
            """SELECT s.staging_id, s.gap_id, s.original_filename, s.file_sha256,
                      s.file_size_bytes, s.status, s.uploaded_by_name,
                      s.reviewed_by_name, s.review_note, s.ingestion_batch_id,
                      s.created_at, s.updated_at, g.canonical_question
               FROM document_upload_staging s
               LEFT JOIN knowledge_gap_candidates g ON g.gap_id=s.gap_id""" +
            where_sql + " ORDER BY s.created_at DESC LIMIT 200",
            params,
        ).fetchall()
        return jsonify({"success": True, "documents": [dict(row) for row in rows]})
    except Exception:
        logger.exception("Gagal memuat dokumen staging.")
        return _error("Gagal memuat daftar dokumen staging.", 500)
    finally:
        conn.close()


@knowledge_gap_bp.post("/staged-documents/upload-url")
@login_required
def create_staged_document_upload():
    """Issue a signed resumable-upload token for one private staging object."""
    payload = request.get_json(silent=True) or {}
    filename = secure_filename(str(payload.get("filename") or ""))
    if not filename or Path(filename).suffix.casefold() != ".pdf":
        return _error("Dokumen sumber harus berformat PDF.")
    try:
        file_size = int(payload.get("file_size_bytes", 0))
    except (TypeError, ValueError):
        return _error("Ukuran file tidak valid.")
    if file_size <= 0:
        return _error("File PDF kosong.")
    if file_size > MAX_PDF_BYTES:
        return _error("Ukuran PDF maksimal 50 MB.", 413)

    gap_id = str(payload.get("gap_id") or "").strip() or None
    if gap_id:
        conn = connect(DB_PATH)
        try:
            exists = conn.execute(
                "SELECT 1 FROM knowledge_gap_candidates WHERE gap_id=?", (gap_id,)
            ).fetchone()
            if exists is None:
                return _error("Kandidat Knowledge Gap yang dipilih tidak ditemukan.", 404)
        finally:
            conn.close()

    staging_id = f"STAGE-{uuid.uuid4().hex}"
    object_path = f"knowledge-gap-staging/{staging_id[6:]}.pdf"
    try:
        signed = SupabaseStorage().create_signed_upload_url(object_path)
        return jsonify({
            "success": True,
            "staging_id": staging_id,
            "filename": filename,
            "gap_id": gap_id,
            "endpoint": signed["endpoint"],
            "upload_token": signed["token"],
            "publishable_key": signed["publishable_key"],
            "bucket_name": signed["bucket_name"],
            "object_path": signed["object_path"],
        })
    except SupabaseStorageError as error:
        logger.exception("Gagal membuat signed upload URL untuk PDF staging.")
        return _error(str(error), 503)


@knowledge_gap_bp.post("/staged-documents")
@login_required
def upload_staged_document():
    """Finalize and verify a PDF already uploaded directly to private Storage."""
    payload = request.get_json(silent=True) or {}
    staging_id = str(payload.get("staging_id") or "").strip().upper()
    match = re.fullmatch(r"STAGE-([0-9A-F]{32})", staging_id)
    if not match:
        return _error("ID staging tidak valid.")
    filename = secure_filename(str(payload.get("filename") or ""))
    if not filename or Path(filename).suffix.casefold() != ".pdf":
        return _error("Dokumen sumber harus berformat PDF.")
    try:
        expected_size = int(payload.get("file_size_bytes", 0))
    except (TypeError, ValueError):
        return _error("Ukuran file tidak valid.")
    if expected_size <= 0 or expected_size > MAX_PDF_BYTES:
        return _error("Ukuran PDF harus lebih dari 0 byte dan maksimal 50 MB.", 413)

    gap_id = str(payload.get("gap_id") or "").strip() or None
    if gap_id:
        conn = connect(DB_PATH)
        try:
            exists = conn.execute(
                "SELECT 1 FROM knowledge_gap_candidates WHERE gap_id=?", (gap_id,)
            ).fetchone()
            if exists is None:
                return _error("Kandidat Knowledge Gap yang dipilih tidak ditemukan.", 404)
        finally:
            conn.close()

    object_path = f"knowledge-gap-staging/{match.group(1).lower()}.pdf"
    storage = None
    persisted = False
    try:
        storage = SupabaseStorage()
        with tempfile.TemporaryDirectory(prefix="kanim-gap-verify-") as temp_dir:
            source = Path(temp_dir) / f"{staging_id}.pdf"
            storage.download_to_file(object_path, source)
            size = source.stat().st_size
            if size != expected_size:
                return _error("Ukuran PDF di Storage tidak cocok dengan file yang dipilih.", 409)
            if size <= 0 or size > MAX_PDF_BYTES:
                return _error("Ukuran PDF staging tidak valid.", 413)
            with source.open("rb") as handle:
                if handle.read(5) != b"%PDF-":
                    return _error("Isi file tidak memiliki signature PDF yang valid.")
            digest_builder = hashlib.sha256()
            with source.open("rb") as handle:
                for block in iter(lambda: handle.read(1024 * 1024), b""):
                    digest_builder.update(block)
            digest = digest_builder.hexdigest()

        actor = _actor()
        now = utc_now()
        conn = connect(DB_PATH)
        try:
            duplicate = conn.execute(
                """SELECT staging_id, status FROM document_upload_staging
                   WHERE file_sha256=? AND status IN ('PENDING_REVIEW','APPLYING','APPLIED') LIMIT 1""",
                (digest,),
            ).fetchone()
            if duplicate:
                try:
                    storage.delete_object(object_path)
                except SupabaseStorageError:
                    logger.warning("Gagal membersihkan PDF duplikat %s dari Storage.", staging_id)
                return _error(
                    f"PDF dengan hash sama sudah tercatat (ID {duplicate['staging_id']}, status {duplicate['status']}).",
                    409,
                )
            with transaction(conn):
                conn.execute(
                    """INSERT INTO document_upload_staging (
                        staging_id, gap_id, original_filename, stored_filename,
                        file_path, file_sha256, file_size_bytes, status,
                        uploaded_by_id, uploaded_by_name, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, 'PENDING_REVIEW', ?, ?, ?, ?)""",
                    (
                        staging_id, gap_id, filename, f"{staging_id[6:]}.pdf",
                        make_storage_uri(storage.bucket_name, object_path), digest, size,
                        str(actor.actor_id) if actor.actor_id is not None else None,
                        actor.name, now, now,
                    ),
                )
                if gap_id:
                    conn.execute(
                        "UPDATE knowledge_gap_candidates SET status='REVIEWING', updated_at=? WHERE gap_id=? AND status='NEW'",
                        (now, gap_id),
                    )
                write_audit_log(
                    conn, actor_id=actor.actor_id, actor_name=actor.name,
                    actor_type="ADMIN", action="UPLOAD",
                    entity_type="document_upload_staging", entity_id=staging_id,
                    changed_fields=["file_sha256", "file_size_bytes", "gap_id", "status", "storage_path"],
                    old_values={},
                    new_values={
                        "file_sha256": digest, "file_size_bytes": size,
                        "gap_id": gap_id, "status": "PENDING_REVIEW",
                        "storage_path": object_path,
                    },
                    description=f"Admin mengunggah PDF '{filename}' ke antrean review staging di Supabase Storage.",
                )
            persisted = True
        finally:
            conn.close()
        return jsonify({
            "success": True,
            "message": "PDF masuk antrean review. Dokumen belum mengubah Knowledge Base aktif.",
            "staging_id": staging_id,
            "status": "PENDING_REVIEW",
            "file_sha256": digest,
        }), 201
    except SupabaseStorageError as error:
        logger.exception("Supabase Storage gagal saat finalisasi PDF staging.")
        return _error(str(error), 503)
    except Exception:
        logger.exception("Gagal memfinalisasi PDF staging.")
        return _error("Gagal menyimpan metadata PDF staging.", 500)
    finally:
        if storage is not None and not persisted:
            try:
                storage.delete_object(object_path)
            except SupabaseStorageError:
                logger.warning("Gagal membersihkan object staging yang belum tersimpan: %s", staging_id)


@knowledge_gap_bp.post("/staged-documents/<staging_id>/apply")
@login_required
def apply_staged_document(staging_id: str):
    conn = connect(DB_PATH)
    try:
        row = conn.execute(
            "SELECT * FROM document_upload_staging WHERE staging_id=?", (staging_id,)
        ).fetchone()
        if row is None:
            return _error("Dokumen staging tidak ditemukan.", 404)
        snapshot = dict(row)
    finally:
        conn.close()

    if snapshot["status"] != "PENDING_REVIEW":
        return _error("Hanya PDF dengan status PENDING_REVIEW yang dapat diterapkan.", 409)
    storage_ref = parse_storage_uri(snapshot.get("file_path"))
    if storage_ref is None:
        return _error(
            "PDF staging lama masih menunjuk ke penyimpanan lokal. Unggah ulang PDF tersebut ke Supabase Storage.",
            409,
        )
    bucket_name, object_path = storage_ref
    expected_path = f"knowledge-gap-staging/{staging_id[6:].lower()}.pdf" if staging_id.startswith("STAGE-") else ""
    if not expected_path or object_path != expected_path:
        return _error("Lokasi object Storage untuk staging tidak sesuai dengan ID.", 409)

    actor = _actor()
    try:
        storage = SupabaseStorage(bucket_name=bucket_name)
        with tempfile.TemporaryDirectory(prefix="kanim-gap-apply-") as temp_dir:
            source = Path(temp_dir) / f"{staging_id}.pdf"
            storage.download_to_file(object_path, source)
            if source.stat().st_size != int(snapshot["file_size_bytes"]):
                return _error("Ukuran file staging berubah. Penerapan dibatalkan.", 409)
            digest_builder = hashlib.sha256()
            with source.open("rb") as handle:
                if handle.read(5) != b"%PDF-":
                    return _error("Signature file bukan PDF valid.", 409)
                handle.seek(0)
                for block in iter(lambda: handle.read(1024 * 1024), b""):
                    digest_builder.update(block)
            if digest_builder.hexdigest() != snapshot["file_sha256"]:
                return _error("Hash file staging tidak cocok. Penerapan dibatalkan.", 409)

            # Claim the row only after the remote object has been fully verified.
            claim_conn = connect(DB_PATH)
            try:
                with transaction(claim_conn):
                    claim = claim_conn.execute(
                        """UPDATE document_upload_staging
                           SET status='APPLYING', reviewed_by_id=?, reviewed_by_name=?,
                               review_note='Sedang diterapkan ke dokumen induk.', updated_at=?
                           WHERE staging_id=? AND status='PENDING_REVIEW'""",
                        (
                            str(actor.actor_id) if actor.actor_id is not None else None,
                            actor.name, utc_now(), staging_id,
                        ),
                    )
                    if claim.rowcount != 1:
                        return _error("PDF sudah diproses oleh admin lain atau statusnya berubah.", 409)
            finally:
                claim_conn.close()

            ingestion_result = None
            try:
                service = SingleMasterDocumentService(db_path=DB_PATH)
                ingestion_result = service.partial_update_pdf(source, actor=actor)
                batch_id = ingestion_result.get("batch_id")
                now = utc_now()
                conn = connect(DB_PATH)
                try:
                    with transaction(conn):
                        current = conn.execute(
                            "SELECT * FROM document_upload_staging WHERE staging_id=?",
                            (staging_id,),
                        ).fetchone()
                        if current is None or current["status"] != "APPLYING":
                            raise RuntimeError("Status staging berubah setelah ingestion berjalan.")
                        conn.execute(
                            """UPDATE document_upload_staging
                               SET status='APPLIED', reviewed_by_id=?, reviewed_by_name=?,
                                   review_note=?, ingestion_batch_id=?, updated_at=?
                               WHERE staging_id=?""",
                            (
                                str(actor.actor_id) if actor.actor_id is not None else None,
                                actor.name, "PDF disetujui dan diterapkan ke dokumen induk.",
                                batch_id, now, staging_id,
                            ),
                        )
                        if snapshot.get("gap_id"):
                            gap = conn.execute(
                                "SELECT * FROM knowledge_gap_candidates WHERE gap_id=?",
                                (snapshot["gap_id"],),
                            ).fetchone()
                            if gap and gap["status"] not in {"RESOLVED", "REJECTED", "DUPLICATE", "OUT_OF_SCOPE"}:
                                conn.execute(
                                    """UPDATE knowledge_gap_candidates
                                       SET status='UPDATED_PENDING_VALIDATION',
                                           updated_at=?, review_notes=COALESCE(review_notes, ?)
                                       WHERE gap_id=?""",
                                    (now, "Sumber PDF sudah diterapkan; pertanyaan terkait perlu diuji ulang.", snapshot["gap_id"]),
                                )
                                conn.execute(
                                    """INSERT INTO knowledge_gap_reviews (
                                        gap_id, admin_id, admin_name, action, old_status,
                                        new_status, notes, created_at
                                    ) VALUES (?, ?, ?, 'APPLY_STAGED_PDF', ?, 'UPDATED_PENDING_VALIDATION', ?, ?)""",
                                    (
                                        snapshot["gap_id"],
                                        str(actor.actor_id) if actor.actor_id is not None else None,
                                        actor.name, gap["status"],
                                        f"PDF {snapshot['original_filename']} diterapkan melalui batch {batch_id}.",
                                        now,
                                    ),
                                )
                        write_audit_log(
                            conn, actor_id=actor.actor_id, actor_name=actor.name,
                            actor_type="ADMIN", action="PROCESS",
                            entity_type="document_upload_staging", entity_id=staging_id,
                            batch_id=batch_id,
                            changed_fields=["status", "reviewed_by_name", "ingestion_batch_id"],
                            old_values={"status": "PENDING_REVIEW"},
                            new_values={"status": "APPLIED", "ingestion_batch_id": batch_id},
                            description=f"PDF staging '{snapshot['original_filename']}' diterapkan ke dokumen induk.",
                        )
                finally:
                    conn.close()
                return jsonify({
                    "success": True,
                    "message": (
                        "PDF berhasil diterapkan. Kandidat terkait tetap menunggu validasi "
                        "ulang dan belum otomatis ditandai selesai."
                    ),
                    "result": ingestion_result,
                    "staging_id": staging_id,
                })
            except Exception as error:
                logger.exception("Gagal menerapkan PDF staging %s.", staging_id)
                try:
                    conn = connect(DB_PATH)
                    try:
                        with transaction(conn):
                            if ingestion_result is None:
                                conn.execute(
                                    """UPDATE document_upload_staging
                                       SET status='FAILED', review_note=?, updated_at=?
                                       WHERE staging_id=? AND status='APPLYING'""",
                                    (f"{type(error).__name__}: {error}"[:1000], utc_now(), staging_id),
                                )
                            else:
                                conn.execute(
                                    """UPDATE document_upload_staging
                                       SET status='APPLIED', reviewed_by_id=?, reviewed_by_name=?,
                                           review_note=?, ingestion_batch_id=?, updated_at=?
                                       WHERE staging_id=? AND status='APPLYING'""",
                                    (
                                        str(actor.actor_id) if actor.actor_id is not None else None,
                                        actor.name,
                                        "Partial update berhasil, tetapi pencatatan status lanjutan gagal. Periksa batch ingestion dan validasi kandidat.",
                                        ingestion_result.get("batch_id"), utc_now(), staging_id,
                                    ),
                                )
                    finally:
                        conn.close()
                except Exception:
                    logger.exception("Gagal menyimpan hasil akhir staging %s.", staging_id)
                if ingestion_result is not None:
                    return _error(
                        "Partial update sudah berhasil dijalankan, tetapi pencatatan hasil review gagal. Periksa ingestion batch dan validasi Knowledge Base sebelum mengulang proses.",
                        500,
                    )
                return _error(
                    f"PDF gagal diterapkan. Data Knowledge Base sebelumnya dipertahankan. Detail: {error}",
                    409,
                )
    except SupabaseStorageError as error:
        logger.exception("Supabase Storage gagal saat mengambil PDF staging %s.", staging_id)
        return _error(str(error), 503)


@knowledge_gap_bp.post("/staged-documents/<staging_id>/reject")
@login_required
def reject_staged_document(staging_id: str):
    payload = request.get_json(silent=True) or {}
    reason = str(payload.get("reason") or "").strip()
    if len(reason) > 2000:
        return _error("Alasan penolakan maksimal 2.000 karakter.")
    actor = _actor()
    storage_ref = None
    conn = connect(DB_PATH)
    try:
        with transaction(conn):
            row = conn.execute(
                "SELECT * FROM document_upload_staging WHERE staging_id=?", (staging_id,)
            ).fetchone()
            if row is None:
                return _error("Dokumen staging tidak ditemukan.", 404)
            if row["status"] != "PENDING_REVIEW":
                return _error("Hanya PDF yang menunggu review yang dapat ditolak.", 409)
            storage_ref = parse_storage_uri(row["file_path"])
            now = utc_now()
            conn.execute(
                """UPDATE document_upload_staging
                   SET status='REJECTED', reviewed_by_id=?, reviewed_by_name=?,
                       review_note=?, updated_at=? WHERE staging_id=?""",
                (
                    str(actor.actor_id) if actor.actor_id is not None else None,
                    actor.name, reason or "Ditolak oleh admin.", now, staging_id,
                ),
            )
            if row["gap_id"]:
                gap = conn.execute(
                    "SELECT status FROM knowledge_gap_candidates WHERE gap_id=?",
                    (row["gap_id"],),
                ).fetchone()
                if gap and gap["status"] == "REVIEWING":
                    conn.execute(
                        "UPDATE knowledge_gap_candidates SET status='NEW', updated_at=? WHERE gap_id=?",
                        (now, row["gap_id"]),
                    )
                conn.execute(
                    """INSERT INTO knowledge_gap_reviews (
                        gap_id, admin_id, admin_name, action, old_status,
                        new_status, notes, created_at
                    ) VALUES (?, ?, ?, 'REJECT_STAGED_PDF', ?, ?, ?, ?)""",
                    (
                        row["gap_id"],
                        str(actor.actor_id) if actor.actor_id is not None else None,
                        actor.name, gap["status"] if gap else None,
                        gap["status"] if gap else None, reason or "PDF ditolak.", now,
                    ),
                )
            write_audit_log(
                conn, actor_id=actor.actor_id, actor_name=actor.name,
                actor_type="ADMIN", action="UPDATE",
                entity_type="document_upload_staging", entity_id=staging_id,
                changed_fields=["status", "review_note"],
                old_values={"status": "PENDING_REVIEW"},
                new_values={"status": "REJECTED", "review_note": reason},
                description=f"Admin menolak PDF staging '{row['original_filename']}'.",
            )
    except Exception:
        logger.exception("Gagal menolak PDF staging %s.", staging_id)
        return _error("Gagal menolak PDF staging.", 500)
    finally:
        conn.close()

    if storage_ref:
        try:
            bucket_name, object_path = storage_ref
            SupabaseStorage(bucket_name=bucket_name).delete_object(object_path)
        except SupabaseStorageError as error:
            # The review decision is already committed; do not reverse it just
            # because an orphaned source object could not be deleted immediately.
            logger.warning("PDF staging ditolak tetapi object Storage gagal dihapus: %s", error)
    return jsonify({"success": True, "message": "PDF staging ditolak."})

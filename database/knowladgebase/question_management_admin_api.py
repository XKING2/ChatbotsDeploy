"""Simple admin API for chatbot questions: review queue and answered list."""
from __future__ import annotations

import json
import logging
from typing import Any

from flask import Blueprint, jsonify, request
from flask_login import current_user, login_required

from .knowledge_base_db import connect, transaction, write_audit_log, utc_now, DB_PATH

logger = logging.getLogger(__name__)

question_management_bp = Blueprint(
    "question_management_admin",
    __name__,
    url_prefix="/admin/api/question-management",
)

REVIEW_STATUSES = {"PENDING", "REVIEWING", "DATA_ADDED", "CANCELLED"}
REVIEW_TYPES = {"UNCERTAIN", "OUT_OF_DOMAIN"}
ACTIONS = {"REVIEW", "DATA_ADDED", "CANCEL"}


def _error(message: str, status: int = 400):
    return jsonify({"success": False, "message": message}), status


def _safe_int(value: Any, default: int, minimum: int, maximum: int) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError):
        return default
    return max(minimum, min(maximum, number))


def _parse(value: Any, fallback: Any):
    try:
        parsed = json.loads(value or "")
        return parsed
    except (TypeError, ValueError, json.JSONDecodeError):
        return fallback


def _review_item(row) -> dict[str, Any]:
    item = dict(row)
    item["selected_headings"] = _parse(item.pop("selected_headings_json", None), [])
    item["supported_aspects"] = _parse(item.pop("supported_aspects_json", None), [])
    item["unsupported_aspects"] = _parse(item.pop("unsupported_aspects_json", None), [])
    item["diagnostics"] = _parse(item.pop("diagnostics_json", None), {})
    item["retrieval_snapshot"] = _parse(item.pop("retrieval_snapshot_json", None), {})
    return item


JOIN_SELECT = """
    SELECT
        r.review_id, r.query_log_id, r.review_type, r.reason_code, r.status,
        r.admin_note, r.reviewed_by_name, r.reviewed_at, r.created_at, r.updated_at,
        q.question_text, q.answer_text, q.domain_status, q.domain_confidence,
        q.evidence_status, q.retrieval_status, q.query_scope, q.response_mode,
        q.response_found, q.source_type, q.source_run_id, q.source_case_id,
        q.source_category, q.source_language, q.selected_headings_json,
        q.supported_aspects_json, q.unsupported_aspects_json,
        q.diagnostics_json, q.retrieval_snapshot_json
    FROM question_review_queue r
    JOIN query_logs q ON q.query_log_id = r.query_log_id
"""


@question_management_bp.get("/summary")
@login_required
def summary():
    conn = connect(DB_PATH)
    try:
        review_counts = {
            row["status"]: row["total"]
            for row in conn.execute(
                "SELECT status, COUNT(*) AS total FROM question_review_queue GROUP BY status"
            ).fetchall()
        }
        answered = conn.execute(
            "SELECT COUNT(*) FROM answered_questions"
        ).fetchone()[0]
        return jsonify({
            "success": True,
            "database": str(DB_PATH),
            "needs_review": int(review_counts.get("PENDING", 0) + review_counts.get("REVIEWING", 0)),
            "pending": int(review_counts.get("PENDING", 0)),
            "reviewing": int(review_counts.get("REVIEWING", 0)),
            "data_added": int(review_counts.get("DATA_ADDED", 0)),
            "cancelled": int(review_counts.get("CANCELLED", 0)),
            "answered": int(answered),
        })
    except Exception:
        logger.exception("Gagal memuat ringkasan pengelolaan pertanyaan.")
        return _error("Gagal memuat ringkasan pertanyaan.", 500)
    finally:
        conn.close()


@question_management_bp.get("/reviews")
@login_required
def reviews():
    limit = _safe_int(request.args.get("limit"), 20, 1, 100)
    offset = _safe_int(request.args.get("offset"), 0, 0, 1_000_000)
    status_filter = request.args.get("status", "PENDING,REVIEWING").strip().upper()
    type_filter = request.args.get("type", "").strip().upper()
    query_text = request.args.get("q", "").strip()

    statuses = [value for value in status_filter.split(",") if value]
    if any(value not in REVIEW_STATUSES for value in statuses):
        return _error("Filter status review tidak dikenal.")
    if type_filter and type_filter not in REVIEW_TYPES:
        return _error("Filter jenis pertanyaan tidak dikenal.")

    clauses: list[str] = []
    params: list[Any] = []
    if statuses:
        clauses.append("r.status IN (" + ",".join("?" for _ in statuses) + ")")
        params.extend(statuses)
    if type_filter:
        clauses.append("r.review_type=?")
        params.append(type_filter)
    if query_text:
        clauses.append("(q.question_text LIKE ? OR q.source_case_id LIKE ?)")
        params.extend([f"%{query_text}%", f"%{query_text}%"])
    where_sql = " WHERE " + " AND ".join(clauses) if clauses else ""

    conn = connect(DB_PATH)
    try:
        total = conn.execute(
            "SELECT COUNT(*) FROM question_review_queue r "
            "JOIN query_logs q ON q.query_log_id=r.query_log_id" + where_sql,
            params,
        ).fetchone()[0]
        rows = conn.execute(
            JOIN_SELECT + where_sql +
            " ORDER BY CASE r.status WHEN 'PENDING' THEN 0 WHEN 'REVIEWING' THEN 1 "
            "WHEN 'DATA_ADDED' THEN 2 ELSE 3 END, r.created_at DESC LIMIT ? OFFSET ?",
            params + [limit, offset],
        ).fetchall()
        return jsonify({
            "success": True,
            "total": total,
            "limit": limit,
            "offset": offset,
            "questions": [_review_item(row) for row in rows],
        })
    except Exception:
        logger.exception("Gagal mengambil antrean pertanyaan review.")
        return _error("Gagal mengambil antrean pertanyaan.", 500)
    finally:
        conn.close()


@question_management_bp.get("/reviews/<review_id>")
@login_required
def review_detail(review_id: str):
    conn = connect(DB_PATH)
    try:
        row = conn.execute(
            JOIN_SELECT + " WHERE r.review_id=?",
            (review_id,),
        ).fetchone()
        if row is None:
            return _error("Pertanyaan tidak ditemukan.", 404)
        return jsonify({"success": True, "question": _review_item(row)})
    except Exception:
        logger.exception("Gagal memuat detail pertanyaan review.")
        return _error("Gagal memuat detail pertanyaan.", 500)
    finally:
        conn.close()


@question_management_bp.post("/reviews/<review_id>/action")
@login_required
def review_action(review_id: str):
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return _error("Format request tidak valid.")
    action = str(payload.get("action") or "").strip().upper()
    note = str(payload.get("note") or "").strip()[:2000]
    if action not in ACTIONS:
        return _error("Tindakan tidak dikenal.")

    conn = connect(DB_PATH)
    try:
        with transaction(conn):
            row = conn.execute(
                "SELECT status, review_type, admin_note FROM question_review_queue WHERE review_id=?",
                (review_id,),
            ).fetchone()
            if row is None:
                return _error("Pertanyaan tidak ditemukan.", 404)

            old_status = row["status"]
            if action == "REVIEW":
                if old_status not in {"PENDING", "REVIEWING"}:
                    return _error("Hanya pertanyaan yang menunggu review yang dapat dibuka untuk review.")
                new_status = "REVIEWING"
            elif action == "DATA_ADDED":
                if old_status not in {"PENDING", "REVIEWING", "DATA_ADDED"}:
                    return _error("Status pertanyaan tidak dapat diubah menjadi data ditambahkan.")
                new_status = "DATA_ADDED"
            else:
                if old_status in {"CANCELLED", "DATA_ADDED"}:
                    return _error("Pertanyaan sudah ditutup atau datanya sudah diperbarui.")
                new_status = "CANCELLED"

            actor_name = str(
                getattr(current_user, "email", None)
                or getattr(current_user, "username", None)
                or "Admin"
            ).strip()
            actor_id = getattr(current_user, "id", None)
            now = utc_now()
            conn.execute(
                """UPDATE question_review_queue
                   SET status=?, admin_note=CASE WHEN ? <> '' THEN ? ELSE admin_note END,
                       reviewed_by_id=?, reviewed_by_name=?, reviewed_at=?, updated_at=?
                   WHERE review_id=?""",
                (new_status, note, note, str(actor_id) if actor_id is not None else None,
                 actor_name, now, now, review_id),
            )
            write_audit_log(
                conn,
                actor_name=actor_name,
                actor_type="ADMIN",
                actor_id=actor_id,
                action="UPDATE",
                entity_type="question_review_queue",
                entity_id=review_id,
                changed_fields=["status", "admin_note"],
                old_values={"status": old_status, "admin_note": row["admin_note"]},
                new_values={"status": new_status, "admin_note": note or row["admin_note"]},
                description=f"Admin mengubah status pertanyaan dari {old_status} menjadi {new_status}.",
            )
        return jsonify({"success": True, "status": new_status})
    except Exception:
        logger.exception("Gagal memperbarui status review pertanyaan.")
        return _error("Gagal memperbarui status pertanyaan.", 500)
    finally:
        conn.close()


@question_management_bp.get("/answered")
@login_required
def answered():
    limit = _safe_int(request.args.get("limit"), 20, 1, 100)
    offset = _safe_int(request.args.get("offset"), 0, 0, 1_000_000)
    query_text = request.args.get("q", "").strip()
    clauses: list[str] = []
    params: list[Any] = []
    if query_text:
        clauses.append("(q.question_text LIKE ? OR q.source_case_id LIKE ?)")
        params.extend([f"%{query_text}%", f"%{query_text}%"])
    where_sql = " WHERE " + " AND ".join(clauses) if clauses else ""

    conn = connect(DB_PATH)
    try:
        total = conn.execute(
            "SELECT COUNT(*) FROM answered_questions a "
            "JOIN query_logs q ON q.query_log_id=a.query_log_id" + where_sql,
            params,
        ).fetchone()[0]
        rows = conn.execute(
            """SELECT a.answered_id, a.query_log_id, a.created_at,
                      q.question_text, q.answer_text, q.domain_status,
                      q.evidence_status, q.retrieval_status, q.source_type,
                      q.source_run_id, q.source_case_id, q.source_category,
                      q.source_language, q.selected_headings_json,
                      q.retrieval_snapshot_json
               FROM answered_questions a
               JOIN query_logs q ON q.query_log_id=a.query_log_id"""
            + where_sql +
            " ORDER BY a.created_at DESC LIMIT ? OFFSET ?",
            params + [limit, offset],
        ).fetchall()
        items = []
        for row in rows:
            item = dict(row)
            item["selected_headings"] = _parse(item.pop("selected_headings_json", None), [])
            item["retrieval_snapshot"] = _parse(item.pop("retrieval_snapshot_json", None), {})
            items.append(item)
        return jsonify({
            "success": True,
            "total": total,
            "limit": limit,
            "offset": offset,
            "questions": items,
        })
    except Exception:
        logger.exception("Gagal mengambil daftar pertanyaan terjawab.")
        return _error("Gagal mengambil daftar pertanyaan terjawab.", 500)
    finally:
        conn.close()

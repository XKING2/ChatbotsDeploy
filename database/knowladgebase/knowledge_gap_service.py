"""Operational query capture and Knowledge Gap lifecycle for the SQLite KB.

User questions are signals, never authoritative knowledge. Only reviewed source
PDFs may be ingested into the master document through the existing partial-update
pipeline.
"""
from __future__ import annotations

import hashlib
import json
import re
import unicodedata
import uuid
from pathlib import Path
from typing import Any

from .knowledge_base_db import DB_PATH, connect, transaction, utc_now


ACTIVE_STATUSES = (
    "NEW", "REVIEWING", "READY_TO_UPDATE", "UPDATED_PENDING_VALIDATION"
)
ERROR_STATUSES = {
    "search_error", "embedding_failed", "understanding_error",
    "normalization_error", "evidence_check_error", "llm_unavailable",
    "error", "empty_question", "empty_query", "chatbot_error", "context_empty",
}


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str)


def sanitize_question(value: str) -> str:
    """Remove common direct identifiers before a question is copied into KB logs."""
    text = unicodedata.normalize("NFKC", str(value or ""))
    patterns = (
        (r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", "[email]"),
        (r"(?<!\w)(?:\+?62|0)8\d[\d\s.-]{6,14}(?!\w)", "[nomor-telepon]"),
        (r"(?<!\d)\d{16}(?!\d)", "[nomor-identitas]"),
        (r"\b[A-Z]{1,2}\d{6,8}\b", "[nomor-paspor]"),
    )
    for pattern, replacement in patterns:
        text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
    return text.strip()


def normalize_question(value: str) -> str:
    """Conservative exact normalization; semantic clustering is admin-reviewed."""
    text = unicodedata.normalize("NFKC", sanitize_question(value)).casefold()
    text = re.sub(r"[^\w\s]", " ", text, flags=re.UNICODE)
    return re.sub(r"\s+", " ", text).strip()


def _sanitize_payload(value: Any, *, depth: int = 0) -> Any:
    """Redact direct identifiers from verifier text before JSON persistence."""
    if depth > 4:
        return None
    if isinstance(value, str):
        return sanitize_question(value)[:1000]
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    if isinstance(value, list):
        return [_sanitize_payload(item, depth=depth + 1) for item in value[:30]]
    if isinstance(value, dict):
        return {
            str(key)[:80]: _sanitize_payload(item, depth=depth + 1)
            for key, item in list(value.items())[:30]
        }
    return sanitize_question(str(value))[:300]


def _safe_candidate_metrics(value: Any) -> dict[str, int | float | bool]:
    """Keep counters/scores only; never copy free-form diagnostic text."""
    if not isinstance(value, dict):
        return {}
    allowed = ("count", "score", "threshold", "margin", "rank", "top_k", "probe_k", "rescue")
    metrics: dict[str, int | float | bool] = {}
    for key, item in value.items():
        key_text = str(key)[:80]
        if any(token in key_text.casefold() for token in allowed) and isinstance(item, (int, float, bool)):
            metrics[key_text] = item
    return metrics


def _domain_status(result: dict[str, Any], retrieval: dict[str, Any]) -> str:
    plan = retrieval.get("query_plan") or {}
    if not isinstance(plan, dict):
        plan = {}
    domain = plan.get("domain_status")
    if not domain:
        relevance = plan.get("domain_relevance") or {}
        domain = relevance.get("status")
    if not domain:
        relevance = retrieval.get("domain_relevance") or {}
        domain = relevance.get("status")
    if not domain:
        retrieval_status = str(result.get("status") or retrieval.get("status") or "").lower()
        if retrieval_status == "out_of_domain":
            domain = "OUT_OF_DOMAIN"
        elif retrieval_status == "domain_uncertain":
            domain = "UNCERTAIN"
        elif retrieval.get("domain_relevant") is True or retrieval.get("domain_relevant") is False:
            domain = "IN_DOMAIN" if retrieval.get("domain_relevant") else "UNKNOWN"
    domain = str(domain or "UNKNOWN").upper()
    return domain if domain in {"IN_DOMAIN", "UNCERTAIN", "OUT_OF_DOMAIN"} else "UNKNOWN"


def _evidence_status(result: dict[str, Any], retrieval: dict[str, Any]) -> str:
    # Domain uncertainty/out-of-domain is decided before evidence inspection;
    # an evidence decision must not collapse these independent dimensions.
    retrieval_status = str(result.get("status") or retrieval.get("status") or "").lower()
    plan = retrieval.get("query_plan") or {}
    if not isinstance(plan, dict):
        plan = {}
    domain_status = str(plan.get("domain_status") or "").upper()
    if retrieval_status in {"domain_uncertain", "out_of_domain"} or domain_status in {"UNCERTAIN", "OUT_OF_DOMAIN"}:
        return "NOT_EVALUATED"
    verification = (
        result.get("evidence_verification")
        or retrieval.get("evidence_verification")
        or {}
    )
    if not isinstance(verification, dict):
        verification = {}
    decision = str(verification.get("decision") or "").upper()
    has_context = any(
        isinstance(item, dict) and item.get("type") != "heading_catalog"
        and (item.get("content") or item.get("document"))
        for item in (retrieval.get("relevant_chunks") or [])
    )
    if decision == "SUFFICIENT":
        return "SUFFICIENT"
    if decision == "PARTIAL":
        return "PARTIAL"
    if decision == "INSUFFICIENT":
        return "RELATED_CONTEXT_ONLY" if has_context else "NO_RELEVANT_CONTEXT"
    if decision in {"VERIFICATION_ERROR", "ERROR"}:
        return "NOT_EVALUATED"
    return "RELATED_CONTEXT_ONLY" if has_context else "NO_RELEVANT_CONTEXT"


def _selected_headings(result: dict[str, Any], retrieval: dict[str, Any]) -> list[dict[str, Any]]:
    analysis = result.get("analysis") or {}
    if not isinstance(analysis, dict):
        analysis = {}
    selected = (
        analysis.get("selected_headings")
        or result.get("selected_headings")
        or retrieval.get("selected_headings")
        or []
    )
    output: list[dict[str, Any]] = []
    for item in selected[:10] if isinstance(selected, list) else []:
        if isinstance(item, dict):
            output.append({
                "heading_id": item.get("heading_id"),
                "heading": sanitize_question(str(item.get("heading") or item.get("name") or ""))[:300] or None,
            })
        elif item:
            output.append({"heading": str(item)})
    if not output and analysis.get("heading"):
        output.append({
            "heading_id": analysis.get("heading_id"),
            "heading": analysis.get("heading"),
            "subheading_id": analysis.get("subheading_id"),
            "subheading": analysis.get("subheading"),
        })
    return output


def _chunk_snapshots(
    retrieval: dict[str, Any],
    *,
    limit: int = 8,
    fallback_to_raw: bool = True,
) -> list[dict[str, Any]]:
    """Keep compact retrieval evidence for admin review, not as generated facts."""
    candidates = retrieval.get("relevant_chunks") or []
    if not candidates and fallback_to_raw:
        candidates = retrieval.get("raw_results") or []
    snapshots: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in candidates:
        if not isinstance(item, dict) or item.get("type") == "heading_catalog":
            continue
        content = item.get("content") or item.get("document")
        if not content:
            continue
        chunk_id = str(item.get("chunk_id") or item.get("id") or "")
        dedupe_key = chunk_id or hashlib.sha256(str(content).encode("utf-8")).hexdigest()
        if dedupe_key in seen:
            continue
        seen.add(dedupe_key)
        snapshots.append({
            "chunk_id": chunk_id or None,
            "heading_id": item.get("heading_id"),
            "heading": sanitize_question(str(item.get("heading") or ""))[:300] or None,
            "subheading_id": item.get("subheading_id"),
            "subheading": sanitize_question(str(item.get("subheading") or ""))[:300] or None,
            "source": sanitize_question(str(item.get("source") or ""))[:300] or None,
            "page_start": item.get("page_start", item.get("page")),
            "page_end": item.get("page_end"),
            "chunk_index": item.get("chunk_index"),
            "score": item.get("score"),
            "excerpt": sanitize_question(str(content))[:2000],
        })
        if len(snapshots) >= limit:
            break
    return snapshots


def _candidate_type(
    domain_status: str,
    evidence_status: str,
    retrieval: dict[str, Any],
    retrieval_status: str,
) -> str | None:
    if domain_status == "OUT_OF_DOMAIN":
        return None
    if domain_status == "UNCERTAIN":
        return None if retrieval_status in ERROR_STATUSES else "DOMAIN_REVIEW"
    verification = retrieval.get("evidence_verification") or {}
    if not isinstance(verification, dict):
        verification = {}
    if domain_status == "IN_DOMAIN" and str(verification.get("decision") or "").upper() == "VERIFICATION_ERROR":
        return "EVIDENCE_ANALYSIS_ISSUE"
    if domain_status != "IN_DOMAIN" or retrieval_status in ERROR_STATUSES:
        return None
    if evidence_status in {"PARTIAL", "RELATED_CONTEXT_ONLY", "NO_RELEVANT_CONTEXT"}:
        diagnostics = retrieval.get("candidate_diagnostics") or {}
        if not isinstance(diagnostics, dict):
            diagnostics = {}
        raw_chunk_count = len([
            item for item in (retrieval.get("raw_results") or [])
            if isinstance(item, dict)
            and item.get("type") == "chunk"
            and (item.get("content") or item.get("document"))
        ])
        selected_count = len([
            item for item in (retrieval.get("relevant_chunks") or [])
            if isinstance(item, dict)
            and item.get("type") == "chunk"
            and (item.get("content") or item.get("document"))
        ])
        if selected_count == 0 and (
            raw_chunk_count > 0
            or int(diagnostics.get("semantic_search_candidate_count") or 0) > 0
            or int(diagnostics.get("score_filtered_candidate_count") or 0) > 0
        ):
            return "RETRIEVAL_GAP"
        return "KNOWLEDGE_GAP"
    return None


class KnowledgeGapService:
    """Persist query diagnostics and admin-reviewable gap candidates in one KB DB."""

    def __init__(self, db_path: str | Path | None = None):
        self.db_path = Path(db_path or DB_PATH).expanduser()

    def evaluation_case_keys(self, run_id: str) -> set[tuple[str, str]]:
        """Return already-persisted evaluation case IDs for a generation run."""
        run_id = str(run_id or "").strip()
        if not run_id:
            return set()
        conn = connect(self.db_path)
        try:
            rows = conn.execute(
                """SELECT source_case_id, COALESCE(source_language, '')
                   FROM query_logs
                   WHERE source_type='HALLUCINATION_EVALUATION'
                     AND source_run_id=?""",
                (run_id,),
            ).fetchall()
            return {
                (str(row["source_case_id"] or ""), str(row[1] or "").lower())
                for row in rows
                if row["source_case_id"]
            }
        finally:
            conn.close()

    def record_query(
        self,
        question: str,
        result: dict[str, Any] | None,
        *,
        session_id: str | None = None,
        answer: str | None = None,
        source_metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if not isinstance(question, str) or not question.strip():
            raise ValueError("Pertanyaan harus berupa teks yang tidak kosong.")
        result = result if isinstance(result, dict) else {}
        retrieval = result.get("retrieval") or {}
        if not isinstance(retrieval, dict):
            retrieval = {}
        safe_question = sanitize_question(question)[:4000]
        normalized = normalize_question(safe_question)
        if not normalized:
            normalized = "pertanyaan-tidak-terbaca"
        now = utc_now()
        retrieval_status = str(result.get("status") or retrieval.get("status") or "unknown").lower()
        domain = _domain_status(result, retrieval)
        evidence = _evidence_status(result, retrieval)
        retrieval_for_classification = dict(retrieval)
        retrieval_for_classification["evidence_verification"] = (
            retrieval.get("evidence_verification")
            or result.get("evidence_verification")
            or {}
        )
        # The admin workflow is intentionally simple: uncertain/out-of-domain
        # questions go to one review queue; only fully supported answers go
        # to the answered list. Legacy candidate tables are no longer populated.
        candidate_type = None
        query_log_id = f"QLOG-{uuid.uuid4().hex}"
        session_hash = (
            hashlib.sha256(session_id.encode("utf-8")).hexdigest()
            if session_id else None
        )
        verification = (
            result.get("evidence_verification")
            or retrieval.get("evidence_verification")
            or {}
        )
        if not isinstance(verification, dict):
            verification = {}
        supported = _sanitize_payload(verification.get("supported_aspects") or [])
        unsupported = _sanitize_payload(verification.get("unsupported_aspects") or [])
        headings = _selected_headings(result, retrieval)
        # Keep the final selected chunks separate from unselected semantic candidates.
        chunk_snapshots = _chunk_snapshots(
            retrieval, limit=20, fallback_to_raw=False
        )
        raw_candidate_snapshots = _chunk_snapshots(
            {"relevant_chunks": retrieval.get("raw_results") or []},
            limit=20,
            fallback_to_raw=False,
        )
        source_metadata = source_metadata if isinstance(source_metadata, dict) else {}
        source_type = str(source_metadata.get("source_type") or "LIVE_CHAT").strip().upper()
        if source_type not in {"LIVE_CHAT", "HALLUCINATION_EVALUATION"}:
            raise ValueError(f"source_type tidak dikenal: {source_type}")
        source_run_id = sanitize_question(str(source_metadata.get("run_id") or ""))[:160] or None
        source_case_id = sanitize_question(str(source_metadata.get("question_id") or ""))[:160] or None
        source_category = sanitize_question(str(source_metadata.get("category") or "")).upper()[:20] or None
        source_language = sanitize_question(str(source_metadata.get("language") or "")).lower()[:20] or None
        plan = retrieval.get("query_plan") or {}
        if not isinstance(plan, dict):
            plan = {}
        domain_relevance = plan.get("domain_relevance") or retrieval.get("domain_relevance") or {}
        if not isinstance(domain_relevance, dict):
            domain_relevance = {}
        confidence_value = domain_relevance.get("domain_score", domain_relevance.get("domain_margin"))
        try:
            domain_confidence = float(confidence_value) if confidence_value is not None else None
        except (TypeError, ValueError):
            domain_confidence = None
        best_candidate = retrieval.get("best_candidate") or {}
        if not isinstance(best_candidate, dict):
            best_candidate = {}
        raw_results = retrieval.get("raw_results") or []
        selected_results = retrieval.get("relevant_chunks") or []
        evaluation_contexts = result.get("evaluation_contexts") or []
        if not isinstance(evaluation_contexts, list):
            evaluation_contexts = []
        evaluation_context_snapshots = [
            sanitize_question(str(item))[:4000]
            for item in evaluation_contexts[:20]
            if str(item or "").strip()
        ]
        retrieval_snapshot = {
            "retrieval_status": retrieval_status,
            "query_scope": result.get("query_scope") or retrieval.get("query_scope"),
            "retrieval_found": bool(retrieval.get("found", result.get("found"))),
            # Exact formatted context supplied to the answer-generation prompt.
            "llm_context": sanitize_question(str(result.get("context") or ""))[:40000] or None,
            # Raw context items returned by evaluation=True, excluding heading catalog.
            "evaluation_contexts": evaluation_context_snapshots,
            "selected_chunk_count": len([
                item for item in selected_results
                if isinstance(item, dict) and item.get("type") == "chunk"
            ]),
            "raw_chunk_candidate_count": len([
                item for item in raw_results
                if isinstance(item, dict) and item.get("type") == "chunk"
            ]),
            "selected_chunks": chunk_snapshots,
            "raw_candidate_chunks": raw_candidate_snapshots,
            "selected_headings": headings,
            "best_candidate": _sanitize_payload({
                key: best_candidate.get(key)
                for key in (
                    "id", "chunk_id", "heading_id", "heading",
                    "subheading_id", "subheading", "source",
                    "page", "page_start", "page_end", "score", "type",
                )
                if key in best_candidate
            }),
            "query_plan": _sanitize_payload(plan),
            "candidate_diagnostics": _safe_candidate_metrics(
                retrieval.get("candidate_diagnostics")
            ),
        }
        diagnostics = {
            "source_type": source_type,
            "source_run_id": source_run_id,
            "source_case_id": source_case_id,
            "response_status": retrieval_status,
            "response_found": bool(result.get("found")),
            "query_scope": result.get("query_scope") or retrieval.get("query_scope"),
            "domain_status_source": sanitize_question(str(plan.get("domain_status_source") or ""))[:120] or None,
            "candidate_diagnostics": _safe_candidate_metrics(retrieval.get("candidate_diagnostics")),
            "retrieved_chunk_count": len(chunk_snapshots),
            "llm_generation_called": bool(result.get("llm_generation_called")),
            "timings": result.get("timings") or {},
            "answer_excerpt": sanitize_question(answer or result.get("answer") or "")[:500],
        }
        if source_type == "HALLUCINATION_EVALUATION":
            diagnostics["evaluation_metadata"] = _sanitize_payload(
                source_metadata.get("evaluation_metadata") or {}
            )
        response_mode = (
            "GENERATED" if bool(result.get("llm_generation_called"))
            else "ABSTAINED" if not bool(result.get("found"))
            else "UNKNOWN"
        )
        answer_text = sanitize_question(
            str(answer or result.get("answer") or "")
        )[:20000] or None

        review_type = None
        review_reason = None
        if domain == "OUT_OF_DOMAIN":
            review_type = "OUT_OF_DOMAIN"
            review_reason = "OUT_OF_DOMAIN"
        elif domain == "UNCERTAIN":
            review_type = "UNCERTAIN"
            review_reason = "DOMAIN_UNCERTAIN"
        elif domain == "IN_DOMAIN" and evidence == "PARTIAL":
            review_type = "UNCERTAIN"
            review_reason = "PARTIAL_EVIDENCE"
        elif domain == "IN_DOMAIN" and evidence == "RELATED_CONTEXT_ONLY":
            review_type = "UNCERTAIN"
            review_reason = "RELATED_CONTEXT_ONLY"
        elif domain == "IN_DOMAIN" and evidence == "NO_RELEVANT_CONTEXT":
            review_type = "UNCERTAIN"
            review_reason = "NO_RELEVANT_CONTEXT"
        elif domain not in {"IN_DOMAIN", "OUT_OF_DOMAIN", "UNCERTAIN"} and retrieval_status not in ERROR_STATUSES:
            review_type = "UNCERTAIN"
            review_reason = "EVIDENCE_NOT_SUFFICIENT"

        # API/provider errors are operational incidents, not missing KB records.
        if retrieval_status in ERROR_STATUSES and domain != "OUT_OF_DOMAIN":
            review_type = None
            review_reason = None

        is_answered = (
            domain == "IN_DOMAIN"
            and evidence == "SUFFICIENT"
            and bool(result.get("llm_generation_called"))
            and bool(result.get("found"))
            and retrieval_status not in ERROR_STATUSES
        )

        conn = connect(self.db_path)
        try:
            with transaction(conn):
                existing_query = None
                if (
                    source_type == "HALLUCINATION_EVALUATION"
                    and source_run_id
                    and source_case_id
                ):
                    existing_query = conn.execute(
                        """SELECT query_log_id
                           FROM query_logs
                           WHERE source_type='HALLUCINATION_EVALUATION'
                             AND source_run_id=?
                             AND source_case_id=?
                             AND COALESCE(source_language, '')=COALESCE(?, '')
                           ORDER BY created_at DESC
                           LIMIT 1""",
                        (source_run_id, source_case_id, source_language),
                    ).fetchone()
                    if existing_query is not None:
                        # A resumed/retried generation updates the same case
                        # instead of creating duplicate history entries.
                        query_log_id = str(existing_query["query_log_id"])
                        conn.execute(
                            "DELETE FROM question_review_queue WHERE query_log_id=?",
                            (query_log_id,),
                        )
                        conn.execute(
                            "DELETE FROM answered_questions WHERE query_log_id=?",
                            (query_log_id,),
                        )

                candidate_id = None
                if candidate_type:
                    existing = conn.execute(
                        f"""SELECT * FROM knowledge_gap_candidates
                            WHERE normalized_question=?
                              AND status IN ({",".join("?" for _ in ACTIVE_STATUSES)})
                            LIMIT 1""",
                        (normalized, *ACTIVE_STATUSES),
                    ).fetchone()
                    if existing:
                        candidate_id = existing["gap_id"]
                        new_count = int(existing["occurrence_count"]) + 1
                        # A query can upgrade an uncertain-domain review once a
                        # later retrieval positively confirms the immigration domain.
                        updated_type = candidate_type
                        if existing["gap_type"] == "DOMAIN_REVIEW" and domain == "IN_DOMAIN":
                            updated_type = candidate_type
                        conn.execute(
                            """UPDATE knowledge_gap_candidates
                               SET gap_type=?, domain_status=?, evidence_status=?,
                                   occurrence_count=?, last_seen=?, priority_score=?,
                                   updated_at=?
                               WHERE gap_id=?""",
                            (
                                updated_type, domain, evidence, new_count, now,
                                min(100, 10 + new_count * 5), now, candidate_id,
                            ),
                        )
                    else:
                        candidate_id = f"GAP-{uuid.uuid4().hex}"
                        topic_hint = (
                            sanitize_question(str(headings[0].get("heading") or ""))[:300] or None if headings else None
                        )
                        conn.execute(
                            """INSERT INTO knowledge_gap_candidates (
                                gap_id, canonical_question, normalized_question,
                                gap_type, domain_status, evidence_status, status,
                                topic_hint, occurrence_count, priority_score,
                                first_seen, last_seen, created_at, updated_at
                            ) VALUES (?, ?, ?, ?, ?, ?, 'NEW', ?, 1, 15, ?, ?, ?, ?)""",
                            (
                                candidate_id, safe_question, normalized,
                                candidate_type, domain, evidence, topic_hint,
                                now, now, now, now,
                            ),
                        )

                conn.execute(
                    """INSERT INTO query_logs (
                        query_log_id, question_text, normalized_question,
                        effective_question, session_hash, domain_status, domain_confidence,
                        evidence_status, retrieval_status, query_scope,
                        response_mode, response_found, candidate_id,
                        source_type, source_run_id, source_case_id, source_category,
                        source_language, selected_headings_json, supported_aspects_json,
                        unsupported_aspects_json, diagnostics_json, retrieval_snapshot_json,
                        created_at, answer_text
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(query_log_id) DO UPDATE SET
                        question_text=excluded.question_text,
                        normalized_question=excluded.normalized_question,
                        effective_question=excluded.effective_question,
                        session_hash=excluded.session_hash,
                        domain_status=excluded.domain_status,
                        domain_confidence=excluded.domain_confidence,
                        evidence_status=excluded.evidence_status,
                        retrieval_status=excluded.retrieval_status,
                        query_scope=excluded.query_scope,
                        response_mode=excluded.response_mode,
                        response_found=excluded.response_found,
                        candidate_id=excluded.candidate_id,
                        source_type=excluded.source_type,
                        source_run_id=excluded.source_run_id,
                        source_case_id=excluded.source_case_id,
                        source_category=excluded.source_category,
                        source_language=excluded.source_language,
                        selected_headings_json=excluded.selected_headings_json,
                        supported_aspects_json=excluded.supported_aspects_json,
                        unsupported_aspects_json=excluded.unsupported_aspects_json,
                        diagnostics_json=excluded.diagnostics_json,
                        retrieval_snapshot_json=excluded.retrieval_snapshot_json,
                        created_at=excluded.created_at,
                        answer_text=excluded.answer_text""",
                    (
                        query_log_id, safe_question, normalized,
                        sanitize_question(str(result.get("effective_question") or ""))[:4000] or None,
                        session_hash, domain, domain_confidence, evidence, retrieval_status,
                        str(result.get("query_scope") or retrieval.get("query_scope") or "")[:40] or None,
                        response_mode, int(bool(result.get("found")),), candidate_id,
                        source_type, source_run_id, source_case_id, source_category, source_language,
                        _json(headings), _json(supported), _json(unsupported),
                        _json(diagnostics), _json(retrieval_snapshot), now, answer_text,
                    ),
                )

                if review_type:
                    conn.execute(
                        """INSERT INTO question_review_queue (
                            review_id, query_log_id, review_type, reason_code,
                            status, created_at, updated_at
                        ) VALUES (?, ?, ?, ?, 'PENDING', ?, ?)""",
                        (
                            f"REV-{uuid.uuid4().hex}",
                            query_log_id,
                            review_type,
                            review_reason,
                            now,
                            now,
                        ),
                    )
                elif is_answered:
                    conn.execute(
                        """INSERT INTO answered_questions (
                            answered_id, query_log_id, created_at
                        ) VALUES (?, ?, ?)""",
                        (f"ANS-{uuid.uuid4().hex}", query_log_id, now),
                    )
            return {
                "query_log_id": query_log_id,
                "candidate_id": candidate_id,
                "candidate_type": candidate_type,
                "review_type": review_type,
                "review_reason": review_reason,
                "is_answered": is_answered,
                "domain_status": domain,
                "evidence_status": evidence,
                "source_type": source_type,
                "source_run_id": source_run_id,
                "source_case_id": source_case_id,
                "updated_existing": existing_query is not None,
            }
        finally:
            conn.close()

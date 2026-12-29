"""Layanan ingestion PDF berbasis SQLite (Schema V2).

Alur: PDF -> parser -> preprocessing -> section -> alias -> chunks -> embedding
-> satu transaksi SQLite untuk dokumen, relasi, konten, vector, batch, dan audit.

Modul ini sengaja TERPISAH dari pipeline ChromaDB lama. Jangan alihkan endpoint
upload aplikasi ke service ini sampai pengujian lokal dan langkah kompatibilitas
retrieval Chroma selesai.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import struct
import time
import uuid
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Iterable
import unicodedata

from database.chunker import chunk_sections
from database.heading_builder import (
    build_heading_embedding_text,
    build_subheading_embedding_text,
    collect_headings,
)
from database.heading_prompt import build_heading_description, build_heading_examples
from .knowledge_base_db import (
    DB_PATH,
    connect,
    initialize_database,
    transaction,
    utc_now,
    write_audit_log,
)
from .knowledge_base_repository import AuditActor

# Integrasi Gemini/PyMuPDF diimpor secara lazy agar test dapat memasukkan
# parser, alias generator, dan embedding tiruan tanpa memerlukan API eksternal.


TASK_TYPE = ""
DEFAULT_CATEGORY = "Layanan Imigrasi"


def _terminal_log(message: str, **details: Any) -> None:
    timestamp = time.strftime("%H:%M:%S")
    extra = " | ".join(f"{key}={value}" for key, value in details.items() if value is not None)
    suffix = f" | {extra}" if extra else ""
    print(f"[{timestamp}] [KB][SQLITE INGEST] {message}{suffix}", flush=True)


def _normal(value: str) -> str:
    value = unicodedata.normalize("NFKC", str(value or ""))
    return " ".join(value.split()).casefold()


def _hash_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _stable_id(prefix: str, *parts: Any) -> str:
    raw = "|".join(str(part) for part in parts)
    return f"{prefix}-{hashlib.sha256(raw.encode('utf-8')).hexdigest()[:28]}"


def _pack_vector(vector: Iterable[float]) -> tuple[bytes, int]:
    values = [float(value) for value in vector]
    if not values:
        raise ValueError("Embedding kosong.")
    if not all(math.isfinite(value) for value in values):
        raise ValueError("Embedding berisi NaN atau infinity.")
    return struct.pack(f"<{len(values)}f", *values), len(values)


def _unpack_vector(blob: bytes, dimension: int) -> list[float]:
    if dimension < 1 or len(blob) != dimension * 4:
        raise ValueError("BLOB embedding tidak sesuai dengan dimensinya.")
    return list(struct.unpack(f"<{dimension}f", blob))


def _vector_audit_snapshot(row: Any, id_column: str, entity_id: str) -> dict[str, Any]:
    return {
        id_column: entity_id,
        "embedding_model": row["embedding_model"],
        "task_type": row["task_type"],
        "vector_dimension": row["vector_dimension"],
        "input_hash": row["input_hash"],
        "vector_sha256": hashlib.sha256(row["vector"]).hexdigest(),
        "created_at": row["created_at"],
    }


class SQLiteKnowledgeBaseIngestionService:
    """Ingestion PDF yang menyimpan seluruh Knowledge Base ke SQLite V2.

    Dependencies parser/embedding/alias dapat diinjeksi agar pengujian tidak
    memerlukan PDF parser/API Gemini sungguhan.
    """

    def __init__(
        self,
        db_path: str | Path | None = None,
        *,
        parser_fn: Callable[[str], list[dict]] | None = None,
        preprocess_fn: Callable[[list[dict]], list[dict]] | None = None,
        embedding_fn: Callable[..., list[list[float]] | None] | None = None,
        heading_alias_fn: Callable[[list[str]], dict[str, list[str]] | None] | None = None,
        subheading_alias_fn: Callable[[list[dict]], dict[str, list[str]] | None] | None = None,
        embedding_model: str | None = None,
        category: str = DEFAULT_CATEGORY,
        embedding_batch_size: int = 20,
    ):
        self.db_path = Path(db_path or DB_PATH).expanduser()
        if parser_fn is None:
            from database.parser import parse_pdf
            parser_fn = parse_pdf
        if preprocess_fn is None:
            from database.preprocessing import preprocess_blocks
            preprocess_fn = preprocess_blocks
        if heading_alias_fn is None or subheading_alias_fn is None:
            from database.alias_generator import (
                generate_heading_aliases_batch,
                generate_subheading_aliases_batch,
            )
            heading_alias_fn = heading_alias_fn or generate_heading_aliases_batch
            subheading_alias_fn = subheading_alias_fn or generate_subheading_aliases_batch
        if embedding_fn is None:
            from database.embedding import create_embeddings_batch
            embedding_fn = create_embeddings_batch
        self.parser_fn = parser_fn
        self.preprocess_fn = preprocess_fn
        self.embedding_fn = embedding_fn
        self.heading_alias_fn = heading_alias_fn
        self.subheading_alias_fn = subheading_alias_fn
        self.embedding_model = embedding_model
        self.category = category
        self.embedding_batch_size = max(1, int(embedding_batch_size))

    def _resolve_embedding_model(self) -> str:
        if self.embedding_model:
            return self.embedding_model
        from database.embedding import get_active_route
        route = get_active_route()
        model = route.get("model") if isinstance(route, dict) else None
        if not model:
            raise RuntimeError("Model embedding aktif tidak ditemukan pada konfigurasi route.")
        return str(model)

    def _find_document(self, pdf_path: Path, document_id: str | None) -> dict[str, Any] | None:
        conn = connect(self.db_path)
        try:
            if document_id:
                row = conn.execute(
                    "SELECT * FROM documents WHERE document_id = ?", (document_id,)
                ).fetchone()
            else:
                row = conn.execute(
                    "SELECT * FROM documents WHERE file_path = ? ORDER BY created_at DESC LIMIT 1",
                    (str(pdf_path),),
                ).fetchone()
            return dict(row) if row else None
        finally:
            conn.close()

    def _start_batch(
        self,
        *,
        batch_id: str,
        document_id: str | None,
        operation: str,
        actor: AuditActor,
        file_hash_before: str | None,
        file_hash_after: str,
    ) -> None:
        now = utc_now()
        conn = connect(self.db_path)
        try:
            with transaction(conn):
                conn.execute(
                    """INSERT INTO ingestion_batches (
                        batch_id, document_id, operation, status, started_by_id,
                        started_by_name, actor_type, started_at, file_hash_before,
                        file_hash_after, result_summary, error_message
                    ) VALUES (?, ?, ?, 'PROCESSING', ?, ?, ?, ?, ?, ?, '{}', NULL)""",
                    (
                        batch_id, document_id, operation,
                        None if actor.actor_id is None else str(actor.actor_id),
                        actor.name, actor.actor_type.upper(), now,
                        file_hash_before, file_hash_after,
                    ),
                )
                write_audit_log(
                    conn,
                    actor_id=actor.actor_id,
                    actor_name=actor.name,
                    actor_type=actor.actor_type,
                    action=operation,
                    entity_type="ingestion_batches",
                    entity_id=batch_id,
                    document_id=document_id,
                    batch_id=batch_id,
                    changed_fields=["operation", "status", "file_hash_before", "file_hash_after"],
                    old_values={},
                    new_values={
                        "operation": operation,
                        "status": "PROCESSING",
                        "file_hash_before": file_hash_before,
                        "file_hash_after": file_hash_after,
                    },
                    description=f"Memulai proses {operation} Knowledge Base untuk {document_id or 'dokumen baru'}.",
                )
        finally:
            conn.close()

    def _finish_batch(
        self,
        batch_id: str,
        *,
        status: str,
        actor: AuditActor,
        document_id: str | None = None,
        summary: dict[str, Any] | None = None,
        error_message: str | None = None,
    ) -> None:
        conn = connect(self.db_path)
        try:
            with transaction(conn):
                row = conn.execute(
                    "SELECT * FROM ingestion_batches WHERE batch_id = ?", (batch_id,)
                ).fetchone()
                if row is None:
                    raise LookupError(f"Batch tidak ditemukan: {batch_id}")
                old = dict(row)
                new = {
                    "document_id": document_id if document_id is not None else old["document_id"],
                    "status": status,
                    "finished_at": utc_now(),
                    "result_summary": json.dumps(summary or {}, ensure_ascii=False, default=str),
                    "error_message": error_message,
                }
                changed = [key for key, value in new.items() if old[key] != value]
                conn.execute(
                    """UPDATE ingestion_batches SET document_id=?, status=?, finished_at=?,
                       result_summary=?, error_message=? WHERE batch_id=?""",
                    (
                        new["document_id"], new["status"], new["finished_at"],
                        new["result_summary"], new["error_message"], batch_id,
                    ),
                )
                updated = dict(conn.execute(
                    "SELECT * FROM ingestion_batches WHERE batch_id = ?", (batch_id,)
                ).fetchone())
                write_audit_log(
                    conn,
                    actor_id=actor.actor_id,
                    actor_name=actor.name,
                    actor_type=actor.actor_type,
                    action="UPDATE",
                    entity_type="ingestion_batches",
                    entity_id=batch_id,
                    document_id=updated["document_id"],
                    batch_id=batch_id,
                    changed_fields=changed,
                    old_values={key: old[key] for key in changed},
                    new_values={key: updated[key] for key in changed},
                    description=f"Batch {batch_id} selesai dengan status {status}.",
                )
        finally:
            conn.close()

    def _resolve_master_ids(
        self,
        headings: list[dict[str, Any]],
    ) -> tuple[
        dict[str, str], dict[str, str], dict[str, list[str]],
        dict[str, list[str]], dict[str, dict[str, str]],
        dict[str, dict[str, str]],
    ]:
        # Resolve master IDs and aliases using batched DB reads.
        heading_ids: dict[str, str] = {}
        subheading_ids: dict[str, str] = {}
        heading_aliases: dict[str, list[str]] = {}
        subheading_aliases: dict[str, list[str]] = {}
        heading_alias_ids: dict[str, dict[str, str]] = {}
        subheading_alias_ids: dict[str, dict[str, str]] = {}

        conn = connect(self.db_path)
        try:
            def fetch_in(sql_prefix: str, values: list[str], suffix: str = "") -> list[Any]:
                rows: list[Any] = []
                for start in range(0, len(values), 400):
                    batch = values[start:start + 400]
                    if not batch:
                        continue
                    marks = ",".join("?" for _ in batch)
                    rows.extend(conn.execute(
                        f"{sql_prefix} IN ({marks}) {suffix}", batch
                    ).fetchall())
                return rows

            normalized_headings = list(dict.fromkeys(
                _normal(item["heading"]) for item in headings
            ))
            heading_rows = fetch_in(
                "SELECT heading_id, normalized_text FROM headings WHERE normalized_text",
                normalized_headings,
            )
            heading_by_norm = {
                row["normalized_text"]: row["heading_id"] for row in heading_rows
            }

            for item in headings:
                logical_hid = item["heading_id"]
                normalized_heading = _normal(item["heading"])
                heading_ids[logical_hid] = heading_by_norm.get(
                    normalized_heading,
                    _stable_id("HDG", normalized_heading),
                )

            db_heading_ids = list(dict.fromkeys(heading_ids.values()))
            heading_alias_rows = fetch_in(
                "SELECT alias_id, alias_text, heading_id FROM aliases "
                "WHERE alias_scope='HEADING' AND heading_id",
                db_heading_ids,
                "ORDER BY display_order, alias_id",
            )
            heading_alias_map: dict[str, list[Any]] = {}
            for row in heading_alias_rows:
                heading_alias_map.setdefault(row["heading_id"], []).append(row)

            subheading_pairs: list[tuple[str, str, str, str]] = []
            for item in headings:
                logical_hid = item["heading_id"]
                db_hid = heading_ids[logical_hid]
                for sub in item["subheadings"].values():
                    logical_sid = str(sub["subheading_id"])
                    normalized_sub = _normal(sub["subheading"])
                    subheading_pairs.append((
                        logical_hid, logical_sid, db_hid, normalized_sub
                    ))

            subheading_rows = fetch_in(
                "SELECT subheading_id, heading_id, normalized_text "
                "FROM subheadings WHERE heading_id",
                list(dict.fromkeys(pair[2] for pair in subheading_pairs)),
            )
            subheading_by_key = {
                (row["heading_id"], row["normalized_text"]): row["subheading_id"]
                for row in subheading_rows
            }

            db_subheading_ids: list[str] = []
            for logical_hid, logical_sid, db_hid, normalized_sub in subheading_pairs:
                db_sid = subheading_by_key.get(
                    (db_hid, normalized_sub),
                    _stable_id("SUBHDG", db_hid, normalized_sub),
                )
                subheading_ids[f"{logical_hid}::{logical_sid}"] = db_sid
                db_subheading_ids.append(db_sid)

            sub_alias_rows = fetch_in(
                "SELECT alias_id, alias_text, subheading_id FROM aliases "
                "WHERE alias_scope='SUBHEADING' AND subheading_id",
                list(dict.fromkeys(db_subheading_ids)),
                "ORDER BY alias_text COLLATE NOCASE",
            )
            sub_alias_map: dict[str, list[Any]] = {}
            for row in sub_alias_rows:
                sub_alias_map.setdefault(row["subheading_id"], []).append(row)

            for item in headings:
                logical_hid = item["heading_id"]
                db_hid = heading_ids[logical_hid]
                hrows = heading_alias_map.get(db_hid, [])
                heading_aliases[logical_hid] = [row["alias_text"] for row in hrows]
                heading_alias_ids[logical_hid] = {
                    _normal(row["alias_text"]): row["alias_id"] for row in hrows
                }

                for sub in item["subheadings"].values():
                    logical_sid = str(sub["subheading_id"])
                    key = f"{logical_hid}::{logical_sid}"
                    db_sid = subheading_ids[key]
                    srows = sub_alias_map.get(db_sid, [])
                    subheading_aliases[key] = [row["alias_text"] for row in srows]
                    subheading_alias_ids[key] = {
                        _normal(row["alias_text"]): row["alias_id"] for row in srows
                    }

            return (
                heading_ids, subheading_ids, heading_aliases,
                subheading_aliases, heading_alias_ids, subheading_alias_ids,
            )
        finally:
            conn.close()

    def _prepare_aliases(
        self,
        headings: list[dict[str, Any]],
        heading_aliases: dict[str, list[str]],
        subheading_aliases: dict[str, list[str]],
    ) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
        pending_headings = [
            item for item in headings if not heading_aliases.get(item["heading_id"])
        ]
        pending_subheadings = []
        for item in headings:
            for sub in item["subheadings"].values():
                key = f"{item['heading_id']}::{sub['subheading_id']}"
                if not subheading_aliases.get(key):
                    pending_subheadings.append({
                        "heading_id": item["heading_id"],
                        "heading": item["heading"],
                        "subheading_id": sub["subheading_id"],
                        "subheading": sub["subheading"],
                    })

        if pending_headings:
            generated = self.heading_alias_fn([item["heading"] for item in pending_headings]) or {}
            for item in pending_headings:
                name = item["heading"]
                if name not in generated:
                    raise RuntimeError(f"Generator alias tidak menghasilkan key untuk Heading: {name}")
                heading_aliases[item["heading_id"]] = self._clean_aliases(generated[name], name)

        if pending_subheadings:
            generated = self.subheading_alias_fn(pending_subheadings) or {}
            for item in pending_subheadings:
                key = f"{item['heading_id']}::{item['subheading_id']}"
                if key not in generated:
                    raise RuntimeError(
                        f"Generator alias tidak menghasilkan key untuk Subheading: {item['subheading']}"
                    )
                subheading_aliases[key] = self._clean_aliases(
                    generated[key], item["subheading"]
                )
        return heading_aliases, subheading_aliases

    @staticmethod
    def _clean_aliases(values: Any, original: str) -> list[str]:
        if not isinstance(values, list):
            return []
        original_key = _normal(original)
        seen = set()
        result = []
        for value in values:
            if not isinstance(value, str):
                continue
            clean = " ".join(value.split())
            key = _normal(clean)
            if not clean or key == original_key or key in seen:
                continue
            seen.add(key)
            result.append(clean)
        return result

    def _build_plan(
        self,
        *,
        document_id: str,
        sections: list[dict[str, Any]],
        headings: list[dict[str, Any]],
        heading_ids: dict[str, str],
        subheading_ids: dict[str, str],
        heading_aliases: dict[str, list[str]],
        subheading_aliases: dict[str, list[str]],
        heading_alias_ids: dict[str, dict[str, str]],
        subheading_alias_ids: dict[str, dict[str, str]],
    ) -> dict[str, Any]:
        heading_lookup = {item["heading_id"]: item for item in headings}
        groups: list[dict[str, Any]] = []
        heading_occurrences: dict[str, int] = defaultdict(int)

        # Heading occurrence dipisah berdasarkan urutan kemunculan berurutan.
        for section in sections:
            logical_hid = section["heading_id"]
            if not groups or groups[-1]["logical_heading_id"] != logical_hid:
                heading_occurrences[logical_hid] += 1
                group = {
                    "logical_heading_id": logical_hid,
                    "heading_id": heading_ids[logical_hid],
                    "heading_text": section["heading"],
                    "occurrence_no": heading_occurrences[logical_hid],
                    "sections": [],
                }
                groups.append(group)
            groups[-1]["sections"].append(section)

        document_headings: list[dict[str, Any]] = []
        document_subheadings: list[dict[str, Any]] = []
        section_to_docsub: dict[int, str] = {}
        chunk_rows: list[dict[str, Any]] = []

        for heading_order, group in enumerate(groups, start=1):
            dh_id = _stable_id(
                "DOC-HDG", document_id, group["heading_id"], group["occurrence_no"]
            )
            group["document_heading_id"] = dh_id
            pages = [
                page for section in group["sections"]
                for page in (section.get("page_start"), section.get("page_end"))
                if page is not None
            ]
            document_headings.append({
                "document_heading_id": dh_id,
                "document_id": document_id,
                "heading_id": group["heading_id"],
                "occurrence_no": group["occurrence_no"],
                "display_order": heading_order,
                "page_start": min(pages) if pages else None,
                "page_end": max(pages) if pages else None,
            })

            sub_occurrences: dict[str, int] = defaultdict(int)
            for sub_order, section in enumerate(group["sections"], start=1):
                logical_hid = section["heading_id"]
                logical_sid = section["subheading_id"]
                sub_key = f"{logical_hid}::{logical_sid}"
                db_sid = subheading_ids[sub_key]
                sub_occurrences[db_sid] += 1
                occurrence_no = sub_occurrences[db_sid]
                ds_id = _stable_id("DOC-SUBHDG", dh_id, db_sid, occurrence_no)
                section_to_docsub[int(section["section_id"])] = ds_id
                document_subheadings.append({
                    "document_subheading_id": ds_id,
                    "document_heading_id": dh_id,
                    "subheading_id": db_sid,
                    "heading_id": group["heading_id"],
                    "occurrence_no": occurrence_no,
                    "display_order": sub_order,
                    "page_start": section.get("page_start"),
                    "page_end": section.get("page_end"),
                })

                generated_chunks = chunk_sections([section])
                for chunk in generated_chunks:
                    index = int(chunk["chunk_index"])
                    chunk_id = _stable_id("CHK", ds_id, index)
                    retrieval_text = chunk["retrieval_text"]
                    display_text = chunk["display_text"]
                    chunk_rows.append({
                        "chunk_id": chunk_id,
                        "document_subheading_id": ds_id,
                        "chunk_index": index,
                        "total_chunks": int(chunk["total_chunks"]),
                        "display_text": display_text,
                        "retrieval_text": retrieval_text,
                        "content_hash": _hash_text(display_text),
                        "embedding_input_hash": _hash_text(retrieval_text),
                        "page_start": section.get("page_start"),
                        "page_end": section.get("page_end"),
                    })

        alias_rows: list[dict[str, Any]] = []
        metadata_inputs: list[dict[str, Any]] = []

        for item in headings:
            logical_hid = item["heading_id"]
            db_hid = heading_ids[logical_hid]
            heading_name = item["heading"]
            aliases = heading_aliases.get(logical_hid, [])
            sub_names = [sub["subheading"] for sub in item["subheadings"].values()]
            heading_input = build_heading_embedding_text(
                heading=heading_name,
                aliases=aliases,
                subheadings=sub_names,
            )
            metadata_inputs.append({
                "entity_type": "HEADING", "entity_id": db_hid,
                "input_text": heading_input, "input_hash": _hash_text(heading_input),
            })

            for alias_order, alias in enumerate(aliases, start=1):
                alias_id = heading_alias_ids.get(logical_hid, {}).get(
                    _normal(alias), _stable_id("ALS", "HEADING", db_hid, _normal(alias))
                )
                alias_input = f"Layanan:\n{heading_name}\n\nNama lain:\n{alias}"
                alias_rows.append({
                    "alias_id": alias_id, "alias_scope": "HEADING",
                    "heading_id": db_hid, "subheading_id": None,
                    "alias_text": alias, "normalized_text": _normal(alias),
                    "display_order": alias_order,
                })
                metadata_inputs.append({
                    "entity_type": "ALIAS", "entity_id": alias_id,
                    "input_text": alias_input, "input_hash": _hash_text(alias_input),
                })

            for sub in item["subheadings"].values():
                logical_sid = str(sub["subheading_id"])
                sub_key = f"{logical_hid}::{logical_sid}"
                db_sid = subheading_ids[sub_key]
                sub_name = sub["subheading"]
                description = build_heading_description(sub_name, heading_name)
                examples = build_heading_examples(sub_name, heading_name)
                sub_input = build_subheading_embedding_text(
                    heading=heading_name,
                    subheading=sub_name,
                    description=description,
                    examples=examples,
                )
                metadata_inputs.append({
                    "entity_type": "SUBHEADING", "entity_id": db_sid,
                    "input_text": sub_input, "input_hash": _hash_text(sub_input),
                })

                for alias_order, alias in enumerate(subheading_aliases.get(sub_key, []), start=1):
                    alias_id = subheading_alias_ids.get(sub_key, {}).get(
                        _normal(alias), _stable_id("ALS", "SUBHEADING", db_sid, _normal(alias))
                    )
                    alias_input = (
                        f"Layanan:\n{heading_name}\n\n"
                        f"Subheading:\n{sub_name}\n\n"
                        f"Alias subheading:\n{alias}"
                    )
                    alias_rows.append({
                        "alias_id": alias_id, "alias_scope": "SUBHEADING",
                        "heading_id": db_hid, "subheading_id": db_sid,
                        "alias_text": alias, "normalized_text": _normal(alias),
                        "display_order": alias_order,
                    })
                    metadata_inputs.append({
                        "entity_type": "ALIAS", "entity_id": alias_id,
                        "input_text": alias_input, "input_hash": _hash_text(alias_input),
                    })

        # Alias dapat muncul dari section lebih dari sekali; hilangkan duplikat logis.
        unique_aliases: dict[str, dict[str, Any]] = {}
        for row in alias_rows:
            unique_aliases[row["alias_id"]] = row

        return {
            "groups": groups,
            "document_headings": document_headings,
            "document_subheadings": document_subheadings,
            "section_to_docsub": section_to_docsub,
            "chunks": chunk_rows,
            "aliases": list(unique_aliases.values()),
            "metadata_inputs": metadata_inputs,
        }

    def _load_reusable_vectors(
        self,
        plan: dict[str, Any],
        *,
        embedding_model: str,
    ) -> tuple[list[dict[str, Any]], list[str]]:
        # Load existing vectors in batches and mark validated rows for write-skip.
        conn = connect(self.db_path)
        try:
            missing: list[dict[str, Any]] = []

            def fetch_rows(
                query_prefix: str,
                ids: list[str],
                suffix_sql: str,
                suffix_params: tuple[Any, ...],
            ) -> list[Any]:
                rows: list[Any] = []
                for start in range(0, len(ids), 400):
                    batch = ids[start:start + 400]
                    if not batch:
                        continue
                    marks = ",".join("?" for _ in batch)
                    rows.extend(conn.execute(
                        f"{query_prefix} IN ({marks}) {suffix_sql}",
                        (*batch, *suffix_params),
                    ).fetchall())
                return rows

            chunks = plan["chunks"]
            chunk_ids = list(dict.fromkeys(item["chunk_id"] for item in chunks))
            chunk_rows = fetch_rows(
                "SELECT chunk_id, vector, vector_dimension, input_hash "
                "FROM chunk_embeddings WHERE chunk_id",
                chunk_ids,
                "AND embedding_model=? AND task_type=?",
                (embedding_model, TASK_TYPE),
            ) if chunk_ids else []
            chunk_rows_by_id = {row["chunk_id"]: row for row in chunk_rows}

            for chunk in chunks:
                row = chunk_rows_by_id.get(chunk["chunk_id"])
                if row and row["input_hash"] == chunk["embedding_input_hash"]:
                    chunk["vector"] = _unpack_vector(row["vector"], row["vector_dimension"])
                    chunk["_vector_reused"] = True
                else:
                    chunk["_vector_reused"] = False
                    missing.append({
                        "target": "CHUNK",
                        "entity_id": chunk["chunk_id"],
                        "input_text": chunk["retrieval_text"],
                        "input_hash": chunk["embedding_input_hash"],
                    })

            table_spec = {
                "HEADING": ("heading_embeddings", "heading_id", "headings"),
                "SUBHEADING": ("subheading_embeddings", "subheading_id", "subheadings"),
                "ALIAS": ("alias_embeddings", "alias_id", "aliases"),
            }
            seen: set[tuple[str, str]] = set()
            deduped_metadata = []
            for item in plan["metadata_inputs"]:
                key = (item["entity_type"], item["entity_id"])
                if key not in seen:
                    seen.add(key)
                    item["_vector_reused"] = False
                    deduped_metadata.append(item)
            plan["metadata_inputs"] = deduped_metadata

            for entity_type, (vector_table, id_column, master_table) in table_spec.items():
                selected = [
                    item for item in deduped_metadata
                    if item["entity_type"] == entity_type
                ]
                entity_ids = list(dict.fromkeys(item["entity_id"] for item in selected))
                if not entity_ids:
                    continue

                query_prefix = (
                    f"SELECT v.{id_column} AS entity_id, v.vector, "
                    f"v.vector_dimension, v.input_hash, "
                    f"m.embedding_input_hash AS master_input_hash "
                    f"FROM {vector_table} v JOIN {master_table} m "
                    f"ON m.{id_column}=v.{id_column} "
                    f"WHERE v.{id_column}"
                )
                rows = fetch_rows(
                    query_prefix,
                    entity_ids,
                    "AND v.embedding_model=? AND v.task_type=?",
                    (embedding_model, TASK_TYPE),
                )
                rows_by_id = {row["entity_id"]: row for row in rows}

                for item in selected:
                    row = rows_by_id.get(item["entity_id"])
                    if (
                        row
                        and row["input_hash"] == item["input_hash"]
                        and row["master_input_hash"] == item["input_hash"]
                    ):
                        item["vector"] = _unpack_vector(
                            row["vector"], row["vector_dimension"]
                        )
                        item["_vector_reused"] = True
                    else:
                        item["_vector_reused"] = False
                        missing.append({
                            "target": item["entity_type"],
                            "entity_id": item["entity_id"],
                            "input_text": item["input_text"],
                            "input_hash": item["input_hash"],
                        })

            return missing, [item["input_text"] for item in missing]
        finally:
            conn.close()

    def _create_missing_vectors(
        self,
        missing: list[dict[str, Any]],
        texts: list[str],
    ) -> None:
        if not missing:
            _terminal_log("Tidak ada vector baru yang perlu dibuat; seluruh input cocok dengan cache/database.")
            return
        target_counts: dict[str, int] = {}
        for item in missing:
            key = str(item.get("target") or "UNKNOWN")
            target_counts[key] = target_counts.get(key, 0) + 1
        _terminal_log(
            "Memulai pembuatan embedding yang belum tersedia.",
            vectors=len(missing), targets=target_counts, batch_size=self.embedding_batch_size,
        )
        embedding_started = time.perf_counter()
        if self.embedding_fn is None:
            raise RuntimeError("Fungsi embedding tidak tersedia.")
        vectors = self.embedding_fn(
            texts,
            batch_size=self.embedding_batch_size,
            task_type=None,
        )
        if vectors is None or len(vectors) != len(missing):
            raise RuntimeError(
                f"Embedding tidak lengkap: {0 if vectors is None else len(vectors)}/{len(missing)}."
            )
        dimensions = set()
        for item, vector in zip(missing, vectors):
            _pack_vector(vector)  # validasi numerik sebelum transaksi tulis
            dimensions.add(len(vector))
            item["vector"] = [float(value) for value in vector]
        if len(dimensions) > 1:
            raise RuntimeError("Dimensi vector dalam satu batch tidak konsisten.")
        _terminal_log(
            "Pembuatan embedding selesai.", vectors=len(missing),
            dimensions=sorted(dimensions),
            elapsed_seconds=f"{time.perf_counter() - embedding_started:.2f}",
        )

    def _audit_vector_delete(
        self,
        conn: Any,
        *,
        table: str,
        id_column: str,
        entity_id: str,
        row: Any,
        actor: AuditActor,
        document_id: str | None,
        batch_id: str,
        reason: str,
    ) -> None:
        snapshot = _vector_audit_snapshot(row, id_column, entity_id)
        write_audit_log(
            conn,
            actor_id=actor.actor_id,
            actor_name=actor.name,
            actor_type=actor.actor_type,
            action="DELETE",
            entity_type=table,
            entity_id=f"{entity_id}::{row['embedding_model']}::{row['task_type']}",
            document_id=document_id,
            batch_id=batch_id,
            changed_fields=list(snapshot),
            old_values=snapshot,
            new_values={},
            description=reason,
        )

    def _save_metadata_vector(
        self,
        conn: Any,
        *,
        entity_type: str,
        entity_id: str,
        input_hash: str,
        vector: Iterable[float],
        embedding_model: str,
        actor: AuditActor,
        batch_id: str,
        document_id: str,
    ) -> None:
        specs = {
            "HEADING": ("headings", "heading_id", "heading_embeddings"),
            "SUBHEADING": ("subheadings", "subheading_id", "subheading_embeddings"),
            "ALIAS": ("aliases", "alias_id", "alias_embeddings"),
        }
        master_table, id_column, vector_table = specs[entity_type]
        blob, dimension = _pack_vector(vector)
        current = conn.execute(
            f"SELECT embedding_input_hash FROM {master_table} WHERE {id_column}=?",
            (entity_id,),
        ).fetchone()
        if current is None:
            raise LookupError(f"Metadata {entity_type} tidak ditemukan: {entity_id}")

        if current["embedding_input_hash"] != input_hash:
            old_vectors = conn.execute(
                f"SELECT * FROM {vector_table} WHERE {id_column}=?", (entity_id,)
            ).fetchall()
            for old in old_vectors:
                self._audit_vector_delete(
                    conn,
                    table=vector_table,
                    id_column=id_column,
                    entity_id=entity_id,
                    row=old,
                    actor=actor,
                    document_id=document_id,
                    batch_id=batch_id,
                    reason=f"Invalidasi embedding {entity_type} karena teks representasi berubah.",
                )
            if old_vectors:
                conn.execute(f"DELETE FROM {vector_table} WHERE {id_column}=?", (entity_id,))
            conn.execute(
                f"UPDATE {master_table} SET embedding_input_hash=?, updated_at=? WHERE {id_column}=?",
                (input_hash, utc_now(), entity_id),
            )
            write_audit_log(
                conn,
                actor_id=actor.actor_id,
                actor_name=actor.name,
                actor_type=actor.actor_type,
                action="UPDATE",
                entity_type=master_table,
                entity_id=entity_id,
                document_id=document_id,
                batch_id=batch_id,
                changed_fields=["embedding_input_hash"],
                old_values={"embedding_input_hash": current["embedding_input_hash"]},
                new_values={"embedding_input_hash": input_hash},
                description=f"Mengubah hash input embedding {entity_type} {entity_id}.",
            )

        old = conn.execute(
            f"""SELECT * FROM {vector_table}
                WHERE {id_column}=? AND embedding_model=? AND task_type=?""",
            (entity_id, embedding_model, TASK_TYPE),
        ).fetchone()
        vector_hash = hashlib.sha256(blob).hexdigest()
        snapshot = {
            id_column: entity_id,
            "embedding_model": embedding_model,
            "task_type": TASK_TYPE,
            "vector_dimension": dimension,
            "input_hash": input_hash,
            "vector_sha256": vector_hash,
        }
        now = utc_now()
        if old and old["input_hash"] == input_hash and old["vector"] == blob:
            return

        action = "CREATE" if old is None else "UPDATE"
        old_snapshot = _vector_audit_snapshot(old, id_column, entity_id) if old else {}
        conn.execute(
            f"""INSERT INTO {vector_table} (
                    {id_column}, embedding_model, task_type, vector,
                    vector_dimension, input_hash, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT({id_column}, embedding_model, task_type) DO UPDATE SET
                    vector=excluded.vector,
                    vector_dimension=excluded.vector_dimension,
                    input_hash=excluded.input_hash,
                    created_at=excluded.created_at""",
            (entity_id, embedding_model, TASK_TYPE, blob, dimension, input_hash, now),
        )
        write_audit_log(
            conn,
            actor_id=actor.actor_id,
            actor_name=actor.name,
            actor_type=actor.actor_type,
            action=action,
            entity_type=vector_table,
            entity_id=f"{entity_id}::{embedding_model}::{TASK_TYPE}",
            document_id=document_id,
            batch_id=batch_id,
            changed_fields=list(snapshot),
            old_values=old_snapshot,
            new_values={**snapshot, "created_at": now},
            description=f"Menyimpan embedding {entity_type} menggunakan model {embedding_model}.",
        )

    def _save_chunk_vector(
        self,
        conn: Any,
        *,
        chunk_id: str,
        input_hash: str,
        vector: Iterable[float],
        embedding_model: str,
        actor: AuditActor,
        document_id: str,
        batch_id: str,
    ) -> None:
        blob, dimension = _pack_vector(vector)
        old = conn.execute(
            """SELECT * FROM chunk_embeddings
               WHERE chunk_id=? AND embedding_model=? AND task_type=?""",
            (chunk_id, embedding_model, TASK_TYPE),
        ).fetchone()
        vector_hash = hashlib.sha256(blob).hexdigest()
        snapshot = {
            "chunk_id": chunk_id,
            "embedding_model": embedding_model,
            "task_type": TASK_TYPE,
            "vector_dimension": dimension,
            "input_hash": input_hash,
            "vector_sha256": vector_hash,
        }
        if old and old["input_hash"] == input_hash and old["vector"] == blob:
            return
        now = utc_now()
        action = "CREATE" if old is None else "UPDATE"
        old_snapshot = _vector_audit_snapshot(old, "chunk_id", chunk_id) if old else {}
        conn.execute(
            """INSERT INTO chunk_embeddings (
                   chunk_id, embedding_model, task_type, vector,
                   vector_dimension, input_hash, created_at
               ) VALUES (?, ?, ?, ?, ?, ?, ?)
               ON CONFLICT(chunk_id, embedding_model, task_type) DO UPDATE SET
                   vector=excluded.vector,
                   vector_dimension=excluded.vector_dimension,
                   input_hash=excluded.input_hash,
                   created_at=excluded.created_at""",
            (chunk_id, embedding_model, TASK_TYPE, blob, dimension, input_hash, now),
        )
        write_audit_log(
            conn,
            actor_id=actor.actor_id,
            actor_name=actor.name,
            actor_type=actor.actor_type,
            action=action,
            entity_type="chunk_embeddings",
            entity_id=f"{chunk_id}::{embedding_model}::{TASK_TYPE}",
            document_id=document_id,
            batch_id=batch_id,
            changed_fields=list(snapshot),
            old_values=old_snapshot,
            new_values={**snapshot, "created_at": now},
            description=f"Menyimpan embedding model {embedding_model} untuk chunk {chunk_id}.",
        )

    def _delete_chunk(self, conn: Any, chunk_id: str, *, actor: AuditActor, document_id: str, batch_id: str) -> None:
        embeddings = conn.execute(
            "SELECT * FROM chunk_embeddings WHERE chunk_id=?", (chunk_id,)
        ).fetchall()
        for row in embeddings:
            self._audit_vector_delete(
                conn,
                table="chunk_embeddings",
                id_column="chunk_id",
                entity_id=chunk_id,
                row=row,
                actor=actor,
                document_id=document_id,
                batch_id=batch_id,
                reason=f"Menghapus embedding karena chunk {chunk_id} dihapus atau diganti.",
            )
        if embeddings:
            conn.execute("DELETE FROM chunk_embeddings WHERE chunk_id=?", (chunk_id,))
        row = conn.execute("SELECT * FROM chunks WHERE chunk_id=?", (chunk_id,)).fetchone()
        if row is None:
            return
        old = dict(row)
        write_audit_log(
            conn,
            actor_id=actor.actor_id,
            actor_name=actor.name,
            actor_type=actor.actor_type,
            action="DELETE",
            entity_type="chunks",
            entity_id=chunk_id,
            document_id=document_id,
            batch_id=batch_id,
            changed_fields=list(old),
            old_values=old,
            new_values={},
            description=f"Menghapus chunk {old['chunk_index']} dari dokumen {document_id}.",
        )
        conn.execute("DELETE FROM chunks WHERE chunk_id=?", (chunk_id,))

    def _write_document_and_structure(
        self,
        conn: Any,
        *,
        document: dict[str, Any],
        plan: dict[str, Any],
        batch_id: str,
        actor: AuditActor,
        embedding_model: str,
        partial_update: bool = False,
        summary_extra: dict[str, Any] | None = None,
    ) -> dict[str, int]:
        now = utc_now()
        document_id = document["document_id"]
        existing_doc = conn.execute(
            "SELECT * FROM documents WHERE document_id=?", (document_id,)
        ).fetchone()
        doc_values = {
            "original_filename": document["original_filename"],
            "stored_filename": document["stored_filename"],
            "file_path": document["file_path"],
            "file_sha256": document["file_sha256"],
            "file_size_bytes": document["file_size_bytes"],
            "mime_type": "application/pdf",
            "status": "ACTIVE",
        }
        if existing_doc is None:
            conn.execute(
                """INSERT INTO documents (
                    document_id, original_filename, stored_filename, file_path,
                    file_sha256, file_size_bytes, mime_type, status,
                    uploaded_by_id, uploaded_by_name, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    document_id, doc_values["original_filename"], doc_values["stored_filename"],
                    doc_values["file_path"], doc_values["file_sha256"], doc_values["file_size_bytes"],
                    doc_values["mime_type"], doc_values["status"],
                    None if actor.actor_id is None else str(actor.actor_id), actor.name, now, now,
                ),
            )
            write_audit_log(
                conn,
                actor_id=actor.actor_id,
                actor_name=actor.name,
                actor_type=actor.actor_type,
                action="CREATE",
                entity_type="documents",
                entity_id=document_id,
                document_id=document_id,
                batch_id=batch_id,
                changed_fields=list(doc_values),
                old_values={},
                new_values=doc_values,
                description=f"Mendaftarkan PDF '{document['original_filename']}' ke Knowledge Base SQLite.",
            )
        else:
            old_values = {key: existing_doc[key] for key in doc_values}
            changed = [key for key, value in doc_values.items() if old_values[key] != value]
            if changed:
                assignments = ", ".join(f"{key}=?" for key in changed)
                conn.execute(
                    f"UPDATE documents SET {assignments}, updated_at=? WHERE document_id=?",
                    [*[doc_values[key] for key in changed], now, document_id],
                )
                write_audit_log(
                    conn,
                    actor_id=actor.actor_id,
                    actor_name=actor.name,
                    actor_type=actor.actor_type,
                    action="UPDATE",
                    entity_type="documents",
                    entity_id=document_id,
                    document_id=document_id,
                    batch_id=batch_id,
                    changed_fields=changed,
                    old_values={key: old_values[key] for key in changed},
                    new_values={key: doc_values[key] for key in changed},
                    description=f"Memperbarui metadata/isi PDF '{document['original_filename']}'.",
                )

        # Ensure every master record exists.
        for group in plan["groups"]:
            hid = group["heading_id"]
            htext = group["heading_text"]
            normalized = _normal(htext)
            row = conn.execute(
                "SELECT * FROM headings WHERE heading_id=?", (hid,)
            ).fetchone()
            if row is None:
                conn.execute(
                    "INSERT INTO headings (heading_id, heading_text, normalized_text, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
                    (hid, htext, normalized, now, now),
                )
                write_audit_log(
                    conn, actor_id=actor.actor_id, actor_name=actor.name,
                    actor_type=actor.actor_type, action="CREATE", entity_type="headings",
                    entity_id=hid, document_id=document_id, batch_id=batch_id,
                    changed_fields=["heading_id", "heading_text", "normalized_text"],
                    old_values={}, new_values={"heading_id": hid, "heading_text": htext, "normalized_text": normalized},
                    description=f"Membuat master Heading '{htext}'.",
                )

        # Ensure Subheading masters exist, based on the owning Heading.
        for item in plan["document_subheadings"]:
            dsid = item["document_subheading_id"]
            sub_id = item["subheading_id"]
            heading_id = item["heading_id"]
            # Resolve display label from logical section by matching planned database subheading id.
            section = next(
                s for s in plan["_sections"]
                if plan["section_to_docsub"].get(int(s["section_id"])) == dsid
            )
            sub_text = section["subheading"]
            normalized = _normal(sub_text)
            row = conn.execute(
                "SELECT * FROM subheadings WHERE subheading_id=?", (sub_id,)
            ).fetchone()
            if row is None:
                conn.execute(
                    """INSERT INTO subheadings (
                        subheading_id, heading_id, subheading_text, normalized_text,
                        created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?)""",
                    (sub_id, heading_id, sub_text, normalized, now, now),
                )
                write_audit_log(
                    conn, actor_id=actor.actor_id, actor_name=actor.name,
                    actor_type=actor.actor_type, action="CREATE", entity_type="subheadings",
                    entity_id=sub_id, document_id=document_id, batch_id=batch_id,
                    changed_fields=["subheading_id", "heading_id", "subheading_text", "normalized_text"],
                    old_values={}, new_values={
                        "subheading_id": sub_id, "heading_id": heading_id,
                        "subheading_text": sub_text, "normalized_text": normalized,
                    },
                    description=f"Membuat master Subheading '{sub_text}' di bawah Heading {heading_id}.",
                )

        # Full re-ingestion rebuilds order values. Partial updates preserve all
        # existing order values and append only genuinely new occurrences.
        if not partial_update:
            conn.execute(
                "UPDATE document_headings SET display_order=display_order+1000000 WHERE document_id=?",
                (document_id,),
            )
            conn.execute(
                """UPDATE document_subheadings SET display_order=display_order+1000000
                   WHERE document_heading_id IN (
                       SELECT document_heading_id FROM document_headings WHERE document_id=?
                   )""",
                (document_id,),
            )

        desired_heading_ids = {item["document_heading_id"] for item in plan["document_headings"]}
        desired_sub_ids = {item["document_subheading_id"] for item in plan["document_subheadings"]}

        for item in plan["document_headings"]:
            old = conn.execute(
                "SELECT * FROM document_headings WHERE document_heading_id=?",
                (item["document_heading_id"],),
            ).fetchone()
            values = {
                "document_id": item["document_id"],
                "heading_id": item["heading_id"],
                "occurrence_no": item["occurrence_no"],
                "display_order": item["display_order"],
                "page_start": item["page_start"],
                "page_end": item["page_end"],
            }
            if old is None:
                conn.execute(
                    """INSERT INTO document_headings (
                        document_heading_id, document_id, heading_id, occurrence_no,
                        display_order, page_start, page_end, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                    (item["document_heading_id"], *values.values(), now),
                )
                write_audit_log(
                    conn, actor_id=actor.actor_id, actor_name=actor.name,
                    actor_type=actor.actor_type, action="CREATE", entity_type="document_headings",
                    entity_id=item["document_heading_id"], document_id=document_id, batch_id=batch_id,
                    changed_fields=list(values), old_values={}, new_values=values,
                    description=f"Menghubungkan Heading {item['heading_id']} ke PDF {document_id}.",
                )
            else:
                old_snapshot = dict(old)
                changed = [key for key, value in values.items() if old_snapshot[key] != value]
                conn.execute(
                    """UPDATE document_headings SET document_id=?, heading_id=?, occurrence_no=?,
                       display_order=?, page_start=?, page_end=? WHERE document_heading_id=?""",
                    (*values.values(), item["document_heading_id"]),
                )
                if changed:
                    write_audit_log(
                        conn, actor_id=actor.actor_id, actor_name=actor.name,
                        actor_type=actor.actor_type, action="UPDATE", entity_type="document_headings",
                        entity_id=item["document_heading_id"], document_id=document_id, batch_id=batch_id,
                        changed_fields=changed,
                        old_values={key: old_snapshot[key] for key in changed},
                        new_values={key: values[key] for key in changed},
                        description=f"Memperbarui kemunculan Heading di PDF {document_id}.",
                    )

        for item in plan["document_subheadings"]:
            old = conn.execute(
                "SELECT * FROM document_subheadings WHERE document_subheading_id=?",
                (item["document_subheading_id"],),
            ).fetchone()
            values = {
                "document_heading_id": item["document_heading_id"],
                "subheading_id": item["subheading_id"],
                "heading_id": item["heading_id"],
                "occurrence_no": item["occurrence_no"],
                "display_order": item["display_order"],
                "page_start": item["page_start"],
                "page_end": item["page_end"],
            }
            if old is None:
                conn.execute(
                    """INSERT INTO document_subheadings (
                        document_subheading_id, document_heading_id, subheading_id,
                        heading_id, occurrence_no, display_order, page_start, page_end, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (item["document_subheading_id"], *values.values(), now),
                )
                write_audit_log(
                    conn, actor_id=actor.actor_id, actor_name=actor.name,
                    actor_type=actor.actor_type, action="CREATE", entity_type="document_subheadings",
                    entity_id=item["document_subheading_id"], document_id=document_id, batch_id=batch_id,
                    changed_fields=list(values), old_values={}, new_values=values,
                    description=f"Menghubungkan Subheading {item['subheading_id']} ke PDF {document_id}.",
                )
            else:
                old_snapshot = dict(old)
                changed = [key for key, value in values.items() if old_snapshot[key] != value]
                conn.execute(
                    """UPDATE document_subheadings SET document_heading_id=?, subheading_id=?,
                       heading_id=?, occurrence_no=?, display_order=?, page_start=?, page_end=?
                       WHERE document_subheading_id=?""",
                    (*values.values(), item["document_subheading_id"]),
                )
                if changed:
                    write_audit_log(
                        conn, actor_id=actor.actor_id, actor_name=actor.name,
                        actor_type=actor.actor_type, action="UPDATE", entity_type="document_subheadings",
                        entity_id=item["document_subheading_id"], document_id=document_id, batch_id=batch_id,
                        changed_fields=changed,
                        old_values={key: old_snapshot[key] for key in changed},
                        new_values={key: values[key] for key in changed},
                        description=f"Memperbarui kemunculan Subheading di PDF {document_id}.",
                    )

        # Sync aliases with two batched lookups instead of two SELECTs per alias.
        heading_alias_ids = list(dict.fromkeys(
            item["heading_id"] for item in plan["aliases"]
            if item["alias_scope"] == "HEADING"
        ))
        subheading_alias_ids = list(dict.fromkeys(
            item["subheading_id"] for item in plan["aliases"]
            if item["alias_scope"] == "SUBHEADING"
        ))
        existing_aliases: dict[tuple[str, str, str], Any] = {}

        def _fetch_alias_rows(scope: str, id_column: str, ids: list[str]) -> None:
            for start in range(0, len(ids), 400):
                batch = ids[start:start + 400]
                if not batch:
                    continue
                marks = ",".join("?" for _ in batch)
                rows = conn.execute(
                    f"SELECT * FROM aliases WHERE alias_scope=? "
                    f"AND {id_column} IN ({marks})",
                    (scope, *batch),
                ).fetchall()
                for row in rows:
                    existing_aliases[(scope, row[id_column], row["normalized_text"])] = row

        _fetch_alias_rows("HEADING", "heading_id", heading_alias_ids)
        _fetch_alias_rows("SUBHEADING", "subheading_id", subheading_alias_ids)

        for alias in plan["aliases"]:
            owner_id = (
                alias["heading_id"]
                if alias["alias_scope"] == "HEADING"
                else alias["subheading_id"]
            )
            old = existing_aliases.get((
                alias["alias_scope"], owner_id, alias["normalized_text"]
            ))
            if old is None:
                conn.execute(
                    """INSERT INTO aliases (
                        alias_id, alias_scope, heading_id, subheading_id, alias_text,
                        normalized_text, display_order, embedding_input_hash, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, NULL, ?, ?)""",
                    (
                        alias["alias_id"], alias["alias_scope"], alias["heading_id"],
                        alias["subheading_id"], alias["alias_text"], alias["normalized_text"],
                        alias["display_order"], now, now,
                    ),
                )
                write_audit_log(
                    conn, actor_id=actor.actor_id, actor_name=actor.name,
                    actor_type=actor.actor_type, action="CREATE", entity_type="aliases",
                    entity_id=alias["alias_id"], document_id=document_id, batch_id=batch_id,
                    changed_fields=["alias_scope", "heading_id", "subheading_id", "alias_text", "normalized_text", "display_order"],
                    old_values={}, new_values={k: alias[k] for k in (
                        "alias_scope", "heading_id", "subheading_id", "alias_text", "normalized_text", "display_order"
                    )},
                    description=f"Menyimpan alias '{alias['alias_text']}' untuk {alias['alias_scope']}.",
                )
            else:
                # Jika ID pernah dibuat oleh repository manual, pertahankan ID tersebut.
                alias["alias_id"] = old["alias_id"]

        # Reused vectors were checked against both master and vector hashes before
        # entering the transaction. Do not read or write these unchanged records again.
        for item in plan["metadata_inputs"]:
            if item.get("_vector_reused"):
                continue
            self._save_metadata_vector(
                conn,
                entity_type=item["entity_type"],
                entity_id=item["entity_id"],
                input_hash=item["input_hash"],
                vector=item["vector"],
                embedding_model=embedding_model,
                actor=actor,
                batch_id=batch_id,
                document_id=document_id,
            )

        # Upsert chunks and their vectors only for this document's section occurrences.
        desired_chunk_ids = {item["chunk_id"] for item in plan["chunks"]}
        chunk_deleted = 0
        if partial_update:
            touched_subheading_ids = sorted({
                item["document_subheading_id"]
                for item in plan["document_subheadings"]
            })
            if touched_subheading_ids:
                placeholders = ",".join("?" for _ in touched_subheading_ids)
                existing_chunk_rows = conn.execute(
                    f"SELECT * FROM chunks WHERE document_subheading_id IN ({placeholders})",
                    touched_subheading_ids,
                ).fetchall()
            else:
                existing_chunk_rows = []
        else:
            existing_chunk_rows = conn.execute(
                """SELECT c.* FROM chunks c
                   JOIN document_subheadings ds ON ds.document_subheading_id=c.document_subheading_id
                   JOIN document_headings dh ON dh.document_heading_id=ds.document_heading_id
                   WHERE dh.document_id=?""",
                (document_id,),
            ).fetchall()
        for old_chunk in existing_chunk_rows:
            if old_chunk["chunk_id"] not in desired_chunk_ids:
                self._delete_chunk(
                    conn, old_chunk["chunk_id"], actor=actor,
                    document_id=document_id, batch_id=batch_id,
                )
                chunk_deleted += 1

        chunk_created = chunk_updated = chunk_unchanged = 0
        embedding_created = 0
        for item in plan["chunks"]:
            old = conn.execute(
                "SELECT * FROM chunks WHERE chunk_id=?", (item["chunk_id"],)
            ).fetchone()
            values = {
                "document_subheading_id": item["document_subheading_id"],
                "chunk_index": item["chunk_index"],
                "total_chunks": item["total_chunks"],
                "display_text": item["display_text"],
                "retrieval_text": item["retrieval_text"],
                "content_hash": item["content_hash"],
                "embedding_input_hash": item["embedding_input_hash"],
                "page_start": item["page_start"],
                "page_end": item["page_end"],
            }
            if old is None:
                conn.execute(
                    """INSERT INTO chunks (
                        chunk_id, document_subheading_id, chunk_index, total_chunks,
                        display_text, retrieval_text, content_hash, embedding_input_hash,
                        page_start, page_end, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        item["chunk_id"], *values.values(), now, now,
                    ),
                )
                write_audit_log(
                    conn, actor_id=actor.actor_id, actor_name=actor.name,
                    actor_type=actor.actor_type, action="CREATE", entity_type="chunks",
                    entity_id=item["chunk_id"], document_id=document_id, batch_id=batch_id,
                    changed_fields=list(values), old_values={}, new_values=values,
                    description=f"Menyimpan chunk {item['chunk_index']}/{item['total_chunks']}.",
                )
                chunk_created += 1
            else:
                old_snapshot = dict(old)
                changed = [key for key, value in values.items() if old_snapshot[key] != value]
                if old_snapshot["embedding_input_hash"] != values["embedding_input_hash"]:
                    old_vectors = conn.execute(
                        "SELECT * FROM chunk_embeddings WHERE chunk_id=?", (item["chunk_id"],)
                    ).fetchall()
                    for vector_row in old_vectors:
                        self._audit_vector_delete(
                            conn, table="chunk_embeddings", id_column="chunk_id",
                            entity_id=item["chunk_id"], row=vector_row, actor=actor,
                            document_id=document_id, batch_id=batch_id,
                            reason="Invalidasi embedding karena retrieval_text chunk berubah.",
                        )
                    if old_vectors:
                        conn.execute("DELETE FROM chunk_embeddings WHERE chunk_id=?", (item["chunk_id"],))
                if changed:
                    conn.execute(
                        """UPDATE chunks SET document_subheading_id=?, chunk_index=?, total_chunks=?,
                           display_text=?, retrieval_text=?, content_hash=?, embedding_input_hash=?,
                           page_start=?, page_end=?, updated_at=? WHERE chunk_id=?""",
                        (*values.values(), now, item["chunk_id"]),
                    )
                    write_audit_log(
                        conn, actor_id=actor.actor_id, actor_name=actor.name,
                        actor_type=actor.actor_type, action="UPDATE", entity_type="chunks",
                        entity_id=item["chunk_id"], document_id=document_id, batch_id=batch_id,
                        changed_fields=changed,
                        old_values={key: old_snapshot[key] for key in changed},
                        new_values={key: values[key] for key in changed},
                        description=f"Memperbarui chunk {item['chunk_index']}/{item['total_chunks']}.",
                    )
                    chunk_updated += 1
                else:
                    chunk_unchanged += 1

            if not item.get("_vector_reused"):
                self._save_chunk_vector(
                    conn,
                    chunk_id=item["chunk_id"],
                    input_hash=item["embedding_input_hash"],
                    vector=item["vector"],
                    embedding_model=embedding_model,
                    actor=actor,
                    document_id=document_id,
                    batch_id=batch_id,
                )

        # Full re-ingestion removes stale structure across this PDF.
        # A partial update never removes a Heading/Subheading merely because
        # that item was absent from the update fragment.
        if not partial_update:
            for stale in conn.execute(
                """SELECT ds.* FROM document_subheadings ds
                   JOIN document_headings dh ON dh.document_heading_id=ds.document_heading_id
                   WHERE dh.document_id=?""",
                (document_id,),
            ).fetchall():
                if stale["document_subheading_id"] not in desired_sub_ids:
                    snapshot = dict(stale)
                    count = conn.execute(
                        "SELECT COUNT(*) FROM chunks WHERE document_subheading_id=?",
                        (stale["document_subheading_id"],),
                    ).fetchone()[0]
                    write_audit_log(
                        conn, actor_id=actor.actor_id, actor_name=actor.name,
                        actor_type=actor.actor_type, action="DELETE", entity_type="document_subheadings",
                        entity_id=stale["document_subheading_id"], document_id=document_id, batch_id=batch_id,
                        changed_fields=list(snapshot), old_values={**snapshot, "remaining_chunks": count}, new_values={},
                        description="Menghapus kemunculan Subheading yang sudah tidak ada pada PDF versi terbaru.",
                    )
                    conn.execute(
                        "DELETE FROM document_subheadings WHERE document_subheading_id=?",
                        (stale["document_subheading_id"],),
                    )

            for stale in conn.execute(
                "SELECT * FROM document_headings WHERE document_id=?", (document_id,)
            ).fetchall():
                if stale["document_heading_id"] not in desired_heading_ids:
                    snapshot = dict(stale)
                    write_audit_log(
                        conn, actor_id=actor.actor_id, actor_name=actor.name,
                        actor_type=actor.actor_type, action="DELETE", entity_type="document_headings",
                        entity_id=stale["document_heading_id"], document_id=document_id, batch_id=batch_id,
                        changed_fields=list(snapshot), old_values=snapshot, new_values={},
                        description="Menghapus kemunculan Heading yang sudah tidak ada pada PDF versi terbaru.",
                    )
                    conn.execute(
                        "DELETE FROM document_headings WHERE document_heading_id=?",
                        (stale["document_heading_id"],),
                    )

        # Finish batch in the same transaction as all KB mutations.
        batch = conn.execute(
            "SELECT * FROM ingestion_batches WHERE batch_id=?", (batch_id,)
        ).fetchone()
        old_batch = dict(batch)
        summary = {
            "document_id": document_id,
            "headings": len(plan["document_headings"]),
            "subheadings": len(plan["document_subheadings"]),
            "chunks_created": chunk_created,
            "chunks_updated": chunk_updated,
            "chunks_unchanged": chunk_unchanged,
            "chunks_deleted": chunk_deleted,
            "chunks_total": len(plan["chunks"]),
        }
        if summary_extra:
            summary.update(summary_extra)
        _terminal_log(
            "Ringkasan perubahan siap sebelum commit.",
            mode="PARTIAL_UPDATE" if partial_update else "FULL_INGEST",
            heading_occurrences=summary.get("headings"),
            subheading_occurrences=summary.get("subheadings"),
            chunks_created=chunk_created, chunks_updated=chunk_updated,
            chunks_unchanged=chunk_unchanged, chunks_total=len(plan["chunks"]),
            embeddings_requested=len(plan["chunks"]) + len(plan["metadata_inputs"]),
        )
        if partial_update:
            conn.execute(
                "UPDATE documents SET updated_at=? WHERE document_id=?",
                (utc_now(), document_id),
            )
            write_audit_log(
                conn, actor_id=actor.actor_id, actor_name=actor.name,
                actor_type=actor.actor_type, action="UPDATE",
                entity_type="single_master_partial_update", entity_id=batch_id,
                document_id=document_id, batch_id=batch_id,
                changed_fields=list((summary_extra or {}).keys()),
                old_values={}, new_values=(summary_extra or {}),
                description=(
                    "Partial update Knowledge Base diterapkan pada dokumen induk. "
                    "Hanya pasangan Heading/Subheading yang dikirim yang disentuh; "
                    "bagian lain dipertahankan."
                ),
            )
        new_batch = {
            "document_id": document_id,
            "status": "SUCCEEDED",
            "finished_at": utc_now(),
            "result_summary": json.dumps(summary, ensure_ascii=False),
            "error_message": None,
            "file_hash_after": document["file_sha256"],
        }
        conn.execute(
            """UPDATE ingestion_batches SET document_id=?, status=?, finished_at=?,
               result_summary=?, error_message=?, file_hash_after=? WHERE batch_id=?""",
            (
                new_batch["document_id"], new_batch["status"], new_batch["finished_at"],
                new_batch["result_summary"], new_batch["error_message"],
                new_batch["file_hash_after"], batch_id,
            ),
        )
        updated_batch = dict(conn.execute(
            "SELECT * FROM ingestion_batches WHERE batch_id=?", (batch_id,)
        ).fetchone())
        changed = [key for key in new_batch if old_batch[key] != new_batch[key]]
        write_audit_log(
            conn, actor_id=actor.actor_id, actor_name=actor.name,
            actor_type=actor.actor_type, action="UPDATE", entity_type="ingestion_batches",
            entity_id=batch_id, document_id=document_id, batch_id=batch_id,
            changed_fields=changed,
            old_values={key: old_batch[key] for key in changed},
            new_values={key: updated_batch[key] for key in changed},
            description=f"Batch ingestion dokumen {document_id} selesai: SUCCEEDED.",
        )
        return summary

    def ingest_pdf(
        self,
        pdf_path: str | Path,
        *,
        actor: AuditActor | None = None,
        document_id: str | None = None,
        category: str | None = None,
    ) -> dict[str, Any]:
        """Ingest satu PDF ke SQLite. File PDF fisik tidak dipindah/dihapus.

        Jika file_path sudah terdaftar, dokumen yang sama diperbarui. Semua
        perubahan tabel Knowledge Base dalam satu transaksi; bila gagal,
        konten versi sebelumnya tetap utuh dan batch ditandai FAILED.
        """
        source = Path(pdf_path).expanduser().resolve()
        if not source.is_file():
            raise FileNotFoundError(f"File PDF tidak ditemukan: {source}")
        if source.suffix.casefold() != ".pdf":
            raise ValueError("File sumber harus berformat PDF.")
        if actor is None:
            actor = AuditActor(name="Knowledge Base System", actor_type="SYSTEM")
        actor.validate()
        initialize_database(self.db_path)

        digest = hashlib.sha256()
        size = 0
        with source.open("rb") as file:
            while True:
                block = file.read(1024 * 1024)
                if not block:
                    break
                digest.update(block)
                size += len(block)
        file_hash = digest.hexdigest()

        old_document = self._find_document(source, document_id)
        if old_document and old_document["status"] == "ARCHIVED":
            raise ValueError(
                "Dokumen ini berstatus ARCHIVED. Pulihkan statusnya secara eksplisit sebelum ingestion."
            )
        resolved_document_id = (
            old_document["document_id"] if old_document else
            (document_id or _stable_id("DOC", str(source)))
        )
        if old_document is None:
            operation = "UPLOAD"
        elif old_document.get("file_sha256") != file_hash:
            operation = "UPDATE"
        else:
            operation = "REPROCESS"
        batch_id = f"BATCH-{uuid.uuid4().hex}"
        self._start_batch(
            batch_id=batch_id,
            document_id=old_document["document_id"] if old_document else None,
            operation=operation,
            actor=actor,
            file_hash_before=old_document.get("file_sha256") if old_document else None,
            file_hash_after=file_hash,
        )

        try:
            parsed = self.parser_fn(str(source))
            if not parsed:
                raise RuntimeError("Parser tidak menghasilkan blok teks dari PDF.")
            parsed = self.preprocess_fn(parsed)
            if not parsed:
                raise RuntimeError("Tidak ada teks setelah preprocessing.")

            from database.section_builder import build_sections
            sections = build_sections(
                parsed,
                document_name=source.name,
                category=category or self.category,
            )
            if not sections:
                raise RuntimeError(
                    "Tidak ada section Heading/Subheading yang valid dari PDF."
                )
            headings = collect_headings(sections)
            if not headings:
                raise RuntimeError("Tidak ditemukan Heading/Subheading dari PDF.")

            (
                heading_ids, subheading_ids, existing_heading_aliases,
                existing_subheading_aliases, existing_heading_alias_ids,
                existing_subheading_alias_ids,
            ) = self._resolve_master_ids(headings)
            heading_aliases, subheading_aliases = self._prepare_aliases(
                headings, existing_heading_aliases, existing_subheading_aliases
            )
            plan = self._build_plan(
                document_id=resolved_document_id,
                sections=sections,
                headings=headings,
                heading_ids=heading_ids,
                subheading_ids=subheading_ids,
                heading_aliases=heading_aliases,
                subheading_aliases=subheading_aliases,
                heading_alias_ids=existing_heading_alias_ids,
                subheading_alias_ids=existing_subheading_alias_ids,
            )
            # Needed by the SQL writer to audit exact Subheading master labels.
            plan["_sections"] = sections

            embedding_model = self._resolve_embedding_model()
            missing, missing_texts = self._load_reusable_vectors(
                plan, embedding_model=embedding_model
            )
            self._create_missing_vectors(missing, missing_texts)
            vector_lookup = {
                (item["target"], item["entity_id"]): item["vector"]
                for item in missing
            }
            for chunk in plan["chunks"]:
                if "vector" not in chunk:
                    chunk["vector"] = vector_lookup[("CHUNK", chunk["chunk_id"])]
            for item in plan["metadata_inputs"]:
                if "vector" not in item:
                    item["vector"] = vector_lookup[(item["entity_type"], item["entity_id"])]

            document = {
                "document_id": resolved_document_id,
                "original_filename": source.name,
                "stored_filename": source.name,
                "file_path": str(source),
                "file_sha256": file_hash,
                "file_size_bytes": size,
            }
            conn = connect(self.db_path)
            try:
                with transaction(conn):
                    summary = self._write_document_and_structure(
                        conn,
                        document=document,
                        plan=plan,
                        batch_id=batch_id,
                        actor=actor,
                        embedding_model=embedding_model,
                    )
            finally:
                conn.close()

            return {
                "success": True,
                "document_id": resolved_document_id,
                "batch_id": batch_id,
                "operation": operation,
                "file_sha256": file_hash,
                "embedding_model": embedding_model,
                "summary": summary,
            }

        except Exception as error:
            try:
                self._finish_batch(
                    batch_id,
                    status="FAILED",
                    actor=actor,
                    document_id=old_document["document_id"] if old_document else None,
                    summary={"operation": operation},
                    error_message=f"{type(error).__name__}: {error}",
                )
            except Exception as batch_error:
                raise RuntimeError(
                    f"Ingestion gagal ({error}); dan batch gagal diperbarui ({batch_error})."
                ) from error
            raise

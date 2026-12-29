"""Single-master-document ingestion and targeted partial updates.

An update PDF is treated as a patch. It never creates a row in ``documents``
and never removes sections absent from the patch. Only affected
Heading/Subheading pairs are synchronized through the active KB backend.
"""
from __future__ import annotations

import hashlib
import json
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

from .knowledge_base_db import connect, initialize_database
from .ingestion_service import SQLiteKnowledgeBaseIngestionService, _normal, _stable_id
from .knowledge_base_repository import AuditActor
from .console_report import ConsoleReporter


DEFAULT_MASTER_FILENAME = "dataset_sop_kanim.pdf"


def _terminal_log(phase: str, message: str, **details: Any) -> None:
    """Write readable, flushed progress messages to the Flask terminal."""
    timestamp = datetime.now().astimezone().strftime("%H:%M:%S")
    extra = " | ".join(f"{key}={value}" for key, value in details.items() if value is not None)
    suffix = f" | {extra}" if extra else ""
    print(f"[{timestamp}] [KB][PARTIAL UPDATE][{phase}] {message}{suffix}", flush=True)


class SingleMasterDocumentService(SQLiteKnowledgeBaseIngestionService):
    """Apply PDF fragments to one pre-existing master document in the KB."""

    def __init__(self, *args: Any, master_filename: str = DEFAULT_MASTER_FILENAME, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self.master_filename = Path(master_filename).name.casefold()

    def _master_document(self) -> dict[str, Any]:
        conn = connect(self.db_path)
        try:
            active_count = conn.execute(
                "SELECT COUNT(*) FROM documents WHERE status='ACTIVE'"
            ).fetchone()[0]
            if active_count != 1:
                raise RuntimeError(
                    "Mode satu dokumen belum siap: database harus memiliki tepat satu "
                    "dokumen ACTIVE. Jalankan konsolidasi single-master terlebih dahulu."
                )
            # The database is required to contain exactly one ACTIVE master.
            # Read that row without a parameterized backslash expression: the
            # SQLite-to-PostgreSQL placeholder adapter can mistake the quote
            # after a backslash for an escaped quote and leave '?' unconverted.
            row = conn.execute(
                """SELECT * FROM documents
                   WHERE status='ACTIVE'
                   LIMIT 1"""
            ).fetchone()
            if row is None:
                raise LookupError("Dokumen induk Knowledge Base belum tersedia.")

            # Normalize both Windows and POSIX path separators independent
            # of the operating system running the application.
            actual_filename = (
                str(row["original_filename"])
                .replace("\\", "/")
                .rsplit("/", 1)[-1]
                .casefold()
            )
            if actual_filename != self.master_filename:
                raise LookupError(
                    f"Nama dokumen induk tidak cocok. Diharapkan '{self.master_filename}', "
                    f"ditemukan '{actual_filename}'."
                )
            return dict(row)
        finally:
            conn.close()

    @staticmethod
    def _file_sha256(path: Path) -> tuple[str, int]:
        digest = hashlib.sha256()
        size = 0
        with path.open("rb") as stream:
            while True:
                block = stream.read(1024 * 1024)
                if not block:
                    break
                digest.update(block)
                size += len(block)
        return digest.hexdigest(), size

    def _merge_existing_subheadings(
        self,
        master_document_id: str,
        headings: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Include existing child labels when rebuilding Heading metadata vectors."""
        conn = connect(self.db_path)
        try:
            for item in headings:
                logical_heading_id = item["heading_id"]
                heading_row = conn.execute(
                    "SELECT heading_id FROM headings WHERE normalized_text=?",
                    (_normal(item["heading"]),),
                ).fetchone()
                if heading_row is None:
                    continue
                heading_id = heading_row["heading_id"]
                existing = conn.execute(
                    """SELECT s.subheading_id, s.subheading_text,
                              MIN(dh.display_order) AS heading_order,
                              MIN(ds.display_order) AS subheading_order
                       FROM subheadings s
                       JOIN document_subheadings ds ON ds.subheading_id=s.subheading_id
                       JOIN document_headings dh ON dh.document_heading_id=ds.document_heading_id
                       WHERE s.heading_id=? AND dh.document_id=?
                       GROUP BY s.subheading_id, s.subheading_text
                       ORDER BY heading_order, subheading_order, s.subheading_text COLLATE NOCASE""",
                    (heading_id, master_document_id),
                ).fetchall()
                incoming_by_norm = {
                    _normal(value["subheading"]): value
                    for value in item["subheadings"].values()
                }
                merged: dict[str, dict[str, str]] = {}
                for row in existing:
                    normalized = _normal(row["subheading_text"])
                    incoming = incoming_by_norm.get(normalized)
                    if incoming is not None:
                        merged[incoming["subheading_id"]] = incoming
                    else:
                        merged[row["subheading_id"]] = {
                            "subheading_id": row["subheading_id"],
                            "subheading": row["subheading_text"],
                        }
                for logical_sid, value in item["subheadings"].items():
                    if _normal(value["subheading"]) not in {
                        _normal(existing_value["subheading"])
                        for existing_value in merged.values()
                    }:
                        merged[logical_sid] = value
                item["subheadings"] = merged
            return headings
        finally:
            conn.close()

    def _map_partial_plan_to_master(
        self,
        plan: dict[str, Any],
        master_document_id: str,
    ) -> None:
        """Reuse existing occurrence and chunk IDs; append only new structures."""
        conn = connect(self.db_path)
        try:
            heading_id_map: dict[str, str] = {}
            heading_order_next = int(conn.execute(
                "SELECT COALESCE(MAX(display_order),0) FROM document_headings WHERE document_id=?",
                (master_document_id,),
            ).fetchone()[0])

            # One logical Heading is represented by one occurrence in the master.
            for group, planned in zip(plan["groups"], plan["document_headings"]):
                existing = conn.execute(
                    """SELECT * FROM document_headings
                       WHERE document_id=? AND heading_id=?
                       ORDER BY display_order, occurrence_no LIMIT 1""",
                    (master_document_id, planned["heading_id"]),
                ).fetchone()
                old_id = planned["document_heading_id"]
                if existing is not None:
                    new_id = existing["document_heading_id"]
                    planned.update({
                        "document_heading_id": new_id,
                        "occurrence_no": existing["occurrence_no"],
                        "display_order": existing["display_order"],
                        "page_start": existing["page_start"],
                        "page_end": existing["page_end"],
                    })
                else:
                    heading_order_next += 1
                    new_id = old_id
                    planned.update({
                        "occurrence_no": 1,
                        "display_order": heading_order_next,
                        # Update-PDF page numbers are local to the patch, not the master.
                        "page_start": None,
                        "page_end": None,
                    })
                heading_id_map[old_id] = new_id
                group["document_heading_id"] = new_id
                group["occurrence_no"] = planned["occurrence_no"]

            subheading_id_map: dict[str, str] = {}
            next_sub_order: dict[str, int] = {}
            next_sub_occurrence: dict[tuple[str, str], int] = {}

            for item in plan["document_subheadings"]:
                old_id = item["document_subheading_id"]
                old_parent_id = item["document_heading_id"]
                parent_id = heading_id_map.get(old_parent_id, old_parent_id)
                item["document_heading_id"] = parent_id
                key = (parent_id, item["subheading_id"])
                desired_occurrence = int(item["occurrence_no"])
                existing = conn.execute(
                    """SELECT * FROM document_subheadings
                       WHERE document_heading_id=? AND subheading_id=? AND occurrence_no=?""",
                    (parent_id, item["subheading_id"], desired_occurrence),
                ).fetchone()
                if existing is not None:
                    new_id = existing["document_subheading_id"]
                    item.update({
                        "document_subheading_id": new_id,
                        "occurrence_no": existing["occurrence_no"],
                        "display_order": existing["display_order"],
                        "page_start": existing["page_start"],
                        "page_end": existing["page_end"],
                    })
                else:
                    max_occurrence = conn.execute(
                        """SELECT COALESCE(MAX(occurrence_no),0)
                           FROM document_subheadings
                           WHERE document_heading_id=? AND subheading_id=?""",
                        key,
                    ).fetchone()[0]
                    max_occurrence = max(
                        max_occurrence, next_sub_occurrence.get(key, 0)
                    )
                    next_occurrence = max(max_occurrence + 1, desired_occurrence)
                    max_order = next_sub_order.get(parent_id)
                    if max_order is None:
                        max_order = int(conn.execute(
                            "SELECT COALESCE(MAX(display_order),0) FROM document_subheadings WHERE document_heading_id=?",
                            (parent_id,),
                        ).fetchone()[0])
                    next_order = max_order + 1
                    next_sub_order[parent_id] = next_order
                    next_sub_occurrence[key] = next_occurrence
                    new_id = _stable_id(
                        "DOC-SUBHDG", parent_id, item["subheading_id"], next_occurrence
                    )
                    item.update({
                        "document_subheading_id": new_id,
                        "occurrence_no": next_occurrence,
                        "display_order": next_order,
                        # Never store update-PDF page numbers as master-document pages.
                        "page_start": None,
                        "page_end": None,
                    })
                subheading_id_map[old_id] = new_id

            # Update section -> document_subheading references after remapping IDs.
            for section_id, old_id in list(plan["section_to_docsub"].items()):
                plan["section_to_docsub"][section_id] = subheading_id_map.get(old_id, old_id)

            # Reuse existing chunk ID by (master Subheading occurrence, chunk_index).
            for chunk in plan["chunks"]:
                old_ds_id = chunk["document_subheading_id"]
                ds_id = subheading_id_map.get(old_ds_id, old_ds_id)
                chunk["document_subheading_id"] = ds_id
                existing = conn.execute(
                    "SELECT * FROM chunks WHERE document_subheading_id=? AND chunk_index=?",
                    (ds_id, chunk["chunk_index"]),
                ).fetchone()
                if existing is not None:
                    chunk["chunk_id"] = existing["chunk_id"]
                    chunk["page_start"] = existing["page_start"]
                    chunk["page_end"] = existing["page_end"]
                else:
                    chunk["chunk_id"] = _stable_id("CHK", ds_id, chunk["chunk_index"])
                    chunk["page_start"] = None
                    chunk["page_end"] = None
        finally:
            conn.close()

    def _log_partial_targets(
        self, plan: dict[str, Any], sections: list[dict[str, Any]], master_document_id: str
    ) -> None:
        """Show exactly which Heading/Subheading pair will be added or replaced."""
        conn = connect(self.db_path)
        counts = {"TAMBAH": 0, "UPDATE": 0, "TIDAK BERUBAH": 0}
        try:
            for section in sections:
                section_id = int(section["section_id"])
                document_subheading_id = plan["section_to_docsub"][section_id]
                existing = conn.execute(
                    "SELECT 1 FROM document_subheadings WHERE document_subheading_id=?",
                    (document_subheading_id,),
                ).fetchone()
                old_rows = conn.execute(
                    "SELECT chunk_index, content_hash FROM chunks "
                    "WHERE document_subheading_id=? ORDER BY chunk_index",
                    (document_subheading_id,),
                ).fetchall()
                new_rows = [
                    item for item in plan["chunks"]
                    if item["document_subheading_id"] == document_subheading_id
                ]
                old_signature = [(int(row["chunk_index"]), row["content_hash"]) for row in old_rows]
                new_signature = [(int(item["chunk_index"]), item["content_hash"]) for item in new_rows]
                if existing is None:
                    status = "TAMBAH"
                elif old_signature == new_signature:
                    status = "TIDAK BERUBAH"
                else:
                    status = "UPDATE"
                counts[status] += 1
                _terminal_log(
                    "4/7 TARGET", f"{status}: {section['heading']} > {section['subheading']}",
                    old_chunks=len(old_rows), new_chunks=len(new_rows),
                )
        finally:
            conn.close()
        _terminal_log("4/7 TARGET", "Pemetaan target selesai.", **counts)

    def partial_update_pdf(
        self,
        pdf_path: str | Path,
        *,
        actor: AuditActor,
        category: str | None = None,
    ) -> dict[str, Any]:
        """Update hanya pasangan Heading/Subheading yang ada di PDF patch."""
        from collections import Counter
        from .console_report import ConsoleReporter

        report = ConsoleReporter("ADMIN | UPLOAD PDF PARTIAL UPDATE")
        stage = "VALIDASI PDF"
        source = Path(pdf_path).expanduser().resolve()
        if not source.is_file():
            error = FileNotFoundError(f"PDF update tidak ditemukan: {source}")
            report.fail(stage, error)
            raise error
        if source.suffix.casefold() != ".pdf":
            error = ValueError("File update harus berformat PDF.")
            report.fail(stage, error)
            raise error
        if actor is None:
            error = ValueError("Actor wajib ditentukan untuk partial update.")
            report.fail(stage, error)
            raise error
        actor.validate()

        # Ensure schema V3 and an automatic pre-migration backup before
        # reading aliases, whose order is now persisted in display_order.
        initialize_database(self.db_path)
        master = self._master_document()
        upload_hash, upload_size = self._file_sha256(source)
        batch_id = f"BATCH-PARTIAL-{uuid.uuid4().hex}"
        report.header({
            "File update": source.name,
            "Dokumen induk": master["original_filename"],
            "Document ID": master["document_id"],
            "Ukuran PDF": f"{upload_size / (1024 * 1024):.2f} MB",
            "SHA-256": upload_hash[:20],
            "Mode": "PARTIAL UPDATE | satu dokumen induk",
        })
        self._start_batch(
            batch_id=batch_id,
            document_id=master["document_id"],
            operation="UPDATE",
            actor=actor,
            file_hash_before=master.get("file_sha256"),
            file_hash_after=upload_hash,
        )

        try:
            stage = "EKSTRAKSI PDF"
            mark = report.mark()
            parsed = self.parser_fn(str(source))
            if not parsed:
                raise RuntimeError("PDF update tidak menghasilkan blok teks.")
            raw_block_count = len(parsed)
            report.step(1, 7, "EKSTRAKSI PDF", "OK", details={
                "Blok teks terbaca": raw_block_count,
                "File": source.name,
            }, started_at=mark)

            stage = "PREPROCESSING"
            mark = report.mark()
            parsed = self.preprocess_fn(parsed)
            if not parsed:
                raise RuntimeError("Tidak ada teks setelah preprocessing.")
            cleaned_block_count = len(parsed)
            report.step(2, 7, "PEMBERSIHAN TEKS", "OK", details={
                "Blok sebelum": raw_block_count,
                "Blok sesudah": cleaned_block_count,
                "Blok kosong/terbuang": max(0, raw_block_count - cleaned_block_count),
            }, started_at=mark)

            stage = "PEMETAAN HEADING DAN SUBHEADING"
            mark = report.mark()
            from database.section_builder import build_sections
            from database.heading_builder import collect_headings
            sections = build_sections(
                parsed,
                document_name=master["original_filename"],
                category=category or self.category,
            )
            if not sections:
                raise RuntimeError(
                    "PDF update tidak memiliki struktur Heading/Subheading yang valid. "
                    "Tidak ada perubahan yang disimpan."
                )
            by_heading: dict[str, list[dict[str, Any]]] = {}
            for section in sections:
                by_heading.setdefault(section["heading_id"], []).append(section)
            sections = [section for grouped in by_heading.values() for section in grouped]
            headings = collect_headings(sections)
            headings = self._merge_existing_subheadings(master["document_id"], headings)
            (
                heading_ids, subheading_ids, heading_aliases,
                subheading_aliases, heading_alias_ids, subheading_alias_ids,
            ) = self._resolve_master_ids(headings)
            heading_aliases, subheading_aliases = self._prepare_aliases(
                headings, heading_aliases, subheading_aliases
            )
            plan = self._build_plan(
                document_id=master["document_id"],
                sections=sections,
                headings=headings,
                heading_ids=heading_ids,
                subheading_ids=subheading_ids,
                heading_aliases=heading_aliases,
                subheading_aliases=subheading_aliases,
                heading_alias_ids=heading_alias_ids,
                subheading_alias_ids=subheading_alias_ids,
            )
            plan["_sections"] = sections
            self._map_partial_plan_to_master(plan, master["document_id"])
            report.step(3, 7, "STRUKTUR DOKUMEN", "OK", details={
                "Section ditemukan": len(sections),
                "Heading unik": len(headings),
                "Subheading pada PDF update": sum(len(item["subheadings"]) for item in headings),
                "Kemunculan Heading berulang": "Digabung untuk pemetaan",
            }, started_at=mark)

            stage = "IDENTIFIKASI TARGET UPDATE"
            mark = report.mark()
            target_actions = Counter()
            target_notes = []
            conn = connect(self.db_path)
            try:
                for section in sections:
                    section_id = int(section["section_id"])
                    document_subheading_id = plan["section_to_docsub"].get(section_id)
                    if not document_subheading_id:
                        raise RuntimeError(
                            f"Relasi Subheading tidak ditemukan untuk section {section_id}."
                        )
                    old_rows = conn.execute(
                        "SELECT chunk_index, content_hash, embedding_input_hash FROM chunks WHERE document_subheading_id=?",
                        (document_subheading_id,),
                    ).fetchall()
                    old_by_index = {int(row["chunk_index"]): row for row in old_rows}
                    new_chunks = [
                        item for item in plan["chunks"]
                        if item["document_subheading_id"] == document_subheading_id
                    ]
                    created = updated = unchanged = 0
                    new_indices = set()
                    for chunk in new_chunks:
                        index = int(chunk["chunk_index"])
                        new_indices.add(index)
                        old = old_by_index.get(index)
                        if old is None:
                            created += 1
                        elif (
                            old["content_hash"] != chunk["content_hash"]
                            or old["embedding_input_hash"] != chunk["embedding_input_hash"]
                        ):
                            updated += 1
                        else:
                            unchanged += 1
                    deleted = len(set(old_by_index) - new_indices)
                    if not old_rows:
                        action = "TAMBAH"
                    elif updated or deleted:
                        action = "UPDATE"
                    elif created:
                        action = "TAMBAH"
                    else:
                        action = "TIDAK BERUBAH"
                    target_actions[action] += 1
                    target_notes.append({
                        "action": action,
                        "heading": section["heading"],
                        "subheading": section["subheading"],
                        "old_chunks": len(old_rows),
                        "new_chunks": len(new_chunks),
                        "created": created,
                        "updated": updated,
                        "unchanged": unchanged,
                        "deleted": deleted,
                    })
            finally:
                conn.close()
            report.step(4, 7, "BAGIAN YANG DISENTUH", "OK", details={
                "Subheading target": len(target_notes),
                "TAMBAH": target_actions.get("TAMBAH", 0),
                "UPDATE": target_actions.get("UPDATE", 0),
                "TIDAK BERUBAH": target_actions.get("TIDAK BERUBAH", 0),
            }, started_at=mark)
            for item in target_notes:
                report.note(
                    f"{item['action']}: {item['heading']} > {item['subheading']} | "
                    f"chunk lama={item['old_chunks']}, baru={item['new_chunks']}, "
                    f"tambah={item['created']}, update={item['updated']}, "
                    f"tetap={item['unchanged']}, hapus={item['deleted']}"
                )

            stage = "PEMBUATAN EMBEDDING"
            mark = report.mark()
            embedding_model = self._resolve_embedding_model()
            required_vectors = len(plan["chunks"]) + len(plan["metadata_inputs"])
            missing, missing_texts = self._load_reusable_vectors(
                plan, embedding_model=embedding_model
            )
            missing_by_type = Counter(item["target"] for item in missing)
            reused_vectors = max(0, required_vectors - len(missing))
            self._create_missing_vectors(missing, missing_texts)
            dimensions = sorted({len(item["vector"]) for item in missing if item.get("vector") is not None})
            report.step(5, 7, "EMBEDDING DAN VECTOR", "OK", details={
                "Model": embedding_model,
                "Vector dibutuhkan": required_vectors,
                "Vector digunakan ulang": reused_vectors,
                "Vector dibuat baru": len(missing),
                "Perincian vector baru": dict(missing_by_type),
                "Dimensi vector baru": dimensions or "Semua menggunakan vector lama",
            }, started_at=mark)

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

            summary_extra = {
                "mode": "PARTIAL_UPDATE",
                "source_pdf": source.name,
                "source_pdf_sha256": upload_hash,
                "source_pdf_size_bytes": upload_size,
                "updated_sections": [
                    {"heading": section["heading"], "subheading": section["subheading"]}
                    for section in sections
                ],
                "target_actions": dict(target_actions),
                "target_details": target_notes,
                "embedding_model": embedding_model,
                "embedding_vectors_required": required_vectors,
                "embedding_vectors_reused": reused_vectors,
                "embedding_vectors_generated": len(missing),
                "embedding_vectors_by_target": dict(missing_by_type),
                "document_metadata_changed": False,
            }
            stage = "PENYIMPANAN SQLITE"
            mark = report.mark()
            conn = connect(self.db_path)
            try:
                from .knowledge_base_db import transaction
                with transaction(conn):
                    summary = self._write_document_and_structure(
                        conn,
                        document={
                            "document_id": master["document_id"],
                            "original_filename": master["original_filename"],
                            "stored_filename": master["stored_filename"],
                            "file_path": master["file_path"],
                            "file_sha256": master["file_sha256"],
                            "file_size_bytes": master["file_size_bytes"],
                        },
                        plan=plan,
                        batch_id=batch_id,
                        actor=actor,
                        embedding_model=embedding_model,
                        partial_update=True,
                        summary_extra=summary_extra,
                    )
            finally:
                conn.close()
            report.step(6, 7, "TRANSAKSI KNOWLEDGE BASE", "COMMIT", details={
                "Chunk dibuat": summary.get("chunks_created", 0),
                "Chunk diperbarui": summary.get("chunks_updated", 0),
                "Chunk tidak berubah": summary.get("chunks_unchanged", 0),
                "Chunk dihapus pada target": sum(item["deleted"] for item in target_notes),
                "Bagian lain": "Dipertahankan",
                "Dokumen baru": "Tidak dibuat",
            }, started_at=mark)
            report.step(7, 7, "AUDIT DAN PENYELESAIAN", "OK", details={
                "Batch ID": batch_id,
                "Status batch": "SUCCEEDED",
                "Dokumen aktif": "Tetap satu dokumen induk",
            })
            report.finish("PARTIAL UPDATE BERHASIL", details={
                "Dokumen induk": master["original_filename"],
                "Subheading target": len(target_notes),
                "Chunk dibuat/diperbarui/tetap": (
                    f"{summary.get('chunks_created', 0)}/"
                    f"{summary.get('chunks_updated', 0)}/"
                    f"{summary.get('chunks_unchanged', 0)}"
                ),
                "Embedding baru/digunakan ulang": f"{len(missing)}/{reused_vectors}",
                "Batch ID": batch_id,
            })
            return {
                "success": True,
                "mode": "PARTIAL_UPDATE",
                "document_id": master["document_id"],
                "batch_id": batch_id,
                "source_pdf": source.name,
                "summary": summary,
            }
        except Exception as error:
            try:
                self._finish_batch(
                    batch_id,
                    status="FAILED",
                    actor=actor,
                    document_id=master["document_id"],
                    summary={"mode": "PARTIAL_UPDATE", "source_pdf": source.name},
                    error_message=f"{type(error).__name__}: {error}",
                )
            except Exception:
                pass
            report.fail(stage, error, rolled_back=(stage == "TRANSAKSI SQLITE"))
            raise
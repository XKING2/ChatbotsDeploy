"""Single-master-document ingestion and targeted partial updates.

An update PDF is treated as a patch. It never creates a row in ``documents``
and never removes sections absent from the patch. Only the affected
Heading/Subheading pairs are synchronized.
"""
from __future__ import annotations

import hashlib
import uuid
from pathlib import Path
from typing import Any

from .knowledge_base_db import connect
from .ingestion_service import SQLiteKnowledgeBaseIngestionService, _normal, _stable_id
from .knowledge_base_repository import AuditActor


DEFAULT_MASTER_FILENAME = "dataset_sop_kanim.pdf"


class SingleMasterDocumentService(SQLiteKnowledgeBaseIngestionService):
    """Apply PDF fragments to one pre-existing master document in SQLite."""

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
            rows = conn.execute(
                """SELECT * FROM documents
                   WHERE status='ACTIVE'
                     AND lower(replace(original_filename, '\\', '/')) = ?""",
                (self.master_filename,),
            ).fetchall()
            if len(rows) != 1:
                # After consolidation, the only ACTIVE document is authoritative.
                row = conn.execute(
                    "SELECT * FROM documents WHERE status='ACTIVE' LIMIT 1"
                ).fetchone()
                if row is None:
                    raise LookupError("Dokumen induk Knowledge Base belum tersedia.")
                if Path(str(row["original_filename"])).name.casefold() != self.master_filename:
                    raise LookupError(
                        f"Nama dokumen induk tidak cocok. Diharapkan '{self.master_filename}', "
                        f"ditemukan '{Path(str(row['original_filename'])).name}'."
                    )
                return dict(row)
            return dict(rows[0])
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

    def partial_update_pdf(
        self,
        pdf_path: str | Path,
        *,
        actor: AuditActor,
        category: str | None = None,
    ) -> dict[str, Any]:
        """Update only Heading/Subheading pairs found inside ``pdf_path``."""
        source = Path(pdf_path).expanduser().resolve()
        if not source.is_file():
            raise FileNotFoundError(f"PDF update tidak ditemukan: {source}")
        if source.suffix.casefold() != ".pdf":
            raise ValueError("File update harus berformat PDF.")
        if actor is None:
            raise ValueError("Actor wajib ditentukan untuk partial update.")
        actor.validate()

        master = self._master_document()
        upload_hash, upload_size = self._file_sha256(source)
        batch_id = f"BATCH-PARTIAL-{uuid.uuid4().hex}"
        self._start_batch(
            batch_id=batch_id,
            document_id=master["document_id"],
            operation="UPDATE",
            actor=actor,
            file_hash_before=master.get("file_sha256"),
            file_hash_after=upload_hash,
        )

        try:
            parsed = self.parser_fn(str(source))
            if not parsed:
                raise RuntimeError("PDF update tidak menghasilkan blok teks.")
            parsed = self.preprocess_fn(parsed)
            if not parsed:
                raise RuntimeError("Tidak ada teks setelah preprocessing.")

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

            # A repeated Heading in one update is merged into one logical group.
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

            summary_extra = {
                "mode": "PARTIAL_UPDATE",
                "source_pdf": source.name,
                "source_pdf_sha256": upload_hash,
                "source_pdf_size_bytes": upload_size,
                "updated_sections": [
                    {"heading": section["heading"], "subheading": section["subheading"]}
                    for section in sections
                ],
                "document_metadata_changed": False,
            }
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

            return {
                "success": True,
                "mode": "PARTIAL_UPDATE",
                "document_id": master["document_id"],
                "batch_id": batch_id,
                "source_pdf": source.name,
                "summary": summary,
            }
        except Exception as error:
            self._finish_batch(
                batch_id,
                status="FAILED",
                actor=actor,
                document_id=master["document_id"],
                summary={"mode": "PARTIAL_UPDATE", "source_pdf": source.name},
                error_message=f"{type(error).__name__}: {error}",
            )
            raise

"""Repository SQLite untuk dokumen, Heading/Subheading, chunks, embeddings.

Semua perubahan data dan audit log dilakukan di dalam transaksi yang sama.
Repository ini mengelola metadata Knowledge Base; penyimpanan file PDF fisik
serta pembuatan embedding melalui API tetap menjadi tanggung jawab service.
"""
from __future__ import annotations

import hashlib
import json
import math
import sqlite3
import struct
import uuid
import unicodedata
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator

from .knowledge_base_db import (
    DB_PATH,
    connect,
    transaction,
    utc_now,
    write_audit_log,
)
from .metadata_embedding_utils import (
    invalidate_heading_metadata_embeddings,
    invalidate_subheading_metadata_embeddings,
)


@dataclass(frozen=True)
class AuditActor:
    """Identitas pelaku setiap perubahan data."""

    name: str
    actor_type: str = "ADMIN"
    actor_id: str | int | None = None

    def validate(self) -> None:
        if not self.name or not self.name.strip():
            raise ValueError("Nama actor wajib diisi.")
        if self.actor_type.upper() not in {"ADMIN", "SYSTEM"}:
            raise ValueError("actor_type harus ADMIN atau SYSTEM.")


class KnowledgeBaseRepository:
    """Lapisan akses database untuk dokumen dan proses ingestion.

    Semua perubahan data dan audit log ditulis dalam transaksi SQLite yang sama.
    Repository ini tidak memindahkan atau menghapus file PDF di filesystem;
    ia hanya mengelola metadata/path file di database.
    """

    DOCUMENT_FIELDS = {
        "original_filename",
        "stored_filename",
        "file_path",
        "file_sha256",
        "file_size_bytes",
        "mime_type",
        "status",
    }
    DOCUMENT_STATUSES = {"ACTIVE", "PROCESSING", "FAILED", "ARCHIVED"}
    BATCH_OPERATIONS = {"UPLOAD", "UPDATE", "REPROCESS", "RESTORE"}
    BATCH_STATUSES = {"PENDING", "PROCESSING", "SUCCEEDED", "PARTIAL", "FAILED"}

    def __init__(self, db_path: str | Path | None = None):
        self.db_path = Path(db_path or DB_PATH).expanduser()

    def _connect(self) -> sqlite3.Connection:
        """Membuka koneksi SQLite baru. Pemanggil wajib menutupnya."""
        return connect(self.db_path)

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        """Konteks koneksi yang selalu menutup handle SQLite setelah dipakai.

        `with sqlite3.Connection` hanya mengatur commit/rollback; ia TIDAK
        otomatis menutup koneksi. Karena itu repository memakai wrapper ini
        agar file database dapat dilepas, terutama saat pengujian di Windows.
        """
        conn = self._connect()
        try:
            yield conn
        finally:
            conn.close()

    @staticmethod
    def _validate_actor(actor: AuditActor) -> None:
        if not isinstance(actor, AuditActor):
            raise TypeError("actor harus berupa AuditActor.")
        actor.validate()

    @staticmethod
    def _row_to_dict(row: sqlite3.Row | None) -> dict[str, Any] | None:
        return dict(row) if row is not None else None

    @staticmethod
    def _document_audit_snapshot(row: sqlite3.Row | dict[str, Any]) -> dict[str, Any]:
        fields = (
            "document_id", "original_filename", "stored_filename", "file_path",
            "file_sha256", "file_size_bytes", "mime_type", "status",
            "uploaded_by_id", "uploaded_by_name", "created_at", "updated_at",
        )
        return {key: row[key] for key in fields}

    def create_document(
        self,
        *,
        original_filename: str,
        stored_filename: str,
        file_path: str,
        actor: AuditActor,
        file_sha256: str | None = None,
        file_size_bytes: int | None = None,
        mime_type: str = "application/pdf",
        status: str = "ACTIVE",
        document_id: str | None = None,
        batch_id: str | None = None,
    ) -> dict[str, Any]:
        """Mendaftarkan satu file PDF dan mencatat audit CREATE.

        File PDF harus sudah ditempatkan oleh lapisan layanan pada file_path.
        Fungsi ini tidak menyalin file secara otomatis.
        """
        self._validate_actor(actor)
        required = {
            "original_filename": original_filename,
            "stored_filename": stored_filename,
            "file_path": file_path,
        }
        for field, value in required.items():
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field} wajib berupa teks dan tidak boleh kosong.")

        status = status.upper().strip()
        if status not in self.DOCUMENT_STATUSES:
            raise ValueError(f"Status dokumen tidak valid: {status}")
        if file_size_bytes is not None and file_size_bytes < 0:
            raise ValueError("file_size_bytes tidak boleh negatif.")
        if not mime_type or not mime_type.strip():
            raise ValueError("mime_type wajib diisi.")

        doc_id = document_id or f"DOC-{uuid.uuid4().hex}"
        now = utc_now()
        uploaded_by_id = None if actor.actor_id is None else str(actor.actor_id)

        with self._connection() as conn:
            with transaction(conn):
                conn.execute(
                    """INSERT INTO documents (
                        document_id, original_filename, stored_filename,
                        file_path, file_sha256, file_size_bytes, mime_type,
                        status, uploaded_by_id, uploaded_by_name,
                        created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        doc_id, original_filename.strip(), stored_filename.strip(),
                        file_path.strip(), file_sha256, file_size_bytes,
                        mime_type.strip(), status, uploaded_by_id,
                        actor.name.strip(), now, now,
                    ),
                )
                row = conn.execute(
                    "SELECT * FROM documents WHERE document_id = ?", (doc_id,)
                ).fetchone()
                snapshot = self._document_audit_snapshot(row)
                write_audit_log(
                    conn,
                    actor_id=actor.actor_id,
                    actor_name=actor.name,
                    actor_type=actor.actor_type,
                    action="CREATE",
                    entity_type="documents",
                    entity_id=doc_id,
                    document_id=doc_id,
                    batch_id=batch_id,
                    changed_fields=list(snapshot.keys()),
                    old_values={},
                    new_values=snapshot,
                    description=f"Mendaftarkan dokumen PDF '{original_filename.strip()}'.",
                )
        return self.get_document(doc_id)  # type: ignore[return-value]

    def get_document(self, document_id: str) -> dict[str, Any] | None:
        with self._connection() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE document_id = ?", (document_id,)
            ).fetchone()
            return self._row_to_dict(row)

    def list_documents(
        self,
        *,
        status: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        if limit < 1 or offset < 0:
            raise ValueError("limit minimal 1 dan offset tidak boleh negatif.")
        query = "SELECT * FROM documents"
        params: list[Any] = []
        if status is not None:
            status = status.upper().strip()
            if status not in self.DOCUMENT_STATUSES:
                raise ValueError(f"Status dokumen tidak valid: {status}")
            query += " WHERE status = ?"
            params.append(status)
        query += " ORDER BY created_at DESC, document_id LIMIT ? OFFSET ?"
        params.extend([limit, offset])
        with self._connection() as conn:
            rows = conn.execute(query, params).fetchall()
            return [dict(row) for row in rows]

    def update_document(
        self,
        document_id: str,
        *,
        changes: dict[str, Any],
        actor: AuditActor,
        batch_id: str | None = None,
    ) -> dict[str, Any]:
        """Memperbarui metadata dokumen dan merekam perbedaan old/new."""
        self._validate_actor(actor)
        if not changes:
            raise ValueError("changes tidak boleh kosong.")
        unknown = set(changes) - self.DOCUMENT_FIELDS
        if unknown:
            raise ValueError(f"Kolom dokumen tidak boleh diubah: {sorted(unknown)}")
        if "status" in changes:
            status = str(changes["status"]).upper().strip()
            if status not in self.DOCUMENT_STATUSES:
                raise ValueError(f"Status dokumen tidak valid: {status}")
            changes = {**changes, "status": status}
        if "file_size_bytes" in changes and changes["file_size_bytes"] is not None:
            if int(changes["file_size_bytes"]) < 0:
                raise ValueError("file_size_bytes tidak boleh negatif.")
        for field in ("original_filename", "stored_filename", "file_path", "mime_type"):
            if field in changes and (
                not isinstance(changes[field], str) or not changes[field].strip()
            ):
                raise ValueError(f"{field} tidak boleh kosong.")

        with self._connection() as conn:
            with transaction(conn):
                current = conn.execute(
                    "SELECT * FROM documents WHERE document_id = ?", (document_id,)
                ).fetchone()
                if current is None:
                    raise LookupError(f"Dokumen tidak ditemukan: {document_id}")
                old_snapshot = self._document_audit_snapshot(current)
                changed = {
                    key: value for key, value in changes.items()
                    if old_snapshot[key] != value
                }
                if not changed:
                    return old_snapshot

                assignments = ", ".join(f"{field} = ?" for field in changed)
                values = list(changed.values()) + [utc_now(), document_id]
                conn.execute(
                    f"UPDATE documents SET {assignments}, updated_at = ? WHERE document_id = ?",
                    values,
                )
                updated = conn.execute(
                    "SELECT * FROM documents WHERE document_id = ?", (document_id,)
                ).fetchone()
                new_snapshot = self._document_audit_snapshot(updated)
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
                    changed_fields=sorted(changed),
                    old_values={key: old_snapshot[key] for key in changed},
                    new_values={key: new_snapshot[key] for key in changed},
                    description=f"Memperbarui metadata dokumen '{old_snapshot['original_filename']}'.",
                )
        return self.get_document(document_id)  # type: ignore[return-value]

    def archive_document(
        self,
        document_id: str,
        *,
        actor: AuditActor,
        batch_id: str | None = None,
    ) -> dict[str, Any]:
        """Mengarsipkan dokumen tanpa menghapus metadata atau turunannya."""
        self._validate_actor(actor)
        with self._connection() as conn:
            with transaction(conn):
                current = conn.execute(
                    "SELECT * FROM documents WHERE document_id = ?", (document_id,)
                ).fetchone()
                if current is None:
                    raise LookupError(f"Dokumen tidak ditemukan: {document_id}")
                old = self._document_audit_snapshot(current)
                if old["status"] == "ARCHIVED":
                    return old
                conn.execute(
                    "UPDATE documents SET status = 'ARCHIVED', updated_at = ? WHERE document_id = ?",
                    (utc_now(), document_id),
                )
                updated = conn.execute(
                    "SELECT * FROM documents WHERE document_id = ?", (document_id,)
                ).fetchone()
                new = self._document_audit_snapshot(updated)
                write_audit_log(
                    conn,
                    actor_id=actor.actor_id,
                    actor_name=actor.name,
                    actor_type=actor.actor_type,
                    action="ARCHIVE",
                    entity_type="documents",
                    entity_id=document_id,
                    document_id=document_id,
                    batch_id=batch_id,
                    changed_fields=["status"],
                    old_values={"status": old["status"]},
                    new_values={"status": "ARCHIVED"},
                    description=f"Mengarsipkan dokumen '{old['original_filename']}'.",
                )
        return self.get_document(document_id)  # type: ignore[return-value]

    def delete_document(
        self,
        document_id: str,
        *,
        actor: AuditActor,
        batch_id: str | None = None,
    ) -> dict[str, Any]:
        """Menghapus metadata dokumen dan seluruh data turunannya.

        File PDF di filesystem tidak dihapus oleh fungsi ini. Audit log disimpan
        tanpa foreign key ke dokumen sehingga riwayat tetap dapat ditelusuri.
        """
        self._validate_actor(actor)
        with self._connection() as conn:
            with transaction(conn):
                current = conn.execute(
                    "SELECT * FROM documents WHERE document_id = ?", (document_id,)
                ).fetchone()
                if current is None:
                    raise LookupError(f"Dokumen tidak ditemukan: {document_id}")
                old = self._document_audit_snapshot(current)
                counts = {
                    "document_headings": conn.execute(
                        "SELECT COUNT(*) FROM document_headings WHERE document_id = ?",
                        (document_id,),
                    ).fetchone()[0],
                    "chunks": conn.execute(
                        """SELECT COUNT(*) FROM chunks c
                           JOIN document_subheadings ds
                             ON ds.document_subheading_id = c.document_subheading_id
                           JOIN document_headings dh
                             ON dh.document_heading_id = ds.document_heading_id
                           WHERE dh.document_id = ?""",
                        (document_id,),
                    ).fetchone()[0],
                }
                write_audit_log(
                    conn,
                    actor_id=actor.actor_id,
                    actor_name=actor.name,
                    actor_type=actor.actor_type,
                    action="DELETE",
                    entity_type="documents",
                    entity_id=document_id,
                    document_id=document_id,
                    batch_id=batch_id,
                    changed_fields=list(old.keys()),
                    old_values={**old, "deleted_children": counts},
                    new_values={},
                    description=(
                        f"Menghapus dokumen '{old['original_filename']}' "
                        f"beserta relasi dan {counts['chunks']} chunk turunannya. "
                        "File PDF fisik tidak dihapus oleh repository."
                    ),
                )
                conn.execute(
                    "DELETE FROM documents WHERE document_id = ?", (document_id,)
                )
        return {"document_id": document_id, "deleted": True, "deleted_children": counts}

    def create_ingestion_batch(
        self,
        *,
        document_id: str | None,
        operation: str,
        actor: AuditActor,
        file_hash_before: str | None = None,
        file_hash_after: str | None = None,
        batch_id: str | None = None,
    ) -> dict[str, Any]:
        """Membuat catatan batch untuk upload/update/reprocess/restore."""
        self._validate_actor(actor)
        operation = operation.upper().strip()
        if operation not in self.BATCH_OPERATIONS:
            raise ValueError(f"Operasi batch tidak valid: {operation}")
        new_batch_id = batch_id or f"BATCH-{uuid.uuid4().hex}"
        now = utc_now()
        with self._connection() as conn:
            with transaction(conn):
                conn.execute(
                    """INSERT INTO ingestion_batches (
                        batch_id, document_id, operation, status,
                        started_by_id, started_by_name, actor_type,
                        started_at, file_hash_before, file_hash_after,
                        result_summary, error_message
                    ) VALUES (?, ?, ?, 'PENDING', ?, ?, ?, ?, ?, ?, '{}', NULL)""",
                    (
                        new_batch_id,
                        document_id,
                        operation,
                        None if actor.actor_id is None else str(actor.actor_id),
                        actor.name.strip(),
                        actor.actor_type.upper(),
                        now,
                        file_hash_before,
                        file_hash_after,
                    ),
                )
                row = conn.execute(
                    "SELECT * FROM ingestion_batches WHERE batch_id = ?",
                    (new_batch_id,),
                ).fetchone()
                snapshot = dict(row)
                audit_action = operation if operation in {
                    "UPLOAD", "UPDATE", "REPROCESS", "RESTORE"
                } else "PROCESS"
                write_audit_log(
                    conn,
                    actor_id=actor.actor_id,
                    actor_name=actor.name,
                    actor_type=actor.actor_type,
                    action=audit_action,
                    entity_type="ingestion_batches",
                    entity_id=new_batch_id,
                    document_id=document_id,
                    batch_id=new_batch_id,
                    changed_fields=list(snapshot.keys()),
                    old_values={},
                    new_values=snapshot,
                    description=f"Memulai batch {operation} untuk dokumen {document_id or 'baru' }.",
                )
        return self.get_ingestion_batch(new_batch_id)  # type: ignore[return-value]

    def finish_ingestion_batch(
        self,
        batch_id: str,
        *,
        status: str,
        actor: AuditActor,
        result_summary: dict[str, Any] | None = None,
        error_message: str | None = None,
        file_hash_after: str | None = None,
    ) -> dict[str, Any]:
        """Mengakhiri batch dengan status hasil dan catatan audit UPDATE."""
        self._validate_actor(actor)
        status = status.upper().strip()
        if status not in self.BATCH_STATUSES - {"PENDING", "PROCESSING"}:
            raise ValueError("Status akhir batch harus SUCCEEDED, PARTIAL, atau FAILED.")
        summary_json = json.dumps(result_summary or {}, ensure_ascii=False, default=str)
        with self._connection() as conn:
            with transaction(conn):
                current = conn.execute(
                    "SELECT * FROM ingestion_batches WHERE batch_id = ?", (batch_id,)
                ).fetchone()
                if current is None:
                    raise LookupError(f"Batch tidak ditemukan: {batch_id}")
                old = dict(current)
                new_values = {
                    "status": status,
                    "finished_at": utc_now(),
                    "result_summary": summary_json,
                    "error_message": error_message,
                    "file_hash_after": file_hash_after or old["file_hash_after"],
                }
                changed = {
                    key: value for key, value in new_values.items()
                    if old[key] != value
                }
                assignments = ", ".join(f"{key} = ?" for key in changed)
                conn.execute(
                    f"UPDATE ingestion_batches SET {assignments} WHERE batch_id = ?",
                    [*changed.values(), batch_id],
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
                    changed_fields=sorted(changed),
                    old_values={key: old[key] for key in changed},
                    new_values={key: updated[key] for key in changed},
                    description=f"Menyelesaikan batch {batch_id} dengan status {status}.",
                )
        return self.get_ingestion_batch(batch_id)  # type: ignore[return-value]

    def get_ingestion_batch(self, batch_id: str) -> dict[str, Any] | None:
        with self._connection() as conn:
            row = conn.execute(
                "SELECT * FROM ingestion_batches WHERE batch_id = ?", (batch_id,)
            ).fetchone()
            return self._row_to_dict(row)


    # ---------------------------------------------------------------
    # Heading master + kemunculan Heading per dokumen
    # ---------------------------------------------------------------

    @staticmethod
    def _normalize_label(value: str) -> str:
        """Normalisasi label untuk pencocokan tanpa mengubah teks tampil."""
        if not isinstance(value, str) or not value.strip():
            raise ValueError("Teks tidak boleh kosong.")
        normalized = unicodedata.normalize("NFKC", value)
        normalized = " ".join(normalized.split())
        return normalized.casefold()

    @staticmethod
    def _validate_page_range(page_start: int | None, page_end: int | None) -> None:
        for name, value in (("page_start", page_start), ("page_end", page_end)):
            if value is not None and int(value) < 1:
                raise ValueError(f"{name} harus >= 1 atau None.")
        if page_start is not None and page_end is not None and page_end < page_start:
            raise ValueError("page_end tidak boleh lebih kecil dari page_start.")

    @staticmethod
    def _heading_snapshot(row: sqlite3.Row | dict[str, Any]) -> dict[str, Any]:
        return {
            "heading_id": row["heading_id"],
            "heading_text": row["heading_text"],
            "normalized_text": row["normalized_text"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    @staticmethod
    def _subheading_snapshot(row: sqlite3.Row | dict[str, Any]) -> dict[str, Any]:
        return {
            "subheading_id": row["subheading_id"],
            "heading_id": row["heading_id"],
            "subheading_text": row["subheading_text"],
            "normalized_text": row["normalized_text"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    def create_heading_occurrence(
        self,
        document_id: str,
        heading_text: str,
        *,
        display_order: int,
        actor: AuditActor,
        occurrence_no: int | None = None,
        page_start: int | None = None,
        page_end: int | None = None,
        batch_id: str | None = None,
    ) -> dict[str, Any]:
        """Membuat/reuse master Heading dan menghubungkannya ke satu PDF.

        Master Heading yang sama (berdasarkan teks normalisasi) digunakan
        bersama lintas PDF. Baris document_headings tetap unik per dokumen,
        sehingga urutan, halaman, dan kemunculannya tidak tercampur.
        """
        self._validate_actor(actor)
        normalized = self._normalize_label(heading_text)
        if display_order < 1:
            raise ValueError("display_order harus minimal 1.")
        self._validate_page_range(page_start, page_end)
        heading_id = None
        heading_created = False
        document_heading_id = f"DOC-HDG-{uuid.uuid4().hex}"
        now = utc_now()

        with self._connection() as conn:
            with transaction(conn):
                if conn.execute(
                    "SELECT 1 FROM documents WHERE document_id = ?", (document_id,)
                ).fetchone() is None:
                    raise LookupError(f"Dokumen tidak ditemukan: {document_id}")

                master = conn.execute(
                    "SELECT * FROM headings WHERE normalized_text = ?", (normalized,)
                ).fetchone()
                if master is None:
                    heading_id = f"HDG-{uuid.uuid4().hex}"
                    heading_created = True
                    conn.execute(
                        """INSERT INTO headings (
                               heading_id, heading_text, normalized_text,
                               created_at, updated_at
                           ) VALUES (?, ?, ?, ?, ?)""",
                        (heading_id, " ".join(heading_text.split()), normalized, now, now),
                    )
                    master = conn.execute(
                        "SELECT * FROM headings WHERE heading_id = ?", (heading_id,)
                    ).fetchone()
                    snapshot = self._heading_snapshot(master)
                    write_audit_log(
                        conn,
                        actor_id=actor.actor_id,
                        actor_name=actor.name,
                        actor_type=actor.actor_type,
                        action="CREATE",
                        entity_type="headings",
                        entity_id=heading_id,
                        document_id=document_id,
                        batch_id=batch_id,
                        changed_fields=list(snapshot),
                        old_values={},
                        new_values=snapshot,
                        description=f"Membuat master Heading '{snapshot['heading_text']}'.",
                    )
                else:
                    heading_id = master["heading_id"]

                if occurrence_no is None:
                    occurrence_no = conn.execute(
                        """SELECT COALESCE(MAX(occurrence_no), 0) + 1
                           FROM document_headings
                           WHERE document_id = ? AND heading_id = ?""",
                        (document_id, heading_id),
                    ).fetchone()[0]
                if occurrence_no < 1:
                    raise ValueError("occurrence_no harus minimal 1.")

                conn.execute(
                    """INSERT INTO document_headings (
                           document_heading_id, document_id, heading_id,
                           occurrence_no, display_order, page_start, page_end,
                           created_at
                       ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        document_heading_id, document_id, heading_id,
                        occurrence_no, display_order, page_start, page_end, now,
                    ),
                )
                link = conn.execute(
                    "SELECT * FROM document_headings WHERE document_heading_id = ?",
                    (document_heading_id,),
                ).fetchone()
                link_snapshot = dict(link)
                write_audit_log(
                    conn,
                    actor_id=actor.actor_id,
                    actor_name=actor.name,
                    actor_type=actor.actor_type,
                    action="CREATE",
                    entity_type="document_headings",
                    entity_id=document_heading_id,
                    document_id=document_id,
                    batch_id=batch_id,
                    changed_fields=list(link_snapshot),
                    old_values={},
                    new_values=link_snapshot,
                    description=(
                        f"Menambahkan Heading '{master['heading_text']}' "
                        f"ke dokumen {document_id} pada urutan {display_order}."
                    ),
                )
                heading_snapshot = self._heading_snapshot(master)

        return {
            "heading": heading_snapshot,
            "document_heading": link_snapshot,
            "heading_reused": not heading_created,
        }

    def list_document_headings(self, document_id: str) -> list[dict[str, Any]]:
        with self._connection() as conn:
            rows = conn.execute(
                """SELECT dh.*, h.heading_text, h.normalized_text
                   FROM document_headings AS dh
                   JOIN headings AS h ON h.heading_id = dh.heading_id
                   WHERE dh.document_id = ?
                   ORDER BY dh.display_order, dh.occurrence_no""",
                (document_id,),
            ).fetchall()
            return [dict(row) for row in rows]

    def rename_heading(
        self,
        heading_id: str,
        new_text: str,
        *,
        actor: AuditActor,
        batch_id: str | None = None,
    ) -> dict[str, Any]:
        """Mengganti teks master Heading untuk SEMUA PDF yang menggunakannya."""
        self._validate_actor(actor)
        normalized = self._normalize_label(new_text)
        clean_text = " ".join(new_text.split())
        with self._connection() as conn:
            with transaction(conn):
                current = conn.execute(
                    "SELECT * FROM headings WHERE heading_id = ?", (heading_id,)
                ).fetchone()
                if current is None:
                    raise LookupError(f"Heading tidak ditemukan: {heading_id}")
                old = self._heading_snapshot(current)
                if old["normalized_text"] == normalized and old["heading_text"] == clean_text:
                    return old
                affected_docs = conn.execute(
                    "SELECT COUNT(DISTINCT document_id) FROM document_headings WHERE heading_id = ?",
                    (heading_id,),
                ).fetchone()[0]
                conn.execute(
                    "UPDATE headings SET heading_text = ?, normalized_text = ?, updated_at = ? WHERE heading_id = ?",
                    (clean_text, normalized, utc_now(), heading_id),
                )
                # Heading menjadi konteks untuk embedding subheading dan alias.
                invalidate_heading_metadata_embeddings(
                    conn, heading_id, actor=actor, batch_id=batch_id,
                    include_children=True,
                )
                updated = conn.execute(
                    "SELECT * FROM headings WHERE heading_id = ?", (heading_id,)
                ).fetchone()
                new = self._heading_snapshot(updated)
                write_audit_log(
                    conn,
                    actor_id=actor.actor_id,
                    actor_name=actor.name,
                    actor_type=actor.actor_type,
                    action="UPDATE",
                    entity_type="headings",
                    entity_id=heading_id,
                    batch_id=batch_id,
                    changed_fields=["heading_text", "normalized_text"],
                    old_values={"heading_text": old["heading_text"], "normalized_text": old["normalized_text"]},
                    new_values={"heading_text": new["heading_text"], "normalized_text": new["normalized_text"]},
                    description=(
                        f"Mengubah master Heading '{old['heading_text']}' menjadi '{clean_text}'. "
                        f"Perubahan berlaku pada {affected_docs} dokumen yang menggunakan Heading ini."
                    ),
                )
        return new

    def create_subheading_occurrence(
        self,
        document_heading_id: str,
        subheading_text: str,
        *,
        display_order: int,
        actor: AuditActor,
        occurrence_no: int | None = None,
        page_start: int | None = None,
        page_end: int | None = None,
        batch_id: str | None = None,
    ) -> dict[str, Any]:
        """Membuat/reuse Subheading dalam master Heading induk, lalu relasikan
        ke kemunculan Heading tertentu di satu PDF.

        Label yang sama di bawah Heading berbeda menjadi master Subheading
        berbeda. Kemunculan Subheading pada PDF tetap memiliki row sendiri.
        """
        self._validate_actor(actor)
        normalized = self._normalize_label(subheading_text)
        if display_order < 1:
            raise ValueError("display_order harus minimal 1.")
        self._validate_page_range(page_start, page_end)
        document_subheading_id = f"DOC-SUBHDG-{uuid.uuid4().hex}"
        subheading_created = False
        now = utc_now()

        with self._connection() as conn:
            with transaction(conn):
                parent = conn.execute(
                    """SELECT dh.*, h.heading_text, d.document_id
                       FROM document_headings AS dh
                       JOIN headings AS h ON h.heading_id = dh.heading_id
                       JOIN documents AS d ON d.document_id = dh.document_id
                       WHERE dh.document_heading_id = ?""",
                    (document_heading_id,),
                ).fetchone()
                if parent is None:
                    raise LookupError(
                        f"Kemunculan Heading tidak ditemukan: {document_heading_id}"
                    )
                heading_id = parent["heading_id"]
                master = conn.execute(
                    """SELECT * FROM subheadings
                       WHERE heading_id = ? AND normalized_text = ?""",
                    (heading_id, normalized),
                ).fetchone()
                if master is None:
                    subheading_id = f"SUBHDG-{uuid.uuid4().hex}"
                    subheading_created = True
                    conn.execute(
                        """INSERT INTO subheadings (
                               subheading_id, heading_id, subheading_text,
                               normalized_text, created_at, updated_at
                           ) VALUES (?, ?, ?, ?, ?, ?)""",
                        (
                            subheading_id, heading_id,
                            " ".join(subheading_text.split()), normalized, now, now,
                        ),
                    )
                    master = conn.execute(
                        "SELECT * FROM subheadings WHERE subheading_id = ?",
                        (subheading_id,),
                    ).fetchone()
                    snapshot = self._subheading_snapshot(master)
                    # Daftar Subheading pada Heading berubah, sehingga vector Heading lama usang.
                    invalidate_heading_metadata_embeddings(
                        conn, heading_id, actor=actor, batch_id=batch_id,
                        include_children=False,
                    )
                    write_audit_log(
                        conn,
                        actor_id=actor.actor_id,
                        actor_name=actor.name,
                        actor_type=actor.actor_type,
                        action="CREATE",
                        entity_type="subheadings",
                        entity_id=subheading_id,
                        document_id=parent["document_id"],
                        batch_id=batch_id,
                        changed_fields=list(snapshot),
                        old_values={},
                        new_values=snapshot,
                        description=(
                            f"Membuat master Subheading '{snapshot['subheading_text']}' "
                            f"di bawah Heading '{parent['heading_text']}'."
                        ),
                    )
                subheading_id = master["subheading_id"]

                if occurrence_no is None:
                    occurrence_no = conn.execute(
                        """SELECT COALESCE(MAX(occurrence_no), 0) + 1
                           FROM document_subheadings
                           WHERE document_heading_id = ? AND subheading_id = ?""",
                        (document_heading_id, subheading_id),
                    ).fetchone()[0]
                if occurrence_no < 1:
                    raise ValueError("occurrence_no harus minimal 1.")

                conn.execute(
                    """INSERT INTO document_subheadings (
                           document_subheading_id, document_heading_id,
                           subheading_id, heading_id, occurrence_no,
                           display_order, page_start, page_end, created_at
                       ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        document_subheading_id, document_heading_id,
                        subheading_id, heading_id, occurrence_no,
                        display_order, page_start, page_end, now,
                    ),
                )
                link = conn.execute(
                    "SELECT * FROM document_subheadings WHERE document_subheading_id = ?",
                    (document_subheading_id,),
                ).fetchone()
                link_snapshot = dict(link)
                write_audit_log(
                    conn,
                    actor_id=actor.actor_id,
                    actor_name=actor.name,
                    actor_type=actor.actor_type,
                    action="CREATE",
                    entity_type="document_subheadings",
                    entity_id=document_subheading_id,
                    document_id=parent["document_id"],
                    batch_id=batch_id,
                    changed_fields=list(link_snapshot),
                    old_values={},
                    new_values=link_snapshot,
                    description=(
                        f"Menambahkan Subheading '{master['subheading_text']}' "
                        f"di bawah Heading '{parent['heading_text']}' "
                        f"pada dokumen {parent['document_id']}."
                    ),
                )
                subheading_snapshot = self._subheading_snapshot(master)
                document_id = parent["document_id"]

        return {
            "subheading": subheading_snapshot,
            "document_subheading": link_snapshot,
            "document_id": document_id,
            "subheading_reused": not subheading_created,
        }

    def list_document_subheadings(self, document_heading_id: str) -> list[dict[str, Any]]:
        with self._connection() as conn:
            rows = conn.execute(
                """SELECT ds.*, s.subheading_text, s.normalized_text
                   FROM document_subheadings AS ds
                   JOIN subheadings AS s ON s.subheading_id = ds.subheading_id
                   WHERE ds.document_heading_id = ?
                   ORDER BY ds.display_order, ds.occurrence_no""",
                (document_heading_id,),
            ).fetchall()
            return [dict(row) for row in rows]

    def rename_subheading(
        self,
        subheading_id: str,
        new_text: str,
        *,
        actor: AuditActor,
        batch_id: str | None = None,
    ) -> dict[str, Any]:
        """Mengganti teks master Subheading untuk semua pemakai di Heading induknya."""
        self._validate_actor(actor)
        normalized = self._normalize_label(new_text)
        clean_text = " ".join(new_text.split())
        with self._connection() as conn:
            with transaction(conn):
                current = conn.execute(
                    """SELECT s.*, h.heading_text FROM subheadings AS s
                       JOIN headings AS h ON h.heading_id = s.heading_id
                       WHERE s.subheading_id = ?""",
                    (subheading_id,),
                ).fetchone()
                if current is None:
                    raise LookupError(f"Subheading tidak ditemukan: {subheading_id}")
                old = self._subheading_snapshot(current)
                if old["normalized_text"] == normalized and old["subheading_text"] == clean_text:
                    return old
                affected_occurrences = conn.execute(
                    "SELECT COUNT(*) FROM document_subheadings WHERE subheading_id = ?",
                    (subheading_id,),
                ).fetchone()[0]
                conn.execute(
                    "UPDATE subheadings SET subheading_text = ?, normalized_text = ?, updated_at = ? WHERE subheading_id = ?",
                    (clean_text, normalized, utc_now(), subheading_id),
                )
                # Perubahan nama Subheading mengubah representasi dirinya, aliasnya,
                # serta daftar Subheading yang menjadi konteks embedding Heading induk.
                invalidate_subheading_metadata_embeddings(
                    conn, subheading_id, actor=actor, batch_id=batch_id,
                    invalidate_parent_heading=True,
                )
                updated = conn.execute(
                    "SELECT * FROM subheadings WHERE subheading_id = ?", (subheading_id,)
                ).fetchone()
                new = self._subheading_snapshot(updated)
                write_audit_log(
                    conn,
                    actor_id=actor.actor_id,
                    actor_name=actor.name,
                    actor_type=actor.actor_type,
                    action="UPDATE",
                    entity_type="subheadings",
                    entity_id=subheading_id,
                    batch_id=batch_id,
                    changed_fields=["subheading_text", "normalized_text"],
                    old_values={"subheading_text": old["subheading_text"], "normalized_text": old["normalized_text"]},
                    new_values={"subheading_text": new["subheading_text"], "normalized_text": new["normalized_text"]},
                    description=(
                        f"Mengubah master Subheading '{old['subheading_text']}' menjadi '{clean_text}'. "
                        f"Perubahan berlaku pada {affected_occurrences} kemunculan."
                    ),
                )
        return new

    def delete_document_subheading_occurrence(
        self,
        document_subheading_id: str,
        *,
        actor: AuditActor,
        batch_id: str | None = None,
    ) -> dict[str, Any]:
        """Menghapus satu kemunculan Subheading dan chunk turunannya, bukan master."""
        self._validate_actor(actor)
        with self._connection() as conn:
            with transaction(conn):
                row = conn.execute(
                    """SELECT ds.*, s.subheading_text, dh.document_id,
                              h.heading_text
                       FROM document_subheadings AS ds
                       JOIN subheadings AS s ON s.subheading_id = ds.subheading_id
                       JOIN document_headings AS dh
                         ON dh.document_heading_id = ds.document_heading_id
                       JOIN headings AS h ON h.heading_id = ds.heading_id
                       WHERE ds.document_subheading_id = ?""",
                    (document_subheading_id,),
                ).fetchone()
                if row is None:
                    raise LookupError(
                        f"Kemunculan Subheading tidak ditemukan: {document_subheading_id}"
                    )
                chunk_count = conn.execute(
                    "SELECT COUNT(*) FROM chunks WHERE document_subheading_id = ?",
                    (document_subheading_id,),
                ).fetchone()[0]
                snapshot = dict(row)
                snapshot.pop("subheading_text", None)
                snapshot.pop("heading_text", None)
                write_audit_log(
                    conn,
                    actor_id=actor.actor_id,
                    actor_name=actor.name,
                    actor_type=actor.actor_type,
                    action="DELETE",
                    entity_type="document_subheadings",
                    entity_id=document_subheading_id,
                    document_id=row["document_id"],
                    batch_id=batch_id,
                    changed_fields=list(snapshot),
                    old_values={**snapshot, "subheading_text": row["subheading_text"], "deleted_chunks": chunk_count},
                    new_values={},
                    description=(
                        f"Menghapus Subheading '{row['subheading_text']}' dari dokumen "
                        f"{row['document_id']} beserta {chunk_count} chunk turunannya. "
                        "Master Subheading tetap dipertahankan."
                    ),
                )
                conn.execute(
                    "DELETE FROM document_subheadings WHERE document_subheading_id = ?",
                    (document_subheading_id,),
                )
        return {"document_subheading_id": document_subheading_id, "deleted": True, "deleted_chunks": chunk_count}

    def delete_document_heading_occurrence(
        self,
        document_heading_id: str,
        *,
        actor: AuditActor,
        batch_id: str | None = None,
    ) -> dict[str, Any]:
        """Menghapus satu kemunculan Heading beserta subheading/chunk turunannya."""
        self._validate_actor(actor)
        with self._connection() as conn:
            with transaction(conn):
                row = conn.execute(
                    """SELECT dh.*, h.heading_text FROM document_headings AS dh
                       JOIN headings AS h ON h.heading_id = dh.heading_id
                       WHERE dh.document_heading_id = ?""",
                    (document_heading_id,),
                ).fetchone()
                if row is None:
                    raise LookupError(
                        f"Kemunculan Heading tidak ditemukan: {document_heading_id}"
                    )
                subheading_count = conn.execute(
                    "SELECT COUNT(*) FROM document_subheadings WHERE document_heading_id = ?",
                    (document_heading_id,),
                ).fetchone()[0]
                chunk_count = conn.execute(
                    """SELECT COUNT(*) FROM chunks c
                       JOIN document_subheadings ds
                         ON ds.document_subheading_id = c.document_subheading_id
                       WHERE ds.document_heading_id = ?""",
                    (document_heading_id,),
                ).fetchone()[0]
                snapshot = dict(row)
                snapshot.pop("heading_text", None)
                write_audit_log(
                    conn,
                    actor_id=actor.actor_id,
                    actor_name=actor.name,
                    actor_type=actor.actor_type,
                    action="DELETE",
                    entity_type="document_headings",
                    entity_id=document_heading_id,
                    document_id=row["document_id"],
                    batch_id=batch_id,
                    changed_fields=list(snapshot),
                    old_values={
                        **snapshot,
                        "heading_text": row["heading_text"],
                        "deleted_subheading_occurrences": subheading_count,
                        "deleted_chunks": chunk_count,
                    },
                    new_values={},
                    description=(
                        f"Menghapus Heading '{row['heading_text']}' dari dokumen "
                        f"{row['document_id']} beserta {subheading_count} Subheading "
                        f"dan {chunk_count} chunk turunannya. Master Heading tetap dipertahankan."
                    ),
                )
                conn.execute(
                    "DELETE FROM document_headings WHERE document_heading_id = ?",
                    (document_heading_id,),
                )
        return {
            "document_heading_id": document_heading_id,
            "deleted": True,
            "deleted_subheading_occurrences": subheading_count,
            "deleted_chunks": chunk_count,
        }

    # ---------------------------------------------------------------
    # Chunks dan embeddings
    # ---------------------------------------------------------------

    @staticmethod
    def _chunk_snapshot(row: sqlite3.Row | dict[str, Any]) -> dict[str, Any]:
        fields = (
            "chunk_id", "document_subheading_id", "chunk_index", "total_chunks",
            "display_text", "retrieval_text", "content_hash",
            "embedding_input_hash", "page_start", "page_end",
            "created_at", "updated_at",
        )
        return {field: row[field] for field in fields}

    @staticmethod
    def _pack_vector(vector: Iterable[float]) -> tuple[bytes, int]:
        """Encode vector sebagai BLOB float32 little-endian yang konsisten."""
        values = [float(value) for value in vector]
        if not values:
            raise ValueError("Vector embedding tidak boleh kosong.")
        if not all(math.isfinite(value) for value in values):
            raise ValueError("Vector embedding mengandung nilai non-finite.")
        try:
            blob = struct.pack(f"<{len(values)}f", *values)
        except (OverflowError, struct.error) as error:
            raise ValueError(f"Vector embedding tidak dapat dienkode: {error}") from error
        return blob, len(values)

    @staticmethod
    def _unpack_vector(blob: bytes, dimension: int) -> list[float]:
        if dimension < 1 or len(blob) != dimension * 4:
            raise ValueError("BLOB embedding tidak sesuai dengan vector_dimension.")
        return list(struct.unpack(f"<{dimension}f", blob))

    @staticmethod
    def _embedding_entity_id(chunk_id: str, model: str, task_type: str) -> str:
        return f"{chunk_id}::{model}::{task_type}"

    @staticmethod
    def _embedding_snapshot(row: sqlite3.Row | dict[str, Any]) -> dict[str, Any]:
        blob = row["vector"]
        return {
            "chunk_id": row["chunk_id"],
            "embedding_model": row["embedding_model"],
            "task_type": row["task_type"],
            "vector_dimension": row["vector_dimension"],
            "input_hash": row["input_hash"],
            "vector_sha256": hashlib.sha256(blob).hexdigest(),
            "created_at": row["created_at"],
        }

    @staticmethod
    def _chunk_input_hash(value: str) -> str:
        return hashlib.sha256(value.encode("utf-8")).hexdigest()

    def replace_chunks_for_subheading(
        self,
        document_subheading_id: str,
        chunks: Iterable[dict[str, Any]],
        *,
        actor: AuditActor,
        batch_id: str | None = None,
        allow_empty: bool = False,
    ) -> dict[str, Any]:
        """Sinkronkan seluruh chunk untuk SATU kemunculan Subheading di SATU PDF.

        Chunk lama yang masih memiliki slot chunk_index dipertahankan ID-nya
        bila chunk_id tidak diberikan. Embedding hanya dihapus jika
        embedding_input_hash berubah. Chunk usang dihapus hanya dari
        document_subheading_id yang diminta; dokumen lain tidak disentuh.
        """
        self._validate_actor(actor)
        if not isinstance(document_subheading_id, str) or not document_subheading_id.strip():
            raise ValueError("document_subheading_id wajib diisi.")
        if isinstance(chunks, (str, bytes)):
            raise TypeError("chunks harus berupa iterable dict, bukan string.")

        incoming = list(chunks)
        if not incoming and not allow_empty:
            raise ValueError(
                "Daftar chunks kosong ditolak agar data tidak terhapus tanpa sengaja. "
                "Gunakan allow_empty=True hanya untuk penghapusan yang disengaja."
            )
        seen_indexes: set[int] = set()
        seen_ids: set[str] = set()
        prepared: list[dict[str, Any]] = []
        total = len(incoming)

        # Validasi semua input sebelum membuka transaksi agar input rusak tidak
        # pernah menghasilkan sebagian perubahan.
        for item in incoming:
            if not isinstance(item, dict):
                raise TypeError("Setiap item chunks harus berupa dict.")
            try:
                chunk_index = int(item["chunk_index"])
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError("Setiap chunk wajib memiliki chunk_index integer.") from error
            if chunk_index < 1:
                raise ValueError("chunk_index harus minimal 1.")
            if chunk_index in seen_indexes:
                raise ValueError(f"chunk_index duplikat: {chunk_index}")
            seen_indexes.add(chunk_index)

            display_text = item.get("display_text")
            retrieval_text = item.get("retrieval_text")
            if not isinstance(display_text, str) or not display_text.strip():
                raise ValueError(f"display_text chunk {chunk_index} kosong atau tidak valid.")
            if not isinstance(retrieval_text, str) or not retrieval_text.strip():
                raise ValueError(f"retrieval_text chunk {chunk_index} kosong atau tidak valid.")

            content_hash = item.get("content_hash") or self._chunk_input_hash(display_text)
            embedding_input_hash = item.get("embedding_input_hash") or self._chunk_input_hash(retrieval_text)
            for field, value in (("content_hash", content_hash), ("embedding_input_hash", embedding_input_hash)):
                if not isinstance(value, str) or not value.strip():
                    raise ValueError(f"{field} chunk {chunk_index} wajib berupa string nonkosong.")

            page_start = item.get("page_start")
            page_end = item.get("page_end")
            self._validate_page_range(page_start, page_end)
            if page_start is not None:
                page_start = int(page_start)
            if page_end is not None:
                page_end = int(page_end)

            chunk_id = item.get("chunk_id")
            if chunk_id is not None:
                if not isinstance(chunk_id, str) or not chunk_id.strip():
                    raise ValueError("chunk_id harus string nonkosong jika diberikan.")
                chunk_id = chunk_id.strip()
                if chunk_id in seen_ids:
                    raise ValueError(f"chunk_id duplikat: {chunk_id}")
                seen_ids.add(chunk_id)

            prepared.append({
                "chunk_id": chunk_id,
                "chunk_index": chunk_index,
                "total_chunks": total,
                "display_text": display_text,
                "retrieval_text": retrieval_text,
                "content_hash": content_hash,
                "embedding_input_hash": embedding_input_hash,
                "page_start": page_start,
                "page_end": page_end,
            })

        # Urutan harus kontigu agar tidak ada nomor chunk yang hilang.
        if seen_indexes and seen_indexes != set(range(1, total + 1)):
            raise ValueError("chunk_index harus berurutan dari 1 sampai jumlah chunk.")

        now = utc_now()
        created_count = 0
        updated_count = 0
        unchanged_count = 0
        deleted_count = 0
        deleted_embedding_count = 0

        with self._connection() as conn:
            with transaction(conn):
                parent = conn.execute(
                    """SELECT ds.document_subheading_id, ds.heading_id,
                              ds.subheading_id, dh.document_id,
                              h.heading_text, s.subheading_text
                       FROM document_subheadings AS ds
                       JOIN document_headings AS dh
                         ON dh.document_heading_id = ds.document_heading_id
                       JOIN headings AS h ON h.heading_id = ds.heading_id
                       JOIN subheadings AS s ON s.subheading_id = ds.subheading_id
                       WHERE ds.document_subheading_id = ?""",
                    (document_subheading_id,),
                ).fetchone()
                if parent is None:
                    raise LookupError(
                        f"Kemunculan Subheading tidak ditemukan: {document_subheading_id}"
                    )

                existing_rows = conn.execute(
                    "SELECT * FROM chunks WHERE document_subheading_id = ?",
                    (document_subheading_id,),
                ).fetchall()
                existing_by_index = {row["chunk_index"]: row for row in existing_rows}
                keep_ids: set[str] = set()

                for item in prepared:
                    old_by_index = existing_by_index.get(item["chunk_index"])
                    chunk_id = item["chunk_id"]
                    if chunk_id is None:
                        if old_by_index is not None:
                            chunk_id = old_by_index["chunk_id"]
                        else:
                            stable = hashlib.sha256(
                                f"{document_subheading_id}:{item['chunk_index']}".encode("utf-8")
                            ).hexdigest()[:24]
                            chunk_id = f"CHK-{stable}"
                    elif old_by_index is not None and old_by_index["chunk_id"] != chunk_id:
                        raise ValueError(
                            "chunk_id baru tidak boleh mengganti ID pada chunk_index yang sudah ada; "
                            "hilangkan chunk_id agar repository mempertahankan ID lama."
                        )

                    owner = conn.execute(
                        "SELECT document_subheading_id FROM chunks WHERE chunk_id = ?",
                        (chunk_id,),
                    ).fetchone()
                    if owner is not None and owner["document_subheading_id"] != document_subheading_id:
                        raise ValueError(
                            f"chunk_id {chunk_id} sudah dimiliki kemunculan Subheading lain."
                        )

                    item["chunk_id"] = chunk_id
                    keep_ids.add(chunk_id)
                    old = conn.execute(
                        "SELECT * FROM chunks WHERE chunk_id = ?", (chunk_id,)
                    ).fetchone()

                    values = {
                        "document_subheading_id": document_subheading_id,
                        "chunk_index": item["chunk_index"],
                        "total_chunks": total,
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
                                   chunk_id, document_subheading_id, chunk_index,
                                   total_chunks, display_text, retrieval_text,
                                   content_hash, embedding_input_hash, page_start,
                                   page_end, created_at, updated_at
                               ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                            (
                                chunk_id, document_subheading_id, item["chunk_index"], total,
                                item["display_text"], item["retrieval_text"],
                                item["content_hash"], item["embedding_input_hash"],
                                item["page_start"], item["page_end"], now, now,
                            ),
                        )
                        new_row = conn.execute(
                            "SELECT * FROM chunks WHERE chunk_id = ?", (chunk_id,)
                        ).fetchone()
                        new_snapshot = self._chunk_snapshot(new_row)
                        write_audit_log(
                            conn,
                            actor_id=actor.actor_id,
                            actor_name=actor.name,
                            actor_type=actor.actor_type,
                            action="CREATE",
                            entity_type="chunks",
                            entity_id=chunk_id,
                            document_id=parent["document_id"],
                            batch_id=batch_id,
                            changed_fields=list(new_snapshot),
                            old_values={},
                            new_values=new_snapshot,
                            description=(
                                f"Membuat chunk {item['chunk_index']}/{total} pada "
                                f"'{parent['subheading_text']}' dalam dokumen {parent['document_id']}."
                            ),
                        )
                        created_count += 1
                        continue

                    old_snapshot = self._chunk_snapshot(old)
                    changed = [field for field, value in values.items() if old[field] != value]
                    if not changed:
                        unchanged_count += 1
                        continue

                    # Embedding hanya masih valid jika input text yang di-embed sama.
                    if old["embedding_input_hash"] != values["embedding_input_hash"]:
                        embeddings = conn.execute(
                            "SELECT * FROM chunk_embeddings WHERE chunk_id = ?", (chunk_id,)
                        ).fetchall()
                        for embedding in embeddings:
                            embedding_snapshot = self._embedding_snapshot(embedding)
                            entity_id = self._embedding_entity_id(
                                embedding["chunk_id"], embedding["embedding_model"], embedding["task_type"]
                            )
                            write_audit_log(
                                conn,
                                actor_id=actor.actor_id,
                                actor_name=actor.name,
                                actor_type=actor.actor_type,
                                action="DELETE",
                                entity_type="chunk_embeddings",
                                entity_id=entity_id,
                                document_id=parent["document_id"],
                                batch_id=batch_id,
                                changed_fields=list(embedding_snapshot),
                                old_values=embedding_snapshot,
                                new_values={},
                                description=(
                                    f"Menghapus embedding model {embedding['embedding_model']} untuk chunk "
                                    f"{chunk_id} karena embedding_input_hash berubah."
                                ),
                            )
                        deleted_embedding_count += len(embeddings)
                        conn.execute("DELETE FROM chunk_embeddings WHERE chunk_id = ?", (chunk_id,))

                    conn.execute(
                        """UPDATE chunks SET document_subheading_id = ?, chunk_index = ?,
                               total_chunks = ?, display_text = ?, retrieval_text = ?,
                               content_hash = ?, embedding_input_hash = ?, page_start = ?,
                               page_end = ?, updated_at = ? WHERE chunk_id = ?""",
                        (
                            document_subheading_id, item["chunk_index"], total,
                            item["display_text"], item["retrieval_text"],
                            item["content_hash"], item["embedding_input_hash"],
                            item["page_start"], item["page_end"], now, chunk_id,
                        ),
                    )
                    updated_row = conn.execute(
                        "SELECT * FROM chunks WHERE chunk_id = ?", (chunk_id,)
                    ).fetchone()
                    new_snapshot = self._chunk_snapshot(updated_row)
                    write_audit_log(
                        conn,
                        actor_id=actor.actor_id,
                        actor_name=actor.name,
                        actor_type=actor.actor_type,
                        action="UPDATE",
                        entity_type="chunks",
                        entity_id=chunk_id,
                        document_id=parent["document_id"],
                        batch_id=batch_id,
                        changed_fields=changed,
                        old_values={field: old_snapshot[field] for field in changed},
                        new_values={field: new_snapshot[field] for field in changed},
                        description=(
                            f"Memperbarui chunk {item['chunk_index']}/{total} pada "
                            f"'{parent['subheading_text']}' dalam dokumen {parent['document_id']}."
                        ),
                    )
                    updated_count += 1

                # Hapus hanya chunk yang sudah tidak ada dari kemunculan Subheading ini.
                stale_rows = [row for row in existing_rows if row["chunk_id"] not in keep_ids]
                for stale in stale_rows:
                    embeddings = conn.execute(
                        "SELECT * FROM chunk_embeddings WHERE chunk_id = ?",
                        (stale["chunk_id"],),
                    ).fetchall()
                    for embedding in embeddings:
                        embedding_snapshot = self._embedding_snapshot(embedding)
                        entity_id = self._embedding_entity_id(
                            embedding["chunk_id"], embedding["embedding_model"], embedding["task_type"]
                        )
                        write_audit_log(
                            conn,
                            actor_id=actor.actor_id,
                            actor_name=actor.name,
                            actor_type=actor.actor_type,
                            action="DELETE",
                            entity_type="chunk_embeddings",
                            entity_id=entity_id,
                            document_id=parent["document_id"],
                            batch_id=batch_id,
                            changed_fields=list(embedding_snapshot),
                            old_values=embedding_snapshot,
                            new_values={},
                            description=f"Menghapus embedding untuk chunk usang {stale['chunk_id']}.",
                        )
                    deleted_embedding_count += len(embeddings)
                    old_snapshot = self._chunk_snapshot(stale)
                    write_audit_log(
                        conn,
                        actor_id=actor.actor_id,
                        actor_name=actor.name,
                        actor_type=actor.actor_type,
                        action="DELETE",
                        entity_type="chunks",
                        entity_id=stale["chunk_id"],
                        document_id=parent["document_id"],
                        batch_id=batch_id,
                        changed_fields=list(old_snapshot),
                        old_values=old_snapshot,
                        new_values={},
                        description=(
                            f"Menghapus chunk usang {stale['chunk_index']} dari "
                            f"'{parent['subheading_text']}' dalam dokumen {parent['document_id']}."
                        ),
                    )
                    conn.execute("DELETE FROM chunks WHERE chunk_id = ?", (stale["chunk_id"],))
                    deleted_count += 1

        rows = self.list_chunks(document_subheading_id)
        return {
            "document_subheading_id": document_subheading_id,
            "created": created_count,
            "updated": updated_count,
            "unchanged": unchanged_count,
            "deleted": deleted_count,
            "deleted_embeddings": deleted_embedding_count,
            "chunks": rows,
        }

    def get_chunk(self, chunk_id: str) -> dict[str, Any] | None:
        with self._connection() as conn:
            row = conn.execute(
                "SELECT * FROM chunks WHERE chunk_id = ?", (chunk_id,)
            ).fetchone()
        return self._row_to_dict(row)

    def list_chunks(self, document_subheading_id: str) -> list[dict[str, Any]]:
        with self._connection() as conn:
            rows = conn.execute(
                """SELECT * FROM chunks WHERE document_subheading_id = ?
                   ORDER BY chunk_index""",
                (document_subheading_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def save_chunk_embeddings(
        self,
        embeddings: Iterable[dict[str, Any]],
        *,
        actor: AuditActor,
        batch_id: str | None = None,
    ) -> dict[str, Any]:
        """Simpan satu atau beberapa vector embedding dalam satu transaksi.

        Setiap embedding harus sesuai dengan embedding_input_hash chunk saat ini.
        Vector disimpan sebagai float32 little-endian BLOB. Audit hanya menyimpan
        dimensi dan SHA-256 vector, bukan menyalin seluruh BLOB ke audit_logs.
        """
        self._validate_actor(actor)
        if isinstance(embeddings, (str, bytes)):
            raise TypeError("embeddings harus berupa iterable dict, bukan string.")
        items = list(embeddings)
        prepared: list[dict[str, Any]] = []
        seen: set[tuple[str, str, str]] = set()
        for item in items:
            if not isinstance(item, dict):
                raise TypeError("Setiap embedding harus berupa dict.")
            chunk_id = item.get("chunk_id")
            model = item.get("embedding_model")
            task_type = item.get("task_type") or ""
            if not isinstance(chunk_id, str) or not chunk_id.strip():
                raise ValueError("chunk_id embedding wajib diisi.")
            if not isinstance(model, str) or not model.strip():
                raise ValueError("embedding_model wajib diisi.")
            if not isinstance(task_type, str):
                raise ValueError("task_type harus berupa string.")
            vector = item.get("vector")
            if vector is None or isinstance(vector, (str, bytes)):
                raise ValueError("vector harus berupa iterable angka.")
            blob, dimension = self._pack_vector(vector)
            input_hash = item.get("input_hash")
            if input_hash is not None and (not isinstance(input_hash, str) or not input_hash.strip()):
                raise ValueError("input_hash harus string nonkosong jika diberikan.")
            key = (chunk_id.strip(), model.strip(), task_type.strip())
            if key in seen:
                raise ValueError(f"Embedding duplikat dalam batch: {key}")
            seen.add(key)
            prepared.append({
                "chunk_id": key[0],
                "embedding_model": key[1],
                "task_type": key[2],
                "vector": blob,
                "vector_dimension": dimension,
                "input_hash": input_hash,
            })

        created_count = 0
        updated_count = 0
        unchanged_count = 0
        now = utc_now()
        with self._connection() as conn:
            with transaction(conn):
                for item in prepared:
                    chunk = conn.execute(
                        "SELECT * FROM chunks WHERE chunk_id = ?", (item["chunk_id"],)
                    ).fetchone()
                    if chunk is None:
                        raise LookupError(f"Chunk tidak ditemukan: {item['chunk_id']}")
                    expected_hash = chunk["embedding_input_hash"]
                    if item["input_hash"] is None:
                        item["input_hash"] = expected_hash
                    elif item["input_hash"] != expected_hash:
                        raise ValueError(
                            f"input_hash embedding tidak cocok dengan chunk {item['chunk_id']}. "
                            "Embedding harus dibuat dari retrieval_text/hash terbaru."
                        )

                    old = conn.execute(
                        """SELECT * FROM chunk_embeddings
                           WHERE chunk_id = ? AND embedding_model = ? AND task_type = ?""",
                        (item["chunk_id"], item["embedding_model"], item["task_type"]),
                    ).fetchone()
                    entity_id = self._embedding_entity_id(
                        item["chunk_id"], item["embedding_model"], item["task_type"]
                    )
                    new_values = {
                        "chunk_id": item["chunk_id"],
                        "embedding_model": item["embedding_model"],
                        "task_type": item["task_type"],
                        "vector_dimension": item["vector_dimension"],
                        "input_hash": item["input_hash"],
                        "vector_sha256": hashlib.sha256(item["vector"]).hexdigest(),
                    }
                    if old is None:
                        conn.execute(
                            """INSERT INTO chunk_embeddings (
                                   chunk_id, embedding_model, task_type, vector,
                                   vector_dimension, input_hash, created_at
                               ) VALUES (?, ?, ?, ?, ?, ?, ?)""",
                            (
                                item["chunk_id"], item["embedding_model"], item["task_type"],
                                item["vector"], item["vector_dimension"], item["input_hash"], now,
                            ),
                        )
                        write_audit_log(
                            conn,
                            actor_id=actor.actor_id,
                            actor_name=actor.name,
                            actor_type=actor.actor_type,
                            action="CREATE",
                            entity_type="chunk_embeddings",
                            entity_id=entity_id,
                            document_id=conn.execute(
                                """SELECT dh.document_id FROM document_subheadings ds
                                   JOIN document_headings dh ON dh.document_heading_id = ds.document_heading_id
                                   JOIN chunks c ON c.document_subheading_id = ds.document_subheading_id
                                   WHERE c.chunk_id = ?""",
                                (item["chunk_id"],),
                            ).fetchone()["document_id"],
                            batch_id=batch_id,
                            changed_fields=list(new_values),
                            old_values={},
                            new_values=new_values,
                            description=(
                                f"Menyimpan embedding model {item['embedding_model']} "
                                f"untuk chunk {item['chunk_id']} (dimensi {item['vector_dimension']})."
                            ),
                        )
                        created_count += 1
                        continue

                    old_snapshot = self._embedding_snapshot(old)
                    same = (
                        old["vector"] == item["vector"]
                        and old["vector_dimension"] == item["vector_dimension"]
                        and old["input_hash"] == item["input_hash"]
                    )
                    if same:
                        unchanged_count += 1
                        continue

                    changed = [
                        key for key, old_value, new_value in (
                            ("vector_dimension", old_snapshot["vector_dimension"], new_values["vector_dimension"]),
                            ("input_hash", old_snapshot["input_hash"], new_values["input_hash"]),
                            ("vector_sha256", old_snapshot["vector_sha256"], new_values["vector_sha256"]),
                        ) if old_value != new_value
                    ]
                    conn.execute(
                        """UPDATE chunk_embeddings SET vector = ?, vector_dimension = ?,
                               input_hash = ?, created_at = ?
                           WHERE chunk_id = ? AND embedding_model = ? AND task_type = ?""",
                        (
                            item["vector"], item["vector_dimension"], item["input_hash"], now,
                            item["chunk_id"], item["embedding_model"], item["task_type"],
                        ),
                    )
                    write_audit_log(
                        conn,
                        actor_id=actor.actor_id,
                        actor_name=actor.name,
                        actor_type=actor.actor_type,
                        action="UPDATE",
                        entity_type="chunk_embeddings",
                        entity_id=entity_id,
                        document_id=conn.execute(
                            """SELECT dh.document_id FROM document_subheadings ds
                               JOIN document_headings dh ON dh.document_heading_id = ds.document_heading_id
                               JOIN chunks c ON c.document_subheading_id = ds.document_subheading_id
                               WHERE c.chunk_id = ?""",
                            (item["chunk_id"],),
                        ).fetchone()["document_id"],
                        batch_id=batch_id,
                        changed_fields=changed,
                        old_values={key: old_snapshot[key] for key in changed},
                        new_values={key: new_values[key] for key in changed},
                        description=(
                            f"Memperbarui embedding model {item['embedding_model']} "
                            f"untuk chunk {item['chunk_id']}."
                        ),
                    )
                    updated_count += 1

        return {
            "created": created_count,
            "updated": updated_count,
            "unchanged": unchanged_count,
            "total": len(prepared),
        }

    def save_chunk_embedding(
        self,
        chunk_id: str,
        embedding_model: str,
        vector: Iterable[float],
        *,
        actor: AuditActor,
        task_type: str = "",
        input_hash: str | None = None,
        batch_id: str | None = None,
    ) -> dict[str, Any]:
        """Convenience wrapper untuk menyimpan satu embedding."""
        return self.save_chunk_embeddings(
            [{
                "chunk_id": chunk_id,
                "embedding_model": embedding_model,
                "task_type": task_type,
                "vector": vector,
                "input_hash": input_hash,
            }],
            actor=actor,
            batch_id=batch_id,
        )

    def get_chunk_embeddings(self, chunk_id: str) -> list[dict[str, Any]]:
        """Ambil metadata embedding beserta vector yang sudah didekode."""
        with self._connection() as conn:
            rows = conn.execute(
                """SELECT * FROM chunk_embeddings WHERE chunk_id = ?
                   ORDER BY embedding_model, task_type""",
                (chunk_id,),
            ).fetchall()
        results = []
        for row in rows:
            item = {
                "chunk_id": row["chunk_id"],
                "embedding_model": row["embedding_model"],
                "task_type": row["task_type"],
                "vector_dimension": row["vector_dimension"],
                "input_hash": row["input_hash"],
                "created_at": row["created_at"],
                "vector": self._unpack_vector(row["vector"], row["vector_dimension"]),
            }
            results.append(item)
        return results

    def delete_chunk_embedding(
        self,
        chunk_id: str,
        embedding_model: str,
        *,
        actor: AuditActor,
        task_type: str = "",
        batch_id: str | None = None,
    ) -> dict[str, Any]:
        """Hapus satu vector embedding dengan catatan audit."""
        self._validate_actor(actor)
        with self._connection() as conn:
            with transaction(conn):
                row = conn.execute(
                    """SELECT ce.*, dh.document_id
                       FROM chunk_embeddings ce
                       JOIN chunks c ON c.chunk_id = ce.chunk_id
                       JOIN document_subheadings ds ON ds.document_subheading_id = c.document_subheading_id
                       JOIN document_headings dh ON dh.document_heading_id = ds.document_heading_id
                       WHERE ce.chunk_id = ? AND ce.embedding_model = ? AND ce.task_type = ?""",
                    (chunk_id, embedding_model, task_type),
                ).fetchone()
                if row is None:
                    raise LookupError("Embedding tidak ditemukan.")
                snapshot = self._embedding_snapshot(row)
                entity_id = self._embedding_entity_id(chunk_id, embedding_model, task_type)
                write_audit_log(
                    conn,
                    actor_id=actor.actor_id,
                    actor_name=actor.name,
                    actor_type=actor.actor_type,
                    action="DELETE",
                    entity_type="chunk_embeddings",
                    entity_id=entity_id,
                    document_id=row["document_id"],
                    batch_id=batch_id,
                    changed_fields=list(snapshot),
                    old_values=snapshot,
                    new_values={},
                    description=f"Menghapus embedding model {embedding_model} untuk chunk {chunk_id}.",
                )
                conn.execute(
                    """DELETE FROM chunk_embeddings
                       WHERE chunk_id = ? AND embedding_model = ? AND task_type = ?""",
                    (chunk_id, embedding_model, task_type),
                )
        return {"deleted": True, "chunk_id": chunk_id, "embedding_model": embedding_model, "task_type": task_type}

    def delete_chunk(
        self,
        chunk_id: str,
        *,
        actor: AuditActor,
        batch_id: str | None = None,
    ) -> dict[str, Any]:
        """Hapus satu chunk dan seluruh embedding turunannya secara ter-audit."""
        self._validate_actor(actor)
        with self._connection() as conn:
            with transaction(conn):
                row = conn.execute(
                    """SELECT c.*, dh.document_id, s.subheading_text
                       FROM chunks c
                       JOIN document_subheadings ds ON ds.document_subheading_id = c.document_subheading_id
                       JOIN document_headings dh ON dh.document_heading_id = ds.document_heading_id
                       JOIN subheadings s ON s.subheading_id = ds.subheading_id
                       WHERE c.chunk_id = ?""",
                    (chunk_id,),
                ).fetchone()
                if row is None:
                    raise LookupError(f"Chunk tidak ditemukan: {chunk_id}")
                embeddings = conn.execute(
                    "SELECT * FROM chunk_embeddings WHERE chunk_id = ?", (chunk_id,)
                ).fetchall()
                for embedding in embeddings:
                    snapshot = self._embedding_snapshot(embedding)
                    entity_id = self._embedding_entity_id(
                        chunk_id, embedding["embedding_model"], embedding["task_type"]
                    )
                    write_audit_log(
                        conn,
                        actor_id=actor.actor_id,
                        actor_name=actor.name,
                        actor_type=actor.actor_type,
                        action="DELETE",
                        entity_type="chunk_embeddings",
                        entity_id=entity_id,
                        document_id=row["document_id"],
                        batch_id=batch_id,
                        changed_fields=list(snapshot),
                        old_values=snapshot,
                        new_values={},
                        description=f"Menghapus embedding turunan dari chunk {chunk_id}.",
                    )
                snapshot = self._chunk_snapshot(row)
                write_audit_log(
                    conn,
                    actor_id=actor.actor_id,
                    actor_name=actor.name,
                    actor_type=actor.actor_type,
                    action="DELETE",
                    entity_type="chunks",
                    entity_id=chunk_id,
                    document_id=row["document_id"],
                    batch_id=batch_id,
                    changed_fields=list(snapshot),
                    old_values=snapshot,
                    new_values={},
                    description=(
                        f"Menghapus chunk {row['chunk_index']} dari Subheading "
                        f"'{row['subheading_text']}' pada dokumen {row['document_id']}."
                    ),
                )
                conn.execute("DELETE FROM chunks WHERE chunk_id = ?", (chunk_id,))
        return {"deleted": True, "chunk_id": chunk_id, "deleted_embeddings": len(embeddings)}

    def list_audit_logs(
        self,
        *,
        document_id: str | None = None,
        actor_id: str | int | None = None,
        entity_type: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        """Mengambil log terbaru; JSON audit diubah kembali menjadi dict/list."""
        if limit < 1 or offset < 0:
            raise ValueError("limit minimal 1 dan offset tidak boleh negatif.")
        clauses: list[str] = []
        params: list[Any] = []
        if document_id is not None:
            clauses.append("document_id = ?")
            params.append(document_id)
        if actor_id is not None:
            clauses.append("actor_id = ?")
            params.append(str(actor_id))
        if entity_type is not None:
            clauses.append("entity_type = ?")
            params.append(entity_type)
        query = "SELECT * FROM audit_logs"
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        query += " ORDER BY audit_id DESC LIMIT ? OFFSET ?"
        params.extend([limit, offset])
        with self._connection() as conn:
            rows = conn.execute(query, params).fetchall()
        results: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            for field in ("changed_fields", "old_values", "new_values"):
                try:
                    item[field] = json.loads(item[field])
                except (TypeError, json.JSONDecodeError):
                    pass
            results.append(item)
        return results


__all__ = ["AuditActor", "KnowledgeBaseRepository"]

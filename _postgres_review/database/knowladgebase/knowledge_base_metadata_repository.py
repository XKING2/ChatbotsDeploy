"""Repository Alias serta embedding Heading/Subheading/Alias untuk schema v2."""
from __future__ import annotations

import hashlib
import math
import sqlite3
import struct
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterable, Iterator

from .knowledge_base_db import DB_PATH, connect, transaction, utc_now, write_audit_log
from .knowledge_base_repository import AuditActor
from .metadata_embedding_utils import (
    invalidate_alias_metadata_embedding,
    invalidate_heading_metadata_embeddings,
)


ENTITY_SPECS = {
    "HEADING": {
        "master_table": "headings",
        "id_column": "heading_id",
        "embedding_table": "heading_embeddings",
        "text_column": "heading_text",
    },
    "SUBHEADING": {
        "master_table": "subheadings",
        "id_column": "subheading_id",
        "embedding_table": "subheading_embeddings",
        "text_column": "subheading_text",
    },
    "ALIAS": {
        "master_table": "aliases",
        "id_column": "alias_id",
        "embedding_table": "alias_embeddings",
        "text_column": "alias_text",
    },
}


class KnowledgeBaseMetadataRepository:
    """Menyimpan alias dan vector metadata dengan audit serta invalidasi hash."""

    def __init__(self, db_path: str | Path | None = None):
        self.db_path = Path(db_path or DB_PATH).expanduser()

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        conn = connect(self.db_path)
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
    def _normalize(value: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("Teks alias tidak boleh kosong.")
        return " ".join(value.split()).casefold()

    @staticmethod
    def _snapshot_alias(row: sqlite3.Row | dict[str, Any]) -> dict[str, Any]:
        keys = (
            "alias_id", "alias_scope", "heading_id", "subheading_id",
            "alias_text", "normalized_text", "embedding_input_hash",
            "created_at", "updated_at",
        )
        return {key: row[key] for key in keys}

    @staticmethod
    def _pack_vector(vector: Iterable[float]) -> tuple[bytes, int]:
        values = [float(value) for value in vector]
        if not values:
            raise ValueError("Vector embedding tidak boleh kosong.")
        if not all(math.isfinite(value) for value in values):
            raise ValueError("Vector embedding mengandung NaN atau infinity.")
        try:
            return struct.pack(f"<{len(values)}f", *values), len(values)
        except (OverflowError, struct.error) as error:
            raise ValueError(f"Vector tidak valid: {error}") from error

    @staticmethod
    def _unpack_vector(blob: bytes, dimension: int) -> list[float]:
        if dimension < 1 or len(blob) != dimension * 4:
            raise ValueError("BLOB vector tidak cocok dengan vector_dimension.")
        return list(struct.unpack(f"<{dimension}f", blob))

    @staticmethod
    def _vector_snapshot(row: sqlite3.Row, entity_id: str, id_column: str) -> dict[str, Any]:
        return {
            id_column: entity_id,
            "embedding_model": row["embedding_model"],
            "task_type": row["task_type"],
            "vector_dimension": row["vector_dimension"],
            "input_hash": row["input_hash"],
            "vector_sha256": hashlib.sha256(row["vector"]).hexdigest(),
            "created_at": row["created_at"],
        }

    def _audit_embedding_delete(
        self,
        conn: sqlite3.Connection,
        entity_type: str,
        entity_id: str,
        row: sqlite3.Row,
        *,
        actor: AuditActor,
        batch_id: str | None,
        reason: str,
    ) -> None:
        spec = ENTITY_SPECS[entity_type]
        snapshot = self._vector_snapshot(row, entity_id, spec["id_column"])
        write_audit_log(
            conn,
            actor_id=actor.actor_id,
            actor_name=actor.name,
            actor_type=actor.actor_type,
            action="DELETE",
            entity_type=spec["embedding_table"],
            entity_id=f"{entity_id}::{row['embedding_model']}::{row['task_type']}",
            batch_id=batch_id,
            changed_fields=list(snapshot),
            old_values=snapshot,
            new_values={},
            description=reason,
        )

    def _invalidate_entity_embeddings(
        self,
        conn: sqlite3.Connection,
        entity_type: str,
        entity_id: str,
        *,
        actor: AuditActor,
        batch_id: str | None = None,
        reason: str = "Input embedding metadata berubah.",
    ) -> int:
        spec = ENTITY_SPECS[entity_type]
        table, id_column = spec["embedding_table"], spec["id_column"]
        rows = conn.execute(
            f"SELECT * FROM {table} WHERE {id_column} = ?", (entity_id,)
        ).fetchall()
        for row in rows:
            self._audit_embedding_delete(
                conn, entity_type, entity_id, row,
                actor=actor, batch_id=batch_id, reason=reason,
            )
        conn.execute(f"DELETE FROM {table} WHERE {id_column} = ?", (entity_id,))
        conn.execute(
            f"UPDATE {spec['master_table']} SET embedding_input_hash = NULL, updated_at = ? WHERE {id_column} = ?",
            (utc_now(), entity_id),
        )
        return len(rows)

    def create_alias(
        self,
        alias_text: str,
        *,
        alias_scope: str,
        heading_id: str,
        actor: AuditActor,
        subheading_id: str | None = None,
        alias_id: str | None = None,
        batch_id: str | None = None,
    ) -> dict[str, Any]:
        """Buat alias untuk satu master Heading atau Subheading."""
        self._validate_actor(actor)
        clean_text = " ".join(alias_text.split()) if isinstance(alias_text, str) else ""
        normalized = self._normalize(clean_text)
        scope = alias_scope.upper().strip()
        if scope not in {"HEADING", "SUBHEADING"}:
            raise ValueError("alias_scope harus HEADING atau SUBHEADING.")
        if not heading_id:
            raise ValueError("heading_id wajib diisi.")
        if scope == "HEADING" and subheading_id is not None:
            raise ValueError("Alias HEADING tidak boleh memiliki subheading_id.")
        if scope == "SUBHEADING" and not subheading_id:
            raise ValueError("Alias SUBHEADING wajib memiliki subheading_id.")

        new_id = alias_id or f"ALS-{uuid.uuid4().hex}"
        now = utc_now()
        with self._connection() as conn:
            with transaction(conn):
                if conn.execute("SELECT 1 FROM headings WHERE heading_id=?", (heading_id,)).fetchone() is None:
                    raise LookupError(f"Heading tidak ditemukan: {heading_id}")
                if scope == "SUBHEADING":
                    parent = conn.execute(
                        "SELECT 1 FROM subheadings WHERE subheading_id=? AND heading_id=?",
                        (subheading_id, heading_id),
                    ).fetchone()
                    if parent is None:
                        raise LookupError("Subheading tidak ditemukan di bawah Heading yang diberikan.")

                conn.execute(
                    """INSERT INTO aliases (
                        alias_id, alias_scope, heading_id, subheading_id,
                        alias_text, normalized_text, embedding_input_hash,
                        created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, NULL, ?, ?)""",
                    (new_id, scope, heading_id, subheading_id, clean_text, normalized, now, now),
                )
                row = conn.execute("SELECT * FROM aliases WHERE alias_id=?", (new_id,)).fetchone()
                snapshot = self._snapshot_alias(row)
                write_audit_log(
                    conn,
                    actor_id=actor.actor_id, actor_name=actor.name, actor_type=actor.actor_type,
                    action="CREATE", entity_type="aliases", entity_id=new_id,
                    batch_id=batch_id,
                    changed_fields=list(snapshot), old_values={}, new_values=snapshot,
                    description=f"Membuat alias '{clean_text}' dengan scope {scope}.",
                )
                # Teks embedding Heading lama memuat daftar alias Heading, maka invalidasi.
                if scope == "HEADING":
                    invalidate_heading_metadata_embeddings(
                        conn, heading_id, actor=actor, batch_id=batch_id,
                        include_children=False,
                    )
        return snapshot

    def list_aliases(
        self,
        *,
        heading_id: str | None = None,
        subheading_id: str | None = None,
        alias_scope: str | None = None,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if heading_id is not None:
            clauses.append("heading_id = ?")
            params.append(heading_id)
        if subheading_id is not None:
            clauses.append("subheading_id = ?")
            params.append(subheading_id)
        if alias_scope is not None:
            scope = alias_scope.upper().strip()
            if scope not in {"HEADING", "SUBHEADING"}:
                raise ValueError("alias_scope harus HEADING atau SUBHEADING.")
            clauses.append("alias_scope = ?")
            params.append(scope)
        query = "SELECT * FROM aliases"
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        query += " ORDER BY alias_scope, alias_text COLLATE NOCASE"
        with self._connection() as conn:
            return [dict(row) for row in conn.execute(query, params).fetchall()]

    def update_alias(
        self,
        alias_id: str,
        new_text: str,
        *,
        actor: AuditActor,
        batch_id: str | None = None,
    ) -> dict[str, Any]:
        """Ubah teks alias; vector alias dan Heading terkait diinvalidasi."""
        self._validate_actor(actor)
        clean_text = " ".join(new_text.split()) if isinstance(new_text, str) else ""
        normalized = self._normalize(clean_text)
        with self._connection() as conn:
            with transaction(conn):
                current = conn.execute("SELECT * FROM aliases WHERE alias_id=?", (alias_id,)).fetchone()
                if current is None:
                    raise LookupError(f"Alias tidak ditemukan: {alias_id}")
                old = self._snapshot_alias(current)
                if old["alias_text"] == clean_text:
                    return old
                invalidate_alias_metadata_embedding(
                    conn, alias_id, actor=actor, batch_id=batch_id
                )
                conn.execute(
                    "UPDATE aliases SET alias_text=?, normalized_text=?, updated_at=? WHERE alias_id=?",
                    (clean_text, normalized, utc_now(), alias_id),
                )
                updated = conn.execute("SELECT * FROM aliases WHERE alias_id=?", (alias_id,)).fetchone()
                new = self._snapshot_alias(updated)
                changed = [key for key in ("alias_text", "normalized_text") if old[key] != new[key]]
                write_audit_log(
                    conn,
                    actor_id=actor.actor_id, actor_name=actor.name, actor_type=actor.actor_type,
                    action="UPDATE", entity_type="aliases", entity_id=alias_id,
                    batch_id=batch_id, changed_fields=changed,
                    old_values={key: old[key] for key in changed},
                    new_values={key: new[key] for key in changed},
                    description=f"Mengubah alias '{old['alias_text']}' menjadi '{clean_text}'.",
                )
        return new

    def delete_alias(
        self,
        alias_id: str,
        *,
        actor: AuditActor,
        batch_id: str | None = None,
    ) -> dict[str, Any]:
        self._validate_actor(actor)
        with self._connection() as conn:
            with transaction(conn):
                row = conn.execute("SELECT * FROM aliases WHERE alias_id=?", (alias_id,)).fetchone()
                if row is None:
                    raise LookupError(f"Alias tidak ditemukan: {alias_id}")
                snapshot = self._snapshot_alias(row)
                invalidate_alias_metadata_embedding(
                    conn, alias_id, actor=actor, batch_id=batch_id
                )
                write_audit_log(
                    conn,
                    actor_id=actor.actor_id, actor_name=actor.name, actor_type=actor.actor_type,
                    action="DELETE", entity_type="aliases", entity_id=alias_id,
                    document_id=None, batch_id=batch_id,
                    changed_fields=list(snapshot), old_values=snapshot, new_values={},
                    description=f"Menghapus alias '{snapshot['alias_text']}'.",
                )
                conn.execute("DELETE FROM aliases WHERE alias_id=?", (alias_id,))
        return {"deleted": True, "alias_id": alias_id}

    def save_metadata_embedding(
        self,
        entity_type: str,
        entity_id: str,
        embedding_model: str,
        vector: Iterable[float],
        *,
        input_text: str,
        actor: AuditActor,
        task_type: str = "",
        batch_id: str | None = None,
    ) -> dict[str, Any]:
        """Simpan vector metadata; hash input menjadi penanda versi representasi teks.

        Jika input_text berubah, seluruh vector model lama untuk entity tersebut
        dihapus dan diaudit sebelum vector baru disimpan.
        """
        self._validate_actor(actor)
        kind = entity_type.upper().strip()
        if kind not in ENTITY_SPECS:
            raise ValueError("entity_type harus HEADING, SUBHEADING, atau ALIAS.")
        if not isinstance(entity_id, str) or not entity_id.strip():
            raise ValueError("entity_id wajib diisi.")
        if not isinstance(embedding_model, str) or not embedding_model.strip():
            raise ValueError("embedding_model wajib diisi.")
        if not isinstance(input_text, str) or not input_text.strip():
            raise ValueError("input_text wajib diisi agar hash dapat diverifikasi.")

        blob, dimension = self._pack_vector(vector)
        input_hash = hashlib.sha256(input_text.encode("utf-8")).hexdigest()
        spec = ENTITY_SPECS[kind]
        table, id_col, master = spec["embedding_table"], spec["id_column"], spec["master_table"]
        now = utc_now()

        with self._connection() as conn:
            with transaction(conn):
                current = conn.execute(
                    f"SELECT * FROM {master} WHERE {id_col}=?", (entity_id,)
                ).fetchone()
                if current is None:
                    raise LookupError(f"{kind} tidak ditemukan: {entity_id}")

                previous_hash = current["embedding_input_hash"]
                if previous_hash != input_hash:
                    old_vectors = conn.execute(
                        f"SELECT * FROM {table} WHERE {id_col}=?", (entity_id,)
                    ).fetchall()
                    for old_vector in old_vectors:
                        self._audit_embedding_delete(
                            conn, kind, entity_id, old_vector,
                            actor=actor, batch_id=batch_id,
                            reason=f"Mengganti embedding {kind.lower()} karena input_text berubah.",
                        )
                    if old_vectors:
                        conn.execute(f"DELETE FROM {table} WHERE {id_col}=?", (entity_id,))
                    conn.execute(
                        f"UPDATE {master} SET embedding_input_hash=?, updated_at=? WHERE {id_col}=?",
                        (input_hash, now, entity_id),
                    )
                    write_audit_log(
                        conn,
                        actor_id=actor.actor_id, actor_name=actor.name, actor_type=actor.actor_type,
                        action="UPDATE", entity_type=master, entity_id=entity_id,
                        batch_id=batch_id,
                        changed_fields=["embedding_input_hash"],
                        old_values={"embedding_input_hash": previous_hash},
                        new_values={"embedding_input_hash": input_hash},
                        description=f"Memperbarui hash teks input embedding untuk {kind.lower()} {entity_id}.",
                    )

                old = conn.execute(
                    f"SELECT * FROM {table} WHERE {id_col}=? AND embedding_model=? AND task_type=?",
                    (entity_id, embedding_model.strip(), task_type.strip()),
                ).fetchone()
                if old is not None and old["input_hash"] == input_hash and old["vector"] == blob:
                    return {
                        "status": "unchanged", "entity_type": kind,
                        "entity_id": entity_id, "embedding_model": embedding_model,
                        "task_type": task_type, "input_hash": input_hash,
                        "vector_dimension": dimension,
                    }

                if old is None:
                    action = "CREATE"
                    old_snapshot = {}
                else:
                    action = "UPDATE"
                    old_snapshot = self._vector_snapshot(old, entity_id, id_col)
                conn.execute(
                    f"""INSERT INTO {table} (
                        {id_col}, embedding_model, task_type, vector,
                        vector_dimension, input_hash, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT({id_col}, embedding_model, task_type) DO UPDATE SET
                        vector=excluded.vector,
                        vector_dimension=excluded.vector_dimension,
                        input_hash=excluded.input_hash,
                        created_at=excluded.created_at""",
                    (entity_id, embedding_model.strip(), task_type.strip(), blob, dimension, input_hash, now),
                )
                new_snapshot = {
                    id_col: entity_id,
                    "embedding_model": embedding_model.strip(),
                    "task_type": task_type.strip(),
                    "vector_dimension": dimension,
                    "input_hash": input_hash,
                    "vector_sha256": hashlib.sha256(blob).hexdigest(),
                    "created_at": now,
                }
                changed_fields = list(new_snapshot) if action == "CREATE" else [
                    key for key in new_snapshot if old_snapshot.get(key) != new_snapshot[key]
                ]
                write_audit_log(
                    conn,
                    actor_id=actor.actor_id, actor_name=actor.name, actor_type=actor.actor_type,
                    action=action, entity_type=table,
                    entity_id=f"{entity_id}::{embedding_model.strip()}::{task_type.strip()}",
                    batch_id=batch_id, changed_fields=changed_fields,
                    old_values=old_snapshot,
                    new_values=new_snapshot,
                    description=f"Menyimpan embedding {kind.lower()} {entity_id} menggunakan model {embedding_model}.",
                )

        return {
            "status": "created" if old is None else "updated",
            "entity_type": kind,
            "entity_id": entity_id,
            "embedding_model": embedding_model.strip(),
            "task_type": task_type.strip(),
            "input_hash": input_hash,
            "vector_dimension": dimension,
        }

    def get_metadata_embeddings(self, entity_type: str, entity_id: str) -> list[dict[str, Any]]:
        """Ambil hanya vector yang input_hash-nya cocok dengan versi input entity."""
        kind = entity_type.upper().strip()
        if kind not in ENTITY_SPECS:
            raise ValueError("entity_type harus HEADING, SUBHEADING, atau ALIAS.")
        spec = ENTITY_SPECS[kind]
        with self._connection() as conn:
            parent = conn.execute(
                f"SELECT embedding_input_hash FROM {spec['master_table']} WHERE {spec['id_column']}=?",
                (entity_id,),
            ).fetchone()
            if parent is None:
                raise LookupError(f"{kind} tidak ditemukan: {entity_id}")
            if not parent["embedding_input_hash"]:
                return []
            rows = conn.execute(
                f"SELECT * FROM {spec['embedding_table']} WHERE {spec['id_column']}=? ORDER BY embedding_model, task_type",
                (entity_id,),
            ).fetchall()
            return [
                {
                    spec["id_column"]: entity_id,
                    "embedding_model": row["embedding_model"],
                    "task_type": row["task_type"],
                    "vector_dimension": row["vector_dimension"],
                    "input_hash": row["input_hash"],
                    "created_at": row["created_at"],
                    "vector": self._unpack_vector(row["vector"], row["vector_dimension"]),
                }
                for row in rows
                if row["input_hash"] == parent["embedding_input_hash"]
            ]

    def list_audit_logs(
        self,
        *,
        entity_type: str | None = None,
        entity_id: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        if limit < 1:
            raise ValueError("limit minimal 1.")
        clauses, params = [], []
        if entity_type:
            clauses.append("entity_type=?")
            params.append(entity_type)
        if entity_id:
            clauses.append("entity_id=?")
            params.append(entity_id)
        query = "SELECT * FROM audit_logs"
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        query += " ORDER BY audit_id DESC LIMIT ?"
        params.append(limit)
        with self._connection() as conn:
            rows = conn.execute(query, params).fetchall()
        import json
        result = []
        for row in rows:
            item = dict(row)
            for name in ("changed_fields", "old_values", "new_values"):
                item[name] = json.loads(item[name])
            result.append(item)
        return result

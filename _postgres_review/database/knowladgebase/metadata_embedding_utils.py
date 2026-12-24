"""Helper invalidasi embedding metadata saat label/alias berubah."""
from __future__ import annotations

import hashlib
import sqlite3
from typing import Any

from .knowledge_base_db import utc_now, write_audit_log


EMBEDDING_SPECS = {
    "HEADING": ("heading_embeddings", "heading_id", "headings"),
    "SUBHEADING": ("subheading_embeddings", "subheading_id", "subheadings"),
    "ALIAS": ("alias_embeddings", "alias_id", "aliases"),
}


def _invalidate_one(
    conn: sqlite3.Connection,
    entity_type: str,
    entity_id: str,
    *,
    actor: Any,
    batch_id: str | None = None,
) -> int:
    """Hapus seluruh vector untuk satu entity dan catat setiap penghapusan."""
    table, id_column, master_table = EMBEDDING_SPECS[entity_type]
    rows = conn.execute(
        f"SELECT * FROM {table} WHERE {id_column} = ?", (entity_id,)
    ).fetchall()
    deleted = 0
    for row in rows:
        vector_hash = hashlib.sha256(row["vector"]).hexdigest()
        model = row["embedding_model"]
        task = row["task_type"]
        audit_id = f"{entity_id}::{model}::{task}"
        snapshot = {
            id_column: entity_id,
            "embedding_model": model,
            "task_type": task,
            "vector_dimension": row["vector_dimension"],
            "input_hash": row["input_hash"],
            "vector_sha256": vector_hash,
            "created_at": row["created_at"],
        }
        write_audit_log(
            conn,
            actor_id=actor.actor_id,
            actor_name=actor.name,
            actor_type=actor.actor_type,
            action="DELETE",
            entity_type=table,
            entity_id=audit_id,
            batch_id=batch_id,
            changed_fields=list(snapshot),
            old_values=snapshot,
            new_values={},
            description=(
                f"Menginvalidasi embedding {entity_type.lower()} {entity_id} "
                f"karena teks sumber/relasi metadata berubah."
            ),
        )
        conn.execute(
            f"DELETE FROM {table} WHERE {id_column} = ? AND embedding_model = ? AND task_type = ?",
            (entity_id, model, task),
        )
        deleted += 1

    conn.execute(
        f"UPDATE {master_table} SET embedding_input_hash = NULL, updated_at = ? WHERE {id_column} = ?",
        (utc_now(), entity_id),
    )
    return deleted


def invalidate_heading_metadata_embeddings(
    conn: sqlite3.Connection,
    heading_id: str,
    *,
    actor: Any,
    batch_id: str | None = None,
    include_children: bool = True,
) -> dict[str, int]:
    """Invalidasi embedding Heading dan, bila perlu, seluruh metadata turunannya."""
    counts = {"heading": 0, "subheading": 0, "alias": 0}
    counts["heading"] += _invalidate_one(
        conn, "HEADING", heading_id, actor=actor, batch_id=batch_id
    )
    if include_children:
        sub_ids = [
            row[0] for row in conn.execute(
                "SELECT subheading_id FROM subheadings WHERE heading_id = ?",
                (heading_id,),
            ).fetchall()
        ]
        alias_ids = [
            row[0] for row in conn.execute(
                "SELECT alias_id FROM aliases WHERE heading_id = ?",
                (heading_id,),
            ).fetchall()
        ]
        for sub_id in sub_ids:
            counts["subheading"] += _invalidate_one(
                conn, "SUBHEADING", sub_id, actor=actor, batch_id=batch_id
            )
        for alias_id in alias_ids:
            counts["alias"] += _invalidate_one(
                conn, "ALIAS", alias_id, actor=actor, batch_id=batch_id
            )
    return counts


def invalidate_subheading_metadata_embeddings(
    conn: sqlite3.Connection,
    subheading_id: str,
    *,
    actor: Any,
    batch_id: str | None = None,
    invalidate_parent_heading: bool = True,
) -> dict[str, int]:
    """Invalidasi embedding Subheading, alias turunannya, dan Heading induk."""
    counts = {"heading": 0, "subheading": 0, "alias": 0}
    row = conn.execute(
        "SELECT heading_id FROM subheadings WHERE subheading_id = ?",
        (subheading_id,),
    ).fetchone()
    if row is None:
        return counts
    heading_id = row[0]
    counts["subheading"] += _invalidate_one(
        conn, "SUBHEADING", subheading_id, actor=actor, batch_id=batch_id
    )
    alias_ids = [
        item[0] for item in conn.execute(
            "SELECT alias_id FROM aliases WHERE subheading_id = ?",
            (subheading_id,),
        ).fetchall()
    ]
    for alias_id in alias_ids:
        counts["alias"] += _invalidate_one(
            conn, "ALIAS", alias_id, actor=actor, batch_id=batch_id
        )
    if invalidate_parent_heading:
        counts["heading"] += _invalidate_one(
            conn, "HEADING", heading_id, actor=actor, batch_id=batch_id
        )
    return counts


def invalidate_alias_metadata_embedding(
    conn: sqlite3.Connection,
    alias_id: str,
    *,
    actor: Any,
    batch_id: str | None = None,
) -> dict[str, int]:
    """Invalidasi vector alias dan Heading embedding jika alias Heading berubah."""
    row = conn.execute(
        "SELECT alias_scope, heading_id FROM aliases WHERE alias_id = ?",
        (alias_id,),
    ).fetchone()
    counts = {"heading": 0, "alias": 0}
    if row is None:
        return counts
    counts["alias"] = _invalidate_one(
        conn, "ALIAS", alias_id, actor=actor, batch_id=batch_id
    )
    if row["alias_scope"] == "HEADING":
        counts["heading"] = _invalidate_one(
            conn, "HEADING", row["heading_id"], actor=actor, batch_id=batch_id
        )
    return counts

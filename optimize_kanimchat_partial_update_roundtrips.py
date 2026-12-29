#!/usr/bin/env python3
# Optimize KanimChat partial-update DB round trips without changing KB data.
from __future__ import annotations

import argparse
import ast
import datetime as dt
import shutil
from pathlib import Path

METHOD_RESOLVE = r'''    def _resolve_master_ids(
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

'''

METHOD_REUSABLE = r'''    def _load_reusable_vectors(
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

'''

ALIAS_OLD = '''        # Sync aliases. Existing alias rows with the same normalized text are reused.
        for alias in plan["aliases"]:
            old = conn.execute(
                \"""SELECT * FROM aliases WHERE alias_scope=? AND heading_id=?
                   AND normalized_text=?\""",
                (alias["alias_scope"], alias["heading_id"], alias["normalized_text"]),
            ).fetchone()
            if alias["alias_scope"] == "SUBHEADING":
                old = conn.execute(
                    \"""SELECT * FROM aliases WHERE alias_scope='SUBHEADING'
                       AND subheading_id=? AND normalized_text=?\""",
                    (alias["subheading_id"], alias["normalized_text"]),
                ).fetchone()
            if old is None:
'''

ALIAS_NEW = '''        # Sync aliases with two batched lookups instead of two SELECTs per alias.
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
'''

META_OLD = '''        # Store all Heading/Subheading/Alias vectors; old vectors are invalidated by input hash.
        for item in plan["metadata_inputs"]:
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
'''

META_NEW = '''        # Reused vectors were checked against both master and vector hashes before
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
'''

CHUNK_OLD = '''            self._save_chunk_vector(
                conn,
                chunk_id=item["chunk_id"],
                input_hash=item["embedding_input_hash"],
                vector=item["vector"],
                embedding_model=embedding_model,
                actor=actor,
                document_id=document_id,
                batch_id=batch_id,
            )
'''

CHUNK_NEW = '''            if not item.get("_vector_reused"):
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
'''


def replace_method(source: str, start_marker: str, end_marker: str, replacement: str) -> str:
    start = source.find(start_marker)
    end = source.find(end_marker, start + len(start_marker))
    if start < 0 or end < 0:
        raise RuntimeError(f"Method markers not found: {start_marker.strip()}")
    return source[:start] + replacement + source[end:]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", default=".", help="Root folder proyek KanimChat")
    args = parser.parse_args()

    project = Path(args.project).expanduser().resolve()
    target = project / "database" / "knowladgebase" / "ingestion_service.py"
    print("KANIMCHAT — PARTIAL UPDATE DATABASE ROUND-TRIP OPTIMIZATION")
    print(f"Project: {project}")
    print(f"Target : {target}")

    if not target.is_file():
        print("[FAIL] database/knowladgebase/ingestion_service.py tidak ditemukan.")
        return 2

    source = target.read_text(encoding="utf-8-sig")
    already = (
        "Resolve master IDs and aliases using batched DB reads." in source
        and "Load existing vectors in batches and mark validated rows for write-skip." in source
        and "Sync aliases with two batched lookups" in source
        and "Do not read or write these unchanged records again." in source
        and 'if not item.get("_vector_reused"):' in source
    )
    if already:
        ast.parse(source, filename=str(target))
        print("[OK] Optimasi batch sudah terpasang.")
        print("[PASS] Syntax Python valid.")
        return 0

    if (
        "    def _resolve_master_ids(\n" not in source
        or "    def _prepare_aliases(\n" not in source
        or "    def _load_reusable_vectors(\n" not in source
        or "    def _create_missing_vectors(\n" not in source
        or ALIAS_OLD not in source
        or META_OLD not in source
        or CHUNK_OLD not in source
    ):
        print("[FAIL] Versi ingestion_service.py tidak cocok dengan patch ini.")
        print("[INFO] Tidak ada file yang diubah.")
        return 3

    try:
        updated = replace_method(
            source, "    def _resolve_master_ids(\n",
            "    def _prepare_aliases(\n", METHOD_RESOLVE
        )
        updated = replace_method(
            updated, "    def _load_reusable_vectors(\n",
            "    def _create_missing_vectors(\n", METHOD_REUSABLE
        )
        updated = updated.replace(ALIAS_OLD, ALIAS_NEW, 1)
        updated = updated.replace(META_OLD, META_NEW, 1)
        updated = updated.replace(CHUNK_OLD, CHUNK_NEW, 1)
        ast.parse(updated, filename=str(target))
    except Exception as exc:
        print(f"[FAIL] Pemeriksaan sebelum penulisan: {type(exc).__name__}: {exc}")
        print("[INFO] Tidak ada perubahan.")
        return 4

    backup_root = project.parent / (
        f"{project.name}_SafetyBackup_DBPerf_"
        f"{dt.datetime.now().strftime('%Y%m%d_%H%M%S')}"
    )
    backup_root.mkdir(parents=True, exist_ok=False)
    backup_file = backup_root / "database" / "knowladgebase" / target.name
    backup_file.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(target, backup_file)

    try:
        target.write_text(updated, encoding="utf-8")
        written = target.read_text(encoding="utf-8")
        ast.parse(written, filename=str(target))
        checks = [
            "Resolve master IDs and aliases using batched DB reads." in written,
            "Load existing vectors in batches and mark validated rows for write-skip." in written,
            "Sync aliases with two batched lookups" in written,
            "Do not read or write these unchanged records again." in written,
            'if not item.get("_vector_reused"):' in written,
        ]
        if not all(checks):
            raise RuntimeError("Pemeriksaan pasca-penulisan tidak lengkap.")
    except Exception as exc:
        shutil.copy2(backup_file, target)
        print(f"[FAIL] Post-write check: {type(exc).__name__}: {exc}")
        print("[INFO] File dipulihkan dari backup.")
        print(f"Backup: {backup_root}")
        return 5

    print("[PASS] Lookup Heading/Subheading/Alias dibatch.")
    print("[PASS] Reusable vectors dibaca secara batch per tabel.")
    print("[PASS] Vector tervalidasi dilewati saat transaksi; tidak dibaca ulang.")
    print("[PASS] Lookup alias saat sinkronisasi dibatch.")
    print("[PASS] Syntax Python valid.")
    print(f"Backup: {backup_root}")
    print("[INFO] Script patch tidak menjalankan query ke database.")
    print("[INFO] Tidak ada data, schema, atau embedding yang diubah.")
    print("Verifikasi: python -m py_compile .\\database\\knowladgebase\\ingestion_service.py")
    print("            git diff --check")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

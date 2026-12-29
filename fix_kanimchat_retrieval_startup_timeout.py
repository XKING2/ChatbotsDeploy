#!/usr/bin/env python
"""Safely optimize KanimChat PostgreSQL retrieval vector loading."""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

BRANCH_REQUIRED = "migration/supabase-postgres"
TARGET_RELATIVE = Path("retrival") / "sqlite_collections.py"
START_MARKER = "    def _read_vectors(\n"
END_MARKER = "    def get(self, *, include=None, limit: int | None = None, offset: int = 0, **_kwargs) -> dict:\n"

NEW_METHOD = """    def _read_vectors(
        self,
        conn,
        table: str,
        id_column: str,
        expected_hashes: dict[str, str | None],
        selected_model: str | None = None,
    ) -> dict[str, dict[str, Any]]:
        \"\"\"Load only active entity vectors in small batches.

        Restricting reads to active IDs avoids transferring unrelated model
        vectors and splits large remote Supabase reads into smaller statements.
        Hash checking and vector validation remain unchanged.
        \"\"\"
        if not expected_hashes or not selected_model:
            return {}

        entity_ids = [
            str(entity_id)
            for entity_id, expected_hash in expected_hashes.items()
            if expected_hash
        ]
        if not entity_ids:
            return {}

        batch_size = 200
        selected: dict[str, dict[str, Any]] = {}

        for start in range(0, len(entity_ids), batch_size):
            batch_ids = entity_ids[start:start + batch_size]
            placeholders = ",".join("?" for _ in batch_ids)
            rows = conn.execute(
                f\"\"\"SELECT {id_column} AS entity_id, embedding_model, task_type,
                           vector, vector_dimension, input_hash
                    FROM {table}
                    WHERE {id_column} IN ({placeholders})
                      AND task_type = ? AND embedding_model = ?\"\"\",
                [*batch_ids, self.task_type, selected_model],
            ).fetchall()

            for row in rows:
                entity_id = str(row["entity_id"])
                expected_hash = expected_hashes.get(entity_id)
                if not expected_hash or row["input_hash"] != expected_hash:
                    continue
                vector = _decode_vector(row["vector"], row["vector_dimension"])
                if vector is None:
                    continue
                selected[entity_id] = {
                    "vector": vector,
                    "embedding_model": str(row["embedding_model"]),
                    "input_hash": str(row["input_hash"]),
                }

        return selected

"""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", default=".", help="Root folder KanimChat")
    parser.add_argument("--allow-other-branch", action="store_true")
    args = parser.parse_args()

    project = Path(args.project).expanduser().resolve()
    target = project / TARGET_RELATIVE
    if not (project / ".git").exists() or not target.is_file():
        print("[FAIL] Folder harus root repository KanimChat dan file target harus ada.")
        return 2

    branch = subprocess.run(
        ["git", "branch", "--show-current"], cwd=project,
        capture_output=True, text=True, check=True
    ).stdout.strip()

    print("KANIMCHAT — RETRIEVAL STARTUP TIMEOUT OPTIMIZATION")
    print("Project:", project)
    print("Branch :", branch)
    if branch != BRANCH_REQUIRED and not args.allow_other_branch:
        print("[FAIL] Branch harus", BRANCH_REQUIRED)
        return 2

    source = target.read_text(encoding="utf-8-sig")
    if "batch_size = 200" in source and "WHERE {id_column} IN ({placeholders})" in source:
        compile(source, str(target), "exec")
        print("[PASS] Optimasi batch sudah terpasang; Python syntax valid.")
        return 0

    start = source.find(START_MARKER)
    end = source.find(END_MARKER, start + len(START_MARKER)) if start >= 0 else -1
    if start < 0 or end < 0:
        print("[FAIL] Struktur _read_vectors() tidak sesuai. Tidak ada file yang diubah.")
        return 3

    updated = source[:start] + NEW_METHOD + source[end:]
    try:
        compile(updated, str(target), "exec")
    except SyntaxError as exc:
        print("[FAIL] Patch menghasilkan syntax error:", exc)
        return 4

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_dir = project.parent / f"{project.name}_SafetyBackup_RetrievalTimeout_{timestamp}"
    backup_dir.mkdir(parents=True, exist_ok=False)
    shutil.copy2(target, backup_dir / "sqlite_collections.py")

    target.write_text(updated, encoding="utf-8", newline="\n")
    saved = target.read_text(encoding="utf-8")
    compile(saved, str(target), "exec")

    checks = {
        "active-ID filter": "WHERE {id_column} IN ({placeholders})",
        "200-ID batches": "batch_size = 200",
        "input hash validation": 'row["input_hash"] != expected_hash',
        "vector validation": '_decode_vector(row["vector"], row["vector_dimension"])',
    }
    failed = [label for label, fragment in checks.items() if fragment not in saved]
    if failed:
        print("[FAIL] Post-write checks failed:", ", ".join(failed))
        print("Backup:", backup_dir)
        return 5

    print("Backup:", backup_dir)
    for label in checks:
        print("[PASS]", label)
    print("[PASS] Python syntax valid.")
    print("[INFO] Tidak ada koneksi atau perubahan database yang dilakukan.")
    print("Next: restart Flask dan ulangi master verification.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except subprocess.CalledProcessError as exc:
        print("[FAIL] Git command gagal:", exc)
        raise SystemExit(10)

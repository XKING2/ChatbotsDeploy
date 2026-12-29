#!/usr/bin/env python3
# KanimChat retrieval startup optimization.
# Run from the repository root: python optimize_retrieval_vector_startup.py
# This script edits code only. It does not update or rebuild Supabase data.

from __future__ import annotations

import tempfile
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent

NEW_CHOOSE = "\n".join([
    "    def _choose_embedding_model(self, conn, specs) -> str | None:",
    "        # Choose one consistent model without downloading vector BLOBs twice.",
    "        # This stage checks entity IDs and input hashes only. The snapshot reader",
    "        # fetches the actual BLOB once and _decode_vector validates its contents.",
    "        try:",
    "            batch_size = int(os.getenv('RETRIEVAL_VECTOR_READ_BATCH_SIZE', '800'))",
    "        except (TypeError, ValueError):",
    "            batch_size = 800",
    "        batch_size = max(100, min(batch_size, 1000))",
    "",
    "        for model in self._model_candidates():",
    "            for table, id_column, expected_hashes in specs:",
    "                entity_ids = [",
    "                    str(entity_id)",
    "                    for entity_id, expected_hash in expected_hashes.items()",
    "                    if expected_hash",
    "                ]",
    "                for start in range(0, len(entity_ids), batch_size):",
    "                    batch_ids = entity_ids[start:start + batch_size]",
    "                    if not batch_ids:",
    "                        continue",
    "                    placeholders = ','.join('?' for _ in batch_ids)",
    "                    rows = conn.execute(",
    "                        f'''SELECT {id_column} AS entity_id, input_hash",
    "                            FROM {table}",
    "                            WHERE task_type = ? AND embedding_model = ?",
    "                              AND {id_column} IN ({placeholders})''',",
    "                        [self.task_type, model, *batch_ids],",
    "                    ).fetchall()",
    "                    for row in rows:",
    "                        entity_id = str(row['entity_id'])",
    "                        expected_hash = expected_hashes.get(entity_id)",
    "                        if expected_hash and row['input_hash'] == expected_hash:",
    "                            return model",
    "        return None",
    "",
])

def backup(path: Path, backup_root: Path) -> None:
    if path.exists():
        target = backup_root / path.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(path.read_bytes())

def patch_choose(source: str) -> str:
    start = source.find("    def _choose_embedding_model(self, conn, specs) -> str | None:")
    if start < 0:
        if "Choose one consistent model without downloading vector BLOBs twice." in source:
            print("[SKIP] Model selection already optimized.")
            return source
        raise RuntimeError("Method _choose_embedding_model was not found.")
    end = source.find("    def _load_snapshot(", start)
    if end < 0:
        raise RuntimeError("Could not find the end of _choose_embedding_model.")
    return source[:start] + NEW_CHOOSE + "\n\n" + source[end:]

def patch_batch(source: str) -> str:
    old = "        batch_size = 200\n        selected: dict[str, dict[str, Any]] = {}"
    new = "\n".join([
        "        try:",
        "            batch_size = int(os.getenv('RETRIEVAL_VECTOR_READ_BATCH_SIZE', '800'))",
        "        except (TypeError, ValueError):",
        "            batch_size = 800",
        "        # Keep bind counts below the traditional SQLite 999-parameter limit.",
        "        batch_size = max(100, min(batch_size, 1000))",
        "        selected: dict[str, dict[str, Any]] = {}",
    ])
    if new in source:
        print("[SKIP] Vector read batch size already configurable.")
        return source
    if old not in source:
        raise RuntimeError("Expected batch_size = 200 block not found.")
    return source.replace(old, new, 1)

def patch_profiler(source: str) -> str:
    old = "\n".join([
        "    optimized = (",
        '        "batch_size = 200" in source',
        '        and "WHERE {id_column} IN ({placeholders})" in source',
        "    )",
    ])
    new = "\n".join([
        "    optimized = (",
        '        "RETRIEVAL_VECTOR_READ_BATCH_SIZE" in source',
        '        and "SELECT {id_column} AS entity_id, input_hash" in source',
        '        and "WHERE {id_column} IN ({placeholders})" in source',
        "    )",
    ])
    if new in source:
        print("[SKIP] Profiler detector already updated.")
        return source
    if old not in source:
        raise RuntimeError("Profiler optimization detector block not found.")
    return source.replace(old, new, 1)

def main() -> int:
    retrieval_path = ROOT / "retrival" / "sqlite_collections.py"
    profiler_path = ROOT / "profile_kanimchat_retrieval_startup.py"
    env_path = ROOT / ".env.example"

    if not retrieval_path.exists():
        print("[FAIL] Run this script from the KanimChat repository root.")
        return 2

    backup_root = Path(tempfile.gettempdir()) / (
        "KanimChat_RetrievalStartupBackup_" + datetime.now().strftime("%Y%m%d_%H%M%S")
    )
    backup_root.mkdir(parents=True, exist_ok=True)

    try:
        original = retrieval_path.read_text(encoding="utf-8")
        updated = patch_choose(original)
        updated = patch_batch(updated)
        if updated != original:
            backup(retrieval_path, backup_root)
            retrieval_path.write_text(updated, encoding="utf-8", newline="\n")
            print("[OK] Updated retrival/sqlite_collections.py")

        if profiler_path.exists():
            original_profiler = profiler_path.read_text(encoding="utf-8")
            updated_profiler = patch_profiler(original_profiler)
            if updated_profiler != original_profiler:
                backup(profiler_path, backup_root)
                profiler_path.write_text(updated_profiler, encoding="utf-8", newline="\n")
                print("[OK] Updated profiler optimization detector")

        if env_path.exists():
            env_text = env_path.read_text(encoding="utf-8")
            if "RETRIEVAL_VECTOR_READ_BATCH_SIZE=" not in env_text:
                backup(env_path, backup_root)
                env_text = env_text.rstrip() + (
                    "\n\n# Retrieval vector read batch size (100-1000; default 800)\n"
                    "RETRIEVAL_VECTOR_READ_BATCH_SIZE=800\n"
                )
                env_path.write_text(env_text, encoding="utf-8", newline="\n")
                print("[OK] Added optional setting to .env.example")

    except Exception as exc:
        print(f"[FAIL] {type(exc).__name__}: {exc}")
        print("Backup directory:", backup_root)
        print("Inspect git diff before proceeding. No database data was changed.")
        return 1

    print("\n[OK] Retrieval startup optimization applied.")
    print("Backup directory:", backup_root)
    print("\nRun these checks:")
    print("  python -m py_compile retrival/sqlite_collections.py profile_kanimchat_retrieval_startup.py")
    print("  python profile_kanimchat_retrieval_startup.py")
    print("  python -m retrival.test_sqlite_collections")
    print("\nNo schema migration or embedding rebuild is required.")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())

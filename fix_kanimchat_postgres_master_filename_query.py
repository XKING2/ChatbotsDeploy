#!/usr/bin/env python3
"""Patch the PostgreSQL-incompatible master filename query safely."""
from __future__ import annotations

import argparse
import ast
import datetime as dt
import shutil
from pathlib import Path

NEW_BLOCK = r'''            # The database is required to contain exactly one ACTIVE master.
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
            return dict(row)'''


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", default=".", help="Root folder proyek KanimChat")
    args = parser.parse_args()

    project = Path(args.project).expanduser().resolve()
    target = project / "database" / "knowladgebase" / "single_master_service.py"
    print("KANIMCHAT — POSTGRES MASTER FILENAME QUERY FIX")
    print(f"Project: {project}")
    print(f"Target : {target}")

    if not target.is_file():
        print("[FAIL] File target tidak ditemukan.")
        return 2

    source = target.read_text(encoding="utf-8-sig")
    if NEW_BLOCK in source:
        ast.parse(source, filename=str(target))
        print("[OK] Patch sudah terpasang; tidak ada perubahan.")
        print("[PASS] Syntax Python valid.")
        return 0

    marker = "            rows = conn.execute(\n"
    start_search = source.index("def _master_document(")
    start = source.find(marker, start_search)
    if start < 0:
        print("[FAIL] Awal query lama tidak ditemukan. File tidak diubah.")
        return 3

    end_marker = "            return dict(rows[0])"
    end = source.find(end_marker, start)
    if end < 0:
        print("[FAIL] Akhir query lama tidak ditemukan. File tidak diubah.")
        return 3
    end += len(end_marker)
    old_segment = source[start:end]
    required = (
        "lower(replace(original_filename" in old_segment
        and "(self.master_filename,)" in old_segment
        and "return dict(rows[0])" in old_segment
    )
    if not required:
        print("[FAIL] Isi query tidak sesuai versi yang diharapkan. File tidak diubah.")
        return 3

    backup_root = project.parent / (
        f"{project.name}_SafetyBackup_MasterQuery_"
        f"{dt.datetime.now().strftime('%Y%m%d_%H%M%S')}"
    )
    backup_root.mkdir(parents=True, exist_ok=False)
    backup_file = backup_root / "database" / "knowladgebase" / target.name
    backup_file.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(target, backup_file)

    updated = source[:start] + NEW_BLOCK + source[end:]
    try:
        ast.parse(updated, filename=str(target))
        target.write_text(updated, encoding="utf-8")
        written = target.read_text(encoding="utf-8")
        ast.parse(written, filename=str(target))
        if NEW_BLOCK not in written:
            raise RuntimeError("Blok baru tidak ditemukan setelah penulisan.")
        if "lower(replace(original_filename" in written:
            raise RuntimeError("Ekspresi SQL lama masih ditemukan.")
    except Exception as exc:
        shutil.copy2(backup_file, target)
        print(f"[FAIL] Post-write check: {type(exc).__name__}: {exc}")
        print("[INFO] File dipulihkan dari backup.")
        return 5

    print("[PASS] Query dokumen induk diperbarui.")
    print("[PASS] Syntax Python valid.")
    print("[PASS] Pencarian nama file tidak lagi memakai placeholder di ekspresi backslash.")
    print(f"Backup: {backup_root}")
    print("[INFO] Tidak ada migrasi, rebuild embedding, atau perubahan database dijalankan.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

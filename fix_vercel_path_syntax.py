#!/usr/bin/env python3
"""Repair the malformed Windows-path check in KanimChat Vercel config files.

Run this file from the KanimChat project root after copying it there:
    python fix_vercel_path_syntax.py

It repairs config.py, vercel_preflight.py, and the patch-generator helper,
creates backups in the system temp directory, and validates Python syntax.
"""
from __future__ import annotations

import ast
import tempfile
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def repair(path: Path, kind: str, backup_dir: Path) -> bool:
    if not path.exists():
        print(f"[SKIP] {path.name} tidak ditemukan")
        return False

    original = path.read_text(encoding="utf-8")
    lines = original.splitlines(keepends=True)
    output: list[str] = []
    changed = False

    for line in lines:
        # Match the intended /tmp validation, including the malformed line
        # whose string literal ends with an unescaped backslash.
        if "replace(" in line and 'startswith("/tmp/")' in line and "DATA_DIR" in line:
            indent = line[: len(line) - len(line.lstrip())]
            if kind == "config":
                output.append(
                    f'{indent}_data_dir_posix = str(DATA_DIR).replace(chr(92), "/")\n'
                )
                output.append(
                    f'{indent}if IS_VERCEL and not _data_dir_posix.startswith("/tmp/"):\n'
                )
            elif kind == "patcher":
                if "IS_VERCEL" in line and "DATA_DIR" in line:
                    output.append(
                        f'{indent}if IS_VERCEL and not str(DATA_DIR).replace(chr(92), "/").startswith("/tmp/"):\n'
                    )
                else:
                    output.append(
                        f'{indent}if not str(config.DATA_DIR).replace(chr(92), "/").startswith("/tmp/"):\n'
                    )
            else:
                output.append(
                    f'{indent}data_dir_posix = str(config.DATA_DIR).replace(chr(92), "/")\n'
                )
                output.append(
                    f'{indent}if not data_dir_posix.startswith("/tmp/"):\n'
                )
            changed = True
        else:
            output.append(line)

    updated = "".join(output)
    if changed and updated != original:
        backup_dir.mkdir(parents=True, exist_ok=True)
        backup = backup_dir / path.name
        backup.write_text(original, encoding="utf-8", newline="\n")
        path.write_text(updated, encoding="utf-8", newline="\n")
        print(f"[OK] Diperbaiki: {path.name}")
    else:
        print(f"[INFO] Tidak ada baris rusak yang perlu diperbaiki: {path.name}")

    # Validate syntax whether changed or already fixed.
    ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    print(f"[OK] Sintaks valid: {path.name}")
    return changed


def main() -> int:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_dir = Path(tempfile.gettempdir()) / f"KanimChat_PreflightSyntaxBackup_{stamp}"
    try:
        repair(ROOT / "config.py", "config", backup_dir)
        repair(ROOT / "vercel_preflight.py", "preflight", backup_dir)
        repair(ROOT / "prepare_kanimchat_vercel.py", "patcher", backup_dir)
    except SyntaxError as error:
        print(f"[FAIL] Sintaks masih bermasalah: {error}")
        return 1
    except Exception as error:
        print(f"[FAIL] {type(error).__name__}: {error}")
        return 1

    print("\nPerbaikan selesai. Backup:", backup_dir)
    print("Lanjutkan: python -m py_compile config.py vercel_preflight.py prepare_kanimchat_vercel.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

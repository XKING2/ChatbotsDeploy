from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

OLD = '<script src="https://cdn.jsdelivr.net/npm/tus-js-client@4.3.1/lib.es5/browser/index.min.js" defer></script>'
NEW = '<script src="https://cdn.jsdelivr.net/npm/tus-js-client@4.3.1/dist/tus.min.js" defer></script>'


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Fix KanimChat browser TUS bundle so it exposes window.tus."
    )
    parser.add_argument("--project", default=".", help="KanimChat repository root")
    parser.add_argument("--allow-branch", action="store_true")
    args = parser.parse_args()

    root = Path(args.project).expanduser().resolve()
    if not (root / ".git").exists():
        print(f"ERROR: bukan root repository Git: {root}", file=sys.stderr)
        return 2

    try:
        branch = subprocess.check_output(
            ["git", "-C", str(root), "branch", "--show-current"],
            text=True,
            stderr=subprocess.STDOUT,
        ).strip()
    except Exception as exc:
        print(f"ERROR: gagal membaca branch Git: {exc}", file=sys.stderr)
        return 2

    if branch != "migration/supabase-postgres" and not args.allow_branch:
        print(
            f"ERROR: branch aktif '{branch}', seharusnya 'migration/supabase-postgres'.",
            file=sys.stderr,
        )
        return 2

    target = root / "templates" / "adminpage.html"
    if not target.is_file():
        print(f"ERROR: file tidak ditemukan: {target}", file=sys.stderr)
        return 2

    try:
        content = target.read_text(encoding="utf-8-sig")
    except UnicodeError as exc:
        print(f"ERROR: gagal membaca UTF-8 template: {exc}", file=sys.stderr)
        return 2

    if content.count(NEW) == 1 and OLD not in content:
        print("[INFO] Bundle UMD sudah terpasang; tidak ada perubahan diperlukan.")
        return 0

    if content.count(OLD) != 1:
        print(
            "ERROR: script src lama tidak ditemukan tepat satu kali. "
            "Patch dibatalkan agar tidak mengubah template yang berbeda.",
            file=sys.stderr,
        )
        return 2

    updated = content.replace(OLD, NEW, 1)
    if updated.count(NEW) != 1 or OLD in updated:
        print("ERROR: validasi hasil penggantian gagal.", file=sys.stderr)
        return 2

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup = root.parent / f"{root.name}_SafetyBackup_TUSBrowserBundle_{stamp}"
    backup.mkdir(parents=True, exist_ok=False)
    shutil.copy2(target, backup / "adminpage.html")

    try:
        target.write_text(updated, encoding="utf-8", newline="\n")
    except Exception:
        shutil.copy2(backup / "adminpage.html", target)
        raise

    # Verify script ordering: tus library -> shared adapter -> admin app.
    tus_pos = updated.find(NEW)
    helper_pos = updated.find("filename='js/supabase-upload.js'")
    admin_pos = updated.find("filename='js/admin-knowledge.js'")
    if not (0 <= tus_pos < helper_pos < admin_pos):
        shutil.copy2(backup / "adminpage.html", target)
        print("ERROR: urutan pemuatan script tidak valid; file dipulihkan dari backup.", file=sys.stderr)
        return 2

    print("KANIMCHAT — BROWSER TUS BUNDLE FIX")
    print(f"Project : {root}")
    print(f"Branch  : {branch}")
    print(f"Backup  : {backup}")
    print("[PASS] tus-js-client script sekarang memakai dist/tus.min.js (UMD).")
    print("[PASS] Script library dimuat sebelum supabase-upload.js.")
    print("[PASS] Shared uploader dimuat sebelum admin-knowledge.js.")
    print("[PASS] Tidak ada file Python, backend, environment, atau database yang diubah.")
    print("NEXT: restart Flask, lalu buka Admin dengan Ctrl+F5 dan periksa uploader.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

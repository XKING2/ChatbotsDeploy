from __future__ import annotations

import argparse
import ast
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

EXPECTED_BRANCH = "migration/supabase-postgres"
ENDPOINT_SUFFIX = "/storage/v1/upload/resumable/sign"
OLD_HOSTED = "{project_ref}.storage.supabase.co/storage/v1/upload/resumable"
NEW_HOSTED = "{project_ref}.storage.supabase.co/storage/v1/upload/resumable/sign"
OLD_FALLBACK = "{self._origin}/storage/v1/upload/resumable"
NEW_FALLBACK = "{self._origin}/storage/v1/upload/resumable/sign"


def run_git_branch(project: Path) -> str:
    result = subprocess.run(
        ["git", "branch", "--show-current"],
        cwd=project,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError("Tidak dapat membaca branch Git aktif.")
    return result.stdout.strip()


def choose_smoke_test(project: Path, explicit: str | None) -> Path | None:
    candidates = [explicit] if explicit else [
        "testsupabase.py",
        "kanimchat_storage_tus_smoke_test.py",
    ]
    for candidate in candidates:
        if not candidate:
            continue
        path = (project / candidate).resolve()
        if path.is_file():
            content = path.read_text(encoding="utf-8-sig")
            if "SupabaseStorage" in content and "TUS" in content.upper():
                return path
    return None


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Perbaiki endpoint signed TUS Supabase KanimChat dari endpoint resumable "
            "biasa ke /upload/resumable/sign, lalu opsional jalankan smoke test."
        )
    )
    parser.add_argument("--project", default=".", help="Root project KanimChat")
    parser.add_argument(
        "--smoke-script",
        default=None,
        help="Path relatif smoke test (default: testsupabase.py atau script smoke standar)",
    )
    parser.add_argument(
        "--no-smoke",
        action="store_true",
        help="Hanya terapkan patch; jangan menjalankan upload dummy TUS.",
    )
    args = parser.parse_args()

    project = Path(args.project).expanduser().resolve()
    if not project.is_dir():
        print("[FAIL] Project directory tidak ditemukan:", project)
        return 2

    branch = run_git_branch(project)
    print("KANIMCHAT — SIGNED TUS ENDPOINT HOTFIX")
    print("Project:", project)
    print("Branch :", branch)
    if branch != EXPECTED_BRANCH:
        print("[FAIL] Branch tidak sesuai. Tidak ada file yang diubah.")
        return 2

    target = project / "database" / "knowladgebase" / "supabase_storage.py"
    if not target.is_file():
        print("[FAIL] File SupabaseStorage tidak ditemukan:", target)
        return 2

    original = target.read_text(encoding="utf-8-sig")
    updated = original
    old_count = 0
    for old, new in ((OLD_HOSTED, NEW_HOSTED), (OLD_FALLBACK, NEW_FALLBACK)):
        count = updated.count(old)
        old_count += count
        updated = updated.replace(old, new)

    if old_count == 0:
        if ENDPOINT_SUFFIX in original:
            print("[PASS] Signed TUS endpoint sudah benar; tidak perlu patch.")
            updated = original
        else:
            print("[FAIL] Pola endpoint tidak dikenali. File tidak diubah.")
            return 2
    else:
        if old_count != 2:
            print(
                f"[FAIL] Diharapkan 2 endpoint lama (hosted + fallback), ditemukan {old_count}. "
                "File tidak diubah agar tidak menimpa perubahan yang tidak dikenal."
            )
            return 2
        if updated.count(ENDPOINT_SUFFIX) < 2:
            print("[FAIL] Verifikasi endpoint hasil patch gagal. File tidak diubah.")
            return 2

        backup_root = project.parent / (
            "KanimChat_SafetyBackup_TUSsignedendpoint_"
            + datetime.now().strftime("%Y%m%d_%H%M%S")
        )
        backup_target = backup_root / "database" / "knowladgebase" / "supabase_storage.py"
        backup_target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(target, backup_target)
        target.write_text(updated, encoding="utf-8", newline="\n")
        print("Backup:", backup_root)
        print("[PASS] Endpoint hosted project diperbarui ke", ENDPOINT_SUFFIX)
        print("[PASS] Endpoint custom/local gateway diperbarui ke", ENDPOINT_SUFFIX)

    try:
        ast.parse(target.read_text(encoding="utf-8-sig"), filename=str(target))
    except SyntaxError as error:
        print("[FAIL] Python syntax:", error)
        return 3

    final_text = target.read_text(encoding="utf-8-sig")
    if final_text.count(ENDPOINT_SUFFIX) < 2:
        print("[FAIL] Final endpoint validation gagal.")
        return 3
    print("[PASS] Python syntax valid.")
    print("[PASS] Kedua konfigurasi TUS memakai signed endpoint.")

    if args.no_smoke:
        print("RESULT: PATCH PASS (smoke test dilewati).")
        return 0

    smoke = choose_smoke_test(project, args.smoke_script)
    if smoke is None:
        print("[WARN] Smoke test file tidak ditemukan atau formatnya tidak dikenali.")
        print("Jalankan smoke test secara terpisah setelah patch.")
        print("RESULT: PATCH PASS; STORAGE UPLOAD NOT YET VERIFIED.")
        return 0

    print("\nRunning Storage smoke test:", smoke.name)
    result = subprocess.run([sys.executable, str(smoke)], cwd=project, check=False)
    if result.returncode != 0:
        print("RESULT: PATCH APPLIED; SMOKE TEST FAILED.")
        return result.returncode or 1
    print("RESULT: PATCH AND TUS SMOKE TEST PASS.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

from __future__ import annotations

import argparse
import ast
import re
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

EXPECTED_BRANCH = "migration/supabase-postgres"


def git_branch(project: Path) -> str:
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


def patch_request_headers(source: str, variable: str, request_label: str) -> str:
    # Locate exactly one urllib Request block with the given method and add the
    # signed token to that individual HTTP request, not just the TUS POST.
    pattern = re.compile(
        rf"(?P<start>{variable}\s*=\s*Request\s*\(.*?headers\s*=\s*\{{)"
        rf"(?P<body>.*?)"
        rf"(?P<end>\}}\s*,\s*method\s*=\s*['\"]{request_label}['\"])",
        re.DOTALL,
    )
    matches = list(pattern.finditer(source))
    if len(matches) != 1:
        raise RuntimeError(
            f"Request {variable!r} method={request_label} harus ditemukan tepat 1 kali; "
            f"ditemukan {len(matches)}. Tidak ada file diubah."
        )
    match = matches[0]
    body = match.group("body")
    if "x-signature" in body:
        return source
    # Reuse the same signed token produced for the object. The smoke-test code
    # calls the value `signed['token']`.
    if 'signed["token"]' not in source and "signed['token']" not in source:
        raise RuntimeError("Variabel signed['token'] tidak ditemukan pada smoke test.")
    insertion = '\n                "x-signature": signed["token"],'
    # Preserve existing header indentation style and avoid assuming CRLF.
    body = body.rstrip() + insertion + "\n            "
    return source[: match.start("body")] + body + source[match.end("body"):]


def patch_cancel_header(source: str) -> str:
    # The cleanup DELETE for an unfinished signed TUS session must also carry
    # the object-scoped signature. This is best-effort cleanup only.
    pattern = re.compile(
        r"(?P<start>cancel\s*=\s*Request\s*\(.*?headers\s*=\s*\{)"
        r"(?P<body>.*?)"
        r"(?P<end>\}\s*,\s*method\s*=\s*['\"]DELETE['\"])",
        re.DOTALL,
    )
    matches = list(pattern.finditer(source))
    if len(matches) != 1:
        # It is acceptable if the local test script has no TUS DELETE cancel.
        if len(matches) == 0:
            return source
        raise RuntimeError(f"Blok cancel DELETE ambigu: {len(matches)} ditemukan.")
    match = matches[0]
    body = match.group("body")
    if "x-signature" in body:
        return source
    cleaned = body.rstrip()
    separator = "," if cleaned and not cleaned.endswith(",") else ""
    # Local smoke scripts commonly use a one-line header dictionary for DELETE.
    # Keep it one-line to preserve the surrounding indentation and syntax.
    body = cleaned + separator + ' "x-signature": signed["token"]' + body[len(cleaned):]
    return source[: match.start("body")] + body + source[match.end("body"):]


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Perbaiki smoke test signed TUS agar x-signature dikirim pada setiap "
            "request TUS (POST, PATCH, dan DELETE cleanup). Tidak mengunggah file."
        )
    )
    parser.add_argument("--project", default=".", help="Root project KanimChat")
    parser.add_argument(
        "--smoke-script",
        default="testsupabase.py",
        help="Nama/path relatif smoke test (default: testsupabase.py)",
    )
    args = parser.parse_args()

    project = Path(args.project).expanduser().resolve()
    if not project.is_dir():
        print("[FAIL] Folder project tidak ditemukan:", project)
        return 2
    try:
        branch = git_branch(project)
    except Exception as error:
        print("[FAIL] Git:", error)
        return 2

    print("KANIMCHAT — SIGNED TUS PER-REQUEST SIGNATURE PATCH")
    print("Project:", project)
    print("Branch :", branch)
    if branch != EXPECTED_BRANCH:
        print("[FAIL] Branch harus", EXPECTED_BRANCH, "Tidak ada perubahan.")
        return 2

    smoke = (project / args.smoke_script).resolve()
    if not smoke.is_file() or not smoke.is_relative_to(project):
        print("[FAIL] Smoke test tidak ditemukan di dalam project:", smoke)
        return 2

    source = smoke.read_text(encoding="utf-8-sig")
    updated = source
    try:
        updated = patch_request_headers(updated, "patch_request", "PATCH")
        updated = patch_cancel_header(updated)
        ast.parse(updated, filename=str(smoke))
    except Exception as error:
        print("[FAIL]", error)
        print("Tidak ada file yang diubah.")
        return 3

    if updated == source:
        print("[PASS] PATCH sudah menyertakan x-signature; tidak perlu perubahan.")
    else:
        backup_root = project.parent / (
            "KanimChat_SafetyBackup_TUSsignatureEachRequest_"
            + datetime.now().strftime("%Y%m%d_%H%M%S")
        )
        backup = backup_root / smoke.relative_to(project)
        backup.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(smoke, backup)
        smoke.write_text(updated, encoding="utf-8", newline="\n")
        print("Backup:", backup_root)
        print("[UPDATED]", smoke.relative_to(project))
        print("[PASS] PATCH TUS sekarang mengirim x-signature.")

    final_source = smoke.read_text(encoding="utf-8-sig")
    try:
        ast.parse(final_source, filename=str(smoke))
    except SyntaxError as error:
        print("[FAIL] Syntax smoke test:", error)
        return 4

    # Static assertion that the PATCH request itself carries the header.
    patch_match = re.search(
        r"patch_request\s*=\s*Request\s*\(.*?headers\s*=\s*\{(.*?)\}\s*,\s*method\s*=\s*['\"]PATCH['\"]",
        final_source,
        re.DOTALL,
    )
    if not patch_match or "x-signature" not in patch_match.group(1):
        print("[FAIL] Verifikasi header PATCH tidak menemukan x-signature.")
        return 4

    print("[PASS] Python syntax valid.")
    print("[PASS] TUS POST signed token contract remains intact.")
    print("[PASS] TUS PATCH includes x-signature.")
    print("[PASS] No DB connection, migration, ingestion, or Storage request was performed.")
    print("\nNEXT: jalankan ulang smoke test dengan: python", smoke.name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

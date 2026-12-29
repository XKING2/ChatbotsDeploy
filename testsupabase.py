from __future__ import annotations

"""Read-only integration check for KanimChat Supabase Storage Flask routes.

This test creates two short-lived signed upload tokens but does NOT upload any
object, finalize a staging row, run ingestion, or write to the Knowledge Base.
It authenticates through Flask's test client using a hidden password prompt.
"""

import getpass
import os
import sys
from urllib.parse import urlparse


def fail(message: str) -> None:
    print(f"[FAIL] {message}")
    raise SystemExit(1)


def require(condition: bool, message: str) -> None:
    if not condition:
        fail(message)
    print(f"[PASS] {message}")


def main() -> int:
    print("KANIMCHAT — STORAGE FLASK ROUTE INTEGRATION CHECK")
    print("Mode       : authenticated route test; no PDF upload")
    print("Database   : no test-owned row writes; app startup runs normal initialization")
    print("Storage    : signed tokens only; no object created")
    print("Ingestion  : disabled")

    email = input("Admin email: ").strip()
    password = getpass.getpass("Admin password (hidden): ")
    if not email or not password:
        fail("Email dan password admin wajib diisi.")

    # Import exactly the application's exported Flask object.
    try:
        import config
        from app import app
    except Exception as exc:
        fail(f"Import aplikasi gagal: {type(exc).__name__}: {exc}")

    bucket_expected = (getattr(config, "SUPABASE_STORAGE_BUCKET", "") or "").strip()
    require(bool(bucket_expected), "SUPABASE_STORAGE_BUCKET terkonfigurasi")

    client = app.test_client()
    try:
        login = client.post(
            "/admin/login",
            data={"email": email, "password": password},
            follow_redirects=False,
        )
    except Exception as exc:
        fail(f"Login test-client gagal: {type(exc).__name__}: {exc}")
    require(login.status_code in (302, 303), f"Admin login diterima (HTTP {login.status_code})")

    summary = client.get("/admin/api/knowledge-base/summary")
    require(summary.status_code == 200, f"Authenticated admin session aktif (summary HTTP {summary.status_code})")

    # Endpoints must remain protected when no authenticated session is present.
    anonymous = app.test_client()
    anon_partial = anonymous.post(
        "/admin/api/knowledge-base/partial-update/upload-url",
        json={"filename": "probe.pdf", "file_size_bytes": 633},
        follow_redirects=False,
    )
    anon_staging = anonymous.post(
        "/admin/api/knowledge-gaps/staged-documents/upload-url",
        json={"filename": "probe.pdf", "file_size_bytes": 633},
        follow_redirects=False,
    )
    require(anon_partial.status_code in (302, 303), "Partial upload-token route terlindungi tanpa login")
    require(anon_staging.status_code in (302, 303), "Staging upload-token route terlindungi tanpa login")

    # Negative validation requests must be rejected before calling Storage.
    bad_partial = client.post(
        "/admin/api/knowledge-base/partial-update/upload-url",
        json={"filename": "probe.txt", "file_size_bytes": 633},
    )
    require(bad_partial.status_code == 400, "Partial upload menolak ekstensi non-PDF")

    too_large = client.post(
        "/admin/api/knowledge-gaps/staged-documents/upload-url",
        json={"filename": "probe.pdf", "file_size_bytes": 50 * 1024 * 1024 + 1},
    )
    require(too_large.status_code == 413, "Staging upload menolak file lebih dari 50 MB")

    tests = [
        (
            "partial update",
            "/admin/api/knowledge-base/partial-update/upload-url",
            {"filename": "kanimchat-route-probe.pdf", "file_size_bytes": 633},
        ),
        (
            "knowledge-gap staging",
            "/admin/api/knowledge-gaps/staged-documents/upload-url",
            {"filename": "kanimchat-route-probe.pdf", "file_size_bytes": 633},
        ),
    ]

    for label, route, payload in tests:
        response = client.post(route, json=payload)
        if response.status_code != 200:
            try:
                detail = (response.get_json(silent=True) or {}).get("message", "")
            except Exception:
                detail = ""
            fail(f"{label}: upload-token endpoint HTTP {response.status_code}; {detail}")

        data = response.get_json(silent=True) or {}
        token = data.get("upload_token")
        endpoint = data.get("endpoint") or ""
        object_path = data.get("object_path") or ""
        bucket = data.get("bucket_name") or ""
        require(data.get("success") is True, f"{label}: response success=true")
        require(isinstance(token, str) and len(token) > 20, f"{label}: signed upload token tersedia (disembunyikan)")
        require(endpoint.endswith("/storage/v1/upload/resumable/sign"), f"{label}: signed TUS endpoint benar")
        require(bucket == bucket_expected, f"{label}: bucket sesuai konfigurasi")
        require(object_path.endswith(".pdf"), f"{label}: object path berakhiran .pdf")
        require(".." not in object_path.split("/"), f"{label}: object path tidak mengandung traversal")

        if label == "partial update":
            upload_id = data.get("upload_id") or ""
            require(len(upload_id) == 32 and all(c in "0123456789abcdef" for c in upload_id),
                    "Partial update: upload_id berbentuk UUID hex")
            require(object_path == f"partial-updates/{upload_id}.pdf",
                    "Partial update: object path terikat pada upload_id")
        else:
            staging_id = data.get("staging_id") or ""
            require(staging_id.startswith("STAGE-") and len(staging_id) == 38,
                    "Staging: staging_id memiliki format yang benar")
            require(object_path == f"knowledge-gap-staging/{staging_id[6:].lower()}.pdf",
                    "Staging: object path terikat pada staging_id")

    print("\n[PASS] Semua pemeriksaan route Storage selesai.")
    print("[INFO] Dua signed token telah dibuat; tidak ada file/object yang diunggah.")
    print("[INFO] Test tidak mengirim INSERT/UPDATE/DELETE, tidak membuat row staging, dan tidak menjalankan ingestion.")
    print("[INFO] Import app menjalankan startup/init normal seperti saat Flask dijalankan.")
    print("RESULT: PASS — authenticated Flask Storage routes are issuing correctly scoped signed tokens.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

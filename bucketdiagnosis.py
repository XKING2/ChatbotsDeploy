from __future__ import annotations

import json
import uuid
from urllib.parse import urlparse

from database.knowladgebase.supabase_storage import (
    SupabaseStorage,
    SupabaseStorageError,
)


def main() -> int:
    try:
        storage = SupabaseStorage()
        project_host = urlparse(storage.base_url).hostname or "unknown"
        print("KANIMCHAT — SUPABASE STORAGE DIAGNOSTIC")
        print("Project host       :", project_host)
        print("Configured bucket  :", storage.bucket_name)
        print("TUS endpoint host  :", urlparse(storage.tus_endpoint).hostname)
        print("Secret key         : configured (hidden)")

        # Read-only request: lists bucket metadata; it does not create or upload files.
        with storage._request("GET", "bucket") as response:
            buckets = json.loads(response.read().decode("utf-8"))

        if not isinstance(buckets, list):
            raise SupabaseStorageError("Respons list bucket tidak berbentuk array.")

        print("\nExisting Storage buckets:")
        if not buckets:
            print("  (none)")
        for item in buckets:
            if not isinstance(item, dict):
                continue
            bucket_id = str(item.get("id") or item.get("name") or "")
            public = bool(item.get("public", False))
            print(f"  - {bucket_id} | {'PUBLIC' if public else 'PRIVATE'}")

        matched = next(
            (
                item for item in buckets
                if isinstance(item, dict)
                and str(item.get("id") or item.get("name") or "") == storage.bucket_name
            ),
            None,
        )
        if matched is None:
            print("\n[FAIL] Configured bucket does not exist in this Supabase project.")
            print("       Create it in Dashboard > Storage > New bucket.")
            print("       Bucket name must match exactly:", storage.bucket_name)
            print("       Keep it PRIVATE.")
            return 2

        print("\n[PASS] Configured bucket exists in this project.")
        if bool(matched.get("public", False)):
            print("[WARN] Bucket is PUBLIC. For PDF staging, use a PRIVATE bucket.")
        else:
            print("[PASS] Bucket is PRIVATE.")

        probe_path = f"healthchecks/no-upload-{uuid.uuid4().hex}.pdf"
        signed = storage.create_signed_upload_url(probe_path)
        assert signed.get("token"), "Signed upload token tidak tersedia."
        assert signed.get("object_path") == probe_path, "Object path tidak sesuai."
        assert signed.get("bucket_name") == storage.bucket_name, "Bucket pada token tidak sesuai."
        assert signed.get("endpoint", "").endswith("/storage/v1/upload/resumable"), (
            "TUS endpoint tidak sesuai."
        )

        print("[PASS] Signed upload token berhasil dibuat.")
        print("[PASS] TUS endpoint tersedia.")
        print("[PASS] Tidak ada object/file yang diunggah.")
        print("[PASS] Token tidak ditampilkan.")
        return 0

    except SupabaseStorageError as error:
        print("\n[FAIL] Supabase Storage diagnostic:", error)
        return 1
    except Exception as error:
        print("\n[FAIL] Unexpected diagnostic error:", type(error).__name__, str(error))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

"""Private Supabase Storage adapter for PDF uploads used by KanimChat.

The application server holds the secret key. Browsers receive only short-lived,
object-scoped signed upload tokens and send PDF bytes directly to Storage via TUS.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlparse, parse_qs
from urllib.request import Request, urlopen

from config import SUPABASE_PUBLISHABLE_KEY, SUPABASE_SECRET_KEY, SUPABASE_STORAGE_BUCKET, SUPABASE_URL


class SupabaseStorageError(RuntimeError):
    """Safe-to-display Storage API error without credentials."""


class SupabaseStorage:
    def __init__(self, bucket_name: str | None = None) -> None:
        self.base_url = (SUPABASE_URL or "").rstrip("/")
        self.api_key = SUPABASE_SECRET_KEY or ""
        # Public project key is safe for browser upload headers; never expose the secret key.
        self.publishable_key = SUPABASE_PUBLISHABLE_KEY or ""
        self.bucket_name = (bucket_name or SUPABASE_STORAGE_BUCKET or "").strip()
        if not self.base_url or not self.api_key or not self.bucket_name:
            raise SupabaseStorageError(
                "Konfigurasi Supabase Storage belum lengkap. Periksa SUPABASE_URL, "
                "SUPABASE_SECRET_KEY, dan SUPABASE_STORAGE_BUCKET di environment."
            )
        parsed = urlparse(self.base_url)
        if parsed.scheme != "https" or not parsed.netloc:
            raise SupabaseStorageError("SUPABASE_URL harus menggunakan HTTPS yang valid.")
        self._origin = f"{parsed.scheme}://{parsed.netloc}"
        hostname = parsed.hostname or ""
        if hostname.endswith(".supabase.co"):
            project_ref = hostname[: -len(".supabase.co")]
            self.tus_endpoint = (
                f"https://{project_ref}.storage.supabase.co/storage/v1/upload/resumable/sign"
            )
        else:
            # Supports custom/local gateways; hosted Supabase projects use the
            # direct storage hostname above for better large-upload performance.
            self.tus_endpoint = f"{self._origin}/storage/v1/upload/resumable/sign"

    def _headers(
        self,
        *,
        json_body: bool = False,
        accept: str = "application/json",
        extra: dict[str, str] | None = None,
    ) -> dict[str, str]:
        headers = {"apikey": self.api_key, "Accept": accept}
        # New sb_secret_* keys are not JWTs and belong only in `apikey`.
        # Legacy service_role JWTs remain supported during key migration.
        if self.api_key.startswith("eyJ"):
            headers["Authorization"] = f"Bearer {self.api_key}"
        if json_body:
            headers["Content-Type"] = "application/json"
        if extra:
            headers.update(extra)
        return headers

    @staticmethod
    def _encoded_path(path: str) -> str:
        cleaned = str(path or "").strip().lstrip("/")
        if not cleaned or any(part in {".", ".."} for part in cleaned.split("/")):
            raise SupabaseStorageError("Storage object path tidak valid.")
        return quote(cleaned, safe="/")

    def _request(
        self,
        method: str,
        path: str,
        body: dict[str, Any] | None = None,
        *,
        headers: dict[str, str] | None = None,
        accept: str = "application/json",
    ):
        url = f"{self._origin}/storage/v1/{path.lstrip('/')}"
        data = json.dumps(body).encode("utf-8") if body is not None else None
        request = Request(
            url,
            data=data,
            headers=self._headers(
                json_body=body is not None, accept=accept, extra=headers
            ),
            method=method.upper(),
        )
        try:
            return urlopen(request, timeout=60)
        except HTTPError as error:
            detail = error.read(2048).decode("utf-8", errors="replace")
            raise SupabaseStorageError(
                f"Supabase Storage HTTP {error.code}: {detail[:1200]}"
            ) from None
        except URLError as error:
            raise SupabaseStorageError(
                f"Tidak dapat terhubung ke Supabase Storage: {error.reason}"
            ) from None

    def create_signed_upload_url(self, object_path: str) -> dict[str, str]:
        if not self.publishable_key:
            raise SupabaseStorageError(
                "SUPABASE_PUBLISHABLE_KEY belum dikonfigurasi. Tambahkan publishable key (atau SUPABASE_ANON_KEY lama) untuk header apikey TUS."
            )
        encoded_bucket = quote(self.bucket_name, safe="")
        encoded_path = self._encoded_path(object_path)
        # New object paths are unique. Omitting x-upsert keeps the Storage
        # default (no overwrite) and matches the signed-upload REST contract.
        with self._request(
            "POST", f"object/upload/sign/{encoded_bucket}/{encoded_path}"
        ) as response:
            payload = json.loads(response.read().decode("utf-8"))
        token = payload.get("token")
        if not token:
            signed_url = payload.get("signedURL") or payload.get("signedUrl") or ""
            token = (parse_qs(urlparse(signed_url).query).get("token") or [None])[0]
        if not isinstance(token, str) or not token:
            raise SupabaseStorageError(
                "Supabase tidak mengembalikan signed upload token yang valid."
            )
        return {
            "endpoint": self.tus_endpoint,
            "token": token,
            "publishable_key": self.publishable_key,
            "bucket_name": self.bucket_name,
            "object_path": object_path,
        }

    def download_to_file(
        self,
        object_path: str,
        destination: str | Path,
        *,
        max_bytes: int = 50 * 1024 * 1024,
    ) -> Path:
        encoded_bucket = quote(self.bucket_name, safe="")
        encoded_path = self._encoded_path(object_path)
        target = Path(destination)
        target.parent.mkdir(parents=True, exist_ok=True)
        downloaded = 0
        try:
            with self._request(
                "GET",
                f"object/{encoded_bucket}/{encoded_path}",
                accept="*/*",
            ) as response, target.open("wb") as output:
                while True:
                    block = response.read(1024 * 1024)
                    if not block:
                        break
                    downloaded += len(block)
                    if downloaded > max_bytes:
                        raise SupabaseStorageError(
                            f"PDF di Storage melebihi batas {max_bytes // (1024 * 1024)} MB."
                        )
                    output.write(block)
            return target
        except Exception:
            target.unlink(missing_ok=True)
            raise

    def delete_object(self, object_path: str) -> None:
        encoded_bucket = quote(self.bucket_name, safe="")
        self._encoded_path(object_path)  # validate before sending the request
        with self._request(
            "DELETE", f"object/{encoded_bucket}", {"prefixes": [object_path]}
        ) as response:
            response.read()


def make_storage_uri(bucket_name: str, object_path: str) -> str:
    return f"supabase://{bucket_name}/{object_path.lstrip('/')}"


def parse_storage_uri(value: str | None) -> tuple[str, str] | None:
    raw = str(value or "")
    if not raw.startswith("supabase://"):
        return None
    remainder = raw[len("supabase://"):]
    bucket, separator, object_path = remainder.partition("/")
    if not separator or not bucket or not object_path:
        return None
    return bucket, object_path

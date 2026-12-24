from __future__ import annotations

import os
import re
import shutil
import tempfile
from datetime import datetime
from pathlib import Path

ROOT = Path.cwd()
TARGET = ROOT / "static" / "js" / "admin-knowledge.js"
NEW_CALL = 'notify("success", "Berhasil disimpan", "Chunk dan embedding berhasil diperbarui.")'


def _skip_quoted_or_comment(source: str, index: int) -> int | None:
    """Return the index after a JS string/comment beginning at index."""
    n = len(source)
    ch = source[index]
    if ch in ("'", '"', "`"):
        quote = ch
        i = index + 1
        while i < n:
            if source[i] == "\\":
                i += 2
                continue
            if source[i] == quote:
                return i + 1
            i += 1
        return n
    if source.startswith("//", index):
        end = source.find("\n", index + 2)
        return n if end < 0 else end + 1
    if source.startswith("/*", index):
        end = source.find("*/", index + 2)
        return n if end < 0 else end + 2
    return None


def _matching_delimiter(source: str, opening_index: int, opening: str, closing: str) -> int | None:
    depth = 0
    i = opening_index
    while i < len(source):
        skipped = _skip_quoted_or_comment(source, i)
        if skipped is not None:
            i = skipped
            continue
        ch = source[i]
        if ch == opening:
            depth += 1
        elif ch == closing:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return None


def _save_chunk_bounds(source: str) -> tuple[int, int] | None:
    match = re.search(r"\basync\s+function\s+saveChunk\s*\(\s*\)\s*\{", source)
    if not match:
        return None
    opening = source.find("{", match.start(), match.end())
    closing = _matching_delimiter(source, opening, "{", "}")
    if closing is None:
        return None
    return match.start(), closing + 1


def _success_notify_call(body: str) -> tuple[int, int] | None:
    """Find exactly one notify(...), whose first argument is the success icon."""
    matches: list[tuple[int, int]] = []
    for match in re.finditer(r"\bnotify\s*\(", body):
        opening = body.find("(", match.start(), match.end())
        first_arg = re.match(r"\s*(['\"])success\1\s*,", body[opening + 1 :])
        if not first_arg:
            continue
        closing = _matching_delimiter(body, opening, "(", ")")
        if closing is None:
            continue
        matches.append((match.start(), closing + 1))
    if len(matches) == 1:
        return matches[0]
    return None


def main() -> int:
    if not TARGET.is_file():
        print("[GAGAL] static/js/admin-knowledge.js tidak ditemukan.")
        print("Jalankan perintah dari folder utama proyek KanimChat.")
        return 1

    source = TARGET.read_text(encoding="utf-8")
    bounds = _save_chunk_bounds(source)
    if bounds is None:
        print("[GAGAL] Fungsi async saveChunk() tidak ditemukan atau kurung kurawalnya tidak lengkap.")
        print("File tidak diubah.")
        return 2

    start, end = bounds
    body = source[start:end]
    if NEW_CALL in body:
        print("[SUDAH SESUAI] Notifikasi edit Chunk sudah singkat.")
        return 0

    call_bounds = _success_notify_call(body)
    if call_bounds is None:
        count = len(re.findall(r"\bnotify\s*\(\s*(['\"])success\1\s*,", body))
        print(f"[GAGAL] Notifikasi sukses di saveChunk() tidak dapat diidentifikasi secara tunggal (ditemukan {count}).")
        print("File tidak diubah. Periksa pemanggilan notify() pada saveChunk().")
        return 3

    call_start, call_end = call_bounds
    updated_body = body[:call_start] + NEW_CALL + body[call_end:]
    updated = source[:start] + updated_body + source[end:]

    backup_dir = ROOT / "backup" / "admin_console_report"
    backup_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup = backup_dir / f"admin-knowledge.js.before_short_alert_{stamp}.bak"
    shutil.copy2(TARGET, backup)

    temp_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="", dir=TARGET.parent,
            prefix=TARGET.name + ".", suffix=".tmp", delete=False,
        ) as handle:
            temp_name = handle.name
            handle.write(updated)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_name, TARGET)
    except Exception:
        if temp_name and os.path.exists(temp_name):
            os.unlink(temp_name)
        shutil.copy2(backup, TARGET)
        raise

    print("[BERHASIL] Notifikasi sukses pada saveChunk() telah disederhanakan:")
    print("  Judul : Berhasil disimpan")
    print("  Pesan : Chunk dan embedding berhasil diperbarui.")
    print(f"[BACKUP] {backup.relative_to(ROOT)}")
    print("Muat ulang halaman Admin dengan Ctrl+F5.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

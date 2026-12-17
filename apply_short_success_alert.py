from __future__ import annotations

import os
import shutil
import tempfile
from datetime import datetime
from pathlib import Path

ROOT = Path.cwd()
TARGET = ROOT / "static" / "js" / "admin-knowledge.js"
OLD = '            notify("success", "Perubahan tersimpan", data.message || "Chunk berhasil diperbarui.");'
NEW = '            notify("success", "Berhasil disimpan", "Chunk dan embedding berhasil diperbarui.");'


def main() -> int:
    if not TARGET.is_file():
        print("[GAGAL] static/js/admin-knowledge.js tidak ditemukan.")
        print("Jalankan perintah ini dari folder utama proyek KanimChat.")
        return 1

    source = TARGET.read_text(encoding="utf-8")
    if NEW in source:
        print("[SUDAH SESUAI] Notifikasi edit Chunk sudah singkat.")
        return 0

    count = source.count(OLD)
    if count != 1:
        print(f"[GAGAL] Baris notifikasi yang diharapkan ditemukan {count} kali; file tidak diubah.")
        print("Periksa saveChunk() di static/js/admin-knowledge.js sebelum menerapkan patch.")
        return 2

    backup_dir = ROOT / "backup" / "admin_console_report"
    backup_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup = backup_dir / f"admin-knowledge.js.before_short_alert_{stamp}.bak"
    shutil.copy2(TARGET, backup)

    updated = source.replace(OLD, NEW, 1)
    temp_name = None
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

    print("[BERHASIL] Notifikasi edit Chunk sekarang lebih singkat:")
    print("  Judul : Berhasil disimpan")
    print("  Pesan : Chunk dan embedding berhasil diperbarui.")
    print(f"[BACKUP] {backup.relative_to(ROOT)}")
    print("Muat ulang halaman Admin dengan Ctrl+F5 agar JavaScript terbaru digunakan.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

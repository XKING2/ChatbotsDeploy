from __future__ import annotations

import argparse
import os
import shutil
import tempfile
from pathlib import Path

PATCH_MARKER = "KANIM_SEARCH_HISTORY_STATS_RUNTIME_FIX_V1"
TARGET = Path("static") / "js" / "admin-knowledge.js"
BACKUP_DIR = Path("backup") / "search_history_stats_runtime_fix"


class PatchError(RuntimeError):
    pass


STATS_FUNCTION = r'''

    // KANIM_SEARCH_HISTORY_STATS_RUNTIME_FIX_V1
    async function loadSearchHistoryStats() {
        const statsRoot = $("#searchHistoryStats");
        if (!statsRoot) return;

        try {
            const response = await fetch("/admin/api/search-history?limit=1&offset=0", {
                credentials: "same-origin",
                headers: { "Accept": "application/json" },
            });
            let data;
            try {
                data = await response.json();
            } catch (_) {
                throw new Error(`Respons statistik tidak valid (${response.status}).`);
            }
            if (!response.ok || data.success === false) {
                throw new Error(data.message || `Gagal memuat statistik (${response.status}).`);
            }

            const stats = data.stats || {};
            const values = [
                ["searchHistoryTotal", stats.total, 0],
                ["searchHistoryFound", stats.found, 1],
                ["searchHistoryNotFound", stats.not_found, 2],
                ["searchHistoryFailed", stats.failed, 3],
            ];
            const numberNodes = statsRoot.querySelectorAll(".ak-stat-number");
            values.forEach(([id, value, index]) => {
                const node = statsRoot.querySelector(`#${id}`) || numberNodes[index];
                if (node) node.textContent = Number(value || 0).toLocaleString("id-ID");
            });
        } catch (error) {
            // Kegagalan endpoint histori tidak boleh merusak pemuatan dashboard.
            console.warn("Statistik histori pencarian belum dapat dimuat:", error);
        }
    }
'''


def transform_js(source: str) -> tuple[str, list[str]]:
    messages: list[str] = []
    if 'async function refreshOverview()' not in source:
        raise PatchError("Fungsi refreshOverview() tidak ditemukan di admin-knowledge.js.")

    definition = 'async function loadSearchHistoryStats()'
    has_definition = definition in source
    has_marker = PATCH_MARKER in source

    updated = source
    if not has_definition:
        anchor = '    async function refreshOverview() {'
        count = updated.count(anchor)
        if count != 1:
            raise PatchError(
                f"Posisi penyisipan fungsi statistik tidak ditemukan tepat satu kali (ditemukan {count})."
            )
        updated = updated.replace(anchor, STATS_FUNCTION + "\n" + anchor, 1)
        messages.append("Fungsi loadSearchHistoryStats() ditambahkan.")
    else:
        messages.append("Fungsi loadSearchHistoryStats() sudah tersedia.")

    # Make sure the summary refresh starts the statistics request. The function
    # catches its own errors, so an unavailable stats endpoint cannot break KB cards.
    refresh_anchor = '    async function refreshOverview() {'
    start = updated.find(refresh_anchor)
    if start < 0:
        raise PatchError("Fungsi refreshOverview() tidak ditemukan setelah perbaikan.")
    next_fn = updated.find('\n    async function ', start + len(refresh_anchor))
    if next_fn < 0:
        next_fn = len(updated)
    refresh_block = updated[start:next_fn]
    if 'loadSearchHistoryStats()' not in refresh_block:
        updated = updated[:start + len(refresh_anchor)] + "\n        void loadSearchHistoryStats();" + updated[start + len(refresh_anchor):]
        messages.append("Pemanggilan statistik ditambahkan ke refreshOverview().")
    else:
        messages.append("Pemanggilan statistik di refreshOverview() sudah tersedia.")

    if definition not in updated:
        raise PatchError("Validasi gagal: definisi loadSearchHistoryStats() tetap tidak ditemukan.")
    if updated.count(definition) != 1:
        raise PatchError("Validasi gagal: definisi loadSearchHistoryStats() harus tepat satu kali.")
    if PATCH_MARKER not in updated:
        raise PatchError("Validasi gagal: marker perbaikan tidak ditemukan.")
    if '"/admin/api/search-history?limit=1&offset=0"' not in updated:
        raise PatchError("Validasi gagal: endpoint statistik histori tidak ditemukan.")
    return updated, messages


def prepare(root: Path) -> tuple[Path, str, list[str]]:
    path = root / TARGET
    if not path.is_file():
        raise FileNotFoundError(f"File target tidak ditemukan: {TARGET.as_posix()}")
    original = path.read_text(encoding="utf-8")
    updated, messages = transform_js(original)
    return path, updated, messages


def apply(root: Path) -> None:
    path, updated, messages = prepare(root)
    original = path.read_text(encoding="utf-8")
    if updated == original:
        print("Patch sudah terpasang; tidak ada file yang perlu diubah.")
        return

    backup_path = root / BACKUP_DIR / (TARGET.as_posix().replace("/", "__") + ".bak")
    backup_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(path, backup_path)

    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="", delete=False,
            dir=path.parent, prefix=f".{path.name}.", suffix=".tmp",
        ) as handle:
            handle.write(updated)
            handle.flush()
            os.fsync(handle.fileno())
            temp_path = Path(handle.name)
        os.replace(temp_path, path)
        temp_path = None
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)

    print("\n".join(f"[OK] {message}" for message in messages))
    print("\nPERBAIKAN BERHASIL DITERAPKAN.")
    print(f"Backup: {backup_path.relative_to(root)}")
    print("Hanya static/js/admin-knowledge.js yang diubah.")


def main() -> int:
    parser = argparse.ArgumentParser(description="Perbaikan pemanggilan statistik histori pencarian Admin KanimChat")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--check", action="store_true", help="Periksa target tanpa mengubah file")
    group.add_argument("--apply", action="store_true", help="Terapkan perbaikan")
    parser.add_argument("--root", type=Path, default=Path.cwd(), help=argparse.SUPPRESS)
    args = parser.parse_args()
    root = args.root.resolve()
    try:
        if args.check:
            _path, updated, messages = prepare(root)
            for message in messages:
                print(f"[SIAP] {message}")
            if updated == (root / TARGET).read_text(encoding="utf-8"):
                print("\nJavaScript sudah konsisten; tidak ada perubahan diperlukan.")
            else:
                print("\nPemeriksaan berhasil. File belum diubah.")
        else:
            apply(root)
        return 0
    except Exception as error:
        print(f"[GAGAL] {error}")
        print("Tidak ada file yang diubah jika pemeriksaan gagal.")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

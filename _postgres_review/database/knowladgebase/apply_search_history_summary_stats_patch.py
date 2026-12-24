from __future__ import annotations

import argparse
import re
import shutil
import tempfile
from pathlib import Path

PATCH_MARKER = "KANIM_SEARCH_HISTORY_SUMMARY_STATS_PATCH_V1"
BACKUP_DIR = Path("backup") / "search_history_summary_stats"
DIV_TAG_RE = re.compile(r"<\s*(/?)\s*div\b[^>]*>", re.IGNORECASE | re.DOTALL)


class PatchError(RuntimeError):
    pass


def find_opening_div(source: str, *, element_id: str) -> re.Match[str]:
    pattern = re.compile(
        rf'<div\b(?=[^>]*\bid=["\']{re.escape(element_id)}["\'])[^>]*>',
        re.IGNORECASE | re.DOTALL,
    )
    matches = list(pattern.finditer(source))
    if len(matches) != 1:
        raise PatchError(
            f"Elemen #{element_id} harus ditemukan tepat satu kali; ditemukan {len(matches)} kali."
        )
    return matches[0]


def extract_div_block(source: str, opening_match: re.Match[str]) -> tuple[int, int]:
    start = opening_match.start()
    depth = 0
    for match in DIV_TAG_RE.finditer(source, start):
        if match.group(1):
            depth -= 1
            if depth == 0:
                return start, match.end()
        else:
            depth += 1
    raise PatchError("Ada elemen <div> yang tidak memiliki tag penutup seimbang.")


def find_overview(source: str) -> tuple[int, int]:
    pattern = re.compile(
        r'<section\b(?=[^>]*\bdata-view-panel=["\']overview["\'])[^>]*>',
        re.IGNORECASE | re.DOTALL,
    )
    matches = list(pattern.finditer(source))
    if len(matches) != 1:
        raise PatchError(
            f"Panel Ringkasan harus ditemukan tepat satu kali; ditemukan {len(matches)} kali."
        )
    start = matches[0].start()
    # The overview is a section, not a div. Balance section tags.
    section_re = re.compile(r"<\s*(/?)\s*section\b[^>]*>", re.IGNORECASE | re.DOTALL)
    depth = 0
    for match in section_re.finditer(source, matches[0].start()):
        if match.group(1):
            depth -= 1
            if depth == 0:
                return start, match.end()
        else:
            depth += 1
    raise PatchError("Panel Ringkasan tidak memiliki tag penutup seimbang.")


def ensure_total_id(block: str) -> str:
    if re.search(r'\bid=["\']searchHistoryTotal["\']', block, re.IGNORECASE):
        return block
    strong_re = re.compile(
        r'(<strong\b(?=[^>]*\bclass=["\'][^"\']*\bak-stat-number\b[^"\']*["\'])[^>]*)(>)',
        re.IGNORECASE | re.DOTALL,
    )
    updated, count = strong_re.subn(r'\1 id="searchHistoryTotal"\2', block, count=1)
    if count != 1:
        raise PatchError("Elemen angka Total pertanyaan tidak ditemukan di dalam #searchHistoryStats.")
    return updated


def prepare_template(source: str) -> tuple[str, str]:
    stats_open = find_opening_div(source, element_id="searchHistoryStats")
    stats_start, stats_end = extract_div_block(source, stats_open)
    stats_block = ensure_total_id(source[stats_start:stats_end].strip())

    # Idempotent fast path: the statistics are already a sibling directly
    # below the original KB stats grid inside the Overview panel.
    overview_start, overview_end = find_overview(source)
    existing_grid = find_opening_div(source, element_id="statsGrid")
    _, existing_grid_end = extract_div_block(source, existing_grid)
    heading_exists = len(re.findall(
        r'<div\b(?=[^>]*\bclass=["\'][^"\']*\bak-search-history-summary-heading\b[^"\']*["\'])[^>]*>',
        source,
        re.IGNORECASE | re.DOTALL,
    )) == 1
    if (
        stats_block == source[stats_start:stats_end].strip()
        and overview_start < existing_grid.start() < existing_grid_end <= stats_start < stats_end < overview_end
        and heading_exists
    ):
        return source, "Statistik pencarian sudah berada di Ringkasan sebagai kelompok terpisah."

    # Remove the stats block from its current location (it may be nested in
    # #statsGrid or currently placed inside the Histori Pencarian panel).
    without_stats = source[:stats_start] + source[stats_end:]

    # Remove a heading introduced by an earlier run of this patch, if present.
    heading_pattern = re.compile(
        r'<div\b(?=[^>]*\bclass=["\'][^"\']*\bak-search-history-summary-heading\b[^"\']*["\'])[^>]*>',
        re.IGNORECASE | re.DOTALL,
    )
    heading_matches = list(heading_pattern.finditer(without_stats))
    if len(heading_matches) > 1:
        raise PatchError("Heading Statistik Pencarian di Ringkasan muncul lebih dari satu kali.")
    if heading_matches:
        h_start, h_end = extract_div_block(without_stats, heading_matches[0])
        without_stats = without_stats[:h_start] + without_stats[h_end:]

    overview_start, overview_end = find_overview(without_stats)
    stats_grid_open = find_opening_div(without_stats, element_id="statsGrid")
    if not (overview_start < stats_grid_open.start() < overview_end):
        raise PatchError("#statsGrid tidak berada di dalam panel Ringkasan.")
    grid_start, grid_end = extract_div_block(without_stats, stats_grid_open)

    heading_and_stats = (
        '\n\n                <div class="ak-search-history-summary-heading">\n'
        '                    <div><h2>Statistik Pencarian Chatbot</h2>'
        '<p>Ringkasan aktivitas pencarian pengunjung.</p></div>\n'
        '                </div>\n'
        f'                {stats_block}\n'
    )
    updated = without_stats[:grid_end] + heading_and_stats + without_stats[grid_end:]

    # Validate that the original Knowledge Base cards remain and the search
    # statistics are a sibling immediately after #statsGrid, not inside it.
    overview_start, overview_end = find_overview(updated)
    grid_open = find_opening_div(updated, element_id="statsGrid")
    _, grid_end = extract_div_block(updated, grid_open)
    final_stats_open = find_opening_div(updated, element_id="searchHistoryStats")
    stats_start, stats_end = extract_div_block(updated, final_stats_open)
    if not (overview_start < grid_open.start() < grid_end <= stats_start < stats_end < overview_end):
        raise PatchError("Validasi gagal: statistik pencarian belum menjadi kelompok terpisah di Ringkasan.")
    if "id=\"searchHistoryTotal\"" not in updated:
        raise PatchError("Validasi gagal: ID statistik total belum ditambahkan.")
    if updated.count('id="searchHistoryStats"') != 1 and updated.count("id='searchHistoryStats'") != 1:
        # The block's ID is allowed to retain its original quote style, but must occur once.
        raise PatchError("Validasi gagal: jumlah #searchHistoryStats tidak tepat satu.")
    if "id=\"overviewDocuments\"" not in updated:
        raise PatchError("Validasi gagal: tabel dokumen Ringkasan tidak ditemukan; perubahan dibatalkan.")

    return updated, "Empat statistik pencarian ditempatkan sebagai kelompok terpisah di Ringkasan; enam statistik Knowledge Base tetap dipertahankan."


JS_STATS_FUNCTION = r'''

    // KANIM_SEARCH_HISTORY_SUMMARY_STATS_PATCH_V1
    async function loadSearchHistoryStats() {
        if (!$("#searchHistoryStats")) return;
        try {
            // Statistik berasal dari agregat seluruh histori, bukan filter tabel yang sedang dipilih.
            const data = await searchHistoryApi("?limit=1&offset=0");
            const stats = data.stats || {};
            const total = $("#searchHistoryTotal");
            const found = $("#searchHistoryFound");
            const missing = $("#searchHistoryNotFound");
            const failed = $("#searchHistoryFailed");
            if (total) total.textContent = Number(stats.total || 0).toLocaleString("id-ID");
            if (found) found.textContent = Number(stats.found || 0).toLocaleString("id-ID");
            if (missing) missing.textContent = Number(stats.not_found || 0).toLocaleString("id-ID");
            if (failed) failed.textContent = Number(stats.failed || 0).toLocaleString("id-ID");
        } catch (error) {
            // Jangan gagalkan Ringkasan Knowledge Base jika endpoint histori sedang tidak tersedia.
            console.warn("Statistik histori pencarian belum dapat dimuat:", error);
        }
    }
'''


def prepare_js(source: str) -> tuple[str, str]:
    if PATCH_MARKER in source:
        return source, "Fungsi pemuatan statistik histori sudah terpasang."
    if "async function searchHistoryApi(path)" not in source:
        raise PatchError("admin-knowledge.js belum berisi fitur histori pencarian.")
    if "async function loadSearchHistory()" not in source:
        raise PatchError("Fungsi loadSearchHistory() tidak ditemukan.")
    refresh_pattern = re.compile(
        r'async function refreshOverview\(\)\s*\{\s*try\s*\{\s*await Promise\.all\(\[loadSummary\(\),\s*loadDocuments\(\)\]\);\s*\}\s*catch\s*\(error\)\s*\{\s*notify\("error",\s*"Gagal memperbarui dashboard",\s*error\.message\);\s*\}\s*\}',
        re.DOTALL,
    )
    if len(list(refresh_pattern.finditer(source))) != 1:
        raise PatchError("Fungsi refreshOverview() tidak sesuai bentuk yang diharapkan.")
    updated = refresh_pattern.sub(
        '''async function refreshOverview() {
        try { await Promise.all([loadSummary(), loadDocuments(), loadSearchHistoryStats()]); }
        catch (error) { notify("error", "Gagal memperbarui dashboard", error.message); }
    }''',
        source,
        count=1,
    )
    anchor = "    async function loadSearchHistory() {"
    if updated.count(anchor) != 1:
        raise PatchError("Anchor loadSearchHistory() tidak ditemukan tepat satu kali.")
    updated = updated.replace(anchor, JS_STATS_FUNCTION + "\n" + anchor, 1)
    if "loadSearchHistoryStats()" not in updated:
        raise PatchError("Pemanggilan pemuatan statistik tidak berhasil ditambahkan.")
    return updated, "Statistik histori akan dimuat di Ringkasan dan diperbarui saat tombol Refresh data digunakan."


def prepare_css(source: str) -> tuple[str, str]:
    css_marker = "/* KANIM_SEARCH_HISTORY_SUMMARY_STATS_PATCH_V1 */"
    if css_marker in source:
        return source, "Style judul statistik Ringkasan sudah terpasang."
    if ".ak-search-history-stats" not in source:
        raise PatchError("Style dasar statistik histori pencarian tidak ditemukan di admin-knowledge.css.")
    addition = r'''

/* KANIM_SEARCH_HISTORY_SUMMARY_STATS_PATCH_V1 */
.ak-search-history-summary-heading { display:flex; align-items:flex-end; justify-content:space-between; gap:12px; margin:22px 0 10px; }
.ak-search-history-summary-heading h2 { margin:0 0 4px; color:var(--admin-text); font-size:15px; font-weight:800; letter-spacing:-.2px; }
.ak-search-history-summary-heading p { margin:0; color:var(--admin-muted); font-size:11px; line-height:1.5; }
.ak-search-history-stats { grid-template-columns:repeat(4,minmax(0,1fr)); margin:0 0 21px; }
@media (max-width:1000px) { .ak-search-history-stats { grid-template-columns:repeat(2,minmax(0,1fr)); } }
@media (max-width:520px) { .ak-search-history-stats { grid-template-columns:repeat(2,minmax(0,1fr)); } }
'''
    return source.rstrip() + addition + "\n", "Style kelompok Statistik Pencarian Chatbot ditambahkan."


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Menempatkan statistik histori pencarian pada halaman Ringkasan tanpa mengganti statistik Knowledge Base."
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="Periksa perubahan tanpa menulis file.")
    mode.add_argument("--apply", action="store_true", help="Terapkan patch dengan backup otomatis.")
    args = parser.parse_args()

    root = Path.cwd()
    targets = {
        Path("templates/adminpage.html"): prepare_template,
        Path("static/js/admin-knowledge.js"): prepare_js,
        Path("static/css/admin-knowledge.css"): prepare_css,
    }
    planned: dict[Path, str] = {}
    messages: list[str] = []
    try:
        for relative, transform in targets.items():
            path = root / relative
            if not path.is_file():
                raise PatchError(f"File tidak ditemukan: {relative.as_posix()}")
            original = path.read_text(encoding="utf-8")
            updated, message = transform(original)
            planned[path] = updated
            state = "SUDAH SESUAI" if original == updated else "SIAP"
            messages.append(f"[{state}] {relative.as_posix()} — {message}")
    except Exception as error:
        print(f"[GAGAL] {error}")
        print("Tidak ada file yang diubah.")
        return 2

    for message in messages:
        print(message)
    changed = {path: content for path, content in planned.items() if path.read_text(encoding="utf-8") != content}
    if args.check:
        print("\n[CHECK] Semua target valid. " + ("Tidak ada perubahan diperlukan." if not changed else "Patch siap diterapkan."))
        return 0
    if not changed:
        print("\n[SUDAH SESUAI] Semua perubahan sudah terpasang.")
        return 0

    backup_root = root / BACKUP_DIR
    backup_root.mkdir(parents=True, exist_ok=True)
    backups: dict[Path, Path] = {}
    replaced: list[Path] = []
    try:
        for path in changed:
            relative = path.relative_to(root)
            backup = backup_root / (relative.as_posix().replace("/", "__") + ".bak")
            if not backup.exists():
                shutil.copy2(path, backup)
            backups[path] = backup
        for path, content in changed.items():
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", newline="", dir=path.parent,
                prefix=path.name + ".", suffix=".tmp", delete=False,
            ) as handle:
                temp_path = Path(handle.name)
                handle.write(content)
                handle.flush()
            temp_path.replace(path)
            replaced.append(path)
    except Exception as error:
        for path in reversed(replaced):
            backup = backups.get(path)
            if backup and backup.exists():
                shutil.copy2(backup, path)
        print(f"[GAGAL] Penerapan dibatalkan: {error}")
        print("File yang sudah sempat diganti dikembalikan dari backup.")
        return 3

    print("\n[BERHASIL] Statistik Pencarian Chatbot sekarang tampil di halaman Ringkasan.")
    print("[INFO] Enam statistik Knowledge Base tetap utuh; empat statistik pencarian berada di kelompok terpisah.")
    print("[INFO] Histori Pencarian tetap menampilkan filter dan tabel histori.")
    print(f"[BACKUP] {backup_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

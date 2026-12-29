from __future__ import annotations

import argparse
import os
import shutil
import tempfile
from pathlib import Path

ROOT = Path.cwd()
HTML_PATH = ROOT / "templates" / "adminpage.html"
CSS_PATH = ROOT / "static" / "css" / "admin-knowledge.css"
TEMPLATE_PATH = ROOT / "static" / "templates" / "template_partial_update.docx"
BACKUP_ROOT = ROOT / "backup" / "admin_dataset_template"

PDF_BADGE = '<span class="admin-format-badge">PDF</span>'
DOWNLOAD_MARKER = "templates/template_partial_update.docx"
CSS_MARKER = "/* Template dataset download action */"

DOWNLOAD_ACTION = '''<div class="ak-template-actions">
                        <a class="ak-button ak-button-light ak-template-download"
                           href="{{ url_for('static', filename='templates/template_partial_update.docx') }}"
                           download="Template_Dataset_Partial_Update.docx"
                           aria-label="Unduh template dataset untuk partial update">
                            <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 3v12m-5-5 5 5 5-5M5 17v4h14v-4"/></svg>
                            <span>Unduh Template Dataset</span>
                        </a>
                        <span class="admin-format-badge">PDF</span>
                    </div>'''

CSS_APPEND = '''\n\n/* Template dataset download action */
.ak-template-actions {
    display: flex;
    align-items: center;
    justify-content: flex-end;
    flex: 0 0 auto;
    gap: 10px;
}
.ak-template-download {
    text-decoration: none;
}
.ak-template-download svg {
    width: 16px;
    height: 16px;
    fill: none;
    stroke: currentColor;
    stroke-width: 1.8;
    stroke-linecap: round;
    stroke-linejoin: round;
}
@media (max-width: 600px) {
    .ak-template-actions {
        align-items: stretch;
        flex-direction: column;
    }
    .ak-template-actions .ak-button {
        white-space: normal;
    }
}
'''


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _build_changes() -> dict[Path, str]:
    if not HTML_PATH.is_file():
        raise FileNotFoundError(f"File tidak ditemukan: {HTML_PATH.relative_to(ROOT)}")
    if not CSS_PATH.is_file():
        raise FileNotFoundError(f"File tidak ditemukan: {CSS_PATH.relative_to(ROOT)}")
    if not TEMPLATE_PATH.is_file() or TEMPLATE_PATH.stat().st_size == 0:
        raise FileNotFoundError(
            "Template DOCX belum ditemukan. Pastikan ZIP diekstrak ke folder utama proyek."
        )

    html = _read_text(HTML_PATH)
    css = _read_text(CSS_PATH)

    html_has_link = DOWNLOAD_MARKER in html
    css_has_styles = CSS_MARKER in css
    if html_has_link and css_has_styles:
        print("[SUDAH TERPASANG] Tombol unduh template sudah tersedia.")
        return {}
    if html_has_link != css_has_styles:
        raise RuntimeError(
            "Patch terpasang sebagian (HTML/CSS tidak seragam). Pulihkan backup atau "
            "periksa kedua file sebelum mencoba lagi."
        )

    count = html.count(PDF_BADGE)
    if count != 1:
        raise RuntimeError(
            f"Penanda PDF yang diharapkan ditemukan {count} kali pada adminpage.html; "
            "file tidak diubah."
        )
    if css_has_styles:
        raise RuntimeError("Style tombol sudah ada tetapi tautan HTML belum ada; file tidak diubah.")

    updated_html = html.replace(PDF_BADGE, DOWNLOAD_ACTION, 1)
    updated_css = css.rstrip() + CSS_APPEND
    return {HTML_PATH: updated_html, CSS_PATH: updated_css}


def _backup_path(path: Path) -> Path:
    relative = path.relative_to(ROOT)
    safe_name = relative.as_posix().replace("/", "__") + ".bak"
    return BACKUP_ROOT / safe_name


def _atomic_write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_name = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="", dir=path.parent,
            prefix=f".{path.name}.", suffix=".tmp", delete=False
        ) as handle:
            temp_name = handle.name
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_name, path)
    finally:
        if temp_name and os.path.exists(temp_name):
            os.unlink(temp_name)


def check() -> bool:
    try:
        changes = _build_changes()
        if changes:
            print("[SIAP] adminpage.html: tombol unduh dapat ditambahkan.")
            print("[SIAP] admin-knowledge.css: style tombol dapat ditambahkan.")
        print(f"[SIAP] Template DOCX tersedia ({TEMPLATE_PATH.stat().st_size:,} bytes).")
        print("CHECK BERHASIL. Jalankan --apply untuk menerapkan patch.")
        return True
    except Exception as exc:
        print(f"CHECK GAGAL: {exc}")
        return False


def apply() -> bool:
    try:
        changes = _build_changes()
        if not changes:
            print("Tidak ada perubahan yang diperlukan.")
            return True

        # Prepare every backup before writing the first project file.
        backups: dict[Path, Path] = {}
        for path in changes:
            backup = _backup_path(path)
            backup.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, backup)
            backups[path] = backup
            print(f"[BACKUP] {path.relative_to(ROOT)} -> {backup.relative_to(ROOT)}")

        written: list[Path] = []
        try:
            for path, content in changes.items():
                _atomic_write(path, content)
                written.append(path)
                print(f"[OK] {path.relative_to(ROOT)}")
        except Exception:
            for path in reversed(written):
                shutil.copy2(backups[path], path)
                print(f"[ROLLBACK] {path.relative_to(ROOT)}")
            raise

        # Verify the actual template reference and style marker after writes.
        if DOWNLOAD_MARKER not in _read_text(HTML_PATH) or CSS_MARKER not in _read_text(CSS_PATH):
            raise RuntimeError("Verifikasi akhir gagal setelah penulisan.")
        print("PATCH BERHASIL. Tombol Unduh Template Dataset sudah ditambahkan.")
        print("Template: static/templates/template_partial_update.docx")
        print("Backup: backup/admin_dataset_template/")
        return True
    except Exception as exc:
        print(f"PATCH GAGAL: {exc}")
        return False


def main() -> int:
    parser = argparse.ArgumentParser(description="Pasang tombol unduh template dataset partial update.")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--check", action="store_true", help="Periksa kesiapan tanpa mengubah file.")
    group.add_argument("--apply", action="store_true", help="Terapkan patch dengan backup otomatis.")
    args = parser.parse_args()
    if args.apply:
        return 0 if apply() else 1
    return 0 if check() else 1


if __name__ == "__main__":
    raise SystemExit(main())

from __future__ import annotations

import argparse
import os
import shutil
import tempfile
from pathlib import Path

ROOT = Path.cwd()
BACKUP_ROOT = ROOT / "backup" / "admin_audit_history"

API_START = '@admin_kb_bp.get("/audit-logs")'
API_END = '@admin_kb_bp.post("/partial-update")'
JS_START = '    async function loadAudit() {'
JS_END = '    function bindEvents() {'
HTML_OLD = '<thead><tr><th>Waktu</th><th>Pelaku</th><th>Aksi</th><th>Entitas</th><th>Deskripsi</th></tr></thead>'

API_REPLACEMENT = r'''@admin_kb_bp.get("/audit-logs")
@login_required
def audit_logs():
    """Return human-readable content history with per-Chunk content versions."""
    limit = _safe_int(request.args.get("limit"), 50, 1, 200)
    offset = _safe_int(request.args.get("offset"), 0, 0, 1000000)
    visible_entities = (
        "chunks", "documents", "document_headings", "document_subheadings",
        "headings", "subheadings", "single_master_partial_update",
    )
    placeholders = ",".join("?" for _ in visible_entities)

    def parse_json(value, fallback):
        try:
            parsed = json.loads(value or "")
            return parsed if isinstance(parsed, type(fallback)) else fallback
        except (TypeError, ValueError, json.JSONDecodeError):
            return fallback

    conn = _connect()
    try:
        total = conn.execute(
            f"SELECT COUNT(*) FROM audit_logs WHERE entity_type IN ({placeholders})",
            visible_entities,
        ).fetchone()[0]
        rows = conn.execute(
            f"""SELECT al.audit_id, al.actor_name, al.actor_type, al.action,
                       al.entity_type, al.entity_id, al.document_id,
                       al.old_values, al.new_values, al.changed_fields,
                       al.description, al.created_at,
                       d.original_filename AS document_name,
                       h.heading_text, s.subheading_text,
                       c.chunk_index, c.total_chunks
                FROM audit_logs al
                LEFT JOIN documents d ON d.document_id=al.document_id
                LEFT JOIN chunks c
                  ON al.entity_type='chunks' AND c.chunk_id=al.entity_id
                LEFT JOIN document_subheadings ds
                  ON ds.document_subheading_id=c.document_subheading_id
                LEFT JOIN document_headings dh
                  ON dh.document_heading_id=ds.document_heading_id
                LEFT JOIN headings h ON h.heading_id=dh.heading_id
                LEFT JOIN subheadings s ON s.subheading_id=ds.subheading_id
                WHERE al.entity_type IN ({placeholders})
                ORDER BY al.audit_id DESC LIMIT ? OFFSET ?""",
            (*visible_entities, limit, offset),
        ).fetchall()

        logs = [dict(row) for row in rows]
        chunk_ids = sorted({
            str(row["entity_id"]) for row in logs
            if row["entity_type"] == "chunks" and row["entity_id"]
        })

        # Version means content revision of one Chunk. Initial content is V1;
        # only a real display/retrieval text change increments the version.
        versions_by_audit = {}
        if chunk_ids:
            marks = ",".join("?" for _ in chunk_ids)
            history = conn.execute(
                f"""SELECT audit_id, entity_id, action, changed_fields, old_values, new_values
                    FROM audit_logs
                    WHERE entity_type='chunks' AND entity_id IN ({marks})
                      AND action IN ('CREATE','UPDATE','DELETE')
                    ORDER BY audit_id ASC""",
                chunk_ids,
            ).fetchall()
            current_versions = {}
            deleted_chunks = set()
            for item in history:
                chunk_id = str(item["entity_id"])
                action = str(item["action"]).upper()
                current = current_versions.get(chunk_id, 1)
                old_values = parse_json(item["old_values"], {})
                new_values = parse_json(item["new_values"], {})
                if action == "CREATE":
                    if chunk_id in deleted_chunks:
                        current += 1
                    else:
                        current = max(1, current)
                    current_versions[chunk_id] = current
                    deleted_chunks.discard(chunk_id)
                    versions_by_audit[item["audit_id"]] = {
                        "version_from": None,
                        "version_to": current,
                        "version_label": f"V{current} (awal)",
                        "content_changed": False,
                    }
                elif action == "UPDATE":
                    changed_content = any(
                        old_values.get(field) != new_values.get(field)
                        for field in ("display_text", "retrieval_text")
                        if field in old_values or field in new_values
                    )
                    if changed_content:
                        next_version = current + 1
                        versions_by_audit[item["audit_id"]] = {
                            "version_from": current,
                            "version_to": next_version,
                            "version_label": f"V{current} → V{next_version}",
                            "content_changed": True,
                        }
                        current = next_version
                    else:
                        versions_by_audit[item["audit_id"]] = {
                            "version_from": current,
                            "version_to": current,
                            "version_label": f"V{current} (metadata)",
                            "content_changed": False,
                        }
                    current_versions[chunk_id] = current
                elif action == "DELETE":
                    versions_by_audit[item["audit_id"]] = {
                        "version_from": current,
                        "version_to": None,
                        "version_label": f"V{current} → dihapus",
                        "content_changed": False,
                    }
                    deleted_chunks.add(chunk_id)

        friendly_actions = {
            "CREATE": "Data ditambahkan",
            "UPDATE": "Data diperbarui",
            "DELETE": "Data dihapus",
            "RESTORE": "Data dipulihkan",
            "UPLOAD": "Dokumen diunggah",
            "PROCESS": "Dokumen diproses",
            "REPROCESS": "Dokumen diproses ulang",
            "ARCHIVE": "Dokumen diarsipkan",
        }
        entity_names = {
            "documents": "Dokumen",
            "document_headings": "Heading pada dokumen",
            "document_subheadings": "Subheading pada dokumen",
            "headings": "Heading",
            "subheadings": "Subheading",
            "single_master_partial_update": "Pembaruan dokumen",
        }

        for log in logs:
            old_values = parse_json(log.get("old_values"), {})
            new_values = parse_json(log.get("new_values"), {})
            log["old_text"] = old_values.get("display_text")
            log["new_text"] = new_values.get("display_text")
            log["document_name"] = log.get("document_name") or "Knowledge Base"
            if log["entity_type"] == "chunks":
                version = versions_by_audit.get(log["audit_id"], {})
                log.update(version)
                action = str(log["action"]).upper()
                if action == "CREATE":
                    log["action_label"] = "Chunk ditambahkan"
                    log["change_summary"] = "Chunk baru ditambahkan ke Knowledge Base."
                elif action == "UPDATE" and version.get("content_changed"):
                    log["action_label"] = "Isi Chunk diperbarui"
                    log["change_summary"] = "Teks Chunk mengalami perubahan."
                elif action == "UPDATE":
                    log["action_label"] = "Informasi Chunk diperbarui"
                    log["change_summary"] = "Informasi pendukung Chunk diperbarui; isi teks tetap."
                else:
                    log["action_label"] = "Chunk dihapus"
                    log["change_summary"] = "Chunk dihapus dari Knowledge Base."
                log["chunk_index"] = log.get("chunk_index") or old_values.get("chunk_index") or new_values.get("chunk_index")
                log["total_chunks"] = log.get("total_chunks") or old_values.get("total_chunks") or new_values.get("total_chunks")
            else:
                log["action_label"] = f"{entity_names.get(log['entity_type'], 'Data Knowledge Base')} — {friendly_actions.get(str(log['action']).upper(), str(log['action']))}"
                log["change_summary"] = log.get("description") or "Perubahan data tersimpan."
                log["version_label"] = "—"

            # Keep internal identifiers and serialized JSON out of the browser payload.
            for key in ("entity_id", "old_values", "new_values", "changed_fields"):
                log.pop(key, None)

        return jsonify({"success": True, "total": total, "logs": logs})
    except Exception:
        logger.exception("Gagal mengambil riwayat perubahan Knowledge Base.")
        return _error("Gagal mengambil riwayat perubahan.", 500)
    finally:
        conn.close()


'''

JS_REPLACEMENT = r'''    async function loadAudit() {
        const tbody = $("#auditRows");
        if (!tbody) return;
        tbody.innerHTML = '<tr><td colspan="5" class="ak-empty">Memuat riwayat perubahan…</td></tr>';
        try {
            const data = await api("/audit-logs?limit=100");
            tbody.replaceChildren();
            if (!data.logs.length) {
                const row = document.createElement("tr");
                const cell = appendCell(row, "Belum ada perubahan.", "ak-empty");
                cell.colSpan = 5;
                tbody.append(row);
                return;
            }

            data.logs.forEach(log => {
                const row = document.createElement("tr");
                row.className = log.entity_type === "chunks" ? "ak-audit-row-chunk" : "ak-audit-row-other";

                appendCell(row, formatDate(log.created_at));
                appendCell(row, log.actor_name || "Sistem");

                const locationCell = document.createElement("td");
                const location = document.createElement("div");
                location.className = "ak-audit-location";
                const documentName = document.createElement("span");
                documentName.className = "ak-audit-document";
                documentName.textContent = log.document_name || "Knowledge Base";
                location.append(documentName);
                if (log.heading_text) {
                    const heading = document.createElement("div");
                    heading.className = "ak-audit-heading";
                    heading.textContent = `Heading: ${log.heading_text}`;
                    location.append(heading);
                }
                if (log.subheading_text) {
                    const subheading = document.createElement("div");
                    subheading.className = "ak-audit-subheading";
                    subheading.textContent = `Subheading: ${log.subheading_text}`;
                    location.append(subheading);
                }
                if (log.chunk_index != null) {
                    const chunk = document.createElement("span");
                    chunk.className = "ak-audit-chunk";
                    chunk.textContent = `Chunk ${log.chunk_index}${log.total_chunks ? ` dari ${log.total_chunks}` : ""}`;
                    location.append(chunk);
                }
                if (!log.heading_text && !log.subheading_text && log.chunk_index == null) {
                    const summary = document.createElement("div");
                    summary.className = "ak-audit-subheading";
                    summary.textContent = log.description || "Perubahan pada Knowledge Base";
                    location.append(summary);
                }
                locationCell.append(location);
                row.append(locationCell);

                const changeCell = document.createElement("td");
                const change = document.createElement("div");
                change.className = "ak-audit-change";
                const action = document.createElement("strong");
                action.className = "ak-audit-action-label";
                action.textContent = log.action_label || "Perubahan data";
                const summary = document.createElement("p");
                summary.textContent = log.change_summary || log.description || "Perubahan tersimpan.";
                change.append(action, summary);

                if (log.entity_type === "chunks" && log.action === "UPDATE"
                    && (typeof log.old_text === "string" || typeof log.new_text === "string")) {
                    const details = document.createElement("details");
                    details.className = "ak-audit-diff";
                    const toggle = document.createElement("summary");
                    toggle.textContent = "Lihat isi sebelum & sesudah";
                    const before = document.createElement("div");
                    before.className = "ak-audit-diff-item";
                    const beforeLabel = document.createElement("strong");
                    beforeLabel.textContent = "Sebelum";
                    const beforeText = document.createElement("p");
                    beforeText.textContent = log.old_text || "(kosong)";
                    before.append(beforeLabel, beforeText);
                    const after = document.createElement("div");
                    after.className = "ak-audit-diff-item";
                    const afterLabel = document.createElement("strong");
                    afterLabel.textContent = "Sesudah";
                    const afterText = document.createElement("p");
                    afterText.textContent = log.new_text || "(kosong)";
                    after.append(afterLabel, afterText);
                    details.append(toggle, before, after);
                    change.append(details);
                }
                changeCell.append(change);
                row.append(changeCell);

                const versionCell = document.createElement("td");
                const version = document.createElement("span");
                version.className = `ak-audit-version${log.version_from != null && log.version_to != null && log.version_to > log.version_from ? " is-updated" : ""}`;
                version.textContent = log.version_label || "—";
                versionCell.append(version);
                row.append(versionCell);
                tbody.append(row);
            });
        } catch (error) {
            tbody.replaceChildren();
            const row = document.createElement("tr");
            const cell = appendCell(row, error.message, "ak-empty");
            cell.colSpan = 5;
            tbody.append(row);
        }
    }

'''

CSS_APPEND = r'''

/* Human-readable Knowledge Base change history */
.ak-audit-table { min-width: 1020px; }
.ak-audit-table th:nth-child(1) { width: 120px; }
.ak-audit-table th:nth-child(2) { width: 190px; }
.ak-audit-table th:nth-child(3) { width: 31%; }
.ak-audit-table th:nth-child(4) { width: 42%; }
.ak-audit-table th:nth-child(5) { width: 135px; }
.ak-audit-table td { vertical-align: top; line-height: 1.55; }
.ak-audit-location { display: flex; flex-direction: column; align-items: flex-start; gap: 5px; min-width: 220px; }
.ak-audit-document { color: #9690a2; font-size: 10px; overflow-wrap: anywhere; }
.ak-audit-heading { color: #393447; font-size: 12px; font-weight: 800; line-height: 1.5; overflow-wrap: anywhere; }
.ak-audit-subheading { color: #686275; font-size: 11px; line-height: 1.5; overflow-wrap: anywhere; }
.ak-audit-chunk { display: inline-flex; align-items: center; padding: 4px 7px; border-radius: 6px; color: #6753a8; background: #f2eeff; font-size: 10px; font-weight: 800; }
.ak-audit-change { min-width: 260px; }
.ak-audit-action-label { display: block; color: #393447; font-size: 12px; }
.ak-audit-change > p { margin: 4px 0 0; color: #777183; font-size: 11px; line-height: 1.55; }
.ak-audit-diff { margin-top: 9px; border: 1px solid #ebe7f1; border-radius: 8px; background: #fcfbff; }
.ak-audit-diff summary { padding: 7px 9px; color: #6544d8; font-size: 10px; font-weight: 750; cursor: pointer; }
.ak-audit-diff-item { padding: 8px 9px; border-top: 1px solid #eeeaf4; }
.ak-audit-diff-item strong { display: block; margin-bottom: 4px; color: #777183; font-size: 10px; }
.ak-audit-diff-item p { max-height: 150px; margin: 0; overflow: auto; color: #514d5d; font-size: 11px; line-height: 1.6; white-space: pre-wrap; overflow-wrap: anywhere; }
.ak-audit-version { display: inline-flex; align-items: center; padding: 6px 9px; border: 1px solid #e5e1ed; border-radius: 8px; color: #696477; background: #f8f7fa; font-size: 11px; font-weight: 850; white-space: nowrap; }
.ak-audit-version.is-updated { border-color: #d9d0f8; color: #5738be; background: #f2eeff; }
.ak-audit-row-chunk:hover { background: #fcfbff; }
.ak-audit-row-other td { background: #fdfcff; }
.ak-audit-version-note { margin: 0; padding: 11px 15px; border-bottom: 1px solid var(--admin-border); color: #777183; background: #fcfbff; font-size: 11px; line-height: 1.6; }
@media (max-width: 760px) {
    .ak-audit-table { min-width: 920px; }
    .ak-audit-location { min-width: 190px; }
    .ak-audit-change { min-width: 240px; }
}
'''


def replace_once(text: str, start: str, end: str, replacement: str, label: str) -> tuple[str, bool]:
    first = text.find(start)
    if first < 0:
        if replacement.strip() in text:
            return text, False
        raise RuntimeError(f"Penanda awal {label} tidak ditemukan.")
    last = text.find(end, first + len(start))
    if last < 0:
        raise RuntimeError(f"Penanda akhir {label} tidak ditemukan.")
    return text[:first] + replacement + text[last:], True


def build_changes() -> dict[Path, str]:
    api_path = ROOT / "database" / "knowladgebase" / "admin_api.py"
    js_path = ROOT / "static" / "js" / "admin-knowledge.js"
    html_path = ROOT / "templates" / "adminpage.html"
    css_path = ROOT / "static" / "css" / "admin-knowledge.css"
    for path in (api_path, js_path, html_path, css_path):
        if not path.is_file():
            raise RuntimeError(f"File proyek tidak ditemukan: {path.relative_to(ROOT)}")

    api = api_path.read_text(encoding="utf-8")
    js = js_path.read_text(encoding="utf-8")
    html = html_path.read_text(encoding="utf-8")
    css = css_path.read_text(encoding="utf-8")

    if "import json" not in api.split("\n")[:30]:
        api = api.replace("import hashlib\n", "import hashlib\nimport json\n", 1)
    api, api_changed = replace_once(api, API_START, API_END, API_REPLACEMENT, "endpoint audit log")

    js, js_changed = replace_once(js, JS_START, JS_END, JS_REPLACEMENT, "fungsi loadAudit")

    if "ak-audit-version-note" not in html:
        if HTML_OLD not in html:
            raise RuntimeError("Header tabel audit lama tidak ditemukan di templates/adminpage.html.")
        html = html.replace(
            HTML_OLD,
            '<thead><tr><th>Waktu</th><th>Pelaku</th><th>Bagian yang diubah</th><th>Keterangan perubahan</th><th>Versi</th></tr></thead>',
            1,
        )
        html = html.replace(
            '<div class="ak-table-wrap"><table class="ak-table"><thead><tr><th>Waktu</th><th>Pelaku</th><th>Bagian yang diubah</th><th>Keterangan perubahan</th><th>Versi</th></tr></thead>',
            '<p class="ak-audit-version-note">Versi dihitung per Chunk: konten pertama adalah V1. Setiap perubahan isi menaikkan versi, sedangkan pembuatan ulang embedding tidak mengubah versi konten.</p><div class="ak-table-wrap"><table class="ak-table ak-audit-table"><thead><tr><th>Waktu</th><th>Pelaku</th><th>Bagian yang diubah</th><th>Keterangan perubahan</th><th>Versi</th></tr></thead>',
            1,
        )
    else:
        html = html.replace('class="ak-table"><thead><tr><th>Waktu</th><th>Pelaku</th><th>Bagian yang diubah</th>', 'class="ak-table ak-audit-table"><thead><tr><th>Waktu</th><th>Pelaku</th><th>Bagian yang diubah</th>', 1)

    if "/* Human-readable Knowledge Base change history */" not in css:
        css = css.rstrip() + "\n" + CSS_APPEND + "\n"

    return {
        api_path: api,
        js_path: js,
        html_path: html,
        css_path: css,
    }


def write_atomically(changes: dict[Path, str]) -> None:
    originals = {path: path.read_bytes() for path in changes}
    BACKUP_ROOT.mkdir(parents=True, exist_ok=True)
    backups: dict[Path, Path] = {}
    for path in changes:
        rel = path.relative_to(ROOT)
        backup = BACKUP_ROOT / (rel.as_posix().replace("/", "__") + ".bak")
        backup.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, backup)
        backups[path] = backup

    replaced: list[Path] = []
    try:
        for path, content in changes.items():
            fd, temp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
            try:
                with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
                    handle.write(content)
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(temp_name, path)
                replaced.append(path)
            finally:
                if os.path.exists(temp_name):
                    os.unlink(temp_name)
    except Exception:
        for path in reversed(replaced):
            path.write_bytes(originals[path])
        raise

    print(f"Backup tersimpan di: {BACKUP_ROOT.relative_to(ROOT)}")
    for path in changes:
        print(f"[OK] {path.relative_to(ROOT)}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Rapikan riwayat perubahan Knowledge Base dan tampilkan versi Chunk.")
    parser.add_argument("--check", action="store_true", help="Periksa kecocokan file tanpa mengubah apa pun.")
    parser.add_argument("--apply", action="store_true", help="Terapkan patch dan buat backup otomatis.")
    args = parser.parse_args()
    if not args.check and not args.apply:
        args.check = True

    try:
        changes = build_changes()
    except Exception as error:
        print(f"[GAGAL] {error}")
        print("Tidak ada file proyek yang diubah.")
        return 1

    if args.check:
        print("[CHECK BERHASIL] Semua file cocok dan siap diperbarui.")
        if not args.apply:
            print("Jalankan dengan --apply untuk menerapkan perubahan.")
        return 0

    try:
        write_atomically(changes)
    except Exception as error:
        print(f"[GAGAL] Penerapan patch dibatalkan: {error}")
        return 1
    print("\n[SELESAI] Tampilan Riwayat Perubahan telah diperbarui.")
    print("Versi dihitung dari perubahan isi setiap Chunk; aktivitas embedding tidak dihitung sebagai versi konten.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

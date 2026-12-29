from __future__ import annotations

import argparse
import os
import shutil
import tempfile
from pathlib import Path

PATCH_MARKER = "KANIM_SEARCH_HISTORY_SELECTED_HEADING_ONLY_V1"
BACKUP_DIR = Path("backup") / "search_history_selected_heading"

NEW_COLLECTOR = r'''def collect_search_history_topics(result: dict[str, Any]) -> list[dict[str, Any]]:
    """Keep only the Heading/Subheading explicitly selected by semantic retrieval.

    Do not infer topic lists from globally retrieved/rescued chunks. Those chunks
    can belong to other headings and made the Admin history panel look like a
    full Knowledge Base catalogue instead of the selected retrieval target.
    """
    retrieval = result.get("retrieval") or {}
    if not isinstance(retrieval, dict):
        retrieval = {}
    analysis = result.get("analysis") or {}
    if not isinstance(analysis, dict):
        analysis = {}
    plan = retrieval.get("query_plan") or {}
    if not isinstance(plan, dict):
        plan = {}

    topics: dict[str, dict[str, Any]] = {}

    def add_topic(
        heading_id: Any = None,
        heading_name: Any = None,
        subheading_name: Any = None,
    ) -> None:
        name = str(heading_name or "").strip()
        hid = str(heading_id or "").strip() or None
        if not name and not hid:
            return
        key = hid or f"name:{name.casefold()}"
        entry = topics.setdefault(key, {
            "heading_id": hid,
            "heading_name": name or hid or "Heading tidak diketahui",
            "subheadings": set(),
            "selected": True,
            "retrieved": False,
        })
        if name and (not entry["heading_name"] or entry["heading_name"] == entry["heading_id"]):
            entry["heading_name"] = name
        if subheading_name:
            sub = str(subheading_name).strip()
            if sub:
                entry["subheadings"].add(sub)

    # `entities` are the Heading(s) actually selected by Semantic Query Understanding.
    for entity in plan.get("entities") or []:
        if isinstance(entity, dict):
            add_topic(entity.get("heading_id"), entity.get("heading"))

    # `facets` are the Subheading(s) selected under those selected Headings.
    for facet in plan.get("facets") or []:
        if isinstance(facet, dict):
            add_topic(facet.get("heading_id"), None, facet.get("facet"))

    # Compatibility fallback for older retrieval result shapes. It is used only
    # when no explicit entity was supplied; broad/global searches remain empty.
    if not topics and analysis.get("heading_id") and analysis.get("heading"):
        add_topic(analysis.get("heading_id"), analysis.get("heading"), analysis.get("subheading"))

    return [
        {
            "heading_id": item["heading_id"],
            "heading_name": item["heading_name"],
            "subheadings": sorted(item["subheadings"], key=str.casefold),
            "selected": True,
            "retrieved": False,
        }
        for item in topics.values()
    ]
'''

NEW_RENDERER = r'''    function renderSearchHistory(records) {
        const tbody = $("#searchHistoryRows");
        if (!tbody) return;
        tbody.replaceChildren();
        if (!records.length) {
            const row = document.createElement("tr");
            const cell = appendCell(row, "Tidak ada histori yang cocok dengan filter.", "ak-empty");
            cell.colSpan = 5;
            tbody.append(row);
            return;
        }

        records.forEach(record => {
            const row = document.createElement("tr");
            appendCell(row, formatDate(record.created_at));
            appendCell(row, record.visitor || "Pengunjung");

            const question = appendCell(row, "");
            question.replaceChildren();
            question.className = "ak-search-history-question";
            const questionText = document.createElement("div");
            questionText.textContent = record.question || "—";
            question.append(questionText);
            if (record.effective_question && record.effective_question !== record.question) {
                const effective = document.createElement("small");
                effective.textContent = `Query lanjutan: ${record.effective_question}`;
                question.append(effective);
            }

            const topicCell = appendCell(row, "");
            topicCell.replaceChildren();
            topicCell.className = "ak-search-history-topics";

            // Show only Heading/Subheading selected by retrieval. Do not display
            // extra headings that appear only as global/rescue chunk candidates.
            const selectedTopics = (record.headings || []).filter(topic => topic && topic.selected);
            if (!selectedTopics.length) {
                const muted = document.createElement("span");
                muted.className = "ak-history-muted";
                muted.textContent = record.legacy
                    ? "Belum tercatat pada histori lama"
                    : "Tidak ada Heading spesifik yang dipilih oleh retrieval";
                topicCell.append(muted);
            } else {
                selectedTopics.forEach(topic => {
                    const group = document.createElement("div");
                    group.className = "ak-search-history-topic";
                    const heading = document.createElement("strong");
                    heading.textContent = topic.heading_name || "Heading";
                    group.append(heading);

                    const flag = document.createElement("small");
                    flag.textContent = "Dipilih oleh retrieval";
                    group.append(flag);

                    (topic.subheadings || []).forEach(name => {
                        const sub = document.createElement("small");
                        sub.className = "ak-search-history-subheading";
                        sub.textContent = `↳ ${name}`;
                        group.append(sub);
                    });
                    topicCell.append(group);
                });
            }

            const resultCell = appendCell(row, "");
            resultCell.replaceChildren();
            const badge = document.createElement("span");
            badge.className = "ak-history-result";
            if (record.legacy) {
                badge.classList.add("is-legacy");
                badge.textContent = "Histori lama";
            } else if (record.found) {
                badge.classList.add("is-found");
                badge.textContent = "Ditemukan";
            } else if (["error", "search_error", "embedding_failed", "understanding_error"].includes(record.status)) {
                badge.classList.add("is-error");
                badge.textContent = "Gangguan pencarian";
            } else if (record.status === "out_of_domain") {
                badge.classList.add("is-legacy");
                badge.textContent = "Di luar cakupan";
            } else {
                badge.classList.add("is-missing");
                badge.textContent = "Tidak ditemukan";
            }
            resultCell.append(badge);
            tbody.append(row);
        });
    }
'''


def replace_function(source: str, start_marker: str, end_marker: str, replacement: str, label: str) -> str:
    start = source.find(start_marker)
    if start < 0:
        raise ValueError(f"{label}: fungsi awal tidak ditemukan.")
    end = source.find(end_marker, start)
    if end < 0:
        raise ValueError(f"{label}: batas akhir fungsi tidak ditemukan.")
    # Keep the end marker; replace only the requested function body.
    return source[:start] + replacement + "\n\n" + source[end:]


def transform_app(source: str) -> tuple[str, str]:
    if PATCH_MARKER in source:
        return source, "Fungsi pencatatan hanya Heading terpilih sudah terpasang."
    if "KANIM_CHAT_SEARCH_HISTORY_PATCH_V1" not in source:
        raise ValueError("app.py belum memiliki fitur histori pencarian. Pasang patch histori pencarian terlebih dahulu.")
    updated = replace_function(
        source,
        "def collect_search_history_topics(result: dict[str, Any]) -> list[dict[str, Any]]:",
        "def _search_history_row(",
        NEW_COLLECTOR.rstrip(),
        "app.py collect_search_history_topics()",
    )
    marker_line = "# KANIM_CHAT_SEARCH_HISTORY_PATCH_V1\n\n"
    function_start = updated.find("def collect_search_history_topics(")
    if function_start < 0:
        raise ValueError("app.py: fungsi collector tidak ditemukan setelah perubahan.")
    updated = updated[:function_start] + f"# {PATCH_MARKER}\n" + updated[function_start:]
    return updated, "Pencatatan baru dibatasi ke query_plan.entities dan query_plan.facets."


def transform_js(source: str) -> tuple[str, str]:
    if PATCH_MARKER in source:
        return source, "Tampilan hanya Heading terpilih sudah terpasang."
    if "KANIM_CHAT_SEARCH_HISTORY_PATCH_V1" not in source:
        raise ValueError("admin-knowledge.js belum memiliki tampilan histori pencarian.")
    updated = replace_function(
        source,
        "    function renderSearchHistory(records) {",
        "    async function loadSearchHistory() {",
        NEW_RENDERER.rstrip(),
        "admin-knowledge.js renderSearchHistory()",
    )
    # Add a one-time marker next to the newly inserted renderer.
    marker = "    // " + PATCH_MARKER + "\n"
    anchor = "    function renderSearchHistory(records) {"
    if updated.count(anchor) != 1:
        raise ValueError("admin-knowledge.js: validasi fungsi renderSearchHistory() gagal.")
    updated = updated.replace(anchor, marker + anchor, 1)
    if "record.headings.forEach(topic =>" in updated:
        raise ValueError("admin-knowledge.js: renderer lama masih memproses seluruh Heading.")
    if "filter(topic => topic && topic.selected)" not in updated:
        raise ValueError("admin-knowledge.js: filter Heading terpilih tidak ditemukan.")
    return updated, "Tampilan hanya menampilkan Heading dan Subheading yang dipilih retrieval."


def prepare(root: Path) -> tuple[dict[Path, str], list[str]]:
    transforms = {
        Path("app.py"): transform_app,
        Path("static/js/admin-knowledge.js"): transform_js,
    }
    planned: dict[Path, str] = {}
    messages: list[str] = []
    for relative, transform in transforms.items():
        path = root / relative
        if not path.is_file():
            raise FileNotFoundError(f"File target tidak ditemukan: {relative}")
        original = path.read_text(encoding="utf-8")
        updated, message = transform(original)
        planned[path] = updated
        status = "SUDAH SESUAI" if updated == original else "SIAP"
        messages.append(f"[{status}] {relative} — {message}")
    return planned, messages


def apply(root: Path) -> None:
    planned, messages = prepare(root)
    for message in messages:
        print(message)
    changed = {path: data for path, data in planned.items() if path.read_text(encoding="utf-8") != data}
    if not changed:
        print("\nPatch sudah terpasang. Tidak ada file yang perlu diubah.")
        return

    backup_root = root / BACKUP_DIR
    backup_root.mkdir(parents=True, exist_ok=True)
    backups: dict[Path, Path] = {}
    for path in changed:
        relative = path.relative_to(root)
        backup_path = backup_root / (relative.as_posix().replace("/", "__") + ".bak")
        shutil.copy2(path, backup_path)
        backups[path] = backup_path

    written: list[Path] = []
    try:
        for path, data in changed.items():
            fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
            try:
                with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
                    handle.write(data)
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(temp_name, path)
                written.append(path)
            finally:
                if os.path.exists(temp_name):
                    os.unlink(temp_name)
    except Exception:
        for path in reversed(written):
            shutil.copy2(backups[path], path)
        raise

    print(f"\nPatch berhasil diterapkan. Backup: {backup_root}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Batasi histori pencarian Admin ke Heading/Subheading yang dipilih retrieval."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--check", action="store_true", help="Periksa perubahan tanpa menulis file.")
    group.add_argument("--apply", action="store_true", help="Terapkan perubahan dengan backup otomatis.")
    args = parser.parse_args()
    try:
        planned, messages = prepare(Path.cwd())
        if args.check:
            for message in messages:
                print(message)
            print("\nPemeriksaan selesai. Tidak ada file yang diubah.")
        else:
            apply(Path.cwd())
        return 0
    except Exception as error:
        print(f"\nPATCH DIBATALKAN: {type(error).__name__}: {error}")
        print("Tidak ada perubahan file aplikasi bila preflight gagal.")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

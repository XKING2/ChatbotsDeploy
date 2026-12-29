from __future__ import annotations

import argparse
import os
import shutil
import tempfile
from pathlib import Path

PATCH_MARKER = "KANIM_SEARCH_HISTORY_PRIMARY_RETRIEVAL_V2"
BACKUP_DIR = Path("backup") / "search_history_primary_retrieval"

COLLECTOR_AND_CONTENT = r'''# KANIM_SEARCH_HISTORY_PRIMARY_RETRIEVAL_V2

def collect_search_history_topics(result: dict[str, Any]) -> list[dict[str, Any]]:
    """Return exactly one primary Heading and one primary Subheading.

    Values follow the same summary used by ImmigrationChatbot's terminal report:
    analysis.heading, analysis.subheading, selected_headings and query_scope.
    We do not build a list from all candidates or global-rescue chunks.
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

    scope = str(
        result.get("query_scope")
        or analysis.get("query_scope")
        or retrieval.get("query_scope")
        or plan.get("query_scope")
        or ""
    ).strip().lower()
    found = bool(result.get("found"))

    if scope == "global":
        return [{
            "heading_id": None,
            "heading_name": "Global",
            "subheadings": ["Global"],
            "selected": True,
            "retrieved": False,
        }]

    if not found:
        return [{
            "heading_id": None,
            "heading_name": "Tidak ditemukan",
            "subheadings": ["Tidak ditemukan"],
            "selected": True,
            "retrieved": False,
        }]

    heading_id = str(analysis.get("heading_id") or "").strip() or None
    heading_name = str(analysis.get("heading") or "").strip()
    subheading_id = str(analysis.get("subheading_id") or "").strip() or None
    subheading_name = str(analysis.get("subheading") or "").strip()

    # Multi-entity / older result compatibility: use only the first selected item.
    if not heading_name:
        selected = analysis.get("selected_headings") or []
        if isinstance(selected, list) and selected:
            first = selected[0]
            if isinstance(first, dict):
                heading_id = heading_id or str(first.get("heading_id") or "").strip() or None
                heading_name = str(first.get("heading") or first.get("name") or "").strip()
            else:
                heading_name = str(first or "").strip()

    if not heading_name:
        entities = plan.get("entities") or []
        if entities and isinstance(entities[0], dict):
            heading_id = heading_id or str(entities[0].get("heading_id") or "").strip() or None
            heading_name = str(entities[0].get("heading") or "").strip()

    if not subheading_name:
        facets = plan.get("facets") or []
        selected_facet = None
        for facet in facets:
            if not isinstance(facet, dict):
                continue
            facet_heading_id = str(facet.get("heading_id") or "").strip()
            if heading_id and facet_heading_id and facet_heading_id != heading_id:
                continue
            selected_facet = facet
            break
        if selected_facet:
            subheading_id = subheading_id or str(selected_facet.get("subheading_id") or "").strip() or None
            subheading_name = str(selected_facet.get("facet") or selected_facet.get("subheading") or "").strip()

    chunks = [
        item for item in (retrieval.get("relevant_chunks") or [])
        if isinstance(item, dict) and item.get("type") == "chunk"
    ]
    best = retrieval.get("best_candidate") or {}
    if isinstance(best, dict) and best.get("type") == "chunk":
        chunks = [best] + [item for item in chunks if item.get("id") != best.get("id")]

    # If semantic selection has no singular label (e.g. broad search), use the
    # top retrieved Chunk's own Heading/Subheading. Still emit only one pair.
    if not heading_name and chunks:
        heading_name = str(chunks[0].get("heading") or "").strip()
        heading_id = heading_id or str(chunks[0].get("heading_id") or "").strip() or None
    if not subheading_name and chunks:
        subheading_name = str(chunks[0].get("subheading") or "").strip()

    return [{
        "heading_id": heading_id,
        "heading_name": heading_name or "Tidak ditentukan",
        "subheadings": [subheading_name or "Tidak ditentukan"],
        "selected": True,
        "retrieved": bool(chunks),
    }]


def collect_search_history_content(result: dict[str, Any]) -> str | None:
    """Return the top Chunk content that belongs to the selected Heading/Subheading."""
    retrieval = result.get("retrieval") or {}
    if not isinstance(retrieval, dict):
        return None
    if not bool(result.get("found")):
        return None

    analysis = result.get("analysis") or {}
    if not isinstance(analysis, dict):
        analysis = {}
    scope = str(
        result.get("query_scope")
        or analysis.get("query_scope")
        or retrieval.get("query_scope")
        or ""
    ).strip().lower()

    best = retrieval.get("best_candidate") or {}
    chunks = [
        item for item in (retrieval.get("relevant_chunks") or [])
        if isinstance(item, dict) and item.get("type") == "chunk"
    ]
    if isinstance(best, dict) and best.get("type") == "chunk":
        chunks = [best] + [item for item in chunks if item.get("id") != best.get("id")]
    if not chunks:
        return None

    # For Global, keep the single top-ranked Chunk across the whole KB.
    if scope == "global":
        value = chunks[0].get("content") or chunks[0].get("document")
        return str(value).strip() if value else None

    topics = collect_search_history_topics(result)
    topic = topics[0] if topics else {}
    heading_id = str(topic.get("heading_id") or "").strip()
    heading_name = str(topic.get("heading_name") or "").strip().casefold()
    subheading_name = str((topic.get("subheadings") or [""])[0] or "").strip().casefold()

    # Prefer a Chunk that matches BOTH selected labels. Never display content
    # from a different global-rescue heading as though it belonged to the match.
    for item in chunks:
        item_heading_id = str(item.get("heading_id") or "").strip()
        item_heading = str(item.get("heading") or "").strip().casefold()
        item_subheading = str(item.get("subheading") or "").strip().casefold()
        heading_matches = (
            (heading_id and item_heading_id == heading_id)
            or (heading_name and item_heading == heading_name)
        )
        subheading_matches = subheading_name and item_subheading == subheading_name
        if heading_matches and subheading_matches:
            value = item.get("content") or item.get("document")
            return str(value).strip() if value else None

    # If selection came directly from the top Chunk (broad scope), exact match
    # is still enforced against the single pair stored above.
    return None
'''

ROW_CONTENT_OLD = '        "headings": topics,\n'
ROW_CONTENT_NEW = '        "headings": topics,\n        "retrieved_content": record.retrieved_content if record else None,\n'

PERSIST_OLD = '''        search_history.found = found
        search_history.headings.clear()
        for topic in collect_search_history_topics(result):
            search_history.headings.append(SearchHistoryHeading(
                heading_id=topic["heading_id"],
                heading_name=topic["heading_name"],
                subheading_names=json.dumps(topic["subheadings"], ensure_ascii=False),
                selected=topic["selected"],
                retrieved=topic["retrieved"],
            ))
'''
PERSIST_NEW = '''        search_history.found = found
        search_history.retrieved_content = collect_search_history_content(result)
        search_history.headings.clear()
        for topic in collect_search_history_topics(result):
            search_history.headings.append(SearchHistoryHeading(
                heading_id=topic["heading_id"],
                heading_name=topic["heading_name"],
                subheading_names=json.dumps(topic["subheadings"], ensure_ascii=False),
                selected=topic["selected"],
                retrieved=topic["retrieved"],
            ))
'''

JS_RENDERER = r'''    // KANIM_SEARCH_HISTORY_PRIMARY_RETRIEVAL_V2
    function renderSearchHistory(records) {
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
            topicCell.className = "ak-search-history-topics";
            const topic = (record.headings || [])[0] || null;
            const isGlobal = String(record.query_scope || "").toLowerCase() === "global";
            const isNotFound = !record.found && !isGlobal && !record.legacy;

            const heading = document.createElement("strong");
            const subheading = document.createElement("small");
            subheading.className = "ak-search-history-subheading";
            if (isGlobal) {
                heading.textContent = "Global";
                subheading.textContent = "↳ Global";
            } else if (isNotFound) {
                heading.textContent = "Tidak ditemukan";
                subheading.textContent = "↳ Tidak ditemukan";
            } else if (topic) {
                heading.textContent = topic.heading_name || "Tidak ditentukan";
                const sub = (topic.subheadings || [])[0] || "Tidak ditentukan";
                subheading.textContent = `↳ ${sub}`;
            } else {
                heading.textContent = record.legacy ? "Histori lama" : "Tidak ditentukan";
                subheading.textContent = record.legacy
                    ? "↳ Metadata retrieval belum tersedia"
                    : "↳ Tidak ditentukan";
            }
            topicCell.append(heading, subheading);

            const contentBox = document.createElement("details");
            contentBox.className = "ak-search-history-content-details";
            const summary = document.createElement("summary");
            summary.textContent = "Lihat isi Chunk teratas";
            const content = document.createElement("div");
            content.className = "ak-search-history-content";
            content.textContent = record.retrieved_content || (
                record.legacy
                    ? "Histori lama belum menyimpan isi hasil retrieval."
                    : isNotFound
                        ? "Tidak ada Chunk yang ditemukan."
                        : "Tidak ada Chunk yang cocok dengan Heading/Subheading terpilih."
            );
            contentBox.append(summary, content);
            topicCell.append(contentBox);

            const resultCell = appendCell(row, "");
            const badge = document.createElement("span");
            badge.className = "ak-history-result";
            if (record.legacy) {
                badge.classList.add("is-legacy");
                badge.textContent = "Histori lama";
            } else if (["error", "search_error", "embedding_failed", "understanding_error"].includes(record.status)) {
                badge.classList.add("is-error");
                badge.textContent = "Gangguan pencarian";
            } else if (record.found) {
                badge.classList.add("is-found");
                badge.textContent = "Ditemukan";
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

CSS_APPEND = r'''

/* KANIM_SEARCH_HISTORY_PRIMARY_RETRIEVAL_V2 */
.ak-search-history-topics { min-width: 290px; max-width: 560px; }
.ak-search-history-topics > strong { display:block; color:#393447; font-size:11px; line-height:1.5; overflow-wrap:anywhere; }
.ak-search-history-subheading { display:block; margin:3px 0 7px; color:#655a82; font-size:10px; line-height:1.5; overflow-wrap:anywhere; }
.ak-search-history-content-details { margin-top:7px; padding-top:6px; border-top:1px dashed #e9e4f0; }
.ak-search-history-content-details summary { color:var(--admin-primary); font-size:10px; font-weight:750; cursor:pointer; }
.ak-search-history-content { max-height:240px; margin-top:7px; padding:9px 10px; overflow:auto; border:1px solid #eeeaf4; border-radius:8px; color:#514d5d; background:#fcfbff; font-size:10px; line-height:1.65; white-space:pre-wrap; overflow-wrap:anywhere; }
'''


def replace_function(source: str, start_marker: str, end_marker: str, replacement: str, label: str) -> str:
    start = source.find(start_marker)
    if start < 0:
        raise ValueError(f"{label}: fungsi awal tidak ditemukan.")
    end = source.find(end_marker, start + len(start_marker))
    if end < 0:
        raise ValueError(f"{label}: batas akhir fungsi tidak ditemukan.")
    return source[:start] + replacement.rstrip() + "\n\n" + source[end:]


def replace_exact(source: str, old: str, new: str, label: str) -> str:
    count = source.count(old)
    if count != 1:
        raise ValueError(f"{label}: anchor harus ditemukan tepat satu kali; ditemukan {count}.")
    return source.replace(old, new, 1)


def transform_models(source: str) -> tuple[str, str]:
    if PATCH_MARKER in source and "retrieved_content = db.Column(db.Text" in source:
        return source, "Kolom isi Chunk teratas sudah tersedia."
    if "class SearchHistory(db.Model):" not in source:
        raise ValueError("models.py belum memiliki class SearchHistory. Pasang fitur Histori Pencarian terlebih dahulu.")
    anchor = '    found = db.Column(db.Boolean, nullable=False, default=False, index=True)\n'
    if "retrieved_content = db.Column(db.Text, nullable=True)" in source:
        updated = source
    else:
        updated = replace_exact(
            source, anchor,
            anchor + '    # ' + PATCH_MARKER + '\n    retrieved_content = db.Column(db.Text, nullable=True)\n',
            "models.py kolom retrieved_content",
        )
    return updated, "Kolom retrieved_content ditambahkan pada histori pencarian."


def transform_app(source: str) -> tuple[str, str]:
    if "def collect_search_history_topics(" not in source or "def _search_history_row(" not in source:
        raise ValueError("app.py belum memiliki pencatatan Histori Pencarian.")

    updated = source
    # Replace the old selected-heading collector with the one-pair collector.
    if PATCH_MARKER not in updated:
        updated = replace_function(
            updated,
            "def collect_search_history_topics(result: dict[str, Any]) -> list[dict[str, Any]]:",
            "def _search_history_row(",
            COLLECTOR_AND_CONTENT,
            "app.py primary retrieval collector",
        )
    else:
        # If app.py was partially patched, ensure the content helper exists.
        if "def collect_search_history_content(" not in updated:
            raise ValueError("app.py memiliki marker patch tetapi fungsi collect_search_history_content() tidak ada.")

    # Expose retrieved content through the admin history API.
    if '"retrieved_content": record.retrieved_content if record else None' not in updated:
        updated = replace_exact(
            updated, ROW_CONTENT_OLD, ROW_CONTENT_NEW,
            "app.py history response retrieved_content",
        )

    if 'search_history.retrieved_content = collect_search_history_content(result)' not in updated:
        updated = replace_exact(
            updated, PERSIST_OLD, PERSIST_NEW,
            "app.py save retrieved content",
        )

    # Migrate the existing application DB table in place; no new database is created.
    migration_marker = f"# {PATCH_MARKER} DB_COLUMN_MIGRATION"
    if migration_marker not in updated:
        anchor = '''    db.create_all()\n'''
        migration = f'''    db.create_all()\n\n    {migration_marker}\n    # Add the column to existing application databases; Knowledge Base SQLite is untouched.\n    if "chat_search_history" in db.inspect(db.engine).get_table_names():\n        _search_history_columns = {{\n            item["name"] for item in db.inspect(db.engine).get_columns("chat_search_history")\n        }}\n        if "retrieved_content" not in _search_history_columns:\n            with db.engine.begin() as _connection:\n                _connection.exec_driver_sql(\n                    "ALTER TABLE chat_search_history ADD COLUMN retrieved_content TEXT NULL"\n                )\n'''
        updated = replace_exact(updated, anchor, migration, "app.py existing chat DB migration")

    return updated, "Pencatatan memakai satu pasangan Heading/Subheading dan satu isi Chunk teratas."


def transform_js(source: str) -> tuple[str, str]:
    if "function renderSearchHistory(records) {" not in source or "async function loadSearchHistory() {" not in source:
        raise ValueError("admin-knowledge.js belum memiliki renderer Histori Pencarian.")
    if PATCH_MARKER not in source:
        updated = replace_function(
            source,
            "    function renderSearchHistory(records) {",
            "    async function loadSearchHistory() {",
            JS_RENDERER,
            "admin-knowledge.js search history renderer",
        )
    else:
        updated = source
    if "record.retrieved_content" not in updated:
        raise ValueError("Renderer tidak menggunakan field retrieved_content.")
    return updated, "Tampilan hanya satu Heading, satu Subheading, dan isi Chunk teratas."


def transform_template(source: str) -> tuple[str, str]:
    updated = source
    old = "<th>Heading / Subheading</th>"
    new = "<th>Heading / Subheading / Isi Chunk Teratas</th>"
    if new not in updated:
        updated = replace_exact(updated, old, new, "adminpage.html history table heading")
    return updated, "Judul kolom diperjelas untuk isi Chunk teratas."


def transform_css(source: str) -> tuple[str, str]:
    if PATCH_MARKER in source:
        return source, "Style konten Chunk teratas sudah tersedia."
    return source.rstrip() + CSS_APPEND + "\n", "Style isi Chunk teratas ditambahkan."


TRANSFORMS = {
    Path("models.py"): transform_models,
    Path("app.py"): transform_app,
    Path("static/js/admin-knowledge.js"): transform_js,
    Path("templates/adminpage.html"): transform_template,
    Path("static/css/admin-knowledge.css"): transform_css,
}


def prepare(root: Path):
    planned: dict[Path, str] = {}
    messages: list[str] = []
    for relative, transform in TRANSFORMS.items():
        path = root / relative
        if not path.is_file():
            raise FileNotFoundError(f"File target tidak ditemukan: {relative.as_posix()}")
        original = path.read_text(encoding="utf-8")
        updated, message = transform(original)
        planned[path] = updated
        state = "SUDAH SESUAI" if updated == original else "SIAP"
        messages.append(f"[{state}] {relative.as_posix()} — {message}")
    return planned, messages


def apply(root: Path) -> None:
    planned, messages = prepare(root)
    for message in messages:
        print(message)
    changed = {
        path: text for path, text in planned.items()
        if path.read_text(encoding="utf-8") != text
    }
    if not changed:
        print("\nPatch sudah terpasang. Tidak ada file yang perlu diubah.")
        return

    backup_root = root / BACKUP_DIR
    backup_root.mkdir(parents=True, exist_ok=True)
    backups: dict[Path, Path] = {}
    for path in changed:
        backup = backup_root / (path.relative_to(root).as_posix().replace("/", "__") + ".bak")
        shutil.copy2(path, backup)
        backups[path] = backup

    replaced: list[Path] = []
    temp_paths: list[Path] = []
    try:
        for path, text in changed.items():
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", newline="", delete=False,
                dir=path.parent, prefix=f".{path.name}.", suffix=".tmp",
            ) as handle:
                handle.write(text)
                handle.flush()
                os.fsync(handle.fileno())
                temp_path = Path(handle.name)
            temp_paths.append(temp_path)
            os.replace(temp_path, path)
            temp_paths.remove(temp_path)
            replaced.append(path)
    except Exception:
        for path in reversed(replaced):
            shutil.copy2(backups[path], path)
        raise
    finally:
        for temp_path in temp_paths:
            temp_path.unlink(missing_ok=True)

    print("\nPATCH BERHASIL DITERAPKAN.")
    print(f"Backup: {backup_root.relative_to(root)}")
    print("File yang diubah:")
    for path in changed:
        print(f" - {path.relative_to(root)}")
    print("Database Knowledge Base, embedding, dan retrieval engine tidak diubah.")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Tampilkan hanya Heading/Subheading utama dan isi Chunk teratas di Histori Pencarian KanimChat."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--check", action="store_true", help="Periksa perubahan tanpa mengubah file.")
    group.add_argument("--apply", action="store_true", help="Terapkan perubahan dengan backup otomatis.")
    parser.add_argument("--root", type=Path, default=Path.cwd(), help=argparse.SUPPRESS)
    args = parser.parse_args()
    root = args.root.resolve()
    try:
        planned, messages = prepare(root)
        if args.check:
            for message in messages:
                print(message)
            print("\nPemeriksaan berhasil. File belum diubah.")
        else:
            apply(root)
        return 0
    except Exception as error:
        print(f"\n[GAGAL] {type(error).__name__}: {error}")
        print("Tidak ada file yang diubah apabila preflight gagal.")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

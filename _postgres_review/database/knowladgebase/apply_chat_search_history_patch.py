from __future__ import annotations

import argparse
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Callable

PATCH_MARKER = "KANIM_CHAT_SEARCH_HISTORY_PATCH_V1"
BACKUP_DIRNAME = "chat_search_history"

MODEL_APPEND = r'''

# KANIM_CHAT_SEARCH_HISTORY_PATCH_V1
class SearchHistory(db.Model):
    """One row for each user question sent to the chatbot."""
    __tablename__ = "chat_search_history"

    id = db.Column(db.Integer, primary_key=True)
    user_message_id = db.Column(
        db.Integer, db.ForeignKey("messages.id", ondelete="CASCADE"),
        nullable=False, unique=True, index=True,
    )
    conversation_id = db.Column(
        db.Integer, db.ForeignKey("conversations.id", ondelete="CASCADE"),
        nullable=False, index=True,
    )
    session_id = db.Column(db.String(36), nullable=True, index=True)
    effective_question = db.Column(db.Text, nullable=True)
    query_scope = db.Column(db.String(40), nullable=True)
    status = db.Column(db.String(40), nullable=False, default="processing", index=True)
    found = db.Column(db.Boolean, nullable=False, default=False, index=True)
    created_at = db.Column(db.DateTime, nullable=False, default=datetime.utcnow, index=True)

    headings = db.relationship(
        "SearchHistoryHeading",
        backref="search_history",
        cascade="all, delete-orphan",
        order_by="SearchHistoryHeading.id",
    )


class SearchHistoryHeading(db.Model):
    """Heading/Subheading evidence associated with one chatbot search."""
    __tablename__ = "chat_search_history_headings"

    id = db.Column(db.Integer, primary_key=True)
    search_history_id = db.Column(
        db.Integer,
        db.ForeignKey("chat_search_history.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    heading_id = db.Column(db.String(128), nullable=True, index=True)
    heading_name = db.Column(db.String(500), nullable=False)
    subheading_names = db.Column(db.Text, nullable=False, default="[]")
    selected = db.Column(db.Boolean, nullable=False, default=False)
    retrieved = db.Column(db.Boolean, nullable=False, default=False)
'''

APP_IMPORT_OLD = "from models import Admin, Conversation, Message, db"
APP_IMPORT_NEW = "from models import (\n    Admin, Conversation, Message, SearchHistory, SearchHistoryHeading, db,\n)"
KB_IMPORT = "from database.knowladgebase.knowledge_base_db import (\n    DB_PATH as KNOWLEDGE_DB_PATH,\n    connect as connect_knowledge_db,\n)"

HELPERS = r'''

# KANIM_CHAT_SEARCH_HISTORY_PATCH_V1

def collect_search_history_topics(result: dict[str, Any]) -> list[dict[str, Any]]:
    """Collect only Heading/Subheading metadata actually identified by retrieval."""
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
        *,
        selected: bool = False,
        retrieved: bool = False,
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
            "selected": False,
            "retrieved": False,
        })
        if name and (not entry["heading_name"] or entry["heading_name"] == entry["heading_id"]):
            entry["heading_name"] = name
        if subheading_name:
            sub = str(subheading_name).strip()
            if sub:
                entry["subheadings"].add(sub)
        entry["selected"] = entry["selected"] or bool(selected)
        entry["retrieved"] = entry["retrieved"] or bool(retrieved)

    for entity in plan.get("entities") or []:
        if isinstance(entity, dict):
            add_topic(
                entity.get("heading_id"), entity.get("heading"),
                selected=True,
            )

    for facet in plan.get("facets") or []:
        if isinstance(facet, dict):
            add_topic(
                facet.get("heading_id"), None, facet.get("facet"),
                selected=True,
            )

    # The primary semantic interpretation is retained as a fallback for
    # retrieval statuses that did not produce any chunk candidates.
    add_topic(
        analysis.get("heading_id"), analysis.get("heading"),
        analysis.get("subheading"), selected=True,
    )

    for item in retrieval.get("relevant_chunks") or []:
        if not isinstance(item, dict) or item.get("type") != "chunk":
            continue
        add_topic(
            item.get("heading_id"), item.get("heading"), item.get("subheading"),
            retrieved=True,
        )

    best = retrieval.get("best_candidate") or {}
    if isinstance(best, dict) and best.get("type") == "chunk":
        add_topic(
            best.get("heading_id"), best.get("heading"), best.get("subheading"),
            retrieved=True,
        )

    return [
        {
            "heading_id": item["heading_id"],
            "heading_name": item["heading_name"],
            "subheadings": sorted(item["subheadings"], key=str.casefold),
            "selected": item["selected"],
            "retrieved": item["retrieved"],
        }
        for item in topics.values()
    ]


def _search_history_row(message: Message, conversation: Conversation, record: SearchHistory | None) -> dict[str, Any]:
    topics: list[dict[str, Any]] = []
    if record is not None:
        for topic in record.headings:
            try:
                subheadings = json.loads(topic.subheading_names or "[]")
            except (TypeError, ValueError):
                subheadings = []
            if not isinstance(subheadings, list):
                subheadings = []
            topics.append({
                "heading_id": topic.heading_id,
                "heading_name": topic.heading_name,
                "subheadings": [str(item) for item in subheadings],
                "selected": bool(topic.selected),
                "retrieved": bool(topic.retrieved),
            })

    session_id = str(conversation.session_id or "")
    created_at = message.created_at
    if created_at is not None and created_at.tzinfo is None:
        created_at = created_at.replace(tzinfo=timezone.utc)
    return {
        "id": message.id,
        "created_at": created_at.isoformat() if created_at else None,
        "time": format_wita(message.created_at),
        "visitor": f"Pengunjung #{session_id[:6].upper()}" if session_id else "Pengunjung",
        "question": message.content,
        "effective_question": record.effective_question if record else None,
        "query_scope": record.query_scope if record else None,
        "status": record.status if record else "legacy",
        "found": bool(record.found) if record else None,
        "legacy": record is None,
        "headings": topics,
    }
'''

CHAT_LOG_CREATE_OLD = '''        db.session.add(user_message)
        db.session.commit()'''
CHAT_LOG_CREATE_NEW = '''        db.session.add(user_message)
        db.session.flush()
        search_history = SearchHistory(
            user_message_id=user_message.id,
            conversation_id=conversation.id,
            session_id=session_id,
            created_at=user_message.created_at or datetime.utcnow(),
            status="processing",
            found=False,
        )
        db.session.add(search_history)
        db.session.commit()'''

CHAT_EXCEPTION_OLD = '''    except Exception:
        app.logger.exception("Gagal memproses pertanyaan chatbot.")
        # The user message is already committed so it remains visible in the
        # conversation history. No bot message is created for a failed answer.
        db.session.rollback()
        return json_error(
            "Terjadi kesalahan saat memproses pertanyaan. Silakan coba kembali.",
            500,
        )'''
CHAT_EXCEPTION_NEW = '''    except Exception:
        app.logger.exception("Gagal memproses pertanyaan chatbot.")
        # The original user question remains visible and its search is marked failed.
        db.session.rollback()
        try:
            search_history.status = "error"
            search_history.found = False
            db.session.commit()
        except Exception:
            db.session.rollback()
            app.logger.exception("Gagal mencatat status pencarian yang gagal.")
        return json_error(
            "Terjadi kesalahan saat memproses pertanyaan. Silakan coba kembali.",
            500,
        )'''

CHAT_SAVE_EXCEPTION_OLD = '''    except Exception:
        db.session.rollback()
        app.logger.exception("Gagal menyimpan jawaban chatbot.")
        return json_error(
            "Jawaban berhasil diproses, tetapi gagal disimpan ke database.",
            500,
        )'''
CHAT_SAVE_EXCEPTION_NEW = '''    except Exception:
        db.session.rollback()
        app.logger.exception("Gagal menyimpan jawaban chatbot.")
        try:
            search_history.status = "error"
            search_history.found = False
            db.session.commit()
        except Exception:
            db.session.rollback()
            app.logger.exception("Gagal mencatat status histori pencarian.")
        return json_error(
            "Jawaban berhasil diproses, tetapi gagal disimpan ke database.",
            500,
        )'''

CHAT_PERSIST_OLD = '''        bot_message = Message(
            conversation_id=conversation.id,
            role="bot",
            content=answer,
        )'''
CHAT_PERSIST_NEW = '''        search_history.effective_question = effective_question
        search_history.query_scope = str(result.get("query_scope") or "")[:40] or None
        search_history.status = str(result.get("status") or ("found" if found else "not_found"))[:40]
        search_history.found = found
        search_history.headings.clear()
        for topic in collect_search_history_topics(result):
            search_history.headings.append(SearchHistoryHeading(
                heading_id=topic["heading_id"],
                heading_name=topic["heading_name"],
                subheading_names=json.dumps(topic["subheadings"], ensure_ascii=False),
                selected=topic["selected"],
                retrieved=topic["retrieved"],
            ))

        bot_message = Message(
            conversation_id=conversation.id,
            role="bot",
            content=answer,
        )'''

ADMIN_ROUTES = r'''

# KANIM_CHAT_SEARCH_HISTORY_PATCH_V1
@app.route("/admin/api/search-history/headings", methods=["GET"])
@login_required
def admin_search_history_headings():
    """Return the current Heading master list for the admin filter."""
    try:
        conn = connect_knowledge_db(KNOWLEDGE_DB_PATH)
        try:
            rows = conn.execute(
                "SELECT heading_id, heading_text FROM headings ORDER BY heading_text COLLATE NOCASE"
            ).fetchall()
        finally:
            conn.close()
        counts = {
            row[0]: int(row[1])
            for row in db.session.query(
                SearchHistoryHeading.heading_id,
                db.func.count(db.func.distinct(SearchHistoryHeading.search_history_id)),
            )
            .filter(SearchHistoryHeading.heading_id.isnot(None))
            .group_by(SearchHistoryHeading.heading_id)
            .all()
        }
        return jsonify({
            "success": True,
            "headings": [
                {
                    "heading_id": row["heading_id"],
                    "heading_name": row["heading_text"],
                    "search_count": counts.get(row["heading_id"], 0),
                }
                for row in rows
            ],
        })
    except Exception:
        app.logger.exception("Gagal memuat daftar Heading untuk histori pencarian.")
        # Keep the page usable if the KB file is temporarily unavailable.
        rows = (
            db.session.query(
                SearchHistoryHeading.heading_id,
                SearchHistoryHeading.heading_name,
                db.func.count(db.func.distinct(SearchHistoryHeading.search_history_id)),
            )
            .filter(SearchHistoryHeading.heading_id.isnot(None))
            .group_by(SearchHistoryHeading.heading_id, SearchHistoryHeading.heading_name)
            .order_by(SearchHistoryHeading.heading_name.asc())
            .all()
        )
        return jsonify({
            "success": True,
            "headings": [
                {"heading_id": row[0], "heading_name": row[1], "search_count": int(row[2])}
                for row in rows
            ],
            "fallback": True,
        })


@app.route("/admin/api/search-history", methods=["GET"])
@login_required
def admin_search_history():
    """Show anonymized user questions and their recorded retrieval headings."""
    try:
        limit = max(1, min(int(request.args.get("limit", 25)), 100))
        offset = max(0, min(int(request.args.get("offset", 0)), 1_000_000))
    except (TypeError, ValueError):
        return jsonify({"success": False, "message": "Parameter halaman tidak valid."}), 400

    heading_id = request.args.get("heading_id", "").strip()
    result_filter = request.args.get("result", "all").strip().lower()
    query_text = request.args.get("q", "").strip()

    query = (
        db.session.query(Message, Conversation, SearchHistory)
        .join(Conversation, Message.conversation_id == Conversation.id)
        .outerjoin(SearchHistory, SearchHistory.user_message_id == Message.id)
        .filter(Message.role == "user")
    )
    if heading_id:
        query = query.filter(
            SearchHistory.headings.any(SearchHistoryHeading.heading_id == heading_id)
        )
    if query_text:
        query = query.filter(Message.content.ilike(f"%{query_text}%"))
    if result_filter == "found":
        query = query.filter(SearchHistory.id.isnot(None), SearchHistory.found.is_(True))
    elif result_filter == "not_found":
        query = query.filter(
            SearchHistory.id.isnot(None),
            SearchHistory.status.in_(["not_found", "context_empty"]),
        )
    elif result_filter == "failed":
        query = query.filter(
            SearchHistory.id.isnot(None),
            SearchHistory.status.in_(["error", "search_error", "embedding_failed", "understanding_error"]),
        )
    elif result_filter == "out_of_domain":
        query = query.filter(SearchHistory.id.isnot(None), SearchHistory.status == "out_of_domain")
    elif result_filter == "legacy":
        query = query.filter(SearchHistory.id.is_(None))
    elif result_filter not in {"", "all"}:
        return jsonify({"success": False, "message": "Filter hasil tidak dikenal."}), 400

    try:
        total = query.count()
        rows = (
            query.order_by(Message.created_at.desc(), Message.id.desc())
            .offset(offset)
            .limit(limit)
            .all()
        )
        records = [
            _search_history_row(message, conversation, record)
            for message, conversation, record in rows
        ]
        all_questions = Message.query.filter_by(role="user").count()
        recorded = SearchHistory.query.count()
        found_count = SearchHistory.query.filter_by(found=True).count()
        not_found_count = SearchHistory.query.filter(
            SearchHistory.status.in_(["not_found", "context_empty"])
        ).count()
        failed_count = SearchHistory.query.filter(
            SearchHistory.status.in_(["error", "search_error", "embedding_failed", "understanding_error"])
        ).count()
        return jsonify({
            "success": True,
            "total": total,
            "limit": limit,
            "offset": offset,
            "records": records,
            "stats": {
                "total": all_questions,
                "recorded": recorded,
                "found": found_count,
                "not_found": not_found_count,
                "failed": failed_count,
                "legacy": max(0, all_questions - recorded),
            },
        })
    except Exception:
        db.session.rollback()
        app.logger.exception("Gagal mengambil histori pencarian chatbot.")
        return jsonify({"success": False, "message": "Gagal mengambil histori pencarian."}), 500
'''

NAV_OLD = '''            <button type="button" class="admin-nav-link" data-view="audit">
                <svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/></svg>
                <span>Riwayat Perubahan</span>
            </button>'''
NAV_NEW = NAV_OLD + '''
            <button type="button" class="admin-nav-link" data-view="search-history">
                <svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="10.8" cy="10.8" r="6.8"/><path d="m16 16 5 5M8 10h6M8 13h4"/></svg>
                <span>Histori Pencarian</span>
            </button>'''

SEARCH_HISTORY_SECTION = r'''            <!-- KANIM_CHAT_SEARCH_HISTORY_PATCH_V1 -->
            <section class="ak-view" data-view-panel="search-history">
                <div class="admin-page-heading">
                    <div>
                        <div class="admin-breadcrumb">Dashboard <span>/</span> Histori Pencarian</div>
                        <h1>Histori Pencarian</h1>
                        <p>Daftar pertanyaan yang dikirim pengunjung dan Heading Knowledge Base yang terdeteksi saat pencarian.</p>
                    </div>
                    <div class="admin-heading-icon"><svg viewBox="0 0 24 24"><circle cx="10.8" cy="10.8" r="6.8"/><path d="m16 16 5 5M8 10h6M8 13h4"/></svg></div>
                </div>

                <div class="ak-stats-grid ak-search-history-stats" id="searchHistoryStats">
                    <article class="ak-stat-card"><span class="ak-stat-label">Total pertanyaan</span><strong class="ak-stat-number" id="searchHistoryTotal">—</strong><span class="ak-stat-hint">Semua pesan pengguna</span></article>
                    <article class="ak-stat-card"><span class="ak-stat-label">Informasi ditemukan</span><strong class="ak-stat-number" id="searchHistoryFound">—</strong><span class="ak-stat-hint">Pencarian dengan hasil</span></article>
                    <article class="ak-stat-card"><span class="ak-stat-label">Tidak ditemukan</span><strong class="ak-stat-number" id="searchHistoryNotFound">—</strong><span class="ak-stat-hint">Pencarian tanpa hasil</span></article>
                    <article class="ak-stat-card"><span class="ak-stat-label">Gangguan</span><strong class="ak-stat-number" id="searchHistoryFailed">—</strong><span class="ak-stat-hint">Pencarian yang gagal diproses</span></article>
                </div>

                <section class="admin-card ak-card">
                    <div class="admin-card-header">
                        <div class="admin-card-heading">
                            <div class="admin-card-icon"><svg viewBox="0 0 24 24"><circle cx="10.8" cy="10.8" r="6.8"/><path d="m16 16 5 5M8 10h6M8 13h4"/></svg></div>
                            <div><h2>Pertanyaan Pengunjung</h2><p>Filter pertanyaan berdasarkan Heading dan status hasil pencarian.</p></div>
                        </div>
                        <button type="button" class="ak-button ak-button-light" id="refreshSearchHistoryButton">Refresh</button>
                    </div>
                    <div class="ak-search-history-filters">
                        <label class="ak-field"><span>Filter Heading</span><select id="searchHistoryHeadingFilter"><option value="">Semua Heading</option></select></label>
                        <label class="ak-field"><span>Hasil pencarian</span><select id="searchHistoryResultFilter"><option value="all">Semua hasil</option><option value="found">Informasi ditemukan</option><option value="not_found">Tidak ditemukan</option><option value="failed">Gangguan pencarian</option><option value="out_of_domain">Di luar cakupan</option><option value="legacy">Histori lama</option></select></label>
                        <label class="ak-field ak-search-history-query"><span>Cari pertanyaan</span><input type="search" id="searchHistoryQuery" placeholder="Ketik kata kunci pertanyaan..."></label>
                        <button type="button" class="ak-button ak-button-primary" id="applySearchHistoryFilter">Terapkan filter</button>
                    </div>
                    <div class="ak-search-history-unsearched"><strong>Heading belum tercatat dicari</strong><p id="searchHistoryUnsearchedHeadings">Memuat data Heading…</p><small>Jumlah dihitung sejak fitur histori pencarian diaktifkan. Riwayat lama belum memiliki metadata Heading per pertanyaan.</small></div>
                    <div class="ak-table-wrap">
                        <table class="ak-table ak-search-history-table">
                            <thead><tr><th>Waktu</th><th>Pengunjung</th><th>Pertanyaan</th><th>Heading / Subheading</th><th>Hasil</th></tr></thead>
                            <tbody id="searchHistoryRows"><tr><td colspan="5" class="ak-empty">Memuat histori pencarian…</td></tr></tbody>
                        </table>
                    </div>
                    <div class="ak-pagination">
                        <span id="searchHistoryPaginationInfo">—</span>
                        <div><button type="button" class="ak-button ak-button-light ak-button-small" id="prevSearchHistoryButton" disabled>Sebelumnya</button><button type="button" class="ak-button ak-button-light ak-button-small" id="nextSearchHistoryButton" disabled>Berikutnya</button></div>
                    </div>
                </section>
                <div class="ak-note"><strong>Catatan data</strong><p>Riwayat pertanyaan lama tetap ditampilkan. Untuk data sebelum fitur ini dipasang, Heading dan hasil retrieval mungkin belum tercatat sehingga ditandai sebagai Histori lama. Pengunjung ditampilkan dengan ID sesi anonim, bukan identitas pribadi.</p></div>
            </section>
'''

JS_STATE_OLD = '''        editingChunk: null,
    };'''
JS_STATE_NEW = '''        editingChunk: null,
        searchHistoryOffset: 0,
        searchHistoryLimit: 25,
        searchHistoryTotal: 0,
    };'''

JS_TITLE_OLD = '''            audit: "Riwayat Perubahan",
        };'''
JS_TITLE_NEW = '''            audit: "Riwayat Perubahan",
            "search-history": "Histori Pencarian",
        };'''
JS_SHOW_OLD = '''        if (name === "audit") loadAudit();'''
JS_SHOW_NEW = '''        if (name === "audit") loadAudit();
        if (name === "search-history") {
            loadSearchHistoryHeadings();
            loadSearchHistory();
        }'''

JS_FUNCTIONS = r'''

    // KANIM_CHAT_SEARCH_HISTORY_PATCH_V1
    async function searchHistoryApi(path) {
        const response = await fetch(`/admin/api/search-history${path}`, {
            credentials: "same-origin",
        });
        let data;
        try { data = await response.json(); }
        catch { throw new Error(`Server mengembalikan respons tidak valid (${response.status}).`); }
        if (!response.ok || data.success === false) {
            throw new Error(data.message || `Permintaan gagal (${response.status}).`);
        }
        return data;
    }

    async function loadSearchHistoryHeadings() {
        const select = $("#searchHistoryHeadingFilter");
        if (!select) return;
        const selected = select.value;
        try {
            const data = await searchHistoryApi("/headings");
            select.replaceChildren(new Option("Semua Heading", ""));
            const unsearched = [];
            (data.headings || []).forEach(item => {
                const count = Number(item.search_count || 0);
                const suffix = count === 0 ? " · belum tercatat" : ` · ${count} pencarian`;
                select.add(new Option(`${item.heading_name}${suffix}`, item.heading_id));
                if (count === 0) unsearched.push(item.heading_name);
            });
            const unsearchedNode = $("#searchHistoryUnsearchedHeadings");
            if (unsearchedNode) {
                unsearchedNode.textContent = unsearched.length
                    ? unsearched.join(" · ")
                    : "Semua Heading sudah memiliki pencarian tercatat.";
            }
            if ([...select.options].some(option => option.value === selected)) {
                select.value = selected;
            }
        } catch (error) {
            notify("error", "Gagal memuat daftar Heading", error.message);
        }
    }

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
            if (!record.headings?.length) {
                const muted = document.createElement("span");
                muted.className = "ak-history-muted";
                muted.textContent = record.legacy ? "Belum tercatat pada histori lama" : "Heading belum teridentifikasi";
                topicCell.append(muted);
            } else {
                record.headings.forEach(topic => {
                    const group = document.createElement("div");
                    group.className = "ak-search-history-topic";
                    const heading = document.createElement("strong");
                    heading.textContent = topic.heading_name || "Heading";
                    group.append(heading);
                    const flags = [];
                    if (topic.selected) flags.push("Terdeteksi");
                    if (topic.retrieved) flags.push("Hasil retrieval");
                    if (flags.length) {
                        const flag = document.createElement("small");
                        flag.textContent = flags.join(" · ");
                        group.append(flag);
                    }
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

    async function loadSearchHistory() {
        const tbody = $("#searchHistoryRows");
        if (!tbody) return;
        setLoading(tbody, "Memuat histori pencarian…");
        const params = new URLSearchParams({
            limit: state.searchHistoryLimit,
            offset: state.searchHistoryOffset,
            heading_id: $("#searchHistoryHeadingFilter")?.value || "",
            result: $("#searchHistoryResultFilter")?.value || "all",
            q: $("#searchHistoryQuery")?.value.trim() || "",
        });
        try {
            const data = await searchHistoryApi(`?${params.toString()}`);
            state.searchHistoryTotal = Number(data.total || 0);
            renderSearchHistory(data.records || []);
            const stats = data.stats || {};
            const total = $("#searchHistoryTotal"); if (total) total.textContent = Number(stats.total || 0).toLocaleString("id-ID");
            const found = $("#searchHistoryFound"); if (found) found.textContent = Number(stats.found || 0).toLocaleString("id-ID");
            const missing = $("#searchHistoryNotFound"); if (missing) missing.textContent = Number(stats.not_found || 0).toLocaleString("id-ID");
            const failed = $("#searchHistoryFailed"); if (failed) failed.textContent = Number(stats.failed || 0).toLocaleString("id-ID");
            const from = state.searchHistoryTotal ? state.searchHistoryOffset + 1 : 0;
            const to = Math.min(state.searchHistoryOffset + state.searchHistoryLimit, state.searchHistoryTotal);
            const info = $("#searchHistoryPaginationInfo");
            if (info) info.textContent = state.searchHistoryTotal ? `Menampilkan ${from}–${to} dari ${state.searchHistoryTotal} pertanyaan` : "Tidak ada pertanyaan";
            const prev = $("#prevSearchHistoryButton"); if (prev) prev.disabled = state.searchHistoryOffset <= 0;
            const next = $("#nextSearchHistoryButton"); if (next) next.disabled = state.searchHistoryOffset + state.searchHistoryLimit >= state.searchHistoryTotal;
        } catch (error) {
            setLoading(tbody, error.message);
            notify("error", "Gagal memuat histori pencarian", error.message);
        }
    }
'''

JS_EVENTS_OLD = '''        $("#refreshAuditButton")?.addEventListener("click", loadAudit);'''
JS_EVENTS_NEW = JS_EVENTS_OLD + r'''
        $("#refreshSearchHistoryButton")?.addEventListener("click", () => {
            loadSearchHistoryHeadings();
            loadSearchHistory();
        });
        $("#applySearchHistoryFilter")?.addEventListener("click", () => {
            state.searchHistoryOffset = 0;
            loadSearchHistory();
        });
        $("#searchHistoryQuery")?.addEventListener("keydown", event => {
            if (event.key === "Enter") {
                event.preventDefault();
                state.searchHistoryOffset = 0;
                loadSearchHistory();
            }
        });
        $("#searchHistoryHeadingFilter")?.addEventListener("change", () => {
            state.searchHistoryOffset = 0;
            loadSearchHistory();
        });
        $("#searchHistoryResultFilter")?.addEventListener("change", () => {
            state.searchHistoryOffset = 0;
            loadSearchHistory();
        });
        $("#prevSearchHistoryButton")?.addEventListener("click", () => {
            state.searchHistoryOffset = Math.max(0, state.searchHistoryOffset - state.searchHistoryLimit);
            loadSearchHistory();
        });
        $("#nextSearchHistoryButton")?.addEventListener("click", () => {
            state.searchHistoryOffset += state.searchHistoryLimit;
            loadSearchHistory();
        });'''

CSS_APPEND = r'''

/* KANIM_CHAT_SEARCH_HISTORY_PATCH_V1 */
.ak-search-history-stats { margin-top: 0; }
.ak-search-history-filters {
    display: grid;
    grid-template-columns: minmax(190px, 1.1fr) minmax(170px, .85fr) minmax(220px, 1.3fr) auto;
    align-items: end;
    gap: 11px;
    padding: 16px 18px;
    border-bottom: 1px solid var(--admin-border);
    background: #fff;
}
.ak-search-history-filters .ak-button { min-height: 39px; }
.ak-search-history-table { min-width: 860px; }
.ak-search-history-unsearched { padding: 12px 18px; border-bottom: 1px solid var(--admin-border); background: #fcfbff; }
.ak-search-history-unsearched strong { display: block; margin-bottom: 4px; color: #4f4380; font-size: 11px; }
.ak-search-history-unsearched p { margin: 0 0 4px; color: #625b73; font-size: 11px; line-height: 1.6; overflow-wrap: anywhere; }
.ak-search-history-unsearched small { color: #9690a2; font-size: 9px; line-height: 1.5; }
.ak-search-history-question { min-width: 260px; max-width: 440px; line-height: 1.6 !important; overflow-wrap: anywhere; }
.ak-search-history-question small { display: block; margin-top: 5px; color: #938da0; font-size: 10px; }
.ak-search-history-topics { min-width: 220px; }
.ak-search-history-topic { display: flex; flex-direction: column; gap: 3px; padding: 3px 0 6px; }
.ak-search-history-topic + .ak-search-history-topic { border-top: 1px dashed #eeeaf4; padding-top: 7px; }
.ak-search-history-topic strong { color: #393447; font-size: 11px; }
.ak-search-history-topic small { color: #948da1; font-size: 9px; }
.ak-search-history-topic .ak-search-history-subheading { color: #655a82; font-size: 10px; }
.ak-history-muted { color: #9993a7; font-size: 10px; }
.ak-history-result { display: inline-flex; padding: 5px 8px; border-radius: 999px; font-size: 10px; font-weight: 750; white-space: nowrap; }
.ak-history-result.is-found { color: #237348; background: #eef8f1; }
.ak-history-result.is-missing { color: #8b5c11; background: #fff5df; }
.ak-history-result.is-error { color: #9b3832; background: #fff0ef; }
.ak-history-result.is-legacy { color: #696477; background: #f1eff5; }
@media (max-width: 900px) {
    .ak-search-history-filters { grid-template-columns: 1fr 1fr; }
    .ak-search-history-query { grid-column: 1 / -1; }
    .ak-search-history-filters .ak-button { width: 100%; }
}
@media (max-width: 520px) {
    .ak-search-history-filters { grid-template-columns: 1fr; padding: 13px; }
    .ak-search-history-query { grid-column: auto; }
}
'''


def replace_once(content: str, old: str, new: str, label: str) -> str:
    count = content.count(old)
    if count != 1:
        raise ValueError(f"{label}: anchor harus ditemukan tepat 1 kali, ditemukan {count} kali")
    return content.replace(old, new, 1)


def transform_models(content: str) -> str:
    if PATCH_MARKER in content:
        return content
    if "class Message(db.Model):" not in content:
        raise ValueError("models.py: class Message tidak ditemukan")
    return content.rstrip() + MODEL_APPEND + "\n"


def transform_app(content: str) -> str:
    if PATCH_MARKER in content:
        return content
    content = replace_once(content, "import os\nimport uuid\n", "import json\nimport os\nimport uuid\n", "app.py import json")
    content = replace_once(content, APP_IMPORT_OLD, APP_IMPORT_NEW, "app.py import models")
    content = replace_once(content, "from database.knowladgebase.admin_api import admin_kb_bp\n", "from database.knowladgebase.admin_api import admin_kb_bp\n" + KB_IMPORT + "\n", "app.py import KB connection")
    content = replace_once(content, "def json_error(message: str, status_code: int):\n    return jsonify({\"success\": False, \"error\": message}), status_code\n", "def json_error(message: str, status_code: int):\n    return jsonify({\"success\": False, \"error\": message}), status_code\n" + HELPERS, "app.py helper insertion")
    content = replace_once(content, CHAT_LOG_CREATE_OLD, CHAT_LOG_CREATE_NEW, "chat question history creation")
    content = replace_once(content, CHAT_EXCEPTION_OLD, CHAT_EXCEPTION_NEW, "chat processing failure logging")
    content = replace_once(content, CHAT_PERSIST_OLD, CHAT_PERSIST_NEW, "chat retrieval metadata persistence")
    content = replace_once(content, CHAT_SAVE_EXCEPTION_OLD, CHAT_SAVE_EXCEPTION_NEW, "chat answer save failure logging")
    anchor = "# ---------------------------------------------------------------------------\n# Admin authentication and dashboard\n# ---------------------------------------------------------------------------"
    content = replace_once(content, anchor, ADMIN_ROUTES + "\n\n" + anchor, "admin search history routes")
    return content


def transform_template(content: str) -> str:
    if PATCH_MARKER in content:
        return content
    content = replace_once(content, NAV_OLD, NAV_NEW, "admin navigation insertion")
    anchor = "            <!-- AUDIT LOG -->"
    content = replace_once(content, anchor, SEARCH_HISTORY_SECTION + "\n" + anchor, "admin search history view insertion")
    return content


def transform_js(content: str) -> str:
    if PATCH_MARKER in content:
        return content
    content = replace_once(content, JS_STATE_OLD, JS_STATE_NEW, "JS search history state")
    content = replace_once(content, JS_TITLE_OLD, JS_TITLE_NEW, "JS search history title")
    content = replace_once(content, JS_SHOW_OLD, JS_SHOW_NEW, "JS show search history view")
    content = replace_once(content, "    function bindEvents() {", JS_FUNCTIONS + "\n\n    function bindEvents() {", "JS search history functions")
    content = replace_once(content, JS_EVENTS_OLD, JS_EVENTS_NEW, "JS search history events")
    return content


def transform_css(content: str) -> str:
    if PATCH_MARKER in content:
        return content
    return content.rstrip() + CSS_APPEND + "\n"


TRANSFORMS: dict[str, Callable[[str], str]] = {
    "models.py": transform_models,
    "app.py": transform_app,
    "templates/adminpage.html": transform_template,
    "static/js/admin-knowledge.js": transform_js,
    "static/css/admin-knowledge.css": transform_css,
}


def prepare(root: Path) -> tuple[dict[Path, str], list[str]]:
    planned: dict[Path, str] = {}
    messages: list[str] = []
    for relative, transform in TRANSFORMS.items():
        path = root / relative
        if not path.is_file():
            raise FileNotFoundError(f"File target tidak ditemukan: {relative}")
        original = path.read_text(encoding="utf-8")
        updated = transform(original)
        planned[path] = updated
        state = "SUDAH TERPASANG" if updated == original else "SIAP"
        messages.append(f"[{state}] {relative}")
    return planned, messages


def apply(root: Path) -> None:
    planned, messages = prepare(root)
    for message in messages:
        print(message)
    changed = {path: value for path, value in planned.items() if path.read_text(encoding="utf-8") != value}
    if not changed:
        print("\nPatch sudah terpasang. Tidak ada file yang perlu diubah.")
        return

    backup_root = root / "backup" / BACKUP_DIRNAME
    backup_root.mkdir(parents=True, exist_ok=True)
    backups: dict[Path, Path] = {}
    for path in changed:
        relative = path.relative_to(root)
        backup_name = relative.as_posix().replace("/", "__") + ".bak"
        backup_path = backup_root / backup_name
        shutil.copy2(path, backup_path)
        backups[path] = backup_path

    replaced: list[Path] = []
    try:
        for path, updated in changed.items():
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", newline="", delete=False,
                dir=path.parent, prefix=f".{path.name}.", suffix=".tmp",
            ) as handle:
                handle.write(updated)
                handle.flush()
                os.fsync(handle.fileno())
                temp_path = Path(handle.name)
            os.replace(temp_path, path)
            replaced.append(path)
    except Exception:
        for path in reversed(replaced):
            shutil.copy2(backups[path], path)
        raise

    print("\nPATCH BERHASIL DITERAPKAN.")
    print(f"Backup: {backup_root}")
    print("Database aplikasi akan membuat tabel histori baru secara otomatis saat Flask dijalankan.")


def main() -> int:
    parser = argparse.ArgumentParser(description="Patch histori pencarian chatbot untuk Admin KanimChat")
    parser.add_argument("--check", action="store_true", help="Periksa target tanpa mengubah file")
    parser.add_argument("--apply", action="store_true", help="Terapkan patch")
    parser.add_argument("--root", type=Path, default=Path.cwd(), help=argparse.SUPPRESS)
    args = parser.parse_args()
    root = args.root.resolve()
    if not args.check and not args.apply:
        parser.error("Gunakan --check atau --apply")
    try:
        if args.check:
            _planned, messages = prepare(root)
            for message in messages:
                print(message)
            print("\nPemeriksaan selesai. Tidak ada file yang diubah.")
            return 0
        apply(root)
        return 0
    except Exception as error:
        print(f"\nPATCH DIBATALKAN: {type(error).__name__}: {error}")
        print("Tidak ada file target yang diubah karena pemeriksaan gagal.")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

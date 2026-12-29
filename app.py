"""Flask application entry point for KanimChat.

Public features:
- Chatbot conversation endpoint.
- Browser-session scoped conversation history.

Admin features:
- Admin login/logout.
- PostgreSQL/Supabase Knowledge Base workspace via ``admin_kb_bp``.
- Knowledge Base updates use the Single Master Document partial-update endpoint
  exposed by the admin blueprint.

The application database and Knowledge Base use Supabase PostgreSQL on Vercel.
SQLite remains available only for local development and isolated tests.
"""
from __future__ import annotations

import logging
import json
import os
import threading
import time
import uuid
from datetime import datetime, timezone
from typing import Any
from zoneinfo import ZoneInfo

from flask import (
    Flask,
    flash,
    g,
    jsonify,
    redirect,
    render_template,
    request,
    url_for,
)
from flask_login import (
    LoginManager,
    current_user,
    login_required,
    login_user,
    logout_user,
)
from werkzeug.security import check_password_hash

import config
from database.knowladgebase.admin_api import admin_kb_bp
from database.knowladgebase.knowledge_gap_admin_api import knowledge_gap_bp
from database.knowladgebase.question_management_admin_api import question_management_bp
from database.knowladgebase.knowledge_gap_service import KnowledgeGapService
from database.knowladgebase.knowledge_base_db import (
    DB_PATH as KNOWLEDGE_DB_PATH,
    connect as connect_knowledge_db,
    initialize_database as initialize_knowledge_database,
)
from models import (
    Admin, Conversation, Message, SearchHistory, SearchHistoryHeading, db,
)


# ---------------------------------------------------------------------------
# Application configuration
# ---------------------------------------------------------------------------

WITA = ZoneInfo("Asia/Makassar")

app = Flask(__name__)


class _QuietAdminReadRequestFilter(logging.Filter):
    """Hide successful read-only Knowledge Base GETs; keep writes and errors visible."""
    def filter(self, record):
        message = record.getMessage()
        is_admin_read = '"GET /admin/api/knowledge-base/' in message
        is_success = '" 200 ' in message
        return not (is_admin_read and is_success)


# Keep the terminal focused on processing reports, not repeated dashboard polling.
_werkzeug_logger = logging.getLogger("werkzeug")
if not any(isinstance(item, _QuietAdminReadRequestFilter) for item in _werkzeug_logger.filters):
    _werkzeug_logger.addFilter(_QuietAdminReadRequestFilter())


_secret_key = os.environ.get("FLASK_SECRET_KEY", "").strip()
if not _secret_key:
    if os.getenv("VERCEL", "").strip().lower() in {"1", "true", "yes"}:
        raise RuntimeError("FLASK_SECRET_KEY wajib diatur di Vercel; secret default dilarang.")
    _secret_key = "local-development-only-change-before-deploy"
app.config["SECRET_KEY"] = _secret_key

app.config.update(
    SQLALCHEMY_DATABASE_URI=config.DATABASE_URL,
    SQLALCHEMY_TRACK_MODIFICATIONS=False,
    # Partial-update endpoint menerima PDF sampai 50 MiB. Batas ini harus
    # konsisten dengan validasi ukuran file di admin_api.py.
    MAX_CONTENT_LENGTH=51 * 1024 * 1024,
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    # Gunakan cookie HTTPS-only pada production Vercel, tetapi jangan mengganggu localhost.
    SESSION_COOKIE_SECURE=os.getenv("VERCEL", "").strip().lower() in {"1", "true", "yes"},
)

# Limit each warm serverless instance to one SQLAlchemy connection.
# Disable psycopg prepared statements for Supabase transaction-mode pooling.
if os.getenv("VERCEL", "").strip().lower() in {"1", "true", "yes"}:
    app.config["SQLALCHEMY_ENGINE_OPTIONS"] = {
        "pool_size": 1,
        "max_overflow": 0,
        "pool_recycle": 240,
        "pool_pre_ping": True,
        "connect_args": {"prepare_threshold": None, "sslmode": "require"},
    }

# Pertahankan konfigurasi folder upload lama untuk kompatibilitas modul lain.
# Endpoint upload Knowledge Base aktif sekarang menggunakan temporary directory,
# bukan menyimpan PDF update sebagai dokumen baru.
UPLOAD_FOLDER = config.UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER


# ---------------------------------------------------------------------------
# Application database (chat history and admin accounts)
# ---------------------------------------------------------------------------

db.init_app(app)

# Vercel production DB schemas are provisioned before deployment.
# Set KANIMCHAT_SKIP_STARTUP_SCHEMA_SETUP=1 there to avoid DDL/introspection
# on every cold function start. Local startup keeps the previous behavior.
_IS_VERCEL = os.getenv("VERCEL", "").strip().lower() in {"1", "true", "yes"}
_SKIP_STARTUP_SCHEMA_SETUP = os.getenv(
    "KANIMCHAT_SKIP_STARTUP_SCHEMA_SETUP", "1" if _IS_VERCEL else ""
).strip().lower() in {"1", "true", "yes"}
if _IS_VERCEL and not _SKIP_STARTUP_SCHEMA_SETUP:
    raise RuntimeError("Startup schema setup harus dinonaktifkan di Vercel; gunakan migration terpisah.")

if not _SKIP_STARTUP_SCHEMA_SETUP:
    with app.app_context():
        # Ini hanya membuat tabel database aplikasi dari models.py.
        # Bukan membuat atau mengganti Knowledge Base SQLite.
        db.create_all()

        # KANIM_SEARCH_HISTORY_PRIMARY_RETRIEVAL_V2 DB_COLUMN_MIGRATION
        # Add the column to existing application databases; Knowledge Base SQLite is untouched.
        if "chat_search_history" in db.inspect(db.engine).get_table_names():
            _search_history_columns = {
                item["name"] for item in db.inspect(db.engine).get_columns("chat_search_history")
            }
            if "retrieved_content" not in _search_history_columns:
                with db.engine.begin() as _connection:
                    _connection.exec_driver_sql(
                        "ALTER TABLE chat_search_history ADD COLUMN retrieved_content TEXT NULL"
                    )


# ---------------------------------------------------------------------------
# Flask-Login
# ---------------------------------------------------------------------------

login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = "admin_login"
login_manager.login_message = "Silakan login sebagai admin terlebih dahulu."
login_manager.login_message_category = "warning"


@login_manager.user_loader
def load_user(admin_id: str) -> Admin | None:
    """Muat akun admin dari database aplikasi berdasarkan primary key."""
    try:
        return db.session.get(Admin, int(admin_id))
    except (TypeError, ValueError):
        return None


# Register exactly once. API routes are protected by Flask-Login decorators.
app.register_blueprint(admin_kb_bp)
app.register_blueprint(knowledge_gap_bp)
app.register_blueprint(question_management_bp)

# Operational query logs and Knowledge Gap tables share the active KB backend.
# Vercel uses Supabase PostgreSQL; local development may use SQLite.
# PostgreSQL schema changes are provisioned separately, not during function startup.
if not _SKIP_STARTUP_SCHEMA_SETUP:
    initialize_knowledge_database()


# ---------------------------------------------------------------------------
# Lazy chatbot initialization
# ---------------------------------------------------------------------------

# Avoid loading all retrieval vectors while Flask/Vercel imports this module.
# The singleton is created only when /chat first calls chatbot.ask().
# Vercel Fluid Compute can reuse a warm Python instance across invocations.
_chatbot_instance = None
_chatbot_init_lock = threading.Lock()


def _get_chatbot():
    global _chatbot_instance
    if _chatbot_instance is not None:
        return _chatbot_instance

    with _chatbot_init_lock:
        if _chatbot_instance is None:
            started_at = time.perf_counter()
            from LLM.chatbot import ImmigrationChatbot

            instance = ImmigrationChatbot()
            _chatbot_instance = instance
            app.logger.info(
                "Chatbot/retrieval initialized lazily in %.2f seconds.",
                time.perf_counter() - started_at,
            )

    return _chatbot_instance


class _LazyChatbotProxy:
    # Keep the historical global chatbot interface without eager startup.
    def ask(self, *args, **kwargs):
        return _get_chatbot().ask(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(_get_chatbot(), name)


chatbot = _LazyChatbotProxy()


# ---------------------------------------------------------------------------
# Browser session identity for conversation ownership
# ---------------------------------------------------------------------------

SESSION_COOKIE_NAME = "session_id"
SESSION_COOKIE_MAX_AGE = 60 * 60 * 24 * 365  # one year


@app.before_request
def ensure_session_cookie() -> None:
    """Prepare a browser session ID when the visitor has no session cookie."""
    existing_session_id = request.cookies.get(SESSION_COOKIE_NAME)
    if not existing_session_id:
        g.new_session_id = str(uuid.uuid4())


@app.after_request
def set_session_cookie(response):
    """Set a new browser session ID after the first request."""
    new_session_id = getattr(g, "new_session_id", None)
    if new_session_id:
        response.set_cookie(
            SESSION_COOKIE_NAME,
            new_session_id,
            max_age=SESSION_COOKIE_MAX_AGE,
            httponly=True,
            secure=bool(app.config.get("SESSION_COOKIE_SECURE", False)),
            samesite="Lax",
        )
    return response


def current_session_id() -> str | None:
    """Return the session ID used to scope public conversation history."""
    new_session_id = getattr(g, "new_session_id", None)
    if new_session_id:
        return new_session_id
    return request.cookies.get(SESSION_COOKIE_NAME)


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def format_wita(value: datetime | None) -> str | None:
    """Format a timestamp as HH.MM in the Asia/Makassar timezone."""
    if value is None:
        return None

    # Database timestamps without timezone information are stored as UTC.
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)

    return value.astimezone(WITA).strftime("%H.%M")


def json_error(message: str, status_code: int):
    return jsonify({"success": False, "error": message}), status_code


# KANIM_CHAT_SEARCH_HISTORY_PATCH_V1

# KANIM_SEARCH_HISTORY_SELECTED_HEADING_ONLY_V1
# KANIM_SEARCH_HISTORY_PRIMARY_RETRIEVAL_V2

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


def record_knowledge_query(
    question: str,
    result: dict[str, Any] | None,
    *,
    session_id: str | None,
    answer: str | None = None,
) -> None:
    """Write query diagnostics to the Knowledge Base DB without blocking chat.

    The app's existing conversation history remains untouched. Only sanitized
    query diagnostics and compact retrieval evidence are copied into the KB DB.
    """
    try:
        service = KnowledgeGapService(db_path=KNOWLEDGE_DB_PATH)
        captured = service.record_query(
            question,
            result,
            session_id=session_id,
            answer=answer,
        )
        app.logger.info(
            "Question captured: domain=%s evidence=%s review=%s answered=%s",
            captured.get("domain_status"),
            captured.get("evidence_status"),
            captured.get("review_type") or "-",
            bool(captured.get("is_answered")),
        )
    except Exception:
        # Observability must never turn a successful chatbot answer into an error.
        app.logger.exception("Gagal mencatat pertanyaan ke Knowledge Base query_logs.")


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
        "retrieved_content": record.retrieved_content if record else None,
    }


# ---------------------------------------------------------------------------
# Error handlers
# ---------------------------------------------------------------------------

@app.errorhandler(413)
def file_too_large(_error):
    """Return JSON for API uploads and a flash message for the legacy form."""
    if request.path.startswith(("/admin/api/knowledge-base/", "/admin/api/knowledge-gaps/")):
        return jsonify({
            "success": False,
            "message": "Ukuran file terlalu besar. Maksimal 50 MB.",
        }), 413

    if request.path == "/admin/upload-dokumen":
        flash("Ukuran file terlalu besar. Maksimal 50 MB.", "error")
        return redirect(url_for("admin_dashboard"))

    return jsonify({
        "success": False,
        "message": "Ukuran request terlalu besar.",
    }), 413


# ---------------------------------------------------------------------------
# Public pages and chatbot API
# ---------------------------------------------------------------------------

@app.route("/", methods=["GET"])
def home():
    return render_template("index.html")


@app.route("/chat", methods=["POST"])
def chat():
    """Accept a question, run the chatbot, and persist both messages."""
    session_id = current_session_id()
    payload: Any = request.get_json(silent=True)

    if not isinstance(payload, dict):
        return json_error("Format request JSON tidak valid.", 400)

    question = payload.get("message")
    if not isinstance(question, str) or not question.strip():
        return json_error("Pesan tidak boleh kosong.", 400)

    question = question.strip()
    conversation_id = payload.get("conversation_id")

    # Load or create a conversation owned by this browser session.
    try:
        conversation = None

        if conversation_id is not None:
            # bool is a subclass of int; do not accept True/False as IDs.
            if isinstance(conversation_id, bool):
                return json_error("ID percakapan tidak valid.", 400)
            try:
                conversation_id = int(conversation_id)
            except (TypeError, ValueError):
                return json_error("ID percakapan tidak valid.", 400)

            if conversation_id < 1:
                return json_error("ID percakapan tidak valid.", 400)

            conversation = Conversation.query.filter_by(
                id=conversation_id,
                session_id=session_id,
            ).first()

        # A missing/foreign conversation ID starts a new conversation rather
        # than exposing another browser session's messages.
        if conversation is None:
            title = question[:50] + ("..." if len(question) > 50 else "")
            conversation = Conversation(
                session_id=session_id,
                title=title,
            )
            db.session.add(conversation)
            db.session.flush()

        previous_entity = conversation.last_entity
        previous_question = conversation.last_question

        last_bot_message = (
            Message.query
            .filter_by(conversation_id=conversation.id, role="bot")
            .order_by(Message.id.desc())
            .first()
        )
        previous_answer = (
            last_bot_message.content if last_bot_message is not None else None
        )

        user_message = Message(
            conversation_id=conversation.id,
            role="user",
            content=question,
        )
        db.session.add(user_message)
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
        db.session.commit()

    except Exception:
        db.session.rollback()
        app.logger.exception("Gagal menyiapkan atau menyimpan percakapan.")
        return json_error("Gagal menyimpan percakapan ke database.", 500)

    # Retrieval and generation are delegated to the existing chatbot class.
    try:
        app.logger.info("Memulai chatbot.ask()")
        result = chatbot.ask(
            question=question,
            previous_entity=previous_entity,
            previous_question=previous_question,
            previous_answer=previous_answer,
        )

        if not isinstance(result, dict):
            raise TypeError(
                "chatbot.ask() harus mengembalikan dictionary, "
                f"bukan {type(result).__name__}."
            )

        answer = result.get("answer")
        if not isinstance(answer, str) or not answer.strip():
            answer = "Maaf, jawaban belum dapat dibuat saat ini."
        answer = answer.strip()

        found = bool(result.get("found", False))
        entity = result.get("entity")
        effective_question = result.get("effective_question", question)
        if not isinstance(effective_question, str) or not effective_question.strip():
            effective_question = question

        app.logger.info("chatbot.ask() berhasil.")
        record_knowledge_query(
            question,
            result,
            session_id=session_id,
            answer=answer,
        )

    except Exception:
        app.logger.exception("Gagal memproses pertanyaan chatbot.")
        # The original user question remains visible and its search is marked failed.
        db.session.rollback()
        record_knowledge_query(
            question,
            {
                "status": "chatbot_error",
                "found": False,
                "effective_question": question,
                "retrieval": {},
            },
            session_id=session_id,
            answer=None,
        )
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
        )

    # Persist the generated answer and the conversational context.
    try:
        conversation.last_entity = entity if found else None
        conversation.last_question = effective_question

        search_history.effective_question = effective_question
        search_history.query_scope = str(result.get("query_scope") or "")[:40] or None
        search_history.status = str(result.get("status") or ("found" if found else "not_found"))[:40]
        search_history.found = found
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

        bot_message = Message(
            conversation_id=conversation.id,
            role="bot",
            content=answer,
        )
        db.session.add(bot_message)
        db.session.commit()

        return jsonify({
            "conversation_id": conversation.id,
            "answer": answer,
            "time": format_wita(bot_message.created_at),
            "found": found,
            "status": result.get("status"),
            # Example: {"entity": "...", "subtopic": "..."}.
            "semantic_score": result.get("semantic_score"),
        })

    except Exception:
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
        )


# ---------------------------------------------------------------------------
# Public conversation history API
# ---------------------------------------------------------------------------

@app.route("/api/conversations", methods=["GET"])
def list_conversations():
    """List only conversations associated with the current browser session."""
    session_id = current_session_id()

    try:
        conversations = (
            Conversation.query
            .filter_by(session_id=session_id)
            .order_by(Conversation.created_at.desc())
            .all()
        )
        return jsonify([item.to_dict() for item in conversations])

    except Exception:
        app.logger.exception("Gagal mengambil daftar percakapan.")
        return json_error("Gagal mengambil riwayat percakapan.", 500)


@app.route(
    "/api/conversations/<int:conversation_id>/messages",
    methods=["GET"],
)
def get_conversation_messages(conversation_id: int):
    """Return messages only when the conversation belongs to this session."""
    session_id = current_session_id()

    try:
        conversation = Conversation.query.filter_by(
            id=conversation_id,
            session_id=session_id,
        ).first()

        if conversation is None:
            return json_error("Percakapan tidak ditemukan.", 404)

        return jsonify([message.to_dict() for message in conversation.messages])

    except Exception:
        app.logger.exception("Gagal mengambil pesan percakapan.")
        return json_error("Gagal mengambil pesan percakapan.", 500)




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


# ---------------------------------------------------------------------------
# Admin authentication and dashboard
# ---------------------------------------------------------------------------

@app.route("/admin/login", methods=["GET", "POST"])
def admin_login():
    if current_user.is_authenticated:
        return redirect(url_for("admin_dashboard"))

    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")

        if not email or not password:
            flash("Email dan password wajib diisi.", "error")
            return redirect(url_for("admin_login"))

        try:
            admin = Admin.query.filter_by(email=email).first()
            if admin is None or not check_password_hash(admin.password_hash, password):
                flash("Email atau password salah.", "error")
                return redirect(url_for("admin_login"))

            login_user(admin)
            flash("Login berhasil.", "success")
            return redirect(url_for("admin_dashboard"))

        except Exception:
            db.session.rollback()
            app.logger.exception("Terjadi kesalahan saat admin login.")
            flash("Login gagal karena terjadi kesalahan pada server.", "error")
            return redirect(url_for("admin_login"))

    return render_template("admin_login.html")


@app.route("/admin/logout", methods=["GET"])
@login_required
def admin_logout():
    logout_user()
    flash("Kamu berhasil logout.", "success")
    return redirect(url_for("admin_login"))


@app.route("/adminpage", methods=["GET"])
@login_required
def admin_dashboard():
    return render_template("adminpage.html")


# ---------------------------------------------------------------------------
# Disabled legacy upload route
# ---------------------------------------------------------------------------

@app.route("/admin/upload-dokumen", methods=["POST"])
@login_required
def admin_upload_dokumen():
    """Reject the old full-document upload path to prevent new KB documents.

    The updated admin page uploads PDF fragments to
    ``admin_kb.partial_update``. Keeping this route avoids a confusing 404 for
    stale browser tabs/forms, but it never invokes the ChromaDB ingestion code.
    """
    flash(
        "Upload dokumen baru telah dinonaktifkan. Gunakan menu Perbarui "
        "Dokumen Induk untuk melakukan partial update.",
        "warning",
    )
    return redirect(url_for("admin_dashboard"))


# ---------------------------------------------------------------------------
# Application entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # Debug mode follows the existing local-development behavior.
    # Disable debug=True when deploying to a public production environment.
    app.run(host="127.0.0.1", port=5000, debug=True)

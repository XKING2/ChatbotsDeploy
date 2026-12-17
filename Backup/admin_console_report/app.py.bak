"""Flask application entry point for KanimChat.

Public features:
- Chatbot conversation endpoint.
- Browser-session scoped conversation history.

Admin features:
- Admin login/logout.
- SQLite Knowledge Base workspace via ``admin_kb_bp``.
- Legacy full-document upload endpoint is intentionally disabled. Knowledge Base
  updates must use the Single Master Document partial-update endpoint exposed by
  the admin blueprint.

The application chat database (Flask-SQLAlchemy) remains separate from the
Knowledge Base database at ``data/Knowladge_base/knowledge_base.sqlite3``.
"""
from __future__ import annotations

import os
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
from LLM.chatbot import ImmigrationChatbot
from database.knowladgebase.admin_api import admin_kb_bp
from models import Admin, Conversation, Message, db


# ---------------------------------------------------------------------------
# Application configuration
# ---------------------------------------------------------------------------

WITA = ZoneInfo("Asia/Makassar")

app = Flask(__name__)

_DEFAULT_SECRET_KEY = "ganti-dengan-secret-key-acak"
_secret_key = os.environ.get("FLASK_SECRET_KEY", "").strip()
if not _secret_key:
    _secret_key = _DEFAULT_SECRET_KEY
    app.logger.warning(
        "FLASK_SECRET_KEY belum diatur. Atur nilai acak yang kuat melalui "
        "environment variable sebelum aplikasi digunakan di lingkungan produksi."
    )
app.config["SECRET_KEY"] = _secret_key

app.config.update(
    SQLALCHEMY_DATABASE_URI=config.DATABASE_URL,
    SQLALCHEMY_TRACK_MODIFICATIONS=False,
    # Partial-update endpoint menerima PDF sampai 50 MiB. Batas ini harus
    # konsisten dengan validasi ukuran file di admin_api.py.
    MAX_CONTENT_LENGTH=51 * 1024 * 1024,
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
)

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

with app.app_context():
    # Ini hanya membuat tabel database aplikasi dari models.py.
    # Bukan membuat atau mengganti Knowledge Base SQLite.
    db.create_all()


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


# ---------------------------------------------------------------------------
# Chatbot initialization
# ---------------------------------------------------------------------------

# Retrieval and answer generation remain inside ImmigrationChatbot.
chatbot = ImmigrationChatbot()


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


# ---------------------------------------------------------------------------
# Error handlers
# ---------------------------------------------------------------------------

@app.errorhandler(413)
def file_too_large(_error):
    """Return JSON for API uploads and a flash message for the legacy form."""
    if request.path.startswith("/admin/api/knowledge-base/"):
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

    except Exception:
        app.logger.exception("Gagal memproses pertanyaan chatbot.")
        # The user message is already committed so it remains visible in the
        # conversation history. No bot message is created for a failed answer.
        db.session.rollback()
        return json_error(
            "Terjadi kesalahan saat memproses pertanyaan. Silakan coba kembali.",
            500,
        )

    # Persist the generated answer and the conversational context.
    try:
        conversation.last_entity = entity if found else None
        conversation.last_question = effective_question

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

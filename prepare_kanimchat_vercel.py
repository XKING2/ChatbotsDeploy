#!/usr/bin/env python3
"""Apply baseline Vercel hardening to a local KanimChat checkout.

Run from the repository root:
    python prepare_kanimchat_vercel.py

The script creates backups under the OS temporary directory. It does not alter
Supabase data, rotate credentials, rewrite Git history, or push to GitHub.
"""
from __future__ import annotations

import argparse
import subprocess
import tempfile
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent

CONFIG_OLD = '''BASE_DIR = os.path.dirname(os.path.abspath(__file__))


DATA_DIR = os.getenv("DATA_DIR") or os.path.join(BASE_DIR, "data")
PDF_FOLDER = os.path.join(DATA_DIR, "pdf")
CHROMA_DB_PATH = os.path.join(DATA_DIR, "chroma_db")
UPLOAD_FOLDER = os.path.join(DATA_DIR, "uploads")
'''
CONFIG_NEW = '''BASE_DIR = os.path.dirname(os.path.abspath(__file__))
IS_VERCEL = os.getenv("VERCEL", "").strip().lower() in {"1", "true", "yes"}

# Vercel deployment files are read-only; runtime state must live under /tmp.
_DEFAULT_DATA_DIR = (
    os.path.join(os.getenv("TMPDIR", "/tmp"), "kanimchat")
    if IS_VERCEL else os.path.join(BASE_DIR, "data")
)
DATA_DIR = os.getenv("DATA_DIR") or _DEFAULT_DATA_DIR
if IS_VERCEL and not str(DATA_DIR).replace(chr(92), "/").startswith("/tmp/"):
    raise RuntimeError("DATA_DIR di Vercel harus berada di /tmp.")
PDF_FOLDER = os.path.join(DATA_DIR, "pdf")
CHROMA_DB_PATH = os.path.join(DATA_DIR, "chroma_db")
UPLOAD_FOLDER = os.path.join(DATA_DIR, "uploads")

# Keep embedding cache/quota files off the read-only deployment bundle.
# Local development keeps the historical database/ defaults.
if IS_VERCEL:
    EMBEDDING_STATE_FILE = os.getenv(
        "EMBEDDING_STATE_FILE", os.path.join(DATA_DIR, "embedding_state.json")
    )
    EMBEDDING_CACHE_FILE = os.getenv(
        "EMBEDDING_CACHE_FILE", os.path.join(DATA_DIR, "embedding_cache.sqlite3")
    )
'''

KB_OLD = '''# Knowledge Base storage backend. Keep SQLite as the safe default until the
# PostgreSQL adapter has been explicitly enabled and validated.
KB_DATABASE_BACKEND = os.getenv("KB_DATABASE_BACKEND", "sqlite").strip().lower()
KB_DATABASE_URL = os.getenv("KB_DATABASE_URL") or APP_DATABASE_URL

if KB_DATABASE_BACKEND not in {"sqlite", "postgres", "postgresql", "supabase"}:
    raise ValueError(
        "KB_DATABASE_BACKEND harus 'sqlite' atau 'postgres'."
    )
'''
KB_NEW = '''# SQLite remains the local default. Vercel must use the provisioned Supabase KB.
_DEFAULT_KB_BACKEND = "postgres" if IS_VERCEL else "sqlite"
KB_DATABASE_BACKEND = os.getenv(
    "KB_DATABASE_BACKEND", _DEFAULT_KB_BACKEND
).strip().lower()
KB_DATABASE_URL = os.getenv("KB_DATABASE_URL") or APP_DATABASE_URL

if KB_DATABASE_BACKEND not in {"sqlite", "postgres", "postgresql", "supabase"}:
    raise ValueError("KB_DATABASE_BACKEND harus 'sqlite' atau 'postgres'.")

if IS_VERCEL:
    if KB_DATABASE_BACKEND not in {"postgres", "postgresql", "supabase"}:
        raise RuntimeError("Vercel wajib menggunakan KB_DATABASE_BACKEND=postgres.")
    required_vercel = {
        "DATABASE_URL": DATABASE_URL,
        "KB_DATABASE_URL": KB_DATABASE_URL,
        "SUPABASE_URL": SUPABASE_URL,
        "SUPABASE_SECRET_KEY": SUPABASE_SECRET_KEY,
        "SUPABASE_PUBLISHABLE_KEY": SUPABASE_PUBLISHABLE_KEY,
        "EMBEDDING_MODEL_1": EMBEDDING_MODEL_1,
        "FLASK_SECRET_KEY": os.getenv("FLASK_SECRET_KEY", "").strip(),
    }
    missing_vercel = [name for name, value in required_vercel.items() if not str(value or "").strip()]
    if not any(os.getenv(f"GEMINI_API_KEY{suffix}", "").strip() for suffix in ("", "_1", "_2", "_3", "_4", "_5")):
        missing_vercel.append("GEMINI_API_KEY (atau GEMINI_API_KEY_1..5)")
    if missing_vercel:
        raise RuntimeError("Environment Vercel belum lengkap: " + ", ".join(missing_vercel))
'''

APP_SECRET_OLD = '''_DEFAULT_SECRET_KEY = "ganti-dengan-secret-key-acak"
_secret_key = os.environ.get("FLASK_SECRET_KEY", "").strip()
if not _secret_key:
    _secret_key = _DEFAULT_SECRET_KEY
    app.logger.warning(
        "FLASK_SECRET_KEY belum diatur. Atur nilai acak yang kuat melalui "
        "environment variable sebelum aplikasi digunakan di lingkungan produksi."
    )
app.config["SECRET_KEY"] = _secret_key
'''
APP_SECRET_NEW = '''_secret_key = os.environ.get("FLASK_SECRET_KEY", "").strip()
if not _secret_key:
    if os.getenv("VERCEL", "").strip().lower() in {"1", "true", "yes"}:
        raise RuntimeError("FLASK_SECRET_KEY wajib diatur di Vercel; secret default dilarang.")
    _secret_key = "local-development-only-change-before-deploy"
app.config["SECRET_KEY"] = _secret_key
'''

APP_SKIP_OLD = '''_SKIP_STARTUP_SCHEMA_SETUP = os.getenv(
    "KANIMCHAT_SKIP_STARTUP_SCHEMA_SETUP", ""
).strip().lower() in {"1", "true", "yes"}
'''
APP_SKIP_NEW = '''_IS_VERCEL = os.getenv("VERCEL", "").strip().lower() in {"1", "true", "yes"}
_SKIP_STARTUP_SCHEMA_SETUP = os.getenv(
    "KANIMCHAT_SKIP_STARTUP_SCHEMA_SETUP", "1" if _IS_VERCEL else ""
).strip().lower() in {"1", "true", "yes"}
if _IS_VERCEL and not _SKIP_STARTUP_SCHEMA_SETUP:
    raise RuntimeError("Startup schema setup harus dinonaktifkan di Vercel; gunakan migration terpisah.")
'''

APP_ENGINE_OLD = '''    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
)
'''
APP_ENGINE_NEW = '''    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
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
'''

PG_CLASS_OLD = '''class PostgreSQLConnection:
    """Connection facade with the small sqlite3-compatible surface we use."""

    is_postgres = True

    def __init__(self, raw_connection):
        self._raw = raw_connection

    def execute(self, sql: str, params=None):
        statement = adapt_sql(sql)
        cursor = self._raw.cursor(row_factory=_hybrid_row_factory)
        if params is None:
            cursor.execute(statement)
        else:
            cursor.execute(statement, params)
        return _Cursor(cursor)

    def commit(self):
        self._raw.commit()

    def rollback(self):
        self._raw.rollback()

    def close(self):
        self._raw.close()

    @property
    def in_transaction(self):
        try:
            return self._raw.info.transaction_status.name != "IDLE"
        except Exception:
            return False

    def executescript(self, _sql):
        raise RuntimeError(
            "executescript() hanya didukung oleh backend SQLite. "
            "Schema PostgreSQL dikelola melalui SQL migration terpisah."
        )
'''
PG_CLASS_NEW = '''class PostgreSQLConnection:
    """SQLite-compatible facade using transaction-local KB schema routing."""

    is_postgres = True

    def __init__(self, raw_connection):
        self._raw = raw_connection

    def _ensure_kb_transaction(self) -> None:
        # Transaction poolers do not preserve session-level SET state.
        # Start a transaction and set search_path only for this transaction.
        try:
            idle = self._raw.info.transaction_status.name == "IDLE"
        except Exception:
            idle = False
        if idle:
            self._raw.execute("BEGIN")
            self._raw.execute("SET LOCAL search_path TO kb, public")

    def execute(self, sql: str, params=None):
        statement = adapt_sql(sql)
        is_begin = bool(re.match(r"^\\s*BEGIN(?:\\s|$)", statement, flags=re.IGNORECASE))
        self._ensure_kb_transaction()
        cursor = self._raw.cursor(row_factory=_hybrid_row_factory)
        # _ensure_kb_transaction already began the transaction for this statement.
        if is_begin:
            return _Cursor(cursor)
        if params is None:
            cursor.execute(statement)
        else:
            cursor.execute(statement, params)
        return _Cursor(cursor)

    def commit(self):
        self._raw.commit()

    def rollback(self):
        self._raw.rollback()

    def close(self):
        self._raw.close()

    @property
    def in_transaction(self):
        try:
            return self._raw.info.transaction_status.name != "IDLE"
        except Exception:
            return False

    def executescript(self, _sql):
        raise RuntimeError(
            "executescript() hanya didukung oleh backend SQLite. "
            "Schema PostgreSQL dikelola melalui SQL migration terpisah."
        )
'''

PG_CONNECT_OLD = '''    raw = psycopg.connect(dsn, connect_timeout=15, autocommit=False)
    try:
        raw.execute("SET search_path TO kb, public")
        raw.commit()
    except Exception:
        raw.close()
        raise
    return PostgreSQLConnection(raw)
'''
PG_CONNECT_NEW = '''    # Supabase transaction pooler: disable prepared statements and avoid
    # session-level SET. PostgreSQLConnection applies SET LOCAL per transaction.
    raw = psycopg.connect(
        dsn,
        connect_timeout=15,
        autocommit=False,
        prepare_threshold=None,
        sslmode="require",
    )
    return PostgreSQLConnection(raw)
'''

VERCEL_JSON = '''{
  "$schema": "https://openapi.vercel.sh/vercel.json",
  "functions": {
    "app.py": {
      "excludeFiles": "{data/**,Backup/**,_postgres_review/**,ragas_eval/**,**/tests/**,**/test_*.py,**/*_test.py,**/*.rar,**/*.zip,**/*.sqlite3,**/*.sqlite3-*,**/*.db,**/*.xlsx,**/*.csv,**/__pycache__/**,venv/**,.venv/**}"
    }
  }
}
'''
VERCELIGNORE = '''# Secrets, archives, databases, and developer-only data
.env
.env.*
!.env.example
.env.rar
*.rar
*.zip
*.sqlite
*.sqlite3
*.sqlite3-*
*.db
*.dump
*.bak

data/
Backup/
_postgres_review/
ragas_eval/
venv/
.venv/
__pycache__/
**/__pycache__/
**/test_*.py
**/*_test.py
**/tests/
*.xlsx
*.csv
'''
GITIGNORE_ADD = '''
# Vercel / secrets / local database files
.env
.env.*
!.env.example
.vercel/
*.rar
*.sqlite
*.sqlite3
*.sqlite3-*
*.db
*.dump
*.bak
'''

PREFLIGHT = '''#!/usr/bin/env python3
"""Read-only Vercel preflight. Never prints credential values."""
from __future__ import annotations
import os
import sys


def main() -> int:
    os.environ.setdefault("VERCEL", "1")
    os.environ.setdefault("KANIMCHAT_SKIP_STARTUP_SCHEMA_SETUP", "1")
    try:
        from dotenv import load_dotenv
        load_dotenv(".env.local", override=False)
    except ImportError:
        pass
    import config

    required = {
        "DATABASE_URL": config.DATABASE_URL,
        "KB_DATABASE_URL": config.KB_DATABASE_URL,
        "SUPABASE_URL": config.SUPABASE_URL,
        "SUPABASE_SECRET_KEY": config.SUPABASE_SECRET_KEY,
        "SUPABASE_PUBLISHABLE_KEY": config.SUPABASE_PUBLISHABLE_KEY,
        "EMBEDDING_MODEL_1": config.EMBEDDING_MODEL_1,
        "FLASK_SECRET_KEY": os.getenv("FLASK_SECRET_KEY", "").strip(),
    }
    missing = [key for key, value in required.items() if not str(value or "").strip()]
    if not any(os.getenv(f"GEMINI_API_KEY{suffix}", "").strip() for suffix in ("", "_1", "_2", "_3", "_4", "_5")):
        missing.append("GEMINI_API_KEY (atau _1 sampai _5)")
    if missing:
        print("[FAIL] Environment belum lengkap:", ", ".join(missing))
        return 2
    if config.KB_DATABASE_BACKEND not in {"postgres", "postgresql", "supabase"}:
        print("[FAIL] KB_DATABASE_BACKEND harus postgres.")
        return 2
    if not str(config.DATA_DIR).replace(chr(92), "/").startswith("/tmp/"):
        print("[FAIL] DATA_DIR bukan lokasi /tmp:", config.DATA_DIR)
        return 2
    print("[OK] Environment tersedia; nilai rahasia tidak ditampilkan.")
    print("[OK] DATA_DIR:", config.DATA_DIR)

    try:
        from database.knowladgebase.knowledge_base_db import connect
        conn = connect()
        try:
            rows = conn.execute(
                "SELECT table_name FROM information_schema.tables WHERE table_schema=? AND table_type='BASE TABLE'",
                ("kb",),
            ).fetchall()
            actual = {str(row["table_name"]) for row in rows}
            expected = {
                "documents", "headings", "document_headings", "subheadings",
                "document_subheadings", "chunks", "chunk_embeddings",
                "ingestion_batches", "audit_logs", "aliases", "heading_embeddings",
                "subheading_embeddings", "alias_embeddings", "knowledge_gap_candidates",
                "knowledge_gap_evidence", "knowledge_gap_reviews", "query_logs",
                "question_review_queue", "answered_questions", "document_upload_staging",
            }
            missing_tables = sorted(expected - actual)
            if missing_tables:
                print("[FAIL] Tabel KB hilang:", ", ".join(missing_tables))
                return 3
            conn.execute("SELECT 1").fetchone()
        finally:
            conn.close()
        print(f"[OK] PostgreSQL KB tersambung; {len(actual)} tabel ditemukan.")
    except Exception as error:
        print(f"[FAIL] PostgreSQL KB: {type(error).__name__}: {error}")
        return 3

    try:
        from sqlalchemy import inspect, text
        from app import app, db
        with app.app_context():
            db.session.execute(text("SELECT 1")).scalar_one()
            app_tables = set(inspect(db.engine).get_table_names(schema="public"))
            expected_app_tables = {
                "admins", "conversations", "messages",
                "chat_search_history", "chat_search_history_headings",
            }
            missing_app_tables = sorted(expected_app_tables - app_tables)
            if missing_app_tables:
                print("[FAIL] Tabel database aplikasi hilang:", ", ".join(missing_app_tables))
                return 4
        print("[OK] Database aplikasi SQLAlchemy tersambung; tabel public lengkap.")
    except Exception as error:
        print(f"[FAIL] Database aplikasi: {type(error).__name__}: {error}")
        return 4

    print("[OK] Preflight dasar selesai; lanjutkan Preview Deployment dan smoke test HTTP.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
'''


def backup(path: Path, backup_root: Path) -> None:
    if path.exists() and path.is_file():
        target = backup_root / path.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(path.read_bytes())


def replace_once(path: Path, old: str, new: str, backup_root: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(path.relative_to(ROOT))
    content = path.read_text(encoding="utf-8")
    if new in content:
        print("[SKIP]", path.relative_to(ROOT), "sudah diterapkan")
        return
    if old not in content:
        raise RuntimeError(f"Anchor tidak cocok: {path.relative_to(ROOT)}; file tidak diubah.")
    backup(path, backup_root)
    path.write_text(content.replace(old, new, 1), encoding="utf-8", newline="\n")
    print("[OK]", path.relative_to(ROOT))


def create_file(path: Path, content: str) -> None:
    if path.exists():
        if path.read_text(encoding="utf-8") == content:
            print("[SKIP]", path.relative_to(ROOT), "sudah sesuai")
            return
        raise RuntimeError(f"File sudah ada dan berbeda: {path.relative_to(ROOT)}")
    path.write_text(content, encoding="utf-8", newline="\n")
    print("[OK] dibuat", path.relative_to(ROOT))


def append_once(path: Path, marker: str, addition: str, backup_root: Path) -> None:
    content = path.read_text(encoding="utf-8") if path.exists() else ""
    if marker in content:
        print("[SKIP]", path.relative_to(ROOT), "ignore rules sudah ada")
        return
    backup(path, backup_root)
    path.write_text(content.rstrip() + "\n" + addition.lstrip(), encoding="utf-8", newline="\n")
    print("[OK] diperbarui", path.relative_to(ROOT))


def untrack_sensitive_files() -> None:
    candidates = [
        ".env.rar",
        "data/Knowladge_base.rar",
        "data/Knowladge_base/knowledge_base.sqlite3",
        "data/Knowladge_base/knowledge_base.sqlite3-wal",
        "data/Knowladge_base/knowledge_base.sqlite3-shm",
    ]
    try:
        listed = subprocess.run(["git", "ls-files", "--", *candidates], cwd=ROOT, capture_output=True, text=True)
    except FileNotFoundError:
        print("[WARN] Git tidak tersedia; tidak dapat untrack file sensitif.")
        return
    tracked = [line for line in listed.stdout.splitlines() if line.strip()]
    if not tracked:
        print("[INFO] Tidak ada file database/arsip tersebut yang tracked.")
        return
    result = subprocess.run(["git", "rm", "--cached", "--", *tracked], cwd=ROOT, capture_output=True, text=True)
    if result.returncode:
        print("[WARN] Gagal menyiapkan untrack:", result.stderr.strip())
    else:
        print("[OK] Disiapkan penghapusan dari Git index (file lokal tetap ada):")
        for item in tracked:
            print("   ", item)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-untrack-sensitive", action="store_true")
    args = parser.parse_args()
    if not (ROOT / "app.py").exists() or not (ROOT / "database/knowladgebase").exists():
        print("Jalankan script dari root repository KanimChat.")
        return 2

    backup_root = Path(tempfile.gettempdir()) / ("KanimChat_VercelBackup_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    backup_root.mkdir(parents=True, exist_ok=True)
    try:
        replace_once(ROOT / "config.py", CONFIG_OLD, CONFIG_NEW, backup_root)
        replace_once(ROOT / "config.py", KB_OLD, KB_NEW, backup_root)
        replace_once(ROOT / "app.py", APP_SECRET_OLD, APP_SECRET_NEW, backup_root)
        replace_once(ROOT / "app.py", APP_SKIP_OLD, APP_SKIP_NEW, backup_root)
        replace_once(ROOT / "app.py", APP_ENGINE_OLD, APP_ENGINE_NEW, backup_root)
        replace_once(ROOT / "database/knowladgebase/postgres_compat.py", PG_CLASS_OLD, PG_CLASS_NEW, backup_root)
        replace_once(ROOT / "database/knowladgebase/postgres_compat.py", PG_CONNECT_OLD, PG_CONNECT_NEW, backup_root)
        create_file(ROOT / "vercel.json", VERCEL_JSON)
        create_file(ROOT / ".vercelignore", VERCELIGNORE)
        create_file(ROOT / ".python-version", "3.13\n")
        create_file(ROOT / "vercel_preflight.py", PREFLIGHT)
        append_once(ROOT / ".gitignore", "# Vercel / secrets / local database files", GITIGNORE_ADD, backup_root)

        env_example = ROOT / ".env.example"
        if env_example.exists():
            text = env_example.read_text(encoding="utf-8")
            marker = "# Vercel deployment variables (set these in Vercel, never commit values)"
            if marker not in text:
                backup(env_example, backup_root)
                addition = """
# Vercel deployment variables (set these in Vercel, never commit values)
KB_DATABASE_BACKEND=postgres
KB_DATABASE_URL=
SUPABASE_URL=
SUPABASE_SECRET_KEY=
SUPABASE_PUBLISHABLE_KEY=
SUPABASE_STORAGE_BUCKET=kanimchat-pdf
KANIMCHAT_SKIP_STARTUP_SCHEMA_SETUP=1
DATA_DIR=/tmp/kanimchat
"""
                env_example.write_text(text.rstrip() + "\n\n" + addition.lstrip(), encoding="utf-8", newline="\n")
                print("[OK] .env.example diperbarui dengan placeholder Vercel")
        if not args.skip_untrack_sensitive:
            untrack_sensitive_files()
    except Exception as error:
        print(f"[ERROR] {type(error).__name__}: {error}")
        print("Backup:", backup_root)
        print("Periksa git diff sebelum melanjutkan; script dapat berhenti setelah beberapa patch.")
        return 1

    print("\nBaseline Vercel diterapkan.")
    print("Backup:", backup_root)
    print("Lanjut: git status --short; git diff; lalu python vercel_preflight.py dengan env yang aman.")
    print("Cold-start retrieval dan pembersihan riwayat Git tetap menjadi gate sebelum production.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

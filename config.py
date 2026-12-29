import os
from urllib.parse import quote_plus

from dotenv import load_dotenv

load_dotenv(override=False)


GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_API_KEY_1 = os.getenv("GEMINI_API_KEY_1")
GEMINI_API_KEY_2 = os.getenv("GEMINI_API_KEY_2")
GEMINI_API_KEY_3 = os.getenv("GEMINI_API_KEY_3")
GEMINI_API_KEY_4 = os.getenv("GEMINI_API_KEY_4")
GEMINI_API_KEY_5 = os.getenv("GEMINI_API_KEY_5")

# Server-only Supabase Storage credentials. Never expose the secret key to browser code.
SUPABASE_URL = (os.getenv("SUPABASE_URL") or "").strip().rstrip("/")
SUPABASE_SECRET_KEY = (os.getenv("SUPABASE_SECRET_KEY") or os.getenv("SUPABASE_SERVICE_ROLE_KEY") or "").strip()
SUPABASE_STORAGE_BUCKET = (os.getenv("SUPABASE_STORAGE_BUCKET") or "kanimchat-pdf").strip()
SUPABASE_PUBLISHABLE_KEY = (os.getenv("SUPABASE_PUBLISHABLE_KEY") or os.getenv("SUPABASE_ANON_KEY") or "").strip()

EMBEDDING_MODEL_1 = os.getenv("EMBEDDING_MODEL_1")
EMBEDDING_MODEL_2 = os.getenv("EMBEDDING_MODEL_2")

LLM_MODEL = os.getenv("LLM_MODEL")

print("=== GEMINI CONFIG CHECK ===")
print(
    "Environment key tersedia:",
    bool(os.getenv("GEMINI_API_KEY"))
)
print(
    "Config key tersedia:",
    bool(GEMINI_API_KEY)
)
print(
    "Environment sama dengan config:",
    os.getenv("GEMINI_API_KEY") == GEMINI_API_KEY
)
print("===========================")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
IS_VERCEL = os.getenv("VERCEL", "").strip().lower() in {"1", "true", "yes"}

# Vercel deployment files are read-only; runtime state must live under /tmp.
_DEFAULT_DATA_DIR = (
    os.path.join(os.getenv("TMPDIR", "/tmp"), "kanimchat")
    if IS_VERCEL else os.path.join(BASE_DIR, "data")
)
DATA_DIR = os.getenv("DATA_DIR") or _DEFAULT_DATA_DIR
_data_dir_posix = str(DATA_DIR).replace(chr(92), "/")
if IS_VERCEL and not _data_dir_posix.startswith("/tmp/"):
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
KNOWLEDGE_DB_DIR = os.path.join(
    DATA_DIR,
    "Knowladge_base"
)

KNOWLEDGE_DB_PATH = os.path.join(
    KNOWLEDGE_DB_DIR,
    "knowledge_base.sqlite3"
)

os.makedirs(KNOWLEDGE_DB_DIR, exist_ok=True)

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(PDF_FOLDER, exist_ok=True)
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# --- Database riwayat chat ---
# Prioritas:
#   1) DATABASE_URL (Railway / SQLite):  sqlite:////data/chat.db
#   2) Kalau tidak ada -> MySQL dari DB_* seperti sebelumnya (laptop)
DB_USER = os.getenv("DB_USER", "root")
DB_PASSWORD = os.getenv("DB_PASSWORD", "")
DB_HOST = os.getenv("DB_HOST", "localhost")
DB_NAME = os.getenv("DB_NAME", "kantor_imigrasi_chat")

# Database aplikasi:
# Prioritas 1: APP_DATABASE_URL (Supabase PostgreSQL)
# Prioritas 2: DATABASE_URL (konfigurasi lama/lokal)
# Prioritas 3: MySQL fallback

APP_DATABASE_URL = (
    os.getenv("APP_DATABASE_URL")
    or os.getenv("DATABASE_URL")
)

if APP_DATABASE_URL:
    if APP_DATABASE_URL.startswith("postgres://"):
        APP_DATABASE_URL = APP_DATABASE_URL.replace(
            "postgres://",
            "postgresql+psycopg://",
            1
        )
    elif APP_DATABASE_URL.startswith("postgresql://"):
        APP_DATABASE_URL = APP_DATABASE_URL.replace(
            "postgresql://",
            "postgresql+psycopg://",
            1
        )

    DATABASE_URL = APP_DATABASE_URL
else:
    DATABASE_URL = (
        f"mysql+pymysql://"
        f"{DB_USER}:{quote_plus(DB_PASSWORD)}@{DB_HOST}/{DB_NAME}"
    )

# SQLite remains the local default. Vercel must use the provisioned Supabase KB.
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

MAX_CHUNK_SIZE = 1200
CHUNK_OVERLAP = 150

CHUNK_COLLECTION_NAME = "knowledge_chunks"
HEADING_COLLECTION_NAME = "knowledge_headings"

TOP_K = 5

KNOWLEDGE_INDEX_PATH = os.path.join(
    DATA_DIR,
    "knowledge_index.json"
)
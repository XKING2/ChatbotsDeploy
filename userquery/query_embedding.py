from userquery.query_normalizer import normalize_query
from database.embedding import create_embedding
from util.terminal_report import terminal_note


# ============================================================
# KONFIGURASI QUERY EMBEDDING
# ============================================================

QUERY_TASK_PREFIX = "task: question answering | query:"


# ============================================================
# PREPROCESS QUERY
# ============================================================

def preprocess_query(query: str) -> str:
    return normalize_query(query)


# ============================================================
# CREATE QUERY EMBEDDING
# ============================================================

def create_query_embedding(query: str):


    normalized_query = preprocess_query(query)

    if not normalized_query:
        return None

    embedding_text = (
        f"{QUERY_TASK_PREFIX} {normalized_query}"
    )

    try:
        embedding = create_embedding(embedding_text)

        if embedding is None:
            terminal_note("Model embedding tidak menghasilkan representasi untuk pertanyaan.", level="warning")
            return None

        return embedding

    except Exception as error:
        terminal_note(
            f"Gagal membuat representasi pertanyaan ({type(error).__name__}).",
            level="warning",
        )
        return None
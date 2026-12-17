from userquery.query_normalizer import normalize_query
from LLM.embedding_service import create_embedding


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
            print("[QUERY EMBEDDING] Gagal membuat embedding.")
            return None

        return embedding

    except Exception as error:
        print(
            f"[QUERY EMBEDDING] Error: "
            f"{type(error).__name__}: {error}"
        )
        return None
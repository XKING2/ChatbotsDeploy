from userquery.query_normalizer import normalize_query
from database.embedding import create_embedding
from util.terminal_report import terminal_detail, terminal_note, terminal_stage


# Prefix ditambahkan ke teks agar tugas embedding pertanyaan dinyatakan secara eksplisit.
QUERY_TASK_PREFIX = "task: question answering | query:"


def preprocess_query(query: str) -> str:
    """Normalize the user's question before creating its query vector."""
    return normalize_query(query)


def create_query_embedding(query: str):
    """Prepare a query text and convert it to a semantic vector."""
    with terminal_stage(
        "Menormalisasi teks untuk embedding",
        "Membersihkan spasi dan format teks agar pertanyaan memiliki bentuk yang konsisten sebelum dikirim ke model.",
        component="preprocess_query() -> normalize_query()",
    ):
        normalized_query = preprocess_query(query)
        terminal_detail("Teks setelah normalisasi", normalized_query or "(kosong)")
        terminal_detail("Panjang teks normal", f"{len(normalized_query)} karakter" if normalized_query else "0 karakter")

    if not normalized_query:
        terminal_note("Tidak ada teks yang tersisa setelah normalisasi; query embedding dilewati.", level="warning")
        return None

    with terminal_stage(
        "Menyiapkan instruksi query embedding",
        "Menambahkan penanda tugas question answering ke pertanyaan. Penanda ini membantu model memahami bahwa teks merupakan query pengguna.",
        component="create_query_embedding()",
    ):
        embedding_text = f"{QUERY_TASK_PREFIX} {normalized_query}"
        terminal_detail("Jenis tugas", "Question answering - query")\n        terminal_detail("Task type API", "Default / tidak diisi; penanda tugas disertakan melalui prefix teks")
        terminal_detail("Prefix tugas", QUERY_TASK_PREFIX)
        terminal_detail("Panjang teks ke model", f"{len(embedding_text)} karakter")

    try:
        with terminal_stage(
            "Meminta model membuat vektor pertanyaan",
            "Teks yang sudah disiapkan diproses oleh layanan Gemini Embedding. Hasilnya berupa deretan angka yang mewakili makna pertanyaan.",
            component="database.embedding.create_embedding()",
        ):
            embedding = create_embedding(embedding_text)
            if embedding is None:
                terminal_note("Model embedding tidak menghasilkan vektor untuk pertanyaan ini.", level="error")
                return None
            try:
                terminal_detail("Dimensi vektor query", f"{len(embedding)} angka")
            except (TypeError, ValueError):
                terminal_detail("Dimensi vektor query", "Tidak dapat dihitung")
            return embedding

    except Exception as error:
        terminal_note(
            f"Permintaan query embedding gagal ({type(error).__name__}: {error}).",
            level="error",
        )
        return None

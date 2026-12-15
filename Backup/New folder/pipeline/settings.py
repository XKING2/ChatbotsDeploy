"""Angka dan pengaturan pipeline (top-k, batas konteks, rescue, rerank). Ubah perilaku retrieval di sini atau lewat .env."""

import os


# KONFIGURASI

HEADING_TOP_K = 10

ALIAS_TOP_K = 30

SUBHEADING_TOP_K = 15

CHUNK_TOP_K = 10

HEADING_CHUNK_TOP_K = 10   # batas chunk scoped untuk heading terpilih

MAX_RELEVANT_CHUNKS = 20   # batas konteks untuk LLM

RUNNER_UP_RATIO = 0.8      # subheading kedua ikut jika skor RRF >= 80% juara

# Batas khusus jalur multi-retrieval. Nilai ini adalah batas konteks, bukan
# klaim bahwa hasil di luar batas tidak relevan.
GLOBAL_PER_HEADING = 2

GLOBAL_MAX_RELEVANT_CHUNKS = 60

HYBRID_PER_SUBHEADING = 2

GLOBAL_SCAN_BATCH_SIZE = 500

SERVICE_LIST_MULTI_OVERVIEW_MIN_SUBHEADINGS = 4

MAX_SERVICE_OVERVIEW_SUBHEADINGS_FOR_MULTI_TOPIC_HEADING = 3

HYBRID_MAX_CONTEXTS_PER_FACET = 6

HYBRID_MAX_TOTAL_CONTEXTS = 20

HYBRID_MAX_CHUNKS_PER_SUBHEADING = 4

HYBRID_CONTENT_FALLBACK_PER_SUBHEADING = 2

HYBRID_MAX_CONTENT_SUPPORT_PER_FACET = 2

HYBRID_CONTENT_SUPPORT_PER_SUBHEADING = 1

MAX_SERVICE_OVERVIEW_CHUNKS_PER_HEADING = 3

PRIMARY_SUBHEADING_MAX_CHUNKS = 8

RUNNER_UP_MAX_CHUNKS = 2

# Penyelamatan chunk: bukti chunk yang skornya hampir sama dengan chunk terbaik
# di konteks boleh ikut walau berada di subheading/heading lain. Ini mengurangi
# kasus "subheading/heading salah -> precision 0".
RESCUE_MARGIN = 0.04       # selisih cosine maksimum terhadap chunk terbaik konteks

RESCUE_MAX_CHUNKS = 3      # maksimum chunk tambahan

# Chunk dari heading yang SUDAH terpilih lebih layak diselamatkan daripada chunk
# heading lain: hasil diagnosa_miss menunjukkan chunk jawaban heading fokus
# berselisih 0.018-0.077 dari chunk terbaik (margin global 0.04 terlalu sempit).
RESCUE_SCOPED_MARGIN = 0.08

RESCUE_SCOPED_MAX_CHUNKS = 3

# URUTAN KONTEKS (rerank). Context Precision (average precision) menghukum chunk tidak relevan
# yang berada DI DEPAN chunk relevan, sedangkan cosine antar-chunk sangat rapat. Maka urutan akhir
# memakai skor cosine + bonus kecocokan kata kunci (hanya untuk pertanyaan beraksara Latin).
RERANK_LEXICAL_WEIGHT = 0.1   # 0 = nonaktif; bobot bonus kata kunci terhadap skor cosine

RERANK_MIN_QUERY_TERMS = 2    # pertanyaan dengan kata kunci lebih sedikit tidak diberi bonus

# Rerank tahap akhir. RETRIEVAL_RERANK di .env:
#   local (bawaan) = cross-encoder lokal, TANPA token LLM (butuh: pip install sentence-transformers)
#   llm            = rerank via LLM (+1 request per pertanyaan, memakai token)
#   none           = hanya cosine + kata kunci
RERANK_MODE = os.getenv("RETRIEVAL_RERANK", "local").strip().lower()

RERANK_TOP_N = int(os.getenv("RETRIEVAL_RERANK_TOP_N", "12"))

LLM_RERANK_ENABLED = RERANK_MODE == "llm"

LLM_RERANK_TOP_N = int(os.getenv("RETRIEVAL_LLM_RERANK_TOP_N", "6"))

# Heading FAQ/umum (bukan satu layanan). Chunk-nya sering mirip secara semantik dengan semua
# pertanyaan yang menyebut nama layanan (mis. "ITK dapat dialihkan menjadi ITAS") sehingga naik ke
# posisi 1 padahal bukan jawaban. Bila pertanyaan sudah terarah ke heading layanan, chunk ini
# dipindah ke belakang (tidak dibuang). Matikan: RETRIEVAL_DEMOTE_GENERIC=0.
DEMOTE_GENERIC = os.getenv("RETRIEVAL_DEMOTE_GENERIC", "1").strip().lower() in {"1", "true", "yes"}

# Pemilihan subheading berdasarkan facet (biaya/durasi/prosedur/...) pada jalur spesifik.
# DIMATIKAN secara bawaan: pada hasil evaluasi, jalur ini menyisakan 1 chunk pada 38 baris dan CP
# baris facet turun (0,76 -> 0,61). Pertanyaan seperti "berapa lama ..." / "when ..." tidak selalu
# berada di subheading "Jangka Waktu". Nyalakan lagi: RETRIEVAL_FACET_SUBHEADING=1.
FACET_SUBHEADING_ENABLED = os.getenv("RETRIEVAL_FACET_SUBHEADING", "0").strip().lower() in {"1", "true", "yes"}

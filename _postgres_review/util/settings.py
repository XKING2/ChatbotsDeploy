"""
Pengaturan bersama untuk proses ingestion knowledge base.

Modul ini menyimpan nilai batch, nama PDF default, lokasi cache/report,
serta opsi CLI. Modul lain mengambil pengaturan dari sini agar nilainya
tidak tersebar dan mudah diubah di satu tempat.
"""

import os  # Mengelola lokasi file dan folder.
import sys  # Membaca argumen CLI yang dikirim saat menjalankan main.py.

from config import CHROMA_DB_PATH, PDF_FOLDER  # Lokasi utama database vektor dan PDF.


# Ukuran batch untuk pekerjaan embedding chunk; membatasi ukuran permintaan.
CHUNK_BATCH_SIZE = 200

# Jumlah teks yang dikirim dalam satu batch ke layanan embedding.
EMBEDDING_BATCH_SIZE = 20

# Jumlah record Chroma yang dibaca/disalin pada satu iterasi.
COPY_BATCH_SIZE = 500

# Nama dokumen yang diproses otomatis jika pengguna tidak memberikan path PDF.
DEFAULT_PDF_NAME = "TesT Update Data2.pdf"

# File cache alias disimpan di dalam folder database Chroma.
ALIAS_CACHE_PATH = os.path.join(CHROMA_DB_PATH, "alias_cache.json")

# Laporan ingestion disimpan terpisah di dalam folder database Chroma.
REPORT_DIR = os.path.join(CHROMA_DB_PATH, "ingestion_reports")

# Mode verbose aktif secara default; flag --ringkas menonaktifkan detail section.
VERBOSE = "--ringkas" not in sys.argv

# Flag --force memaksa pembuatan embedding baru tanpa memakai embedding lama.
FORCE = "--force" in sys.argv

# Ambil semua argumen --hapus-source=...; argumen ini boleh dipakai lebih dari sekali.
REMOVE_SOURCES = [
    argument.split("=", 1)[1].strip()
    for argument in sys.argv
    if argument.startswith("--hapus-source=") and argument.split("=", 1)[1].strip()
]

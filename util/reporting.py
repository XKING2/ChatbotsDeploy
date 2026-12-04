"""
Fungsi pencatatan proses ingestion.

Semua pesan ditampilkan di terminal dan dikumpulkan ke REPORT agar laporan
akhir tetap berisi urutan proses, peringatan, dan informasi kegagalan.
"""

import os  # Membuat direktori laporan dan menyusun path file laporan.
from datetime import datetime  # Membuat nama laporan berdasarkan waktu eksekusi.

from util.settings import REPORT_DIR  # Direktori penyimpanan laporan.


# Penampung seluruh pesan selama satu proses ingestion.
REPORT = []


def log(message=""):
    """Mencetak pesan ke console sekaligus menyimpan salinannya pada buffer laporan."""
    print(message)
    REPORT.append(str(message))


def step(number, message):
    """Menampilkan pemisah dan judul tahap agar progres ingestion mudah dibaca."""
    log(f"\n{'=' * 65}\n[{number}/8] {message}\n{'=' * 65}")


def save_report(generation):
    """Menyimpan semua pesan ingestion ke file teks; kegagalan menulis laporan tidak membatalkan ingestion."""
    try:
        os.makedirs(REPORT_DIR, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = os.path.join(
            REPORT_DIR,
            f"ingestion_{timestamp}_{generation or 'failed'}.txt"
        )
        with open(path, "w", encoding="utf-8") as file:
            file.write("\n".join(REPORT) + "\n")
        print(f"Laporan ingestion: {path}")
    except OSError as error:
        print(f"Gagal menyimpan laporan: {error}")

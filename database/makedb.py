"""Entry point migrasi/inisialisasi database Knowledge Base.

Jalankan dari root proyek:
    python makedb.py

Untuk database v1, backup dibuat terlebih dahulu sebelum migrasi schema v2.
"""
from database.knowladgebase.migration_v2 import main


if __name__ == "__main__":
    raise SystemExit(main())

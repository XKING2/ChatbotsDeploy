"""Entry point migrasi/inisialisasi database Knowledge Base.

Jalankan dari root proyek:
    python makedb.py

Untuk database lama, backup dibuat terlebih dahulu sebelum migrasi schema terkini (V3).
"""
from database.knowladgebase.migration_v3 import main


if __name__ == "__main__":
    raise SystemExit(main())



from util.pipeline import run_ingestion  # Memanggil orkestrator ingestion dari paket util.


def main():
    """Menjalankan seluruh proses ingestion melalui modul util."""
    run_ingestion()  # Jalankan pipeline tanpa mengubah kontrak command lama.


if __name__ == "__main__":
    main()  # Eksekusi hanya terjadi saat file dipanggil sebagai program utama.

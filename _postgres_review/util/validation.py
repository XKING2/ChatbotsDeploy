"""
Validasi collection dan pembersihan generation lama.

Sebelum generation staging diaktifkan, seluruh record diperiksa: jumlah,
dokumen, metadata, content hash, heading ID, dan dimensi embedding harus
konsisten. Generation lama baru dibersihkan setelah generation baru aktif.
"""

from database.chroma_db import (
    client,  # Client Chroma untuk melihat daftar collection.
    validate_generation,  # Memastikan struktur generation staging valid.
    delete_generation,  # Menghapus generation yang sudah tidak diperlukan.
)
from util.common import batches  # Membaca collection per batch.
from util.reporting import log  # Mencatat hasil cleanup generation.


def validate_collection(collection, expected_count, label):
    """Memvalidasi jumlah record, dokumen, metadata, hash, heading ID, embedding, dan konsistensi dimensi."""
    # Ambil jumlah aktual record Chroma untuk dibandingkan dengan nilai yang diharapkan.
    actual_count = collection.count()

    # Perbedaan jumlah menandakan koleksi tidak lengkap atau berubah saat proses validasi.
    if actual_count != expected_count:
        raise RuntimeError(
            f"Jumlah {label} tidak sesuai. "
            f"Expected={expected_count}, actual={actual_count}"
        )

    # Dimensi vector pertama menjadi patokan untuk seluruh vector di collection.
    dimension = None

    # Validasi isi collection secara bertahap agar tidak mengambil seluruh embedding sekaligus.
    for data in batches(
        collection, ["documents", "metadatas", "embeddings"]
    ):
        # Collection harus memiliki embedding karena dipakai untuk semantic retrieval.
        if data["embeddings"] is None:
            raise RuntimeError(f"Embedding {label} tidak ditemukan.")

        # Pastikan jumlah ID, dokumen, metadata, dan embedding sejajar satu sama lain.
        if not (
            len(data["ids"])
            == len(data["documents"])
            == len(data["metadatas"])
            == len(data["embeddings"])
        ):
            raise RuntimeError(f"Data {label} tidak lengkap.")

        for record_id, document, metadata, vector in zip(
            data["ids"], data["documents"],
            data["metadatas"], data["embeddings"]
        ):
            metadata = metadata or {}

            # Record tanpa dokumen, metadata, atau vector tidak layak diaktifkan.
            if not document or not metadata or vector is None:
                raise RuntimeError(
                    f"Record {label} tidak lengkap: {record_id}"
                )

            # Content hash dibutuhkan untuk mendeteksi perubahan pada ingestion selanjutnya.
            if not metadata.get("content_hash"):
                raise RuntimeError(f"Hash tidak ditemukan: {record_id}")

            # Heading ID wajib ada agar chunk dapat dikelompokkan dalam retrieval.
            if not metadata.get("heading_id"):
                raise RuntimeError(
                    f"Heading ID tidak ditemukan: {record_id}"
                )

            # Simpan dimensi vector record pertama sebagai acuan.
            if dimension is None:
                dimension = len(vector)
            # Tolak collection dengan dimensi embedding yang tidak seragam.
            elif len(vector) != dimension:
                raise RuntimeError(
                    f"Dimensi embedding berbeda: {record_id}"
                )

    return dimension


def validate_all(generation, chunk_collection, heading_collection):
    """Memvalidasi generation dan kedua collection, lalu memastikan dimensi embedding chunk dan heading sama."""
    # Periksa struktur generation sebelum memvalidasi collection di dalamnya.
    validate_generation(generation)

    # Hitung jumlah chunk pada staging untuk laporan dan validasi.
    chunk_count = chunk_collection.count()
    # Hitung jumlah record heading/subheading/alias pada staging.
    heading_count = heading_collection.count()

    chunk_dim = validate_collection(chunk_collection, chunk_count, "chunk")
    heading_dim = validate_collection(
        heading_collection, heading_count, "heading"
    )

    # Chunk dan heading harus berasal dari model embedding berdimensi sama.
    if (
        chunk_dim is not None
        and heading_dim is not None
        and chunk_dim != heading_dim
    ):
        raise RuntimeError("Dimensi embedding chunk dan heading berbeda.")

    return chunk_count, heading_count


def cleanup_old_generations(keep):
    """Menghapus generation yang tidak termasuk daftar keep setelah generation baru berhasil diaktifkan."""
    # Ambil nama semua collection yang saat ini ada di Chroma.
    names = {
        c if isinstance(c, str) else c.name
        for c in client.list_collections()
    }

    # Ekstrak ID generation dari pola nama collection yang menggunakan suffix __g_.
    generations = {
        name.rpartition("__g_")[2] for name in names if "__g_" in name
    }

    # Pertahankan generation yang diminta dan hapus generation lain yang sudah usang.
    for generation in sorted(generations - set(keep)):
        # Cleanup bersifat best-effort: kegagalan hapus dicatat, bukan membatalkan generation aktif.
        try:
            delete_generation(generation)
            log(f"Generation lama dihapus: {generation}")
        except Exception as error:
            log(f"Gagal menghapus generation {generation}: {error}")

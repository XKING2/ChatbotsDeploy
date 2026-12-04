"""
Operasi khusus chunk knowledge base.

Modul ini memberi identitas sumber pada chunk, menyimpan chunk beserta
embedding, menghapus chunk kedaluwarsa hanya dari sumber yang sedang
diperbarui, dan menangani penggantian subheading lintas PDF.
"""

from database.chroma_db import add_chunks  # Menyimpan chunk ke collection target.
from util.embeddings import embed_items  # Menggunakan ulang atau membuat embedding chunk.
from util.common import batches  # Membaca record Chroma per batch.
from util.reporting import log  # Mencatat jumlah chunk yang diproses/dihapus.
from util.settings import COPY_BATCH_SIZE  # Batas jumlah ID saat penghapusan batch.


def prepare_chunks(chunks, source_id, source_file):
    """Beri identitas dokumen dan ID chunk unik antar-PDF."""

    # Beri setiap chunk identitas dokumen asal sebelum disimpan ke Chroma.
    for chunk in chunks:
        # source_id mengikat chunk ke satu file PDF untuk update/hapus terarah.
        chunk["source_id"] = source_id
        # source_file menyimpan nama/path sumber untuk pelacakan dan audit.
        chunk["source_file"] = source_file
        # Prefix source_id mencegah ID chunk bertabrakan antar-PDF.
        chunk["content_chunk_id"] = (
            f"{source_id}::{chunk['content_chunk_id']}"
        )

        # Chunk tanpa teks retrieval tidak boleh masuk ke vector 
        if not chunk.get("retrieval_text"):
            raise ValueError("Retrieval text chunk kosong.")

    return chunks


def process_chunks(chunks, collection, active):
    """Membuat/menggunakan ulang embedding chunk lalu menyimpan chunk ke collection staging."""
    # Siapkan bentuk ringkas item yang dibutuhkan oleh modul embedding.
    items = [
        {
            "id": chunk["content_chunk_id"],
            "text": chunk["retrieval_text"],
            "hash": chunk["content_hash"]
        }
        for chunk in chunks
    ]

    # Gunakan embedding lama jika hash sama, atau buat embedding baru.
    vectors = embed_items(items, active, "Chunk")

    # Tempelkan embedding yang cocok ke masing-masing chunk dalam urutan yang sama.
    for chunk, vector in zip(chunks, vectors):
        chunk["embedding"] = vector

    # Pastikan jumlah chunk yang diterima storage sama dengan jumlah input.
    if add_chunks(chunks, target_collection=collection) != len(chunks):
        raise RuntimeError("Jumlah chunk yang disimpan tidak sesuai.")


def delete_stale_chunks(collection, source_id, current_ids):
    """Hapus hanya chunk milik source_id yang sedang diproses."""

    # Ambil seluruh ID chunk lama yang dimiliki PDF/source_id ini saja.
    old_ids = set(
        collection.get(where={"source_id": source_id}, include=[])["ids"]
    )
    # Selisih ID lama dan ID terbaru adalah chunk yang sudah tidak ada di PDF.
    stale_ids = old_ids - set(current_ids)

    # Hindari operasi delete jika tidak ada chunk lama yang harus dihapus.
    if stale_ids:
        collection.delete(ids=list(stale_ids))

    log(f"Chunk lama yang dihapus: {len(stale_ids)}")

    for record_id in sorted(stale_ids):
        log(f"  HAPUS: {record_id}")

    return len(stale_ids)


def list_sources(collection):
    """{source_id: (source_file, jumlah_chunk)}"""

    # Menyimpan ringkasan jumlah chunk berdasarkan source_id.
    sources = {}

    # Baca metadata semua chunk secara bertahap untuk menghitung sumber.
    # Scan metadata seluruh chunk di staging untuk mencari pasangan yang sama.
    for data in batches(collection, ["metadatas"]):
        for metadata in data["metadatas"]:
            metadata = metadata or {}
            sid = metadata.get("source_id") or "(tanpa source_id)"
            file, count = sources.get(sid, (metadata.get("source_file"), 0))
            sources[sid] = (file, count + 1)

    return sources


def delete_sources(collection, source_ids, current_source_id):
    """Hapus seluruh chunk milik source_id lama (opsional: --hapus-source)."""

    # Hanya hapus source yang diminta secara eksplisit oleh pengguna.
    for source_id in source_ids:
        # Lindungi PDF yang sedang diproses agar tidak ikut terhapus.
        if source_id == current_source_id:
            raise RuntimeError(
                "--hapus-source tidak boleh sama dengan PDF yang diproses."
            )

        # Cari semua chunk yang dimiliki source lama yang diminta dihapus.
        ids = collection.get(
            where={"source_id": source_id}, include=[]
        )["ids"]

        # Source ID yang tidak ditemukan dianggap kesalahan agar tidak diam-diam diabaikan.
        if not ids:
            raise RuntimeError(f"source_id tidak ditemukan: {source_id}")

        for start in range(0, len(ids), COPY_BATCH_SIZE):
            collection.delete(ids=ids[start:start + COPY_BATCH_SIZE])

        log(f"Sumber lama dihapus: {source_id} ({len(ids)} chunk)")


def delete_replaced_chunks(collection, source_id, chunks):
    """
    Satu subheading hanya boleh dimiliki satu PDF.

    Chunk milik PDF lain dengan (heading_id, subheading_id) yang sama
    dengan chunk PDF ini dihapus; PDF yang terbaru menggantikan.
    Subheading lain milik PDF tersebut tidak disentuh.
    """

    # Buat pasangan heading/subheading dari dokumen baru untuk mendeteksi bagian yang digantikan.
    keys = {
        (chunk.get("heading_id"), chunk.get("subheading_id"))
        for chunk in chunks
    }

    # Kumpulkan ID chunk milik PDF lain yang harus diganti.
    replaced = []

    for data in batches(collection, ["metadatas"]):
        for record_id, metadata in zip(data["ids"], data["metadatas"]):
            metadata = metadata or {}

            # Hapus hanya record dari sumber lain dengan heading dan subheading yang sama.
            if (
                metadata.get("source_id") != source_id
                and (
                    metadata.get("heading_id"),
                    metadata.get("subheading_id"),
                ) in keys
            ):
                replaced.append(
                    (record_id, metadata.get("source_file"))
                )

    # Hapus penggantian dalam batch agar permintaan Chroma tidak terlalu besar.
    for start in range(0, len(replaced), COPY_BATCH_SIZE):
        collection.delete(
            ids=[rid for rid, _ in replaced[start:start + COPY_BATCH_SIZE]]
        )

    log(f"Chunk PDF lain yang digantikan: {len(replaced)}")

    for record_id, file in replaced:
        log(f"  DIGANTIKAN: {record_id} | {file}")

    return len(replaced)

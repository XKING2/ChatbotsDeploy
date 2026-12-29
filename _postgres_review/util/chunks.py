"""Operasi chunk untuk pipeline ChromaDB lama selama masa transisi.

Penyimpanan Knowledge Base SQLite menggunakan
`database.knowladgebase.ingestion_service`. Modul ini dipertahankan untuk
pipeline ChromaDB lama agar retrieval tetap dapat dipakai sampai cutover.

PENTING: chunk milik PDF lain tidak boleh dihapus hanya karena Heading dan
Subheading-nya sama. Fungsi delete_replaced_chunks dipertahankan sebagai
kompatibilitas, tetapi sengaja menjadi no-op.
"""

from database.chroma_db import add_chunks
from util.embeddings import embed_items
from util.common import batches
from util.reporting import log
from util.settings import COPY_BATCH_SIZE


def prepare_chunks(chunks, source_id, source_file):
    """Beri identitas sumber pada chunk tanpa menggandakan prefix source_id."""
    prefix = f"{source_id}::"
    for chunk in chunks:
        chunk["source_id"] = source_id
        chunk["source_file"] = source_file
        chunk_id = str(chunk.get("content_chunk_id") or "")
        if not chunk_id:
            raise ValueError("Chunk tidak memiliki content_chunk_id.")
        if not chunk_id.startswith(prefix):
            chunk_id = prefix + chunk_id
        chunk["content_chunk_id"] = chunk_id
        if not chunk.get("retrieval_text"):
            raise ValueError("Retrieval text chunk kosong.")
    return chunks


def process_chunks(chunks, collection, active):
    """Buat/reuse embedding lalu simpan ke collection Chroma target."""
    if not chunks:
        return
    items = [
        {"id": chunk["content_chunk_id"], "text": chunk["retrieval_text"], "hash": chunk["content_hash"]}
        for chunk in chunks
    ]
    vectors = embed_items(items, active, "Chunk")
    if len(vectors) != len(chunks) or any(vector is None for vector in vectors):
        raise RuntimeError("Jumlah embedding chunk tidak lengkap.")
    for chunk, vector in zip(chunks, vectors):
        chunk["embedding"] = vector
    if add_chunks(chunks, target_collection=collection) != len(chunks):
        raise RuntimeError("Jumlah chunk yang disimpan tidak sesuai.")


def delete_stale_chunks(collection, source_id, current_ids):
    """Hapus hanya chunk milik source_id yang sedang diproses."""
    old_ids = set(collection.get(where={"source_id": source_id}, include=[])["ids"])
    stale_ids = old_ids - set(current_ids or [])
    if stale_ids:
        collection.delete(ids=sorted(stale_ids))
    log(f"Chunk lama yang dihapus dari sumber ini: {len(stale_ids)}")
    for record_id in sorted(stale_ids):
        log(f"  HAPUS: {record_id}")
    return len(stale_ids)


def list_sources(collection):
    """Kembalikan {source_id: (source_file, jumlah_chunk)}."""
    sources = {}
    for data in batches(collection, ["metadatas"]):
        for metadata in data["metadatas"]:
            metadata = metadata or {}
            source_id = metadata.get("source_id") or "(tanpa source_id)"
            source_file, count = sources.get(source_id, (metadata.get("source_file"), 0))
            sources[source_id] = (source_file, count + 1)
    return sources


def delete_sources(collection, source_ids, current_source_id):
    """Hapus source hanya bila pengguna menyebut source_id secara eksplisit."""
    for source_id in source_ids:
        if source_id == current_source_id:
            raise RuntimeError("--hapus-source tidak boleh sama dengan PDF yang diproses.")
        ids = collection.get(where={"source_id": source_id}, include=[])["ids"]
        if not ids:
            raise RuntimeError(f"source_id tidak ditemukan: {source_id}")
        for start in range(0, len(ids), COPY_BATCH_SIZE):
            collection.delete(ids=ids[start:start + COPY_BATCH_SIZE])
        log(f"Sumber lama dihapus atas permintaan eksplisit: {source_id} ({len(ids)} chunk)")


def delete_replaced_chunks(collection, source_id, chunks):
    """Kompatibilitas legacy: tidak menghapus chunk dari PDF lain.

    Versi lama menghapus chunk di sumber lain jika pasangan Heading/Subheading
    sama. Perilaku tersebut bertentangan dengan model dokumen SQLite dan dapat
    menyebabkan hilangnya isi PDF lain. Fungsi ini sengaja no-op.
    """
    log("Penghapusan lintas PDF berdasarkan Heading/Subheading dinonaktifkan.")
    return 0

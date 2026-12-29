"""
Pengelolaan embedding dan penyalinan collection Chroma.

Strategi utamanya adalah memakai ulang embedding jika ID dan content_hash
masih identik. Embedding baru hanya dibuat untuk record baru/berubah atau
embedding lama yang tidak dapat dibaca dari Chroma.
"""

from database.embedding import create_embeddings_batch  # Membuat embedding untuk teks yang perlu diproses.
from util.common import get_vectors, batches, validate_vectors, as_list  # Helper baca dan validasi vektor.
from util.reporting import log  # Mencatat progres penyalinan dan embedding.
from util.settings import (
    CHUNK_BATCH_SIZE,  # Batas item per bagian saat proses embedding.
    EMBEDDING_BATCH_SIZE,  # Batas teks per pemanggilan layanan embedding.
    COPY_BATCH_SIZE,  # Batas record yang dibaca sekaligus dari Chroma.
    FORCE,  # Menentukan apakah embedding lama boleh digunakan ulang.
)


def copy_collection(source, target, label):
    """Salin semua record (ID, dokumen, metadata, embedding) ke staging."""

    # Hitung jumlah record sumber agar progres penyalinan dapat ditampilkan.
    total = source.count()
    # Penghitung jumlah record yang telah berhasil masuk ke staging.
    copied = 0

    # Baca collection aktif bertahap, bukan mengambil seluruh data sekaligus.
    for data in batches(source, ["documents", "metadatas"]):
        # Simpan ID batch saat ini untuk mengambil embedding dan menyalin record.
        ids = data["ids"]
        # Coba baca embedding yang sudah ada agar tidak perlu membuat ulang.
        vectors = get_vectors(source, ids)

        # Embedding lama tidak terbaca (indeks vektor Chroma tidak sinkron):
        # buat ulang dari dokumen yang tersimpan.
        # Catat posisi embedding yang tidak bisa dibaca dari collection sumber.
        missing = [i for i, rid in enumerate(ids) if rid not in vectors]

        # Hanya buat embedding ulang jika memang ada vector yang hilang.
        if missing:
            # Gunakan isi dokumen lama sebagai input pembuatan ulang embedding.
            generated = create_embeddings_batch(
                [data["documents"][i] or "" for i in missing],
                batch_size=EMBEDDING_BATCH_SIZE
            )

            # Pastikan semua embedding yang dibuat ulang lengkap dan dimensinya konsisten.
            validate_vectors(generated, len(missing), label)

            for i, vector in zip(missing, generated):
                vectors[ids[i]] = as_list(vector)

            log(
                f"  PERINGATAN: {len(missing)} embedding {label} "
                f"tidak terbaca dan dibuat ulang."
            )

        # Upsert mempertahankan ID, dokumen, metadata, dan embedding ke staging.
        target.upsert(
            ids=ids,
            documents=data["documents"],
            metadatas=data["metadatas"],
            embeddings=[vectors[rid] for rid in ids]
        )

        # Perbarui progres setelah batch berhasil disimpan.
        copied += len(data["ids"])
        log(f"  Menyalin {label}: {copied}/{total}")

    # Cegah lanjut ke tahap berikutnya jika penyalinan staging tidak lengkap.
    if copied != total:
        raise RuntimeError(f"Penyalinan {label} tidak lengkap.")

    return copied


def old_vectors(collection, wanted):
    """Ambil embedding lama hanya jika ID sama dan hash sama."""

    # Menyimpan embedding lama yang lolos pemeriksaan hash.
    found = {}
    # Ubah kumpulan ID menjadi list agar mudah dipotong per batch.
    ids = list(wanted)

    # Ambil metadata dalam potongan untuk menghindari query ID yang terlalu besar.
    for start in range(0, len(ids), COPY_BATCH_SIZE):
        # Ambil metadata saja; embedding akan diambil terpisah untuk ID yang cocok.
        data = collection.get(
            ids=ids[start:start + COPY_BATCH_SIZE],
            include=["metadatas"]
        )

        # Pilih ID yang metadata content_hash-nya sama dengan konten terbaru.
        same_hash = [
            rid
            for rid, meta in zip(data["ids"], data["metadatas"])
            if (meta or {}).get("content_hash") == wanted[rid]
        ]

        # Reuse embedding hanya dari ID yang hash-nya cocok.
        found.update(get_vectors(collection, same_hash))

    return found


def embed_items(items, active, label):
    """Pakai ulang embedding yang tidak berubah; embed hanya yang perlu."""

    # Cache sementara untuk embedding lama yang boleh digunakan ulang.
    reuse = {}

    # Jika --force digunakan, lewati reuse agar semua embedding dibuat ulang.
    if not FORCE:
        reuse = old_vectors(
            active,
            {item["id"]: item["hash"] for item in items}
        )

    # Letakkan embedding reuse sesuai urutan item; yang tidak tersedia bernilai None.
    vectors = [reuse.get(item["id"]) for item in items]
    # Kumpulkan indeks item yang harus dikirim ke layanan embedding.
    todo = [i for i, vector in enumerate(vectors) if vector is None]

    log(
        f"\n{label}:"
        f"\n  Total item       : {len(items)}"
        f"\n  Vektor digunakan : {len(items) - len(todo)}"
        f"\n  Embedding baru   : {len(todo)}"
    )

    # Bagi pekerjaan embedding besar menjadi kelompok yang dibatasi CHUNK_BATCH_SIZE.
    for start in range(0, len(todo), CHUNK_BATCH_SIZE):
        # Ambil indeks item untuk batch embedding sekarang.
        positions = todo[start:start + CHUNK_BATCH_SIZE]

        # Buat vector hanya untuk teks yang belum mempunyai embedding valid.
        generated = create_embeddings_batch(
            [items[i]["text"] for i in positions],
            batch_size=EMBEDDING_BATCH_SIZE
        )

        validate_vectors(generated, len(positions), label)

        # Pasangkan hasil embedding ke posisi item aslinya.
        for index, vector in zip(positions, generated):
            vectors[index] = as_list(vector)

        log(
            f"  Progress embedding: "
            f"{min(start + len(positions), len(todo))}/{len(todo)}"
        )

    return vectors

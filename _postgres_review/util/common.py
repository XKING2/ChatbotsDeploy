"""
Helper umum yang digunakan oleh beberapa tahap ingestion.

Berisi normalisasi teks, pembersihan alias, pembacaan embedding Chroma,
iterasi data per batch, identitas sumber PDF, dan validasi vektor.
"""

import math  # Memastikan nilai embedding bukan NaN atau infinity.
import os  # Mengubah path PDF menjadi path absolut/relatif.

from config import PDF_FOLDER  # Folder dasar PDF untuk membuat source identity.
from database.hashing import compute_hash  # Fungsi hash stabil untuk identitas sumber.
from util.settings import COPY_BATCH_SIZE  # Ukuran batch pembacaan Chroma.


def normalize(value):
    """Menormalisasi teks untuk pencocokan alias: lowercase Unicode dan spasi dirapikan."""
    # Ubah None menjadi string kosong, samakan huruf besar/kecil, dan rapikan spasi berulang.
    return " ".join(str(value or "").casefold().split())


def clean_aliases(aliases):
    """Memfilter alias yang valid dan menghapus duplikat tanpa mengubah urutan kemunculan."""
    # Alias generator seharusnya menghasilkan list; tipe lain dianggap tidak valid.
    if not isinstance(aliases, list):
        return []

    # result mempertahankan urutan alias; seen mempercepat pemeriksaan duplikat.
    result, seen = [], set()

    # Periksa setiap alias satu per satu agar urutan aslinya tetap terjaga.
    for alias in aliases:
        # Abaikan item yang bukan teks, misalnya None atau object yang tidak diharapkan.
        if not isinstance(alias, str):
            continue

        # Pangkas spasi di tepi dan satukan beberapa spasi menjadi satu.
        alias = " ".join(alias.split())

        # Simpan hanya alias tidak kosong yang belum pernah muncul (case-insensitive).
        if alias and alias.casefold() not in seen:
            seen.add(alias.casefold())
            result.append(alias)

    return result


def as_list(vector):
    """Mengubah array embedding menjadi list float agar kompatibel dengan operasi Chroma."""
    # Pastikan setiap elemen menjadi float agar konsisten saat dikirim kembali ke Chroma.
    return [float(value) for value in vector]


def get_vectors(collection, ids):
    """
    {id: vector} untuk ID yang embedding-nya bisa dibaca.

    Jika Chroma gagal membaca (indeks vektor tidak sinkron), batch dibagi
    dua berulang kali sampai ID bermasalah terisolasi dan dilewati.
    """

    # Tidak ada ID berarti tidak ada embedding yang perlu diminta ke Chroma.
    if not ids:
        # Pasangkan setiap ID dengan vektornya dan lewati embedding yang kosong.
        return {}

    try:
        # Ambil hanya embedding agar payload dari Chroma sekecil mungkin.
        # Ambil maksimal COPY_BATCH_SIZE record mulai dari offset saat ini.
        data = collection.get(ids=ids, include=["embeddings"])

        # Chroma dapat mengembalikan None jika embedding tidak tersedia.
        if data["embeddings"] is None:
            return {}

        return {
            rid: as_list(vector)
            for rid, vector in zip(data["ids"], data["embeddings"])
            if vector is not None and len(vector)
        }

    # Jika batch gagal, coba isolasi record bermasalah dengan membagi batch lebih kecil.
    except Exception:
        # Jika satu ID saja yang gagal, lewati ID itu agar proses lain tetap bisa berjalan.
        if len(ids) == 1:
            return {}

        # Bagi daftar ID menjadi dua bagian untuk percobaan rekursif.
        middle = len(ids) // 2

        return {
            **get_vectors(collection, ids[:middle]),
            **get_vectors(collection, ids[middle:]),
        }


def batches(collection, include, where=None):
    """Membaca collection per batch sampai habis."""

    # Tambahkan filter metadata hanya jika pemanggil memang memberikan filter.
    kwargs = {"where": where} if where else {}
    # offset menunjukkan posisi record berikutnya dalam pagination Chroma.
    offset = 0

    # Ulangi pembacaan sampai Chroma mengembalikan batch kosong.
    while True:
        data = collection.get(
            limit=COPY_BATCH_SIZE,
            offset=offset,
            include=include,
            **kwargs
        )

        # Batch kosong menandakan tidak ada record berikutnya.
        if not data["ids"]:
            return

        # Kirim batch ke pemanggil tanpa menampung semua collection sekaligus.
        yield data
        # Geser offset sebanyak ukuran batch untuk mengambil halaman berikutnya.
        offset += COPY_BATCH_SIZE


def make_source_identity(pdf_path):
    """source_id unik per PDF berdasarkan path relatif."""

    # Normalisasi path PDF menjadi path absolut agar identitas sumber konsisten.
    absolute_path = os.path.abspath(pdf_path)

    try:
        # Gunakan path relatif dari folder PDF agar identitas tidak terikat drive/lokasi mesin.
        relative_path = os.path.relpath(
            absolute_path,
            os.path.abspath(PDF_FOLDER)
        )
    except ValueError:
        # Jika path relatif lintas drive tidak bisa dibuat, gunakan nama file saja.
        relative_path = os.path.basename(absolute_path)

    normalized = relative_path.replace("\\", "/").casefold()

    # ID sumber stabil dibentuk dari potongan hash dan dikembalikan bersama path ternormalisasi.
    return "src_" + compute_hash(normalized)[:16], normalized


def validate_vectors(vectors, expected, label):
    """Memastikan jumlah, isi, nilai numerik, dan dimensi embedding sesuai sebelum disimpan."""
    # None menandakan layanan embedding tidak menghasilkan hasil sama sekali.
    if vectors is None:
        raise RuntimeError(f"Embedding {label} gagal dibuat.")

    # Jumlah vector harus sama dengan jumlah teks yang diminta untuk di-embed.
    if len(vectors) != expected:
        raise RuntimeError(
            f"Jumlah embedding {label} tidak sesuai. "
            f"Expected={expected}, actual={len(vectors)}"
        )

    # Dimensi pertama menjadi acuan untuk seluruh embedding di batch ini.
    dimension = None

    # Validasi setiap vector untuk menemukan hasil kosong/tidak valid sedini mungkin.
    for index, vector in enumerate(vectors):
        # Vector kosong tidak bisa digunakan untuk pencarian cosine similarity.
        if vector is None or len(vector) == 0:
            raise RuntimeError(
                f"Embedding {label} kosong pada index {index}."
            )

        # Tolak NaN atau infinity karena dapat merusak indeks dan perhitungan jarak.
        if not all(math.isfinite(float(v)) for v in vector):
            raise RuntimeError(
                f"Embedding {label} mengandung nilai tidak valid."
            )

        # Simpan dimensi vector pertama sebagai standar seluruh batch.
        if dimension is None:
            dimension = len(vector)
        # Semua vector dalam collection harus memiliki dimensi yang sama.
        elif len(vector) != dimension:
            raise RuntimeError(
                f"Dimensi embedding {label} tidak konsisten."
            )

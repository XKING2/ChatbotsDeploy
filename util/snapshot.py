"""
Operasi snapshot dan perbandingan data lama dengan hasil parsing terbaru.

Snapshot dipakai untuk mendeteksi chunk baru, berubah, tetap sama, atau
dihapus. Untuk chunk, pembacaan dapat dibatasi pada source_id agar perubahan
satu PDF tidak memengaruhi dokumen lain.
"""

from util.common import batches  # Membaca collection secara bertahap.
from util.reporting import log  # Menulis ringkasan perbandingan ke terminal/laporan.


def snapshot(collection, label, source_id=None):
    """Snapshot database; jika source_id diberikan, hanya PDF tersebut."""

    # Saat source_id diberikan, batasi snapshot ke satu PDF agar dokumen lain tidak terpengaruh.
    where = {"source_id": source_id} if source_id else None
    # Dictionary ini akan menyimpan record dengan ID Chroma sebagai kunci.
    rows = {}

    try:
        # Baca collection per batch supaya penggunaan memori tetap terkendali.
        for data in batches(collection, ["documents", "metadatas"], where):
            for rid, doc, meta in zip(
                data["ids"], data["documents"], data["metadatas"]
            ):
                # Metadata kosong diubah menjadi dictionary agar aman diakses.
                meta = meta or {}
                # Simpan hash, metadata, dan isi dokumen untuk proses pembandingan.
                rows[rid] = {
                    "hash": meta.get("content_hash"),
                    "meta": meta,
                    "doc": doc or ""
                }
    # Kesalahan membaca snapshot fatal karena compare tidak boleh memakai data yang tidak lengkap.
    except Exception as error:
        raise RuntimeError(
            f"Gagal membaca snapshot {label}: {error}"
        ) from error

    return rows


def compare(items, old):
    """
    BARU    : ID tidak ada di database.
    BERUBAH : ID ada, hash berbeda.
    SAMA    : ID ada, hash sama.
    removed : ID lama yang tidak ada di data terbaru.
    """

    # Status menyimpan hasil pemeriksaan untuk setiap ID baru.
    status = {}

    for item in items:
        # Cari record lama yang mempunyai ID sama dengan record hasil parsing terbaru.
        previous = old.get(item["id"])

        # ID baru belum pernah ada di collection aktif.
        if previous is None:
            status[item["id"]] = "BARU"
        # ID sama tetapi isi berubah jika content_hash berbeda.
        elif previous["hash"] != item["hash"]:
            status[item["id"]] = "BERUBAH"
        # ID dan hash sama berarti konten tidak berubah, sehingga embedding bisa dipakai ulang.
        else:
            status[item["id"]] = "SAMA"

    # ID lama yang tidak lagi muncul pada PDF terbaru dianggap sudah dihapus dari sumber.
    removed = sorted(set(old) - {item["id"] for item in items})

    # Kembalikan status tiap ID dan daftar ID lama yang sudah tidak ada.
    return status, removed


def count_status(status):
    """Menghitung jumlah item untuk setiap status hasil compare."""
    # Siapkan penghitung untuk tiga status yang dihasilkan compare().
    result = {"BARU": 0, "BERUBAH": 0, "SAMA": 0}

    # Hitung kemunculan setiap status dari seluruh item.
    for value in status.values():
        result[value] += 1

    return result


def print_comparison(label, status, removed):
    """Mencetak ringkasan perbandingan dan jumlah item yang perlu dihapus."""
    # Hitung total item pada setiap kategori agar hasilnya mudah dibaca.
    counts = count_status(status)

    log(f"\nPerbandingan {label}:")
    log(f"  BARU    : {counts['BARU']}")
    log(f"  BERUBAH : {counts['BERUBAH']}")
    log(f"  SAMA    : {counts['SAMA']}")
    log(f"  HAPUS   : {len(removed)}")

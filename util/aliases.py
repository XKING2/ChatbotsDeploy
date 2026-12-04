import json  # Membaca/menulis cache alias dalam format JSON.
import os  # Membuat folder cache dan mengganti file cache secara atomik.

from database.alias_generator import (
    generate_heading_aliases_batch,  # Membuat alias untuk beberapa heading sekaligus.
    generate_subheading_aliases_batch,  # Membuat alias subheading sekaligus.
)
from database.heading_prompt import (
    build_heading_description,  # Membuat deskripsi tambahan untuk representasi subheading.
    build_heading_examples,  # Membuat contoh yang membantu representasi subheading.
)
from database.chroma_db import (
    get_heading_collection,  # Mengambil collection metadata heading dan alias.
    heading_alias_id,  # Membuat ID stabil untuk alias heading.
)
from util.common import normalize, clean_aliases  # Normalisasi dan deduplikasi alias.
from util.reporting import log  # Menampilkan progres alias.
from util.settings import ALIAS_CACHE_PATH  # Lokasi cache alias.


def load_alias_cache():
    """Membaca cache alias JSON; jika file belum ada atau rusak, gunakan cache kosong."""
    # Tangani file cache yang belum ada atau JSON yang tidak valid tanpa menghentikan ingestion.
    try:
        # Buka cache sebagai UTF-8 agar alias bahasa Indonesia/asing tetap terbaca.
        with open(ALIAS_CACHE_PATH, "r", encoding="utf-8") as file:
            return json.load(file)
    # Cache yang hilang/rusak dianggap kosong dan dapat dibangun kembali.
    except (OSError, ValueError):
        return {}


def save_alias_cache(cache):
    """Menyimpan cache alias melalui file sementara agar penggantian file lebih aman."""
    # Pastikan folder cache tersedia sebelum menulis file.
    os.makedirs(os.path.dirname(ALIAS_CACHE_PATH), exist_ok=True)

    # Gunakan file sementara agar file cache lama tidak terpotong saat proses menulis gagal.
    temp_path = ALIAS_CACHE_PATH + ".tmp"

    # Tulis JSON cache ke file sementara dalam encoding UTF-8.
    with open(temp_path, "w", encoding="utf-8") as file:
        json.dump(cache, file, ensure_ascii=False, indent=2)

    # Ganti cache lama secara atomik setelah file sementara selesai ditulis.
    os.replace(temp_path, ALIAS_CACHE_PATH)


def read_existing_aliases():
    """Membaca alias dari collection heading dan mengelompokkan berdasarkan heading/subheading."""
    # Ambil record bertipe alias dari collection heading Chroma.
    data = get_heading_collection().get(
        where={"type": "alias"},
        include=["metadatas"]
    )

    # Kelompokkan alias menurut heading dan subheading agar mudah dipakai ulang.
    found = {}

    # Periksa metadata tiap alias yang tersimpan di Chroma.
    for metadata in data["metadatas"]:
        metadata = metadata or {}

        # Ambil teks alias dari metadata.
        alias = metadata.get("alias")
        scope = metadata.get("alias_scope")
        heading_id = metadata.get("heading_id")

        # Abaikan record yang tidak memiliki alias atau heading_id.
        if not alias or not heading_id:
            continue

        # Siapkan struktur penyimpanan untuk heading yang belum pernah ditemukan.
        slot = found.setdefault(
            heading_id,
            {"heading": [], "by_id": {}, "by_name": {}}
        )

        if scope == "heading":
            slot["heading"].append(alias)

        elif scope == "subheading":
            sid = str(metadata.get("subheading_id") or "")
            slot["by_id"].setdefault(sid, []).append(alias)
            slot["by_name"].setdefault(
                normalize(metadata.get("subheading")), []
            ).append(alias)

    return found


def prepare_aliases(headings):
    """Menggabungkan alias database/cache dan membuat alias yang belum tersedia melalui generator."""
    # Ambil alias yang sudah tersimpan dalam Chroma agar tidak membuat ulang.
    existing = read_existing_aliases()
    # Ambil cache lokal untuk mempercepat proses alias yang pernah dibuat.
    cache = load_alias_cache()

    # Hasil akhir dipisahkan antara alias heading dan alias subheading.
    heading_aliases, subheading_aliases = {}, {}
    # Daftar ini hanya berisi heading/subheading yang belum punya alias.
    pending_headings, pending_subheadings = [], []

    # Proses semua heading yang dihasilkan dari struktur dokumen PDF.
    for item in headings:
        hid = item["heading_id"]
        heading = item["heading"]
        slot = existing.get(hid, {})

        # Prioritaskan alias dari Chroma; jika kosong, gunakan cache berdasarkan heading.
        aliases = clean_aliases(slot.get("heading")) or clean_aliases(
            cache.get(f"{hid}::{normalize(heading)}")
        )

        heading_aliases[hid] = aliases

        # Tandai heading yang tetap belum memiliki alias agar dibuat oleh generator.
        if not aliases:
            pending_headings.append(item)

        for sub in item["subheadings"].values():
            sid = str(sub["subheading_id"])
            name = sub["subheading"]
            key = f"{hid}::{sid}"

            aliases = clean_aliases(
                slot.get("by_id", {}).get(sid)
                or slot.get("by_name", {}).get(normalize(name))
            ) or clean_aliases(cache.get(f"{key}::{normalize(name)}"))

            subheading_aliases[key] = aliases

            if not aliases:
                pending_subheadings.append({
                    "heading_id": hid,
                    "heading": heading,
                    "subheading_id": sub["subheading_id"],
                    "subheading": name
                })

    log(f"Alias heading yang perlu dibuat: {len(pending_headings)}")
    log(f"Alias subheading yang perlu dibuat: {len(pending_subheadings)}")

    if pending_headings:
        generated = generate_heading_aliases_batch(
            [item["heading"] for item in pending_headings]
        ) or {}

        for item in pending_headings:
            heading, hid = item["heading"], item["heading_id"]

            if heading not in generated:
                raise RuntimeError(
                    f"Gagal membuat alias heading: {heading}"
                )

            aliases = clean_aliases(generated[heading])
            heading_aliases[hid] = aliases
            cache[f"{hid}::{normalize(heading)}"] = aliases

    if pending_subheadings:
        generated = generate_subheading_aliases_batch(
            pending_subheadings
        ) or {}

        for item in pending_subheadings:
            hid, sid = item["heading_id"], item["subheading_id"]
            name = item["subheading"]
            key = f"{hid}::{sid}"

            if key not in generated:
                raise RuntimeError(
                    f"Gagal membuat alias subheading: {name}"
                )

            aliases = clean_aliases(generated[key])
            subheading_aliases[key] = aliases
            cache[f"{key}::{normalize(name)}"] = aliases

    # Simpan cache baru hanya jika ada alias yang baru dihasilkan.
    if pending_headings or pending_subheadings:
        save_alias_cache(cache)

    return heading_aliases, subheading_aliases

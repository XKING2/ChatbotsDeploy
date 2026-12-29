"""
Operasi heading, subheading, dan alias di collection metadata.

Modul ini membentuk record embedding untuk heading/subheading/alias,
menyimpannya ke collection target, dan membersihkan record yang tidak lagi
dipakai oleh chunk mana pun.
"""

from database.hashing import compute_hash  # Membuat hash alias subheading yang stabil.
from database.chroma_db import (
    add_heading_item,  # Menyimpan record heading/subheading/alias.
    heading_alias_id,  # Membuat ID deterministik untuk alias heading.
)
from database.heading_builder import (
    build_heading_embedding_text,  # Menyusun teks representasi heading untuk embedding.
    build_subheading_embedding_text,  # Menyusun teks representasi subheading untuk embedding.
)
from database.heading_prompt import (
    build_heading_description,  # Membuat deskripsi subheading.
    build_heading_examples,  # Membuat contoh subheading.
)
from util.embeddings import embed_items  # Menggunakan ulang atau membuat embedding metadata.
from util.common import batches  # Membaca collection per batch.
from util.reporting import log  # Mencatat progres dan cleanup.


def subheading_alias_id(heading_id, subheading_id, alias):
    """Membuat ID alias subheading yang deterministik berdasarkan heading, subheading, dan teks alias."""
    # Hash alias mencegah dua teks alias berbeda menghasilkan ID yang sama.
    alias_hash = compute_hash(alias.strip().casefold())[:16]

    return (
        f"{heading_id}::subheading::"
        f"{subheading_id}::alias::{alias_hash}"
    )


def build_heading_jobs(headings, heading_aliases, subheading_aliases):
    """Menyusun pekerjaan embedding heading, subheading, dan alias lengkap dengan metadata dan content hash."""
    # Menampung semua pekerjaan embedding untuk heading, subheading, dan alias.
    jobs = []

    def add(kind, record_id, heading_id, text, name, **extra):
        # Setiap job menyimpan jenis record, ID, teks embedding, hash, dan metadata.
        jobs.append({
            "type": kind,
            "id": record_id,
            "heading_id": heading_id,
            "text": text,
            "hash": compute_hash(text),
            "name": name,
            "extra": extra
        })

    # Bentuk record metadata untuk setiap heading yang ditemukan dari PDF.
    for item in headings:
        # ID heading dipakai sebagai identitas stabil antar-ingestion.
        hid = item["heading_id"]
        heading = item["heading"]
        # Ambil alias yang sudah disiapkan sebelumnya untuk heading ini.
        aliases = heading_aliases.get(hid, [])
        subs = list(item["subheadings"].values())

        add(
            "heading", hid, hid,
            build_heading_embedding_text(
                heading=heading,
                aliases=aliases,
                subheadings=[sub["subheading"] for sub in subs]
            ),
            heading,
            subheading_count=len(subs),
            alias_count=len(aliases)
        )

        # Setiap subheading mendapat record sendiri agar retrieval lebih spesifik.
        for sub in subs:
            sid = sub["subheading_id"]
            name = sub["subheading"]
            # Buat deskripsi konteks yang menjelaskan subheading di bawah heading tersebut.
            description = build_heading_description(name, heading)
            # Buat contoh penggunaan agar teks embedding subheading lebih representatif.
            examples = build_heading_examples(name, heading)

            add(
                "subheading", sid, hid,
                build_subheading_embedding_text(
                    heading=heading,
                    subheading=name,
                    description=description,
                    examples=examples
                ),
                name,
                subheading_id=sid,
                heading=heading,
                description=description,
                examples=" | ".join(examples)
            )

            # Setiap alias subheading disimpan sebagai record terpisah untuk retrieval alternatif.
            for alias in subheading_aliases.get(f"{hid}::{sid}", []):
                add(
                    "alias",
                    subheading_alias_id(hid, sid, alias),
                    hid,
                    (
                        f"Layanan:\n{heading}\n\n"
                        f"Subheading:\n{name}\n\n"
                        f"Alias subheading:\n{alias}"
                    ),
                    alias,
                    alias_scope="subheading",
                    heading=heading,
                    subheading_id=sid,
                    subheading=name
                )

        # Simpan alias heading sebagai record terpisah dalam collection heading.
        for alias in aliases:
            add(
                "alias",
                heading_alias_id(hid, alias),
                hid,
                f"Layanan:\n{heading}\n\nNama lain:\n{alias}",
                alias,
                alias_scope="heading",
                heading=heading
            )

    return jobs


def process_headings(jobs, collection, active):
    """Membuat/menggunakan ulang embedding metadata lalu menyimpan record ke collection heading staging."""
    # Buat atau gunakan ulang embedding berdasarkan ID dan hash metadata.
    vectors = embed_items(jobs, active, "Heading")

    # Simpan setiap job bersama vector yang sesuai urutannya.
    for job, vector in zip(jobs, vectors):
        add_heading_item(
            item_type=job["type"],
            item_id=job["id"],
            heading_id=job["heading_id"],
            text=job["text"],
            embedding=vector,
            content_hash=job["hash"],
            target_collection=collection,
            name=job["name"],
            **job["extra"]
        )

    return len(jobs)


def delete_unused_heading_records(heading_collection, chunk_collection):
    """
    Heading/subheading/alias bersifat global, jadi hanya dihapus jika
    tidak ada chunk (dari PDF mana pun) yang masih memakainya.
    """

    # Kumpulkan semua ID heading/subheading yang masih direferensikan chunk.
    used_headings, used_subheadings = set(), set()

    # Baca seluruh metadata chunk untuk mengetahui heading yang masih aktif.
    for data in batches(chunk_collection, ["metadatas"]):
        for metadata in data["metadatas"]:
            metadata = metadata or {}

            if metadata.get("heading_id"):
                used_headings.add(metadata["heading_id"])

            if metadata.get("subheading_id"):
                used_subheadings.add(metadata["subheading_id"])

    # Menampung record metadata yang tidak lagi digunakan oleh chunk manapun.
    stale_ids = []

    # Periksa record heading/subheading/alias satu per satu.
    for data in batches(heading_collection, ["metadatas"]):
        for record_id, metadata in zip(data["ids"], data["metadatas"]):
            metadata = metadata or {}

            kind = metadata.get("type")
            scope = metadata.get("alias_scope")
            heading_unused = metadata.get("heading_id") not in used_headings
            sub_unused = (
                metadata.get("subheading_id") not in used_subheadings
            )

            # Hanya record yang benar-benar tidak direferensikan yang masuk daftar hapus.
            if (
                (kind == "heading" and heading_unused)
                or (kind == "subheading" and sub_unused)
                or (kind == "alias" and scope == "heading" and heading_unused)
                or (kind == "alias" and scope == "subheading" and sub_unused)
            ):
                stale_ids.append(record_id)

    # Jalankan penghapusan hanya jika ditemukan record metadata usang.
    if stale_ids:
        heading_collection.delete(ids=stale_ids)

    log(
        f"Heading/subheading/alias yang tidak digunakan lagi: "
        f"{len(stale_ids)}"
    )

    return len(stale_ids)

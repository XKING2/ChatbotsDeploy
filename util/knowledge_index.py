"""
Pembangunan ulang knowledge_index.json dari collection staging.

Index dibuat dari seluruh chunk yang valid pada generation staging, bukan
hanya dari PDF yang sedang diperbarui. Dengan begitu, dokumen lain tetap
terwakili setelah generation baru diaktifkan.
"""

from contextlib import redirect_stdout  # Menyembunyikan output internal builder agar log ingestion tetap ringkas.
from io import StringIO  # Menyediakan buffer kosong untuk menampung output yang dialihkan.

from database.index_builder import build_knowledge_index  # Builder knowledge index proyek.
from util.common import batches  # Membaca semua record secara bertahap.
from util.reporting import log  # Menulis ringkasan hasil rebuild index.


def rebuild_knowledge_index(collection, heading_collection):
    """Membangun ulang knowledge_index dari seluruh chunk di staging, bukan hanya PDF yang diperbarui."""
    # Index builder membutuhkan daftar section dan daftar chunk dari seluruh collection.
    sections, chunks = [], []
    # Set mencegah section yang sama dimasukkan berulang akibat beberapa chunk.
    seen_sections = set()

    # Baca seluruh staging secara batch agar semua dokumen tetap masuk index.
    for data in batches(collection, ["documents", "metadatas"]):
        for record_id, document, metadata in zip(
            data["ids"], data["documents"], data["metadatas"]
        ):
            # Pastikan metadata selalu dictionary sebelum mengambil field.
            metadata = metadata or {}

            # Abaikan record metadata heading/alias; knowledge index hanya dibentuk dari chunk.
            if metadata.get("type") != "chunk":
                continue

            heading_id = metadata.get("heading_id")
            subheading_id = metadata.get("subheading_id")

            # Chunk tanpa identitas heading/subheading tidak cukup terstruktur untuk index.
            if not heading_id or not subheading_id:
                continue

            document = document or ""

            # Ambil metadata sumber dan posisi dokumen yang dibutuhkan oleh knowledge index.
            common = {
                key: metadata.get(key)
                for key in (
                    "source_id", "source_file", "document", "category",
                    "section_id", "heading", "subheading",
                    "page_start", "page_end"
                )
            }
            common["heading_id"] = heading_id
            common["subheading_id"] = subheading_id
            common["subheading_occurrence"] = metadata.get(
                "subheading_occurrence", 1
            )

            # Buat kunci unik untuk section berdasarkan dokumen, section, heading, dan subheading.
            section_key = (
                metadata.get("source_id"),
                metadata.get("section_id"),
                heading_id,
                subheading_id
            )

            # Tambahkan section sekali saja meskipun memiliki beberapa chunk.
            if section_key not in seen_sections:
                seen_sections.add(section_key)
                sections.append({**common, "content": document})

            # Setiap chunk tetap dimasukkan agar retrieval index menyimpan detail granular.
            chunks.append({
                **common,
                "content_chunk_id": record_id,
                "content_hash": metadata.get("content_hash"),
                "chunk_index": metadata.get("chunk_index", 0),
                "total_chunks": metadata.get("total_chunks", 0),
                "retrieval_text": document
            })

    # Index kosong dianggap kegagalan; generation tidak boleh diaktifkan tanpa section.
    if not sections:
        raise RuntimeError(
            "Tidak ada section untuk membangun knowledge index."
        )

    # Redam print internal builder supaya log proses utama tidak tercampur output tambahan.
    with redirect_stdout(StringIO()):
        build_knowledge_index(sections, chunks, heading_collection)

    log(
        f"Knowledge index diperbarui dari "
        f"{len(chunks)} chunk seluruh dokumen."
    )

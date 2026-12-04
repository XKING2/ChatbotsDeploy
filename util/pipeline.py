"""
Orkestrator utama ingestion knowledge base.

Modul ini mengatur urutan delapan tahap: parsing, pembentukan section/chunk,
alias, perbandingan hash, staging, pemrosesan chunk, pembaruan heading,
validasi, pembangunan knowledge index, dan aktivasi generation.

Fungsi-fungsi teknis sudah dipisah ke modul util agar file ini fokus pada
alur kerja dan transaksi ingestion.
"""

import os  # Memeriksa file PDF dan menyusun path default.
import sys  # Membaca argumen CLI yang diberikan pengguna.
import time  # Mengukur durasi seluruh proses ingestion.

from database.chroma_db import (
    create_staging_generation,  # Membuat collection staging untuk pembaruan aman.
    get_chunk_collection,  # Mengambil collection chunk generation aktif.
    get_heading_collection,  # Mengambil collection heading generation aktif.
    get_active_generation,  # Mengetahui generation yang sedang digunakan aplikasi.
    activate_generation,  # Mengaktifkan generation staging setelah validasi lulus.
    discard_staging_generation,  # Membersihkan staging jika ingestion gagal.
    database_info,  # Mengambil informasi ringkas database untuk laporan.
)
from util.aliases import prepare_aliases  # Menyiapkan alias heading dan subheading.
from util.chunks import (
    prepare_chunks,  # Menambahkan source_id/source_file dan memeriksa retrieval_text.
    process_chunks,  # Membuat embedding dan menyimpan chunk.
    delete_stale_chunks,  # Menghapus chunk lama dari sumber PDF yang sama.
    list_sources,  # Menampilkan daftar PDF yang ada dalam 
    delete_sources,  # Menghapus source lama jika diminta melalui argumen CLI.
    delete_replaced_chunks,  # Mengganti chunk lain yang memiliki heading/subheading sama.
)
from util.embeddings import copy_collection  # Menyalin data aktif ke staging.
from util.headings import (
    build_heading_jobs,  # Membentuk record heading/subheading/alias.
    process_headings,  # Membuat embedding dan menyimpan record heading.
    delete_unused_heading_records,  # Membersihkan heading yang tidak dipakai chunk.
)
from util.knowledge_index import rebuild_knowledge_index  # Membangun ulang knowledge_index.json.
from util.reporting import log, step, save_report  # Logging dan laporan ingestion.
from util.settings import (
    DEFAULT_PDF_NAME,  # Nama PDF default jika path tidak disertakan pada CLI.
    VERBOSE,  # Menentukan apakah daftar section dicetak secara detail.
    REMOVE_SOURCES,  # Daftar source_id lama yang diminta untuk dihapus.
    FORCE,  # Menentukan apakah embedding harus dibuat ulang.
    PDF_FOLDER,  # Folder tempat PDF default disimpan.
)
from util.snapshot import (
    snapshot,  # Mengambil kondisi data aktif sebelum perubahan.
    compare,  # Membandingkan ID dan hash data lama dengan data baru.
    count_status,  # Menghitung jumlah chunk berdasarkan status.
    print_comparison,  # Menampilkan ringkasan perbandingan.
)
from util.common import make_source_identity  # Membuat identitas sumber PDF yang stabil.
from util.validation import validate_all, cleanup_old_generations  # Validasi staging dan cleanup generation.
from database.parser import parse_pdf  # Mengekstrak teks dari PDF.
from database.preprocessing import preprocess_blocks  # Membersihkan blok hasil parsing.
from database.section_builder import build_sections  # Mengelompokkan blok menjadi section.
from database.chunker import chunk_sections  # Memecah section menjadi chunk.
from database.heading_builder import collect_headings  # Mengumpulkan heading/subheading dari section.


def run_ingestion():
    """Mengatur seluruh tahapan ingestion dalam pola staging/validasi/aktivasi; jika gagal, staging dibersihkan dan generation aktif tidak diganti."""
    # Catat waktu mulai untuk menghitung durasi total ingestion.
    started = time.perf_counter()
    # Menyimpan ID staging agar dapat dibersihkan jika proses gagal sebelum aktivasi.
    generation = None
    # Penanda apakah generation staging sudah resmi menjadi generation aktif.
    activated = False

    try:
        # Ambil argumen posisi (misalnya path PDF), sambil membuang flag seperti --force.
        args = [a for a in sys.argv[1:] if not a.startswith("--")]
        # Gunakan path dari CLI jika tersedia; jika tidak, gunakan nama PDF default di PDF_FOLDER.
        pdf_path = (
            args[0] if args
            else os.path.join(PDF_FOLDER, DEFAULT_PDF_NAME)
        )

        # Hentikan proses lebih awal jika file sumber tidak benar-benar ada.
        if not os.path.isfile(pdf_path):
            raise FileNotFoundError(f"PDF tidak ditemukan: {pdf_path}")

        # Bentuk identitas stabil untuk melacak chunk milik PDF yang akan diproses.
        source_id, source_file = make_source_identity(pdf_path)
        # Catat generation aktif saat ini sebagai sumber data dan titik rollback.
        previous = get_active_generation()
        # Ambil collection chunk dari generation aktif.
        active_chunks = get_chunk_collection()
        # Ambil collection heading dari generation aktif.
        active_headings = get_heading_collection()

        log("=" * 65)
        log("KNOWLEDGE BASE INGESTION")
        log("=" * 65)
        log(f"PDF          : {pdf_path}")
        log(f"Source ID    : {source_id}")
        log(f"Source file  : {source_file}")
        log(f"Force        : {FORCE}")
        log(f"Generation   : {previous}")
        log(f"Database     : {database_info()}")

        # 1. Parsing
        step(1, "Parsing dan preprocessing PDF")

        # Ekstrak blok teks dan informasi halaman dari dokumen PDF.
        parsed = parse_pdf(pdf_path)

        if not parsed:
            raise RuntimeError(
                "Tidak ada teks yang berhasil diekstrak dari PDF."
            )

        log(f"Blok hasil parsing: {len(parsed)}")

        # Bersihkan hasil parsing sebelum pembentukan struktur dokumen.
        parsed = preprocess_blocks(parsed)

        if not parsed:
            raise RuntimeError("Tidak ada teks setelah preprocessing.")

        log(f"Blok setelah preprocessing: {len(parsed)}")

        # 2. Section, chunk, heading
        step(2, "Membentuk section, chunk, heading, dan subheading")

        # Kelompokkan blok teks menjadi section dengan heading/subheading.
        sections = build_sections(parsed)

        if not sections:
            raise RuntimeError("Section tidak berhasil dibentuk.")

        # Tempelkan identitas sumber ke section agar metadata ikut terbawa ke chunk.
        for section in sections:
            section["source_id"] = source_id
            section["source_file"] = source_file

        # Potong section menjadi chunk dan lengkapi identitas tiap chunk.
        chunks = prepare_chunks(
            chunk_sections(sections), source_id, source_file
        )
        # Kumpulkan daftar heading dan subheading untuk metadata retrieval.
        headings = collect_headings(sections)

        if not chunks:
            raise RuntimeError("Chunk tidak berhasil dibentuk.")

        if not headings:
            raise RuntimeError("Heading tidak berhasil dikumpulkan.")

        log(f"Section   : {len(sections)}")
        log(f"Chunk     : {len(chunks)}")
        log(f"Heading   : {len(headings)}")

        if VERBOSE:
            for section in sections:
                log(
                    f"  {section.get('heading')} > "
                    f"{section.get('subheading')}"
                )

        # 3. Alias
        step(3, "Menyiapkan alias heading dan subheading")

        # Dapatkan alias existing/cache dan generate alias yang belum tersedia.
        heading_aliases, subheading_aliases = prepare_aliases(headings)
        jobs = build_heading_jobs(
            headings, heading_aliases, subheading_aliases
        )

        log(f"Record heading yang diproses: {len(jobs)}")

        # 4. Compare
        step(4, "Membandingkan ID dan hash")

        # Chunk dibandingkan hanya dengan PDF yang sama;
        # heading ID bersifat global.
        # Snapshot hanya chunk dari PDF yang sama agar perubahan sumber lain tidak ikut dihitung.
        old_chunks = snapshot(active_chunks, "chunk", source_id=source_id)
        # Snapshot seluruh metadata heading karena heading dikelola lintas sumber PDF.
        old_heads = snapshot(active_headings, "heading")

        chunk_status, chunk_removed = compare(
            [
                {
                    "id": c["content_chunk_id"],
                    "hash": c["content_hash"],
                    "text": c["retrieval_text"]
                }
                for c in chunks
            ],
            old_chunks
        )
        head_status, _ = compare(jobs, old_heads)

        print_comparison("CHUNK", chunk_status, chunk_removed)
        print_comparison("HEADING", head_status, [])

        sources = list_sources(active_chunks)

        log("\nSumber PDF di database aktif:")

        for sid, (file, count) in sources.items():
            marker = "   <- PDF ini" if sid == source_id else ""
            log(f"  {sid} | {file} | {count} chunk{marker}")

        for sid, (file, _) in sources.items():
            if (
                sid != source_id
                and os.path.basename(str(file)) == os.path.basename(source_file)
            ):
                log(
                    f"PERINGATAN: {sid} memiliki nama file yang sama "
                    f"tetapi source_id berbeda. Jika itu versi lama, "
                    f"jalankan dengan --hapus-source={sid}"
                )

        for record_id in chunk_removed:
            old_hash = old_chunks[record_id]["hash"]
            log(
                f"  Chunk lama dihapus: {record_id} "
                f"| hash={str(old_hash)[:12] if old_hash else '-'}"
            )

        # 5. Staging + salin semua data lama
        step(5, "Membuat staging dan mempertahankan seluruh data lama")

        # Buat collection baru terpisah; data aktif tidak disentuh selama proses berlangsung.
        staging = create_staging_generation()
        generation = staging["generation"]
        staging_chunks = staging["chunk_collection"]
        staging_headings = staging["heading_collection"]

        log(f"Generation staging: {generation}")

        # Salin semua chunk aktif ke staging sebagai dasar generation baru.
        copied_chunks = copy_collection(
            active_chunks, staging_chunks, "chunk"
        )
        # Salin semua metadata heading aktif ke staging.
        copied_headings = copy_collection(
            active_headings, staging_headings, "heading"
        )

        log(f"Total chunk awal staging: {copied_chunks}")
        log(f"Total heading awal staging: {copied_headings}")

        # 6. Chunk
        step(6, "Menambahkan, memperbarui, dan menghapus chunk")

        # Tambahkan atau perbarui chunk PDF ini di staging menggunakan embedding reuse.
        process_chunks(chunks, staging_chunks, active_chunks)

        # Hapus chunk lama milik PDF ini yang tidak ada lagi pada hasil parsing baru.
        deleted_chunks = delete_stale_chunks(
            staging_chunks,
            source_id,
            [c["content_chunk_id"] for c in chunks]
        )

        # Hapus chunk sumber lain hanya jika pasangan heading/subheading digantikan dokumen ini.
        replaced_chunks = delete_replaced_chunks(
            staging_chunks, source_id, chunks
        )

        # Jalankan penghapusan source tambahan hanya jika flag --hapus-source diberikan.
        delete_sources(staging_chunks, REMOVE_SOURCES, source_id)

        chunk_counts = count_status(chunk_status)

        log(
            f"Chunk baru/berubah disimpan: "
            f"{chunk_counts['BARU'] + chunk_counts['BERUBAH']}"
        )
        log(f"Chunk lama dihapus: {deleted_chunks}")

        # 7. Heading
        step(7, "Memperbarui heading, subheading, dan alias")

        # Simpan metadata heading/subheading/alias terbaru ke staging.
        process_headings(jobs, staging_headings, active_headings)
        # Bersihkan metadata yang sudah tidak direferensikan chunk di staging.
        delete_unused_heading_records(staging_headings, staging_chunks)

        # 8. Validasi + aktivasi
        step(8, "Validasi dan aktivasi database")

        # Validasi kedua collection dan generation sebelum dipublikasikan.
        chunk_total, heading_total = validate_all(
            generation, staging_chunks, staging_headings
        )

        log(
            f"Validasi berhasil."
            f"\nTotal chunk: {chunk_total}"
            f"\nTotal heading: {heading_total}"
        )

        log("\nMembangun knowledge_index.json dari seluruh dokumen...")
        # Bangun index JSON dari keseluruhan staging, termasuk semua PDF lama.
        rebuild_knowledge_index(staging_chunks, staging_headings)

        # Tukar generation aktif hanya setelah semua tahapan dan validasi berhasil.
        activate_generation(generation)
        # Tandai aktivasi sukses agar blok error tidak menghapus generation aktif yang baru.
        activated = True

        log(f"\nDatabase berhasil diaktifkan:\n{previous} -> {generation}")

        # Simpan satu generation sebelumnya untuk rollback.
        # Simpan generation baru dan sebelumnya untuk dukungan rollback.
        cleanup_old_generations(keep={generation, previous})

        log("\n" + "=" * 65)
        log("INGESTION BERHASIL")
        log("=" * 65)
        log(f"PDF             : {source_file}")
        log(f"Generation      : {generation}")
        log(f"Chunk BARU      : {chunk_counts['BARU']}")
        log(f"Chunk BERUBAH   : {chunk_counts['BERUBAH']}")
        log(f"Chunk SAMA      : {chunk_counts['SAMA']}")
        log(f"Chunk DIHAPUS   : {deleted_chunks}")
        log(f"Chunk DIGANTIKAN: {replaced_chunks}")
        log(f"Total chunk DB  : {chunk_total}")
        log(f"Total heading DB: {heading_total}")
        log(f"Waktu proses    : {time.perf_counter() - started:.2f} detik")
        log(f"Database        : {database_info()}")

        save_report(generation)

    # Semua kegagalan ingestion ditangani di sini agar staging gagal tidak tertinggal.
    except (Exception, KeyboardInterrupt) as error:
        log(
            "\nINGESTION DIBATALKAN."
            if isinstance(error, KeyboardInterrupt)
            else f"\nINGESTION GAGAL: {error}"
        )

        # Staging hanya boleh dibuang jika sudah dibuat tetapi belum diaktifkan.
        if generation and not activated:
            try:
                discard_staging_generation(generation)
                log("Staging yang gagal berhasil dibersihkan.")
            except Exception as cleanup_error:
                log(f"Gagal membersihkan staging: {cleanup_error}")

        # Catat bahwa generation aktif lama tetap dipertahankan saat ingestion gagal.
        log("Database aktif sebelumnya tidak diganti.")
        save_report(generation)

        raise

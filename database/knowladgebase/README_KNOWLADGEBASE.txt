KNOWLADGEBASE - SQLITE KNOWLEDGE BASE (SCHEMA V2)

Lokasi paket:
  database/knowladgebase/

Modul inti:
  knowledge_base_db.py                    Schema v1/v2, koneksi, transaksi, audit.
  migration_v2.py                          Backup dan migrasi database ke schema v2.
  knowledge_base_repository.py             Dokumen, batch, Heading, Subheading, chunks.
  knowledge_base_metadata_repository.py    Alias dan embedding Heading/Subheading/Alias.
  metadata_embedding_utils.py               Invalidasi vector metadata yang sudah stale.
  check_knowledge_db.py                     Pemeriksaan database utama.

Migrasi:
  1. Pastikan config.py menyediakan KNOWLEDGE_DB_PATH.
  2. Tutup aplikasi Flask/worker yang sedang membuka database.
  3. Jalankan: python -m database.knowladgebase.migration_v2
  4. Migrasi otomatis membuat backup database v1 di:
       data/Knowladge_base/backups/
  5. Verifikasi: python -m database.knowladgebase.check_knowledge_db

Schema v2 terdiri dari 13 tabel:
  documents, headings, document_headings, subheadings,
  document_subheadings, chunks, chunk_embeddings,
  aliases, heading_embeddings, subheading_embeddings,
  alias_embeddings, ingestion_batches, audit_logs.

Pengujian (semuanya memakai database sementara):
  python -m database.knowladgebase.test_knowledge_db
  python -m database.knowladgebase.test_knowledge_base_repository
  python -m database.knowladgebase.test_knowledge_base_headings
  python -m database.knowladgebase.test_knowledge_base_chunks
  python -m database.knowladgebase.test_knowledge_base_migration
  python -m database.knowladgebase.test_knowledge_base_metadata

Catatan:
- Pertahankan ejaan folder `knowladgebase` agar import tetap cocok.
- Jangan menghapus/mengganti database utama secara manual.
- Migration v2 menambah kolom dan tabel; sembilan tabel v1 tidak dihapus.
- Alias Heading dan Subheading disimpan terpisah dengan parent yang jelas.
- Embedding vector disimpan sebagai BLOB float32 little-endian.
- Embedding metadata memiliki input_hash; perubahan input akan menginvalidasi vector lama.
- Audit log bersifat append-only dan perubahan dalam repository memakai transaksi.
- Repository tidak memindahkan/menghapus file PDF fisik.
- Pipeline PDF, ChromaDB, knowledge_index.json, dan retrieval belum diubah pada paket ini.
- database/chunker.py di luar folder ini tetap dibutuhkan untuk split_text(),
  build_retrieval_text(), generate_content_chunk_id(), dan chunk_sections().
  Jangan hapus file database/chunker.py.

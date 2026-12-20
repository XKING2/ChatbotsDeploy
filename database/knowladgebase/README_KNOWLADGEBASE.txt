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



SCHEMA V4 - KNOWLEDGE GAP MANAGEMENT
------------------------------------
Schema V4 menambahkan lima tabel operasional di file database yang sama:
  query_logs                  Pertanyaan pengguna dan hasil klasifikasi retrieval.
  knowledge_gap_candidates    Kandidat isu knowledge/retrieval/domain untuk review admin.
  knowledge_gap_evidence      Snapshot chunk dan aspek bukti saat pertanyaan diproses.
  knowledge_gap_reviews       Riwayat keputusan dan catatan admin.
  document_upload_staging     Antrean PDF resmi sebelum diterapkan.

Database tetap satu:
  data/Knowladge_base/knowledge_base.sqlite3

File sementara PDF staging disimpan terpisah dari tabel KB, di folder:
  data/Knowladge_base/staging/
Metadata, status, hash file, serta histori review-nya tersimpan di SQLite yang sama.
PDF staging tidak memengaruhi dokumen induk sampai admin menekan "Terapkan ke KB".

Workflow:
  pertanyaan pengguna
    -> query_logs (pertanyaan disamarkan dari beberapa pengenal pribadi langsung)
    -> klasifikasi domain dan bukti
    -> kandidat gap (hanya untuk IN_DOMAIN yang perlu review,
       atau UNCERTAIN yang masuk antrean DOMAIN_REVIEW)
    -> admin review sumber resmi
    -> upload PDF ke staging
    -> pemeriksaan hash dan signature PDF
    -> admin setujui penerapan
    -> SingleMasterDocumentService.partial_update_pdf()
    -> kandidat UPDATED_PENDING_VALIDATION
    -> admin uji ulang pertanyaan terkait
    -> tandai RESOLVED dengan jenis penyelesaian dan catatan.

Aturan klasifikasi:
- OUT_OF_DOMAIN: hanya dicatat untuk analitik; tidak membuat kandidat knowledge gap.
- UNCERTAIN: masuk DOMAIN_REVIEW, bukan langsung dianggap kekurangan dokumen.
- IN_DOMAIN + PARTIAL / RELATED_CONTEXT_ONLY / NO_RELEVANT_CONTEXT:
  dibuat sebagai kandidat KNOWLEDGE_GAP atau RETRIEVAL_GAP.
- Kesalahan verifikasi bukti dicatat sebagai EVIDENCE_ANALYSIS_ISSUE.
- Pertanyaan tidak pernah dimasukkan langsung sebagai fakta ke Knowledge Base.
- Pengelompokan awal menggunakan normalisasi teks yang konservatif (huruf besar/kecil
  dan tanda baca); kemiripan semantik tetap perlu keputusan admin.

Migrasi dan pemeriksaan:
  python -m database.knowladgebase.migration_v4
  python -m database.knowladgebase.check_knowledge_db
  python -m database.knowladgebase.test_knowledge_gap_management
  python -m database.knowladgebase.test_knowledge_base_migration

Aplikasi juga menjalankan initialize_database() ketika Flask dimulai; jika versi
database lebih lama dari V4, initializer membuat backup terlebih dahulu sebelum
migrasi. Meski demikian, jalankan migrasi dan pemeriksaan pada maintenance window
serta tutup worker lain sebelum meng-upgrade database utama.

Catatan privasi:
Redaksi otomatis menutupi beberapa pola langsung seperti email, nomor telepon,
nomor 16 digit, dan pola nomor paspor umum sebelum pertanyaan disalin ke query_logs.
Ini adalah perlindungan awal, bukan anonimisasi menyeluruh. Jangan menyimpan informasi
sensitif yang tidak diperlukan, dan batasi akses halaman admin sesuai kebutuhan.


SCHEMA V5 - HALLUCINATION EVALUATION QUERY CAPTURE
--------------------------------------------------
Schema V5 memperluas query_logs agar satu eksekusi benchmark chatbot juga
tercatat di database Knowledge Base yang sama.

Kolom baru pada query_logs:
  source_type               LIVE_CHAT atau HALLUCINATION_EVALUATION.
  source_run_id             ID satu sesi pengujian benchmark.
  source_case_id            ID pertanyaan pada dataset.
  source_category           K1, K2, atau K3.
  source_language           Kode bahasa pertanyaan.
  retrieval_snapshot_json   Snapshot Heading/Subheading, Chunk terpilih,
                            skor, status retrieval, query plan, dan diagnostik.

Setiap pertanyaan yang diproses runner evaluasi harus memiliki satu baris
query_logs, termasuk K1 yang didukung, K2 yang abstain, dan K3 yang ditolak
Domain Gate. Snapshot retrieval tetap disimpan walaupun pertanyaan tidak
membentuk kandidat Knowledge Gap.

API admin untuk menelusuri data:
  GET /admin/api/knowledge-gaps/queries
  Filter opsional: source_type, run_id, category, q, limit, offset.

Contoh:
  /admin/api/knowledge-gaps/queries?source_type=HALLUCINATION_EVALUATION&run_id=RUN-...&category=K2

Migrasi:
  python -m database.knowladgebase.migration_v5
  python -m database.knowladgebase.check_knowledge_db
  python -m database.knowladgebase.test_knowledge_gap_management

Catatan:
- Teks pertanyaan benchmark tetap merupakan sinyal evaluasi, bukan fakta KB.
- Pertanyaan tidak dimasukkan ke tabel chunks atau dibuatkan embedding.
- File hasil judge dan skor halusinasi tetap disimpan oleh evaluation database;
  query_logs menyimpan interaksi dan jejak retrieval aktual pada Knowledge Base.
- source_type membedakan traffic benchmark dari pengunjung chatbot.


SCHEMA V6 - SIMPLE QUESTION MANAGEMENT
--------------------------------------
Schema V6 menyederhanakan tampilan admin menjadi dua daftar utama.

1. question_review_queue
   Menampung pertanyaan yang:
   - OUT_OF_DOMAIN: tidak terkait layanan imigrasi, dapat dibatalkan oleh admin.
   - UNCERTAIN: cakupan belum pasti.
   - IN_DOMAIN tetapi PARTIAL / RELATED_CONTEXT_ONLY / NO_RELEVANT_CONTEXT:
     Heading atau konteks terkait mungkin ditemukan, tetapi dokumen tidak mendukung
     jawaban spesifik yang diminta. Pertanyaan ini juga masuk antrean UNCERTAIN.

   Status admin:
   - PENDING: menunggu review.
   - REVIEWING: sedang ditinjau.
   - DATA_ADDED: admin sudah menambahkan/memperbarui data resmi.
   - CANCELLED: admin membatalkan pertanyaan (misalnya karena di luar cakupan).

2. answered_questions
   Menampung pertanyaan yang domain-nya IN_DOMAIN, Evidence Gate memberi
   keputusan SUFFICIENT, LLM berhasil menghasilkan jawaban, dan response_found=1.

Tabel query_logs tetap menjadi catatan teknis setiap interaksi. Kolom answer_text
menyimpan teks jawaban chatbot lengkap (dengan redaksi pola pengenal pribadi langsung).
Kedua tabel di atas hanya menjadi daftar kerja admin dan menautkan record ke query_logs.
Snapshot retrieval tetap menyimpan Heading, Subheading, Chunk terpilih, kandidat Chunk,
skor, dan cuplikan isi. Pertanyaan tidak menjadi Chunk/fakta Knowledge Base.

Tampilan admin baru:
  Tinjauan Pertanyaan
    - Perlu Ditinjau: UNCERTAIN dan OUT_OF_DOMAIN dalam satu tabel.
    - Sudah Terjawab: pertanyaan yang dijawab dengan bukti cukup.
  Detail pertanyaan menampilkan jawaban chatbot dan Chunk yang ditemukan.
  Aksi admin: Mulai Review, Tambah/Perbarui Data (membuka menu Upload Dokumen),
  Tandai Data Sudah Ditambahkan, atau Batalkan Pertanyaan.

Tabel lama knowledge_gap_candidates, knowledge_gap_evidence,
knowledge_gap_reviews, dan document_upload_staging dipertahankan untuk menjaga
riwayat lama dan kompatibilitas; alur admin baru tidak lagi menggunakannya.

Migrasi V6:
  python -m database.knowladgebase.migration_v6
  python -m database.knowladgebase.check_knowledge_db
  python -m database.knowladgebase.test_knowledge_gap_management
  python -m database.knowladgebase.test_knowledge_base_migration

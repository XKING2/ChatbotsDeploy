# SQLite Retrieval V2 — patch untuk KanimChat

## Tujuan

Mengganti sumber data retrieval produksi dari koleksi ChromaDB ke satu file:

`data/Knowladge_base/knowledge_base.sqlite3`

Algoritma retrieval dari GitHub tetap digunakan:

- semantic query understanding dan intent classification;
- ranking Heading tiga kanal: Heading/Alias, Subheading, dan probe Chunk;
- RRF untuk pemilihan Heading;
- scope `specific`, `multi_entity`, `global`, dan `broad`;
- global rescue, diversifikasi, dan pool cap;
- cosine similarity ranking pada kandidat Chunk;
- minimum cosine score threshold yang dapat diatur melalui `RETRIEVAL_MIN_CHUNK_SCORE`;
- domain gate dua sinyal yang dievaluasi setelah `SemanticRetriever.search()` selesai: skor global dan keyakinan intent/Heading menentukan apakah kandidat hasil pencarian layak diteruskan ke LLM.

Local cross-encoder reranker tidak lagi digunakan dalam jalur retrieval. Kandidat yang lolos threshold tetap terurut berdasarkan cosine similarity.

## File paket

Salin folder `retrival` dari ZIP ke root proyek (gabungkan dengan folder `retrival` yang sudah ada):

- `retrival/sqlite_collections.py` — adapter SQLite dengan interface `get/count/query` yang dipakai kode Retrieval V2.
- `retrival/check_sqlite_index.py` — pemeriksaan read-only kelengkapan vector dan index.
- `retrival/test_sqlite_collections.py` — unit test adapter menggunakan database sementara.
- `retrival/apply_sqlite_backend.py` — pemeriksa dan penerap perubahan source yang aman.

## Penerapan

1. Matikan Flask dengan `Ctrl+C`.
2. Pastikan backup database utama sudah tersedia. Jangan membuat database Knowledge Base baru.
3. Ekstrak ZIP ke root proyek `C:\Users\IT\Documents\KanimChat`, pilih merge folder `retrival`.
4. Dari root proyek, periksa apakah source lokal cocok dengan versi GitHub yang menjadi dasar patch:

   ```powershell
   python -m retrival.apply_sqlite_backend --check
   ```

5. Jika hasilnya `SQLITE RETRIEVAL PATCH CHECK: READY`, terapkan:

   ```powershell
   python -m retrival.apply_sqlite_backend --apply
   ```

   Script akan memvalidasi semua blok source terlebih dahulu. Jika satu blok tidak cocok, tidak ada file source yang diubah. Sebelum menulis, script menyimpan backup file source di `backup/retrieval_pre_sqlite/`.
6. Jika `--check` memberi `[PATCH ERROR]`, jangan edit file secara acak. Source lokal berbeda dari versi basis patch; periksa branch/commit Git terlebih dahulu.

## Model embedding

Query sekarang menggunakan `database.embedding.create_embedding()`, sama seperti service embedding Knowledge Base. Semua route failover untuk Retrieval V2 menggunakan `EMBEDDING_MODEL_1`, sehingga query tidak diam-diam berpindah ke `EMBEDDING_MODEL_2` yang bisa memiliki ruang vector berbeda. Primary route juga menerima `GEMINI_API_KEY` sebagai fallback jika `GEMINI_API_KEY_1` tidak diisi.

Migrasi Chroma menyimpan label `LEGACY_CHROMA_UNVERIFIED`, karena Chroma tidak menyimpan identitas model dalam setiap record. Adapter menerima vector dengan label model aktif dari `EMBEDDING_MODEL_1` dan label legacy tersebut. Ini sesuai kode ingestion Chroma lama yang menggunakan `EMBEDDING_MODEL_1`, tetapi pastikan `.env` tidak pernah mengganti model itu sejak vector Chroma dibuat. Jika model lama berbeda, jangan melakukan evaluasi retrieval dulu; vector lama perlu diverifikasi/dibuat ulang dengan model yang benar.

Untuk menolak vector legacy (misalnya setelah semua vector selesai dibuat ulang menggunakan model yang terverifikasi), set:

```env
RETRIEVAL_INCLUDE_LEGACY_EMBEDDINGS=0
```

Override model/task retrieval jika diperlukan:

```env
RETRIEVAL_EMBEDDING_MODEL=nama-model-yang-sama-dengan-EMBEDDING_MODEL_1
RETRIEVAL_EMBEDDING_TASK_TYPE=
```

Task type kosong (`""`) mempertahankan format vector yang dipakai migrasi dan ingestion saat ini.

## Validasi setelah penerapan

```powershell
python -m py_compile retrival\sqlite_collections.py retrival\apply_sqlite_backend.py retrival\retrieval_pipeline.py retrival\semantic_query_understanding.py retrival\semantic_retriever.py userquery\query_embedding.py database\embedding.py
python -m unittest retrival.test_apply_sqlite_backend retrival.test_sqlite_collections retrival.test_semantic_retriever retrival.test_retrieval_domain_gate retrival.test_retrieval_domain_confidence -v
python -m retrival.check_sqlite_index
```

Jalankan diagnostic retrieval. Output default dibuat ringkas dalam tiga bagian: **HEADING SEMANTIC SEARCH**, **HEADING VALIDATION**, dan **CHUNK SEMANTIC SEARCH**. Tidak ada opsi reranker karena cross-encoder lokal sudah dilepas dari jalur retrieval:

```powershell
python -m retrival.test_retrieval_v2 "berapa biaya perpanjangan Visa on Arrival?"
```

Untuk melihat seluruh detail audit (embedding, ranking RRF, alias, subheading, global probe, daftar kandidat chunk, dan score threshold), tambahkan opsi `--verbose`:

```powershell
python -m retrival.test_retrieval_v2 "berapa biaya perpanjangan Visa on Arrival?" --verbose
```

Threshold awal bersifat konfigurabel dan harus dikalibrasi kembali menggunakan dataset pengujian K1/K2/K3. Contoh konfigurasi awal:

```env
RETRIEVAL_MIN_CHUNK_SCORE=0.30
RETRIEVAL_DOMAIN_HEADING_MARGIN=0.01
```

RETRIEVAL_DOMAIN_HEADING_MARGIN mengatur jarak cosine minimum antara Heading teratas dan kandidat kedua agar Heading dapat dianggap dominan. `SemanticRetriever.search()` tetap dijalankan terlebih dahulu untuk setiap pertanyaan valid. Setelah hasil semantic search dan score filtering tersedia, pipeline dapat menahan kandidat dan mengembalikan `out_of_domain` bila intent tidak pasti dan tidak ada Heading dominan. Kandidat tetap tersedia pada `raw_results` dan `candidate_diagnostics` untuk audit, tetapi tidak diteruskan ke LLM. Nilai 0.01 adalah nilai awal yang perlu diuji terhadap distribusi skor K1/K2/K3, bukan batas universal.

## Catatan perilaku penting

- Adapter hanya membaca dokumen dengan status `ACTIVE` dan menolak jika ditemukan lebih dari satu dokumen aktif. Ini menjaga kontrak Single Master.
- Chunk/metadata hanya dapat dicari jika embedding tersedia dan `input_hash` masih cocok dengan teks yang sedang tersimpan.
- Chunk yang belum memiliki embedding (misalnya Chunk yang baru diedit tetapi belum dibuatkan vector) tidak akan ikut semantic search. Jalankan tombol **Buat embedding** pada panel Admin untuk Chunk tersebut.
- Adapter memeriksa file SQLite dan sidecar WAL; perubahan dari panel Admin akan memperbarui cache retrieval pada request berikutnya tanpa restart Flask.
- `check_sqlite_index` bersifat read-only terhadap konten Knowledge Base. Script ini tidak membuat atau mengubah database Knowledge Base.
- Adapter tidak membuat database alternatif dan tidak menulis ke `knowledge_base.sqlite3`.
- Chroma masih dapat dipakai secara eksplisit untuk diagnosis dengan `RetrievalPipeline(storage_backend="chroma")`, tetapi default aplikasi berubah ke SQLite.
- Skor di bawah `RETRIEVAL_MIN_CHUNK_SCORE` dikeluarkan langsung oleh `SemanticRetriever.search()`. Pencarian semantic utama tetap dijalankan sebelum keputusan domain final; bila tidak ada chunk yang lolos dan probe global juga di bawah threshold, pipeline mengembalikan `out_of_domain`. Jika sinyal intent dan Heading sama-sama tidak meyakinkan, kandidat hasil search juga ditahan dari LLM setelah proses search selesai.
- Threshold skor adalah heuristik kemiripan, bukan bukti kecukupan jawaban. Pertanyaan near-OOD yang mirip SOP masih dapat lolos threshold dan tetap harus dinilai berdasarkan dukungan konteks.

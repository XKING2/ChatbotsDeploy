# SQLite Retrieval V2 — patch untuk KanimChat

## Tujuan

Mengganti sumber data retrieval produksi dari koleksi ChromaDB ke satu file:

`data/Knowladge_base/knowledge_base.sqlite3`

Algoritma retrieval dari GitHub tetap digunakan:

- semantic domain gate berbasis prototype embedding keimigrasian dan non-keimigrasian, terpisah dari Heading ranking;
- semantic query understanding dan intent classification (intent hanya menentukan bentuk pertanyaan, bukan domain);
- ranking Heading tiga kanal: Heading/Alias, Subheading, dan probe Chunk;
- threshold cosine absolut diterapkan sebelum RRF; RRF hanya mengurutkan kandidat yang sudah lolos threshold;
- scope `specific`, `multi_entity`, `global`, dan `broad`;
- cross-heading global rescue nonaktif secara default dan hanya dapat diaktifkan secara eksplisit;
- cosine similarity ranking pada kandidat Chunk;
- threshold terpisah untuk Domain, Heading, Alias, Subheading, dan Chunk.

Local cross-encoder reranker tidak lagi digunakan dalam jalur retrieval. Kandidat yang lolos threshold tetap terurut berdasarkan cosine similarity.

## File paket

Salin folder `retrival` dari ZIP ke root proyek (gabungkan dengan folder `retrival` yang sudah ada):

- `retrival/domain_relevance.py` — semantic domain gate independen dengan prototype in-domain dan out-of-domain.
- `retrival/sqlite_collections.py` — adapter SQLite dengan interface `get/count/query` yang dipakai kode Retrieval V2.
- `retrival/check_sqlite_index.py` — pemeriksaan read-only kelengkapan vector, konsistensi model, dan index.
- `retrival/test_domain_relevance.py` — unit test domain prototype classification.
- `retrival/test_sqlite_collections.py` — unit test adapter menggunakan database sementara, termasuk pencegahan campur model vector.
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

Migrasi Chroma menyimpan label `LEGACY_CHROMA_UNVERIFIED`, karena identitas model pada vector historis belum dapat diverifikasi. Adapter sekarang memilih satu model untuk satu snapshot koleksi: vector model aktif dipakai jika tersedia; vector legacy hanya dipakai jika tidak ada vector aktif yang valid. Adapter tidak lagi melakukan fallback legacy per record, karena itu dapat mencampurkan dua ruang embedding dalam satu koleksi. Retrieval Pipeline juga menolak jika model koleksi Heading dan Chunk berbeda. Jika label legacy masih digunakan, hasil skor tetap harus dianggap sementara sampai model asalnya dipastikan atau seluruh vector dibuat ulang.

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

## Membangun ulang embedding legacy di SQLite

Migrasi ChromaDB menandai vector historis sebagai `LEGACY_CHROMA_UNVERIFIED` karena identitas model asalnya tidak dibuktikan oleh proses migrasi. Jangan mengganti label tersebut menjadi nama model Gemini hanya berdasarkan dimensi vector.

Gunakan backfill khusus SQLite untuk membuat vector model aktif dari teks yang saat ini tersimpan, tanpa parsing ulang PDF dan tanpa mengubah struktur/ID Heading, Subheading, Alias, atau Chunk. Tool ini mempertahankan vector legacy, memverifikasi ulang `embedding_input_hash` terhadap teks representasi yang direkonstruksi, menulis audit log, dan membuat backup database sebelum penulisan.

Jalankan dry-run terlebih dahulu. Perintah ini tidak mengirim request Gemini dan tidak mengubah database:

```powershell
python -m database.knowladgebase.rebuild_embeddings
```

Jika dry-run berhenti dengan pesan hash input tidak cocok, jangan gunakan `--apply`. Versi teks representasi harus ditelusuri terlebih dahulu karena tool sengaja menolak membuat vector dari teks yang belum terbukti sama dengan hash tersimpan.

Jika jumlah target sesuai, jalankan:

```powershell
python -m database.knowladgebase.rebuild_embeddings --apply
```

Default batch size adalah 20. Backup dibuat otomatis dengan nama `*.pre_embedding_rebuild_*.sqlite3`. Jika API quota habis atau proses terhenti, vector yang sudah tersimpan dan valid akan dilewati ketika perintah dijalankan ulang. Tool tidak menghapus atau menimpa vector legacy.

Untuk uji terbatas sebelum backfill penuh:

```powershell
python -m database.knowladgebase.rebuild_embeddings --target chunk --limit 5 --apply
```

Setelah backfill penuh selesai, jalankan:

```powershell
python -m retrival.check_sqlite_index
```

Target index lengkap adalah seluruh Chunk dan metadata aktif memiliki embedding valid dari satu model yang sama. Untuk database hasil audit pada 19 Desember 2026, perkiraan awal berdasarkan vector aktif yang sudah ada adalah 333 Chunk, 16 Heading, 266 Subheading, dan 2.615 Alias yang perlu dibuat ulang (total 3.230 vector). Dry-run tetap menjadi sumber angka aktual sebelum request API dilakukan.

## Validasi setelah penerapan

```powershell
python -m py_compile retrival\domain_relevance.py retrival\sqlite_collections.py retrival\apply_sqlite_backend.py retrival\retrieval_pipeline.py retrival\semantic_query_understanding.py retrival\semantic_retriever.py retrival\test_retrieval_v2.py userquery\query_embedding.py database\embedding.py
python -m unittest retrival.test_apply_sqlite_backend retrival.test_sqlite_collections retrival.test_semantic_retriever retrival.test_domain_relevance retrival.test_retrieval_domain_gate retrival.test_retrieval_domain_confidence database.knowladgebase.test_rebuild_embeddings -v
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

Threshold awal yang digunakan pada branch ini bersifat konservatif dan belum dikalibrasi dari dataset K1/K2/K3. Nilai default yang dapat diubah melalui `.env`:

```env
RETRIEVAL_MIN_DOMAIN_SCORE=0.55
RETRIEVAL_MIN_OOD_SCORE=0.55
RETRIEVAL_DOMAIN_MIN_MARGIN=0.03
RETRIEVAL_MIN_HEADING_SCORE=0.55
RETRIEVAL_MIN_ALIAS_SCORE=0.55
RETRIEVAL_MIN_SUBHEADING_SCORE=0.55
RETRIEVAL_MIN_CHUNK_SCORE=0.55
RETRIEVAL_MIN_HEADING_MARGIN=0.02
RETRIEVAL_ENABLE_GLOBAL_RESCUE=0
```

Domain gate membandingkan query dengan prototype semantic keimigrasian dan sejumlah domain non-keimigrasian. Pada penggunaan pertama, sistem membuat embedding untuk 16 teks prototype dan menyimpannya ke `data/.cache/retrieval_domain_vectors.json`; pemanggilan berikutnya memakai cache selama model, task type, dan teks prototype tidak berubah. Hasilnya memiliki tiga status: `IN_DOMAIN`, `OUT_OF_DOMAIN`, dan `UNCERTAIN`. Status `OUT_OF_DOMAIN` melewati SQU Heading/Alias; namun global probe dan `SemanticRetriever.search()` broad tetap berjalan untuk audit. Kandidat hasil OOD tidak pernah diteruskan ke LLM. Status `UNCERTAIN` juga tidak diberi konteks ke LLM kecuali threshold Heading dan bukti pendukung secara independen cukup kuat. Pertanyaan near-OOD yang masih termasuk domain keimigrasian dapat lolos domain gate, tetapi tetap harus mempunyai bukti chunk yang memenuhi threshold.

RRF hanya digunakan untuk mengurutkan kandidat yang sudah lolos threshold absolut. Heading tidak dapat dikonfirmasi hanya karena menjadi peringkat pertama atau karena dua/lebih kanal menempatkannya pada posisi teratas. Heading/Alias harus memenuhi threshold sendiri dan didukung Subheading atau Chunk yang juga melewati threshold. Satu margin Heading (`RETRIEVAL_MIN_HEADING_MARGIN`) dipakai konsisten untuk keputusan dominasi.

Global rescue lintas Heading dinonaktifkan secara default karena dapat memasukkan potongan dari layanan lain yang hanya memiliki skor/rank mirip. Aktifkan `RETRIEVAL_ENABLE_GLOBAL_RESCUE=1` hanya setelah pengujian recall/precision membuktikan manfaatnya; meski aktif, chunk rescue harus berada dalam batas rank dan margin skor yang ditetapkan.

Nilai 0.55/0.02/0.03 adalah titik awal engineering untuk pengujian ulang, bukan nilai universal. Jangan menganggapnya telah terkalibrasi. Gunakan skor aktual 90 pertanyaan K1/K2/K3 untuk mengukur false positive dan false negative, kemudian sesuaikan threshold tanpa mengoptimalkan hanya satu contoh query.

## Catatan perilaku penting

- Adapter hanya membaca dokumen dengan status `ACTIVE` dan menolak jika ditemukan lebih dari satu dokumen aktif. Ini menjaga kontrak Single Master.
- Chunk/metadata hanya dapat dicari jika embedding tersedia dan `input_hash` masih cocok dengan teks yang sedang tersimpan.
- Chunk yang belum memiliki embedding (misalnya Chunk yang baru diedit tetapi belum dibuatkan vector) tidak akan ikut semantic search. Jalankan tombol **Buat embedding** pada panel Admin untuk Chunk tersebut.
- Adapter memeriksa file SQLite dan sidecar WAL; perubahan dari panel Admin akan memperbarui cache retrieval pada request berikutnya tanpa restart Flask.
- `check_sqlite_index` bersifat read-only terhadap konten Knowledge Base. Script ini tidak membuat atau mengubah database Knowledge Base.
- Adapter tidak membuat database alternatif dan tidak menulis ke `knowledge_base.sqlite3`.
- Chroma masih dapat dipakai secara eksplisit untuk diagnosis dengan `RetrievalPipeline(storage_backend="chroma")`, tetapi default aplikasi berubah ke SQLite.
- Skor di bawah threshold dikeluarkan sebelum pembatasan Top-K dan pool cap agar chunk lemah tidak memakai slot hasil.
- Pertanyaan OOD tetap menjalankan global semantic probe dan broad chunk search untuk audit, tetapi Heading ranking dilewati dan semua kandidat ditahan dari LLM.
- Intent classification tidak digunakan sebagai klasifikasi domain. Pertanyaan dengan bentuk spesifik belum tentu termasuk domain keimigrasian.
- Threshold cosine adalah heuristik kemiripan, bukan probabilitas dan bukan bukti kecukupan jawaban. Jawaban akhir tetap harus dibatasi pada dukungan konteks Knowledge Base.
- Vector legacy dapat dipakai hanya sebagai satu model koleksi penuh jika tidak ada vector terverifikasi; peringatan legacy tidak boleh diabaikan untuk evaluasi akademik.

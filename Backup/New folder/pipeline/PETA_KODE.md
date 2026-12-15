# Peta kode RetrievalPipeline

Satu file besar (1.700 baris) dipecah menjadi potongan kecil. Isi kodenya sama persis; hanya lokasinya yang berbeda.

## Alur satu pertanyaan (file `retrieve_flow.py`)
1. Pertanyaan dinormalisasi lalu diubah menjadi embedding.
2. `query_scope.py` menentukan jenis pertanyaan: specific, global, multi_entity, atau hybrid.
3. `ContextUnderstanding.analyze` memilih heading dan subheading.
4. Jalur specific: `assemble.py` memilih chunk, lalu `_rescue` menambah chunk yang skornya dekat.
5. Jalur global/hybrid: `global_scan.py` memindai semua chunk.
6. `rerank.py` mengurutkan konteks akhir: bonus kata kunci, cross-encoder lokal, penurunan chunk FAQ.
7. `result_builders.py` dan akhir `retrieve()` membentuk hasil.

## Isi tiap file (folder retrival/pipeline/)
| File | Fungsi | Dibaca bila ingin... |
|---|---|---|
| `settings.py` | angka pengaturan (top-k, batas konteks, rescue, rerank, demote FAQ, facet) | mengubah perilaku lewat angka atau `.env` |
| `markers.py` | daftar kata penanda per bahasa (biaya, facet, daftar layanan) | menambah kata pemicu |
| `helpers.py` | `_score`, `_parse_number_token`, regex | memahami nominal rupiah |
| `result_rows.py` | mengubah hasil Chroma menjadi dict, mengurutkan chunk | memahami bentuk data chunk |
| `assemble.py` | `_assemble` (subheading utama + runner-up), `_rescue` | memahami chunk apa yang masuk konteks |
| `rerank.py` | `_rerank`, `_local_rerank`, `_llm_rerank`, `_demote_generic` | memahami urutan konteks |
| `query_scope.py` | `_query_scope`, facet, nominal, entitas eksplisit | memahami routing pertanyaan |
| `facets.py` | `_facet_match_source` dan pembantunya | memahami pencocokan facet |
| `global_scan.py` | `_global_retrieve`, ringkasan layanan | memahami jalur global/hybrid |
| `result_builders.py` | `_empty_result`, `_unique` | bentuk hasil kosong |
| `retrieve_flow.py` | `retrieve()` (alur utama) | memahami urutan semua langkah |

`retrival/retrieval_pipeline.py` kini hanya menyusun class `RetrievalPipeline` dari potongan-potongan di atas.

## Urutan belajar yang disarankan
1. `settings.py` 2. `retrieve_flow.py` 3. `assemble.py` 4. `rerank.py` 5. `query_scope.py` 6. sisanya.

## Cara mengubah perilaku tanpa menyentuh kode
`.env`: `RETRIEVAL_RERANK` (local/llm/none), `RETRIEVAL_DEMOTE_GENERIC` (1/0), `RETRIEVAL_FACET_SUBHEADING` (1/0), `RETRIEVAL_RERANK_POOL`, `RERANK_MODEL`.

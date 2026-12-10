import os
import re
import time
from collections import defaultdict

from database.chroma_db import heading_collection
from retrival.chunk_retrieval import ChunkRetrieval
from retrival.context_understanding import ContextUnderstanding
from retrival.semantic_search import semantic_search
from userquery.query_embedding import create_query_embedding
from userquery.query_normalizer import normalize_query

# KONFIGURASI

HEADING_TOP_K = 10
ALIAS_TOP_K = 30
SUBHEADING_TOP_K = 15
CHUNK_TOP_K = 10

HEADING_CHUNK_TOP_K = 10   # batas chunk scoped untuk heading terpilih
MAX_RELEVANT_CHUNKS = 20   # batas konteks untuk LLM
RUNNER_UP_RATIO = 0.8      # subheading kedua ikut jika skor RRF >= 80% juara

# Batas khusus jalur multi-retrieval. Nilai ini adalah batas konteks, bukan
# klaim bahwa hasil di luar batas tidak relevan.
GLOBAL_PER_HEADING = 2
GLOBAL_MAX_RELEVANT_CHUNKS = 60
HYBRID_PER_SUBHEADING = 2
GLOBAL_SCAN_BATCH_SIZE = 500

GLOBAL_LIST_MARKERS = (
    "apa saja", "sebutkan", "daftar", "seluruh", "semua", "masing masing",
    "all", "list", "every", "which services", "what services",
    "有哪些", "全部", "所有", "すべて", "一覧", "どんなサービス",
    "利用できるサービス", "サービス一覧", "какие услуги",
    "какие иммиграционные услуги", "все услуги",
)
GLOBAL_CROSS_MARKERS = (
    "semua layanan", "seluruh layanan", "layanan apa saja", "apa saja layanan",
    "layanan lain", "layanan lainnya", "layanan yang berkaitan",
    "layanan terkait", "berbagai layanan", "selain", "antar layanan",
    "di berbagai layanan", "all services",
    "other services", "across services", "compare", "bandingkan",
    "perbedaan antara", "dibandingkan", "哪些服务", "他のサービス",
)

# Intent yang secara khusus meminta katalog layanan. Untuk intent ini, global
# scan tetap dilakukan, tetapi hasilnya diringkas menjadi perwakilan tiap
# heading layanan, bukan potongan SOP umum yang kebetulan mirip secara semantik.
GLOBAL_SERVICE_LIST_MARKERS = (
    "layanan yang tersedia", "layanan apa saja", "apa saja layanan",
    "jenis layanan", "daftar layanan", "daftar pelayanan",
    "jenis pelayanan", "pelayanan apa saja", "layanan di kantor imigrasi",
    "layanan kantor imigrasi", "service available", "available services",
    "services available", "services offered", "what services",
    "list of services", "types of services", "哪些服务", "提供哪些服务",
    "利用できるサービス", "どんなサービス", "какие услуги доступны",
    "список услуг", "какие иммиграционные услуги", "иммиграционные услуги",
    "какие услуги", "どんなサービス", "利用できるサービス",
    "サービス一覧", "入国管理局のサービス", "移民局提供的服务",
)

# Nama heading ini merupakan kelompok FAQ tambahan, bukan satu jenis layanan.
# Isinya masih dapat dicari oleh global retrieval biasa; hanya dikeluarkan dari
# jawaban yang secara eksplisit meminta katalog layanan.
SERVICE_LIST_EXCLUDED_HEADING_MARKERS = (
    "informasi tambahan",
)
SERVICE_LIST_GROUP_HEADING_MARKERS = ("layanan", "service", "services")
SERVICE_LIST_MULTI_OVERVIEW_MIN_SUBHEADINGS = 4
MAX_SERVICE_OVERVIEW_SUBHEADINGS_FOR_MULTI_TOPIC_HEADING = 3

SERVICE_OVERVIEW_SUBHEADING_MARKERS = (
    "pengertian", "definisi", "apa itu", "what is", "definition", "meaning",
    "untuk apa", "fungsi", "jenis layanan", "jenis visa", "jenis splp",
    "produk pelayanan", "deskripsi layanan", "service description",
    "maksud", "penjelasan",
)

SERVICE_LIST_GENERIC_SUBHEADING_MARKERS = (
    "jaminan keamanan", "jaminan keselamatan", "jaminan pelayanan",
    "jumlah pelaksana", "kompetensi pelaksana", "pengawasan internal",
    "penanganan pengaduan", "sarana dan prasarana", "dasar hukum",
    "jangka waktu pelayanan", "biaya", "tarif", "persyaratan",
    "sistem mekanisme dan prosedur",
)
DOMAIN_MARKERS = (
    "layanan", "imigrasi", "keimigrasian", "visa", "paspor", "izin tinggal",
    "voa", "kitas", "kitap", "pnbp", "immigration", "passport", "visa",
    "stay permit", "residence permit", "签证", "护照", "居留", "ビザ",
    "パスポート", "在留", "入国管理", "виза", "паспорт",
    "вид на жительство", "иммиграция", "иммиграционные услуги",
    "移民", "移民局",
)
COST_MARKERS = (
    "biaya", "biayanya", "tarif", "tarifnya", "harga", "harganya",
    "pembayaran", "pnbp", "ongkos",
    "fee", "cost", "price", "charge", "payment", "料金", "費用",
    "费用", "价格", "стоимость", "цена", "оплата",
)

# Marker untuk mengenali aspek yang BENAR-BENAR diminta pengguna.
# Hindari kata "proses" sebagai marker prosedur karena frasa seperti
# "berapa lama proses ..." menanyakan durasi, bukan langkah/prosedur.
FACET_QUERY_MARKERS = {
    "biaya": (
        "biaya", "biayanya", "tarif", "tarifnya", "harga", "harganya",
        "pnbp", "pembayaran", "ongkos",
        "fee", "fees", "cost", "price", "charge", "payment",
        "料金", "費用", "费用", "价格", "стоимость", "цена", "оплата",
    ),
    "persyaratan": (
        "syarat", "syaratnya", "persyaratan", "persyaratannya",
        "persyaratan dokumen",
        "dokumen apa saja", "dokumen yang diperlukan", "dokumen wajib",
        "berkas yang diperlukan", "requirement", "requirements",
        "required documents", "what documents", "documents needed",
        "what do i need", "材料", "必要書類", "需要什么材料",
        "需要哪些材料", "требования", "какие документы",
    ),
    "prosedur": (
        "prosedur", "prosedurnya", "alur", "langkah", "langkah langkah", "tahapan",
        "bagaimana cara", "cara", "cara mengajukan", "cara membuat",
        "cara memperpanjang", "bagaimana mengurus", "how to", "how do i",
        "how can i", "how can i apply", "steps", "procedure",
        "application procedure", "how is the process",
        "手続", "办理流程", "как подать", "порядок оформления",
    ),
    "durasi": (
        "durasi", "berapa lama", "lama", "jangka waktu", "waktu", "waktunya",
        "waktu penyelesaian", "waktu proses", "berapa hari", "masa berlaku",
        "how long", "when", "processing time", "duration", "time required", "validity",
        "多久", "多长时间", "办理时间", "什么时候", "どのくらい", "いつ", "期間",
        "срок", "сколько времени", "когда",
    ),
    "lokasi": (
        "lokasi", "alamat", "tempat", "di mana", "dimana", "where",
        "location", "address", "地点", "場所", "адрес", "где",
    ),
}

# Marker evidence dalam isi chunk. Dibuat lebih ketat daripada query markers:
# kata generik seperti "dokumen" atau "waktu" tidak cukup untuk menyatakan
# bahwa sebuah chunk menjawab facet tertentu.
FACET_SUBHEADING_MARKERS = {
    "biaya": ("biaya", "tarif", "pnbp", "fee", "cost", "price", "料金", "費用", "费用", "стоимость"),
    "persyaratan": ("persyaratan", "syarat", "requirements", "required documents", "必要書類", "требования"),
    "prosedur": ("prosedur", "mekanisme", "alur", "procedure", "application steps", "手続", "办理流程", "процедур"),
    "durasi": ("jangka waktu", "durasi", "waktu penyelesaian", "processing time", "duration", "期間", "срок"),
    "lokasi": ("lokasi", "alamat", "tempat", "where to apply", "location", "address", "場所", "адрес"),
}

FACET_CONTENT_MARKERS = {
    "biaya": (
        "biaya", "tarif", "pnbp", "rp.", "rupiah", "idr", "fee", "cost",
        "price", "payment", "料金", "費用", "费用", "стоимость",
    ),
    "persyaratan": (
        "persyaratan", "syarat dokumen", "dokumen wajib", "dokumen yang harus",
        "wajib melampirkan", "harus melampirkan", "harus menyertakan",
        "requirements", "required documents", "must submit", "must provide",
        "必要書類", "требования",
    ),
    "prosedur": (
        "prosedur", "tahap", "langkah", "alur", "mengajukan permohonan",
        "permohonan diajukan", "petugas melakukan", "procedure", "steps",
        "application process", "手続", "办理流程", "процедур",
    ),
    "durasi": (
        "jangka waktu", "waktu penyelesaian", "membutuhkan waktu",
        "memerlukan waktu", "hari kerja", "hari kalender", "lama penyelesaian",
        "processing time", "duration", "business days", "calendar days",
        "需要多久", "期間", "срок",
    ),
    "lokasi": (
        "beralamat", "berlokasi", "alamat kantor", "lokasi pengajuan",
        "kantor imigrasi yang", "where to apply", "located at", "address",
        "場所", "адрес",
    ),
}

HYBRID_MAX_CONTEXTS_PER_FACET = 6
HYBRID_MAX_TOTAL_CONTEXTS = 20
HYBRID_MAX_CHUNKS_PER_SUBHEADING = 4
HYBRID_CONTENT_FALLBACK_PER_SUBHEADING = 2
HYBRID_MAX_CONTENT_SUPPORT_PER_FACET = 2
HYBRID_CONTENT_SUPPORT_PER_SUBHEADING = 1
MAX_SERVICE_OVERVIEW_CHUNKS_PER_HEADING = 3
PRIMARY_SUBHEADING_MAX_CHUNKS = 8
RUNNER_UP_MAX_CHUNKS = 2

# Penyelamatan chunk: bukti chunk yang skornya hampir sama dengan chunk terbaik
# di konteks boleh ikut walau berada di subheading/heading lain. Ini mengurangi
# kasus "subheading/heading salah -> precision 0".
RESCUE_MARGIN = 0.04       # selisih cosine maksimum terhadap chunk terbaik konteks
RESCUE_MAX_CHUNKS = 3      # maksimum chunk tambahan

# URUTAN KONTEKS (rerank). Context Precision (average precision) menghukum chunk tidak relevan
# yang berada DI DEPAN chunk relevan, sedangkan cosine antar-chunk sangat rapat. Maka urutan akhir
# memakai skor cosine + bonus kecocokan kata kunci (hanya untuk pertanyaan beraksara Latin).
RERANK_LEXICAL_WEIGHT = 0.1   # 0 = nonaktif; bobot bonus kata kunci terhadap skor cosine
RERANK_MIN_QUERY_TERMS = 2    # pertanyaan dengan kata kunci lebih sedikit tidak diberi bonus
# Rerank LLM opsional (+1 request LLM per pertanyaan). Aktifkan: RETRIEVAL_LLM_RERANK=1 di .env.
LLM_RERANK_ENABLED = os.getenv("RETRIEVAL_LLM_RERANK", "0").strip().lower() in {"1", "true", "yes"}
LLM_RERANK_TOP_N = int(os.getenv("RETRIEVAL_LLM_RERANK_TOP_N", "8"))

_QUERY_STOPWORDS = frozenset(
    "apa yang dan di ke dari untuk dengan dalam pada adalah itu ini atau berapa kapan siapa bagaimana "
    "saja menurut sop dimaksud apakah dapat harus bisa oleh akan sudah telah ada tidak kepada serta "
    "the of is are a an to in for what how when which who does do can must should with and or by "
    "from on at as be it its this that per sop".split()
)
_LATIN_TERM = re.compile(r"[a-z0-9]{3,}")

# Angka harus mempunyai penanda mata uang/satuan atau konteks biaya di
# sekitarnya. Ini mencegah nomor halaman, tahun, nomor formulir, dan durasi
# otomatis dianggap sebagai nominal biaya.
_MONEY_RE = re.compile(
    r"(?<![\w])(?:(?P<currency>rp\.?|idr|rupiah)\s*)?"
    r"(?P<number>\d{1,3}(?:[.,]\d{3})+|\d{5,}|\d+)"
    r"(?:\s*(?P<unit>ribu|rb|k|juta|jt))?",
    re.IGNORECASE,
)


def _score(distance):
    try:
        return None if distance is None else 1.0 - float(distance)
    except (TypeError, ValueError):
        return None


def _parse_number_token(value, unit=None):
    """Normalisasi nominal umum Indonesia/Inggris ke integer rupiah."""
    value = str(value or "").strip()
    if not value:
        return None

    # Titik/koma yang diikuti tiga digit diperlakukan sebagai pemisah ribuan.
    if "." in value and "," in value:
        decimal_sep = "." if value.rfind(".") > value.rfind(",") else ","
        thousands_sep = "," if decimal_sep == "." else "."
        value = value.replace(thousands_sep, "")
        if decimal_sep == ",":
            value = value.replace(",", ".")
    elif "." in value or "," in value:
        sep = "." if "." in value else ","
        parts = value.split(sep)
        if len(parts[-1]) == 3:
            value = "".join(parts)
        else:
            value = value.replace(sep, ".")

    try:
        number = float(value)
    except ValueError:
        return None

    unit = (unit or "").casefold()
    if unit in {"ribu", "rb", "k"}:
        number *= 1_000
    elif unit in {"juta", "jt"}:
        number *= 1_000_000
    return int(round(number))


class RetrievalPipeline:

    def __init__(self, context_engine=None, chunk_retrieval=None, rerank_generate=None):
        self._rerank_generate = rerank_generate   # fungsi generate(prompt)->str untuk rerank LLM
        self.context_engine = context_engine or ContextUnderstanding()
        self.chunk_retrieval = chunk_retrieval or ChunkRetrieval()
        self.heading_collection = heading_collection
        self.chunk_collection = self.chunk_retrieval.collection

    # KONVERSI HASIL CHROMA

    @staticmethod
    def _rows(raw):
        raw = raw or {}
        columns = [(raw.get(k) or [[]])[0]
                   for k in ("ids", "documents", "metadatas", "distances")]
        for item_id, doc, meta, dist in zip(*columns):
            yield item_id, doc or "", meta or {}, _score(dist)

    def _heading_rows(self, raw, catalog, kind):
        """Hasil pencarian heading atau alias -> daftar dict."""
        results = []
        for rid, doc, meta, score in self._rows(raw):
            hid = meta.get("heading_id") or (rid if kind == "heading" else None)
            if not hid:
                continue
            hid = str(hid)
            sid = meta.get("subheading_id")
            sub = catalog.subheading(sid)
            item = {
                **meta,
                "id": rid, "type": kind, "score": score, "document": doc,
                "heading_id": hid,
                "heading": meta.get("heading") or catalog.heading_name(hid)
                           or (doc if kind == "heading" else None),
                "subheading_id": str(sid) if sid else None,
                "subheading": meta.get("subheading")
                              or (sub["name"] if sub else None),
            }
            if kind == "alias":
                item["alias"] = meta.get("alias") or doc
                item["alias_scope"] = "subheading" if sid else "heading"
            results.append(item)
        return results

    def _subheading_rows(self, raw, catalog):
        results = []
        for rid, doc, meta, score in self._rows(raw):
            hid = meta.get("heading_id")
            sid = meta.get("subheading_id") or rid
            if not hid or not sid:
                continue
            sub = catalog.subheading(sid)
            results.append({
                **meta,
                "id": rid, "type": "subheading", "score": score,
                "document": doc,
                "heading_id": str(hid),
                "heading": meta.get("heading") or catalog.heading_name(hid),
                "subheading_id": str(sid),
                "subheading": meta.get("subheading")
                              or (sub["name"] if sub else doc),
            })
        return results

    @staticmethod
    def _chunk_item(rid, content, meta, score, catalog):
        hid = meta.get("heading_id")
        sid = meta.get("subheading_id")
        sub = catalog.subheading(sid)
        return {
            **meta,
            "id": rid,
            "type": "chunk",
            "heading_id": str(hid) if hid else None,
            "heading": meta.get("heading") or catalog.heading_name(hid),
            "subheading_id": str(sid) if sid else None,
            "subheading": meta.get("subheading") or (sub["name"] if sub else None),
            "score": score,
            "content": content,
            "document": meta.get("document"),
            "content_chunk_id": meta.get("content_chunk_id") or rid,
            "category": meta.get("category"),
            "page_start": meta.get("page_start"),
            "page_end": meta.get("page_end"),
            "chunk_index": meta.get("chunk_index"),
            "total_chunks": meta.get("total_chunks"),
        }

    def _chunk_rows(self, raw, catalog):
        return [self._chunk_item(rid, doc, meta, score, catalog)
                for rid, doc, meta, score in self._rows(raw)
                if meta.get("heading_id")]

    # ---------------------------------------------------------
    # PENCARIAN
    # ---------------------------------------------------------

    @staticmethod
    def _order(item):
        index = item.get("chunk_index")
        return (index is None, index if index is not None else 0)

    def _search(self, embedding, where, top_k):
        return semantic_search(embedding, self.heading_collection, where=where,
                               top_k=top_k, min_score=0.0)

    @staticmethod
    def _chunk_rank_key(item):
        """Urutkan chunk berdasarkan cosine similarity tertinggi terlebih dahulu."""
        score = item.get("score")
        try:
            score = float(score) if score is not None else -1.0
        except (TypeError, ValueError):
            score = -1.0
        return (
            -score,
            RetrievalPipeline._order(item),
            str(item.get("id") or ""),
        )

    def _assemble(self, embedding, context, scoped_chunks, catalog):
        """Pilih context relevan; jangan memasukkan semua chunk satu subheading.

        Chunk subheading utama diambil berdasarkan skor cosine. Subheading
        runner-up hanya ditambahkan jika skor RRF-nya cukup dekat. Tidak ada
        lagi penambahan chunk acak dari sisa heading.
        """
        heading_id = context.get("heading_id")
        subheading_id = context.get("subheading_id")
        scoped_chunks = list(scoped_chunks or [])
        scored = {c["id"]: c for c in scoped_chunks if c.get("id")}

        def full(sid):
            items = []
            for rid, doc, meta, score in self.chunk_retrieval.get_all_scored(
                    embedding, heading_id, sid):
                known = scored.get(rid)
                if score is None and known:
                    score = known.get("score")
                items.append(self._chunk_item(rid, doc, meta, score, catalog))
            return items

        # Jika subheading belum terpilih, gunakan Top-K scoped berdasarkan skor,
        # bukan urutan dokumen/ID Chroma.
        if not subheading_id:
            return sorted(scoped_chunks, key=self._chunk_rank_key)[:HEADING_CHUNK_TOP_K]

        primary = full(subheading_id)
        if not primary:
            primary = [
                item for item in scoped_chunks
                if str(item.get("subheading_id")) == str(subheading_id)
            ]

        primary = sorted(primary, key=self._chunk_rank_key)
        selected = primary[:PRIMARY_SUBHEADING_MAX_CHUNKS]
        seen = {item.get("id") for item in selected}

        candidates = context.get("subheading_candidates") or []
        if len(candidates) > 1 and candidates[0].get("rrf_score", 0) > 0:
            runner = candidates[1]
            if runner.get("rrf_score", 0) >= RUNNER_UP_RATIO * candidates[0]["rrf_score"]:
                runner_id = runner.get("subheading_id")
                if runner_id and str(runner_id) != str(subheading_id):
                    runner_chunks = full(runner_id)
                    if not runner_chunks:
                        runner_chunks = [
                            item for item in scoped_chunks
                            if str(item.get("subheading_id")) == str(runner_id)
                        ]
                    runner_chunks = sorted(runner_chunks, key=self._chunk_rank_key)
                    runner_added = 0
                    for item in runner_chunks:
                        if item.get("id") not in seen:
                            selected.append(item)
                            seen.add(item.get("id"))
                            runner_added += 1
                        if runner_added >= RUNNER_UP_MAX_CHUNKS:
                            break

        return sorted(selected, key=self._chunk_rank_key)[:MAX_RELEVANT_CHUNKS]

    @staticmethod
    def _query_terms(*texts):
        """Kata kunci pertanyaan beraksara Latin (tanpa kata umum). Kosong bila bukan Latin."""
        terms = set()
        for text in texts:
            terms.update(t for t in _LATIN_TERM.findall(str(text or "").casefold())
                         if t not in _QUERY_STOPWORDS)
        return terms

    def _rerank(self, question, normalized, items):
        """Urutkan ulang konteks: cosine + bonus kata kunci. Skor cosine asli tidak diubah."""
        items = list(items)
        terms = self._query_terms(question, normalized)
        if (RERANK_LEXICAL_WEIGHT <= 0 or len(items) < 2
                or len(terms) < RERANK_MIN_QUERY_TERMS):
            return items

        def fused(item):
            base = item.get("score")
            base = float(base) if base is not None else -1.0
            words = set(_LATIN_TERM.findall(str(item.get("content") or "").casefold()))
            bonus = RERANK_LEXICAL_WEIGHT * len(terms & words) / len(terms)
            return base + bonus

        scored = [(fused(item), item) for item in items]
        scored.sort(key=lambda pair: (-pair[0], self._chunk_rank_key(pair[1])))
        out = []
        for value, item in scored:
            item = dict(item)
            item["rerank_score"] = round(value, 6)
            out.append(item)
        return out

    def _llm_rerank(self, question, items, search_errors):
        if not LLM_RERANK_ENABLED or len(items) < 2:
            return items
        try:
            if self._rerank_generate is None:
                from LLM.generator import generate_answer
                self._rerank_generate = generate_answer
            from retrival.Llm_reranker import llm_rerank
            return llm_rerank(question, items, self._rerank_generate, LLM_RERANK_TOP_N)
        except Exception as exc:  # rerank tidak boleh menggagalkan retrieval
            search_errors.append(f"llm_rerank: {type(exc).__name__}: {exc}")
            return items

    def _rescue(self, selected, *pools):
        """Tambahkan chunk berskor dekat juara dari pool lain (heading/subheading lain)."""
        selected = list(selected)
        scores = [c.get("score") for c in selected if c.get("score") is not None]
        seen = {c.get("id") for c in selected}
        extras = []
        for pool in pools:
            for item in pool or []:
                if item.get("id") not in seen and item.get("score") is not None:
                    seen.add(item.get("id"))
                    extras.append(item)
        # Konteks kosong: ambil pool terbaik saja; selain itu patokan = skor terbaik konteks.
        pivot = max(scores) if scores else max(
            (c["score"] for c in extras), default=None)
        if pivot is None:
            return selected
        extras = sorted((c for c in extras if c["score"] >= pivot - RESCUE_MARGIN),
                        key=self._chunk_rank_key)[:RESCUE_MAX_CHUNKS]
        for item in extras:
            item = dict(item)
            item["match_type"] = "rescue"
            selected.append(item)
        return sorted(selected, key=self._chunk_rank_key)[:MAX_RELEVANT_CHUNKS]

    # ---------------------------------------------------------
    # ADAPTIVE QUERY SCOPE / MULTI-RETRIEVAL
    # ---------------------------------------------------------

    @staticmethod
    def _matches_marker(text, marker):
        """Pencocokan frasa: batas kata untuk Latin, substring untuk CJK."""
        text = str(text or "").casefold()
        marker = str(marker or "").casefold().strip()
        if not text or not marker:
            return False
        if re.search(r"[\u3000-\u9fff\uf900-\ufaff\u3040-\u30ff]", marker):
            return marker in text
        pattern = r"(?<!\w)" + r"\s+".join(
            re.escape(part) for part in marker.split()
        ) + r"(?!\w)"
        return re.search(pattern, text, flags=re.UNICODE) is not None

    @classmethod
    def _contains_marker(cls, text, markers):
        return any(cls._matches_marker(text, marker) for marker in markers)

    @staticmethod
    def _amount_values(text, require_cost_context=True):
        text = str(text or "")
        lowered = text.casefold()
        values = []
        for match in _MONEY_RE.finditer(lowered):
            currency = match.group("currency")
            unit = match.group("unit")
            start, end = match.span()
            nearby = lowered[max(0, start - 45):min(len(lowered), end + 45)]
            has_cost_context = RetrievalPipeline._contains_marker(nearby, COST_MARKERS)
            if require_cost_context and not currency and not unit:
                # Bare angka seperti tahun 2026 atau nomor dokumen tidak boleh
                # dianggap nominal hanya karena kata "biaya" ada di paragraf.
                digit_count = len(re.sub(r"\D", "", match.group("number")))
                if digit_count < 5 or not has_cost_context:
                    continue
            amount = _parse_number_token(match.group("number"), unit)
            if amount is not None and amount not in values:
                values.append(amount)
        return values

    @classmethod
    def _extract_amount_constraint(cls, question, previous_question=None,
                                   previous_context=None):
        amounts = cls._amount_values(question, require_cost_context=True)
        if not amounts and (previous_question or previous_context):
            # Mendukung follow-up seperti "layanan lain dengan biaya yang sama"
            # apabila pemanggil meneruskan konteks pertanyaan/jawaban sebelumnya.
            q = str(question or "").casefold()
            same_cost = any(x in q for x in (
                "yang sama", "biaya yang sama", "harga yang sama", "same cost",
                "same price", "same amount", "同じ料金", "相同费用", "та же стоимость",
            ))
            if same_cost:
                prior_text = "\n".join((str(previous_question or ""),
                                         str(previous_context or "")))
                amounts = cls._amount_values(prior_text, require_cost_context=True)
        return amounts[0] if amounts else None

    @classmethod
    def _extract_facets(cls, question):
        text = str(question or "").casefold()
        return [
            facet for facet, markers in FACET_QUERY_MARKERS.items()
            if cls._contains_marker(text, markers)
        ]

    def _query_scope(self, question, normalized, catalog, previous_question=None,
                     previous_context=None):
        texts = [str(question or "").casefold(), str(normalized or "").casefold()]
        explicit_ids, _ = catalog.find_all_explicit(texts)
        explicit_ids = list(dict.fromkeys(str(h) for h in explicit_ids))
        amount = self._extract_amount_constraint(
            question, previous_question, previous_context)
        facets = self._extract_facets(" ".join(texts))

        has_list_intent = self._contains_marker(question, GLOBAL_LIST_MARKERS)
        has_cross_intent = self._contains_marker(question, GLOBAL_CROSS_MARKERS)
        has_domain_term = self._contains_marker(question, DOMAIN_MARKERS)
        has_cost_term = self._contains_marker(question, COST_MARKERS)
        service_list_intent = (
            has_list_intent
            and has_domain_term
            and not facets
            and self._contains_marker(question, GLOBAL_SERVICE_LIST_MARKERS)
        )

        # Pertahankan hirarki routing yang sudah ada:
        # multi-entity > hybrid multi-facet > exact amount global > list global > specific.
        if len(explicit_ids) >= 2:
            scope = "multi_entity"
        elif len(explicit_ids) == 1 and len(facets) >= 2:
            scope = "hybrid"
        elif amount is not None and has_cost_term and (
                not explicit_ids or has_cross_intent):
            scope = "global"
        elif has_list_intent and has_domain_term and (
                not explicit_ids or has_cross_intent):
            scope = "global"
        else:
            scope = "specific"

        return {
            "query_scope": scope,
            "explicit_heading_ids": explicit_ids,
            "amount_constraint": amount,
            "required_facets": facets,
            "has_list_intent": has_list_intent,
            "service_list_intent": service_list_intent,
        }

    @classmethod
    def _facet_match_source(cls, item, facet):
        """Kembalikan sumber bukti facet: subheading, content, atau None.

        Label subheading merupakan sinyal struktural yang lebih kuat daripada
        kata yang kebetulan muncul di isi chunk. Content hanya menjadi fallback
        ketika heading tersebut tidak menyediakan subheading untuk facet itu.
        """
        subheading = str(item.get("subheading") or "")
        content = str(item.get("content") or "")
        sub_markers = FACET_SUBHEADING_MARKERS.get(facet, (facet,))
        content_markers = FACET_CONTENT_MARKERS.get(facet, (facet,))
        if cls._contains_marker(subheading, sub_markers):
            return "subheading"
        if cls._contains_marker(content, content_markers):
            return "content"
        return None

    @classmethod
    def _facet_matches(cls, item, facet):
        """Kompatibilitas boolean untuk pemeriksaan facet."""
        return cls._facet_match_source(item, facet) is not None

    @classmethod
    def _facet_content_is_strong_support(cls, item, facet):
        """Validasi tambahan untuk bukti isi di luar subheading utama.

        Suplemen hanya ditambahkan bila isi chunk menyatakan fakta yang cukup
        eksplisit. Untuk persyaratan, misalnya, frasa 'wajib melampirkan' lebih
        kuat daripada sekadar kata 'dokumen'.
        """
        content = str(item.get("content") or "")
        if facet == "persyaratan":
            markers = (
                "persyaratan utama", "syarat dokumen", "dokumen wajib",
                "wajib melampirkan", "wajib dilampirkan",
                "harus melampirkan", "harus menyertakan",
                "required documents", "must submit", "must provide",
                "must include", "necessary documents",
            )
            return cls._contains_marker(content, markers)
        if facet == "biaya":
            return bool(RetrievalPipeline._amount_values(
                content, require_cost_context=True))
        return False

    @classmethod
    def _service_overview_match(cls, item):
        """Apakah subheading cukup representatif untuk menjelaskan suatu layanan."""
        subheading = str(item.get("subheading") or "")
        return cls._contains_marker(subheading, SERVICE_OVERVIEW_SUBHEADING_MARKERS)

    @classmethod
    def _generic_service_subheading(cls, item):
        subheading = str(item.get("subheading") or "")
        return cls._contains_marker(subheading, SERVICE_LIST_GENERIC_SUBHEADING_MARKERS)

    def _select_service_overview(self, candidates):
        """Pilih ringkasan representatif per heading untuk pertanyaan katalog.

        Utamakan subheading definisi/jenis/fungsi/produk layanan. Heading yang
        memang merupakan kelompok multi-topik (misalnya layanan WNA) boleh
        menyumbang beberapa subheading teratas agar ragam layanannya tidak hilang.
        """
        grouped = defaultdict(list)
        excluded_headings = []
        for item in candidates:
            heading = str(item.get("heading") or "")
            if self._contains_marker(heading, SERVICE_LIST_EXCLUDED_HEADING_MARKERS):
                excluded_headings.append(str(item.get("heading_id") or heading))
                continue
            grouped[str(item.get("heading_id") or "__unknown__")].append(item)

        selected = []
        selected_heading_ids = []
        overview_subheadings = {}
        for heading_id, group in grouped.items():
            group = sorted(group, key=self._chunk_rank_key)
            overview = [item for item in group if self._service_overview_match(item)]

            if overview:
                by_subheading = defaultdict(list)
                for item in overview:
                    sid = str(item.get("subheading_id") or "__unknown__")
                    by_subheading[sid].append(item)
                is_multi_topic_group = (
                    len(by_subheading) >= SERVICE_LIST_MULTI_OVERVIEW_MIN_SUBHEADINGS
                    and self._contains_marker(
                        group[0].get("heading"), SERVICE_LIST_GROUP_HEADING_MARKERS)
                )
                if is_multi_topic_group:
                    # Kelompok multi-topik membutuhkan lebih dari satu contoh
                    # subheading definisi agar jenis layanan utamanya terwakili.
                    ranked_subheadings = sorted(
                        by_subheading.values(),
                        key=lambda items: self._chunk_rank_key(
                            sorted(items, key=self._chunk_rank_key)[0]),
                    )
                    chosen_subheadings = ranked_subheadings[
                        :MAX_SERVICE_OVERVIEW_SUBHEADINGS_FOR_MULTI_TOPIC_HEADING
                    ]
                else:
                    chosen_subheadings = [[overview[0]]]
                source = "overview_subheading"
            else:
                informative = [item for item in group
                               if not self._generic_service_subheading(item)]
                if not informative:
                    # Fallback terakhir menjaga recall jika struktur suatu
                    # heading memang tidak mengikuti format SOP yang umum.
                    informative = group
                if not informative:
                    continue
                best = sorted(informative, key=self._chunk_rank_key)[0]
                chosen_subheadings = [[best]]
                source = "best_non_generic_subheading"

            selected_names = []
            heading_best_score = max(
                (item.get("score") if item.get("score") is not None else -1.0)
                for subheading_group in chosen_subheadings
                for item in subheading_group
            )
            for subheading_rank, subheading_group in enumerate(chosen_subheadings):
                best = sorted(subheading_group, key=self._chunk_rank_key)[0]
                sid = str(best.get("subheading_id") or "")
                same_subheading = [item for item in group
                                   if sid and str(item.get("subheading_id") or "") == sid]
                if same_subheading:
                    same_subheading.sort(key=lambda item: (
                        self._order(item), self._chunk_rank_key(item)))
                    chosen = same_subheading[:MAX_SERVICE_OVERVIEW_CHUNKS_PER_HEADING]
                else:
                    chosen = [best]

                for item in chosen:
                    item = dict(item)
                    item["match_type"] = "service_overview"
                    item["overview_selection"] = source
                    item["overview_heading_score"] = heading_best_score
                    item["overview_subheading_rank"] = subheading_rank
                    selected.append(item)
                selected_names.append(best.get("subheading"))

            selected_heading_ids.append(heading_id)
            overview_subheadings[heading_id] = selected_names

        selected.sort(key=self._chunk_rank_key)
        return selected, {
            "scan_complete": True,
            "candidate_headings": len(grouped),
            "selected_headings": len(selected_heading_ids),
            "selected_heading_ids": selected_heading_ids,
            "excluded_heading_ids": list(dict.fromkeys(excluded_headings)),
            "overview_subheadings": overview_subheadings,
            "selected_chunks": len(selected),
            "match_set_complete": False,
            "selection": "service_overview_per_heading",
        }

    @staticmethod
    def _select_diverse_by_heading(items, per_heading=GLOBAL_PER_HEADING,
                                   max_items=GLOBAL_MAX_RELEVANT_CHUNKS):
        """Ranking per heading mencegah satu heading mendominasi Top-K global."""
        grouped = defaultdict(list)
        for item in items:
            grouped[str(item.get("heading_id") or "__unknown__")].append(item)

        selected = []
        for heading_id, group in grouped.items():
            group.sort(key=lambda c: (
                -(c.get("score") if c.get("score") is not None else -1.0),
                RetrievalPipeline._order(c),
                str(c.get("id")),
            ))
            selected.extend(group[:per_heading])

        selected.sort(key=lambda c: (
            -(c.get("score") if c.get("score") is not None else -1.0),
            str(c.get("heading_id") or ""),
            RetrievalPipeline._order(c),
        ))
        return selected[:max_items]

    def _global_retrieve(self, embedding, catalog, scope_info):
        """Pencarian chunk lintas heading; tidak memakai satu heading_id filter."""
        rows = self.chunk_retrieval.get_all_scored_global(
            embedding, batch_size=GLOBAL_SCAN_BATCH_SIZE)
        all_items = [
            self._chunk_item(rid, doc, meta, score, catalog)
            for rid, doc, meta, score in rows
            if (meta or {}).get("heading_id")
        ]

        scope = scope_info["query_scope"]
        explicit_ids = set(scope_info.get("explicit_heading_ids") or [])
        amount = scope_info.get("amount_constraint")
        facets = scope_info.get("required_facets") or []

        if explicit_ids and scope in {"multi_entity", "hybrid"}:
            candidates = [c for c in all_items
                          if str(c.get("heading_id")) in explicit_ids]
        else:
            candidates = all_items

        # Pertanyaan katalog layanan membutuhkan satu ringkasan representatif
        # per heading, bukan Top-K chunk berdasarkan kemiripan semata.
        if (scope == "global" and scope_info.get("service_list_intent")
                and amount is None):
            selected, coverage = self._select_service_overview(candidates)
            coverage["scanned_chunks"] = len(all_items)
            coverage["matched_chunks"] = len(candidates)
            return selected, coverage

        # Pada query hybrid, nominal hanya membatasi facet biaya. Facet lain
        # seperti persyaratan/prosedur tetap harus diambil dari heading yang sama.
        if amount is not None and not (scope == "hybrid" and facets):
            # Untuk constraint nominal, exact scan seluruh chunk lebih tepat
            # daripada hanya mengambil semantic Top-K global.
            matched = [c for c in candidates
                       if amount in self._amount_values(
                           c.get("content", ""), require_cost_context=True)]
            matched.sort(key=lambda c: (
                str(c.get("heading_id") or ""),
                str(c.get("subheading_id") or ""),
                self._order(c),
            ))
            selected = matched[:GLOBAL_MAX_RELEVANT_CHUNKS]
            coverage = {
                "scan_complete": True,
                "scanned_chunks": len(all_items),
                "matched_chunks": len(matched),
                "selected_chunks": len(selected),
                "match_set_complete": len(matched) <= GLOBAL_MAX_RELEVANT_CHUNKS,
                "constraint": {"amount_idr": amount},
                "selection": "exact_amount_scan",
            }
            for item in selected:
                item["match_type"] = "exact_amount"
                item["matched_amount_idr"] = amount
            return selected, coverage

        if scope == "hybrid" and facets:
            selected_by_id = {}
            missing_facets = []
            facet_selected_counts = {}

            # Ambil kandidat per aspek. Setiap facet dibatasi agar satu aspek
            # yang memiliki banyak kecocokan lemah tidak membanjiri context.
            facet_match_sources = {}
            for facet in facets:
                if facet == "biaya" and amount is not None:
                    # Bila nominal tertentu diminta, hanya chunk yang memuat
                    # nominal itu yang boleh memenuhi facet biaya.
                    facet_items = [
                        (c, "exact_amount") for c in candidates
                        if amount in self._amount_values(
                            c.get("content", ""), require_cost_context=True)
                    ]
                    facet_match_sources[facet] = "exact_amount"
                else:
                    structural_items = [
                        c for c in candidates
                        if self._facet_match_source(c, facet) == "subheading"
                    ]
                    if structural_items:
                        # Subheading adalah sumber utama. Tambahkan paling banyak
                        # dua chunk pendukung yang menyatakan fakta facet secara
                        # eksplisit, bukan semua chunk yang sekadar menyebut kata.
                        facet_items = [(c, "subheading") for c in structural_items]
                        structural_ids = {c.get("id") for c in structural_items}
                        support_items = [
                            c for c in candidates
                            if c.get("id") not in structural_ids
                            and self._facet_match_source(c, facet) == "content"
                            and self._facet_content_is_strong_support(c, facet)
                        ]
                        support_items.sort(key=self._chunk_rank_key)
                        facet_items.extend(
                            (c, "content_support") for c in support_items
                        )
                        facet_match_sources[facet] = (
                            "subheading+content_support" if support_items
                            else "subheading"
                        )
                    else:
                        fallback_items = [
                            c for c in candidates
                            if self._facet_match_source(c, facet) == "content"
                        ]
                        facet_items = [(c, "content_fallback") for c in fallback_items]
                        facet_match_sources[facet] = "content_fallback"

                facet_items.sort(
                    key=lambda pair: self._chunk_rank_key(pair[0]))
                primary_per_subheading = defaultdict(int)
                fallback_per_subheading = defaultdict(int)
                support_per_subheading = defaultdict(int)
                support_count = 0
                matched_for_facet = 0

                for item, match_source in facet_items:
                    key = item.get("id")
                    sid = str(item.get("subheading_id") or "__unknown__")

                    if match_source == "subheading":
                        if primary_per_subheading[sid] >= HYBRID_MAX_CHUNKS_PER_SUBHEADING:
                            continue
                        primary_per_subheading[sid] += 1
                    elif match_source == "content_fallback":
                        if fallback_per_subheading[sid] >= HYBRID_CONTENT_FALLBACK_PER_SUBHEADING:
                            continue
                        fallback_per_subheading[sid] += 1
                    elif match_source == "content_support":
                        if support_count >= HYBRID_MAX_CONTENT_SUPPORT_PER_FACET:
                            continue
                        if support_per_subheading[sid] >= HYBRID_CONTENT_SUPPORT_PER_SUBHEADING:
                            continue
                        support_count += 1
                        support_per_subheading[sid] += 1

                    if key in selected_by_id:
                        existing_facets = selected_by_id[key].setdefault(
                            "matched_facets", [])
                        if facet not in existing_facets:
                            existing_facets.append(facet)
                        selected_by_id[key].setdefault(
                            "facet_match_sources", {})[facet] = match_source
                    else:
                        if len(selected_by_id) >= HYBRID_MAX_TOTAL_CONTEXTS:
                            break
                        selected_item = dict(item)
                        selected_item["matched_facets"] = [facet]
                        selected_item["facet_match_sources"] = {facet: match_source}
                        selected_by_id[key] = selected_item

                    matched_for_facet += 1
                    if matched_for_facet >= HYBRID_MAX_CONTEXTS_PER_FACET:
                        break

                facet_selected_counts[facet] = min(
                    matched_for_facet, HYBRID_MAX_CONTEXTS_PER_FACET)
                if matched_for_facet == 0:
                    missing_facets.append(facet)

            selected = sorted(selected_by_id.values(), key=self._chunk_rank_key)
            fallback_used = False
            if not selected:
                # Fallback semantik tetap ada untuk ketahanan retrieval, tetapi
                # hanya dipakai jika tidak satu pun facet menemukan bukti.
                selected = self._select_diverse_by_heading(candidates)
                fallback_used = bool(selected)

            coverage = {
                "scan_complete": True,
                "scanned_chunks": len(all_items),
                "matched_chunks": len(candidates),
                "selected_chunks": len(selected),
                "match_set_complete": False,
                "required_facets": facets,
                "missing_facets": missing_facets,
                "facet_selected_counts": facet_selected_counts,
                "facet_match_sources": facet_match_sources,
                "fallback_used": fallback_used,
                "constraint": {"amount_idr": amount} if amount is not None else None,
                "selection": "facet_aware_hybrid_scan",
            }
            return selected[:HYBRID_MAX_TOTAL_CONTEXTS], coverage

        selected = self._select_diverse_by_heading(candidates)
        coverage = {
            "scan_complete": True,
            "scanned_chunks": len(all_items),
            "matched_chunks": len(candidates),
            "selected_chunks": len(selected),
            # Semantic ranking + batas per-heading bukan bukti bahwa seluruh
            # fakta relevan telah ditemukan; jangan klaim daftar pasti lengkap.
            "match_set_complete": False,
            "selection": "diversified_global_semantic_scan",
        }
        return selected, coverage

    # ---------------------------------------------------------
    # HASIL
    # ---------------------------------------------------------

    @staticmethod
    def _empty_result(status="not_found", context=None, search_errors=None,
                      timings=None):
        return {
            "found": False, "status": status, "domain_relevant": False,
            "retrieval_found": False, "context": context,
            "heading_results": [], "subheading_results": [],
            "chunk_results": [], "alias_hits": [],
            "relevant_chunks": [], "results": [], "top3": [],
            "best_candidate": None, "raw_results": [],
            "query_scope": "specific", "coverage": None,
            "global_chunk_results": [],
            "search_errors": search_errors or [], "timings": timings or {},
        }

    @staticmethod
    def _unique(*groups):
        seen, out = set(), []
        for group in groups:
            for item in group:
                key = (item.get("type"), item.get("id"))
                if key not in seen:
                    seen.add(key)
                    out.append(item)
        return out

    # ---------------------------------------------------------
    # UTAMA
    # ---------------------------------------------------------

    def retrieve(self, question, previous_heading=None,
                 previous_heading_id=None, top_k=CHUNK_TOP_K,
                 previous_question=None, previous_context=None):
        if not isinstance(question, str) or not question.strip():
            return self._empty_result()
        if not isinstance(top_k, int) or top_k < 1:
            raise ValueError("top_k harus berupa integer minimal 1.")

        clock = time.perf_counter
        timings, started = {}, clock()

        normalized = normalize_query(question)
        if not normalized:
            return self._empty_result("empty_query")

        mark = clock()
        embedding = create_query_embedding(normalized)
        timings["embedding"] = clock() - mark
        if embedding is None:
            timings["retrieval_total"] = clock() - started
            return self._empty_result("embedding_failed", timings=timings)

        try:
            catalog = self.context_engine.catalog()
        except Exception as exc:
            return self._empty_result(
                "search_error", search_errors=[f"catalog: {exc}"], timings=timings)

        scope_info = self._query_scope(
            question, normalized, catalog,
            previous_question=previous_question,
            previous_context=previous_context,
        )
        query_scope = scope_info["query_scope"]

        # --- Empat kanal awal tetap dijalankan untuk kompatibilitas dan
        #     sebagai bukti ranking/entity resolution lama. ---
        mark = clock()
        raws = {
            "heading": self._search(embedding, {"type": "heading"}, HEADING_TOP_K),
            "alias": self._search(embedding, {"type": "alias"}, ALIAS_TOP_K),
            "subheading": self._search(
                embedding, {"type": "subheading"}, SUBHEADING_TOP_K),
            "chunk": self.chunk_retrieval.retrieve(
                query_embedding=embedding, top_k=top_k, min_score=0.0),
        }
        timings["chroma_search"] = clock() - mark
        search_errors = [str(r["error"]) for r in raws.values()
                         if r and r.get("error")]

        heading_results = self._heading_rows(raws["heading"], catalog, "heading")
        alias_results = self._heading_rows(raws["alias"], catalog, "alias")
        subheading_results = self._subheading_rows(raws["subheading"], catalog)
        chunk_results = self._chunk_rows(raws["chunk"], catalog)

        alias_hits = [{
            "alias": a["alias"], "heading": a["heading"],
            "subheading": a["subheading"], "heading_id": a["heading_id"],
            "subheading_id": a["subheading_id"], "score": a["score"],
        } for a in alias_results]

        # Callback scoped hanya untuk alur spesifik lama. Jalur global/hybrid
        # melakukan full scan chunk sendiri dan tidak perlu query scoped tambahan.
        scoped_cache = {}

        def scoped_chunks(heading_id):
            if heading_id not in scoped_cache:
                raw = self.chunk_retrieval.retrieve(
                    query_embedding=embedding, heading_id=heading_id,
                    top_k=HEADING_CHUNK_TOP_K, min_score=0.0)
                if raw.get("error"):
                    search_errors.append(str(raw["error"]))
                scoped_cache[heading_id] = self._chunk_rows(raw, catalog)
            return scoped_cache[heading_id]

        mark = clock()
        context = self.context_engine.analyze(
            question=question,
            previous_heading=previous_heading,
            previous_heading_id=previous_heading_id,
            normalized_question=normalized,
            query_embedding=embedding,
            heading_results=heading_results,
            alias_results=alias_results,
            subheading_results=subheading_results,
            chunk_results=chunk_results,
            scoped_chunks=scoped_chunks if query_scope == "specific" else None,
        )
        timings["context_analysis"] = clock() - mark

        relevant = []
        coverage = None
        global_chunk_results = []

        if query_scope == "specific":
            # Jalur spesifik lama dipertahankan agar perilakunya tidak berubah.
            domain_relevant = bool(context.get("domain_relevant"))
            heading_id = context.get("heading_id")
            if domain_relevant and heading_id:
                mark = clock()
                relevant = self._assemble(
                    embedding, context, scoped_chunks(heading_id), catalog)
                if not context.get("is_followup"):
                    relevant = self._rescue(
                        relevant, scoped_chunks(heading_id), chunk_results)
                timings["collect_chunks"] = clock() - mark
        else:
            # Global / multi-entity / hybrid: tidak mengunci retrieval ke satu
            # heading_id hasil ranking ContextUnderstanding.
            mark = clock()
            try:
                relevant, coverage = self._global_retrieve(
                    embedding, catalog, scope_info)
                global_chunk_results = relevant
            except Exception as exc:
                search_errors.append(f"global_chunk_scan: {type(exc).__name__}: {exc}")
                relevant = []
            timings["global_scan"] = clock() - mark

            matched_heading_ids = list(dict.fromkeys(
                str(c.get("heading_id")) for c in relevant if c.get("heading_id")))
            matched_headings = [catalog.heading_name(hid) or hid
                                for hid in matched_heading_ids]

            if query_scope == "hybrid" and len(scope_info["explicit_heading_ids"]) == 1:
                selected_id = scope_info["explicit_heading_ids"][0]
                context["heading_id"] = selected_id
                context["heading"] = catalog.heading_name(selected_id)
            else:
                # Cegah heading tunggal hasil ranking lama memengaruhi prompt
                # untuk pertanyaan yang memang meminta lintas entity.
                context["heading_id"] = None
                context["heading"] = None
            context["subheading_id"] = None
            context["subheading"] = None
            context["query_scope"] = query_scope
            context["explicit_heading_ids"] = scope_info["explicit_heading_ids"]
            context["selected_headings"] = matched_headings
            context["required_facets"] = scope_info["required_facets"]
            context["amount_constraint"] = scope_info["amount_constraint"]
            context["multi_entity"] = query_scope in {"global", "multi_entity"}
            context["coverage"] = coverage
            context["domain_relevant"] = bool(relevant)
            domain_relevant = bool(relevant)

        # Pastikan jalur spesifik juga mengembalikan scope eksplisit di metadata.
        context.setdefault("query_scope", query_scope)
        found = bool(domain_relevant and relevant)
        if found:
            status = "found"
        elif search_errors:
            status = "search_error"
        elif query_scope != "specific":
            status = "not_found"
        elif not domain_relevant:
            status = "out_of_domain"
        else:
            status = "not_found"

        # Urutan relevant_chunks adalah urutan context yang akan dikonsumsi LLM
        # dan collector evaluasi. Karena itu urutkan berdasarkan skor terbaik
        # untuk semua mode, termasuk hybrid yang menggabungkan beberapa facet.
        if (query_scope == "global" and coverage
                and coverage.get("selection") == "service_overview_per_heading"):
            # Kelompokkan chunk satu subheading agar bagian uraian yang terpecah
            # tetap berurutan, sambil mempertahankan ranking antar-heading.
            relevant = sorted(relevant, key=lambda item: (
                -(item.get("overview_heading_score")
                  if item.get("overview_heading_score") is not None else -1.0),
                item.get("heading_id") or "",
                item.get("overview_subheading_rank", 0),
                self._order(item),
                str(item.get("id") or ""),
            ))
        else:
            relevant = sorted(relevant, key=self._chunk_rank_key)
            if query_scope == "specific":
                # Urutan akhir konteks: cosine + kata kunci, lalu (opsional) rerank LLM.
                mark = clock()
                relevant = self._rerank(question, normalized, relevant)
                relevant = self._llm_rerank(question, relevant, search_errors)
                timings["rerank"] = clock() - mark
        if query_scope != "specific":
            global_chunk_results = relevant
        ranked = relevant
        raw_results = self._unique(
            heading_results, alias_results, subheading_results,
            chunk_results, global_chunk_results)
        timings["retrieval_total"] = clock() - started

        return {
            "found": found,
            "status": status,
            "domain_relevant": domain_relevant,
            "retrieval_found": bool(raw_results),
            "context": context,
            "query_scope": query_scope,
            "scope_info": scope_info,
            "coverage": coverage,
            "heading_results": heading_results,
            "alias_results": alias_results,
            "subheading_results": subheading_results,
            "chunk_results": chunk_results,
            "global_chunk_results": global_chunk_results,
            "alias_hits": alias_hits,
            "relevant_chunks": relevant,
            "results": relevant,
            "top3": ranked[:3],
            "best_candidate": ranked[0] if ranked else None,
            "raw_results": raw_results,
            "search_errors": search_errors,
            "timings": timings,
        }
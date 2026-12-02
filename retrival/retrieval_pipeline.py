import re
import time
from collections import defaultdict

from database.chroma_db import heading_collection
from retrival.chunk_retrieval import ChunkRetrieval
from retrival.context_understanding import ContextUnderstanding
from retrival.semantic_search import semantic_search
from userquery.query_embedding import create_query_embedding
from userquery.query_normalizer import normalize_query

# ============================================================
# KONFIGURASI
# ============================================================

HEADING_TOP_K = 10
ALIAS_TOP_K = 30
SUBHEADING_TOP_K = 15
CHUNK_TOP_K = 10

HEADING_CHUNK_TOP_K = 10   # chunk berperingkat di dalam heading terpilih
EXTRA_CHUNK_TOP_K = 2      # chunk tambahan di luar subheading terpilih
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
    "有哪些", "全部", "所有", "すべて", "一覧", "какие услуги", "все услуги",
)
GLOBAL_CROSS_MARKERS = (
    "semua layanan", "seluruh layanan", "layanan apa saja", "apa saja layanan",
    "layanan lain", "layanan lainnya", "layanan yang berkaitan",
    "layanan terkait", "berbagai layanan", "selain", "antar layanan",
    "di berbagai layanan", "all services",
    "other services", "across services", "compare", "bandingkan",
    "perbedaan antara", "dibandingkan", "哪些服务", "他のサービス",
)
DOMAIN_MARKERS = (
    "layanan", "imigrasi", "keimigrasian", "visa", "paspor", "izin tinggal",
    "voa", "kitas", "kitap", "pnbp", "immigration", "passport", "visa",
    "stay permit", "residence permit", "签证", "护照", "居留", "ビザ",
    "パスポート", "在留", "виза", "паспорт", "вид на жительство",
)
COST_MARKERS = (
    "biaya", "tarif", "harga", "pembayaran", "pnbp", "ongkos",
    "fee", "cost", "price", "charge", "payment", "料金", "費用",
    "费用", "价格", "стоимость", "цена", "оплата",
)

FACET_MARKERS = {
    "biaya": ("biaya", "tarif", "harga", "pnbp", "fee", "cost", "price", "料金", "费用", "стоимость"),
    "persyaratan": ("syarat", "persyaratan", "dokumen", "requirement", "document", "材料", "必要書類", "требования", "документы"),
    "prosedur": ("prosedur", "proses", "alur", "langkah", "procedure", "process", "办理", "手続", "процедур", "порядок"),
    "durasi": ("durasi", "lama", "waktu", "masa berlaku", "how long", "duration", "validity", "多久", "期間", "срок"),
    "lokasi": ("lokasi", "alamat", "tempat", "where", "location", "address", "地点", "場所", "адрес"),
}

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

    def __init__(self, context_engine=None, chunk_retrieval=None):
        self.context_engine = context_engine or ContextUnderstanding()
        self.chunk_retrieval = chunk_retrieval or ChunkRetrieval()
        self.heading_collection = heading_collection
        self.chunk_collection = self.chunk_retrieval.collection

    # ---------------------------------------------------------
    # KONVERSI HASIL CHROMA
    # ---------------------------------------------------------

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

    def _assemble(self, embedding, context, scoped_chunks, catalog):
        """
        Susun konteks LLM: seluruh chunk subheading terpilih (urut dokumen),
        subheading pesaing yang skornya berdekatan, dan beberapa chunk
        terbaik lain dalam heading.
        """
        heading_id = context.get("heading_id")
        subheading_id = context.get("subheading_id")
        scored = {c["id"]: c for c in scoped_chunks}

        if not subheading_id:
            return list(scoped_chunks)[:MAX_RELEVANT_CHUNKS]

        def full(sid):
            items = []
            for rid, doc, meta, score in self.chunk_retrieval.get_all_scored(
                    embedding, heading_id, sid):
                known = scored.get(rid)
                if score is None and known:
                    score = known["score"]
                items.append(self._chunk_item(rid, doc, meta, score, catalog))
            return items

        primary = full(subheading_id)
        if len(primary) > MAX_RELEVANT_CHUNKS:
            primary = sorted(primary, key=lambda c: -(c["score"] or -1))
            primary = sorted(primary[:MAX_RELEVANT_CHUNKS], key=self._order)

        selected, seen = list(primary), {c["id"] for c in primary}

        candidates = context.get("subheading_candidates") or []
        if len(candidates) > 1 and candidates[0]["rrf_score"] > 0:
            runner = candidates[1]
            if runner["rrf_score"] >= RUNNER_UP_RATIO * candidates[0]["rrf_score"]:
                extra = [c for c in scoped_chunks
                         if c.get("subheading_id") == runner["subheading_id"]
                         and c["id"] not in seen][:EXTRA_CHUNK_TOP_K]
                selected += extra
                seen.update(c["id"] for c in extra)

        extras = [c for c in scoped_chunks if c["id"] not in seen][:EXTRA_CHUNK_TOP_K]
        return (selected + extras)[:MAX_RELEVANT_CHUNKS]

    # ---------------------------------------------------------
    # ADAPTIVE QUERY SCOPE / MULTI-RETRIEVAL
    # ---------------------------------------------------------

    @staticmethod
    def _contains_marker(text, markers):
        text = str(text or "").casefold()
        return any(marker.casefold() in text for marker in markers)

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

    @staticmethod
    def _extract_facets(question):
        text = str(question or "").casefold()
        return [facet for facet, markers in FACET_MARKERS.items()
                if any(marker.casefold() in text for marker in markers)]

    def _query_scope(self, question, normalized, catalog, previous_question=None,
                     previous_context=None):
        texts = [str(question or "").casefold(), str(normalized or "").casefold()]
        explicit_ids, _ = catalog.find_all_explicit(texts)
        explicit_ids = list(dict.fromkeys(str(h) for h in explicit_ids))
        amount = self._extract_amount_constraint(
            question, previous_question, previous_context)
        facets = self._extract_facets(question)

        has_list_intent = self._contains_marker(question, GLOBAL_LIST_MARKERS)
        has_cross_intent = self._contains_marker(question, GLOBAL_CROSS_MARKERS)
        has_domain_term = self._contains_marker(question, DOMAIN_MARKERS)
        has_cost_term = self._contains_marker(question, COST_MARKERS)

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
        }

    @staticmethod
    def _facet_matches(item, facet):
        markers = FACET_MARKERS.get(facet, (facet,))
        text = " ".join((
            str(item.get("subheading") or ""),
            str(item.get("content") or ""),
        )).casefold()
        return any(marker.casefold() in text for marker in markers)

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
            selected, seen = [], set()
            # Ambil kandidat untuk setiap aspek (biaya, persyaratan, prosedur, dll.)
            missing_facets = []
            for facet in facets:
                if facet == "biaya" and amount is not None:
                    facet_items = [
                        c for c in candidates
                        if amount in self._amount_values(
                            c.get("content", ""), require_cost_context=True)
                    ]
                else:
                    facet_items = [c for c in candidates if self._facet_matches(c, facet)]
                if not facet_items:
                    missing_facets.append(facet)
                facet_items.sort(key=lambda c: -(
                    c.get("score") if c.get("score") is not None else -1.0))
                per_subheading = defaultdict(int)
                for item in facet_items:
                    key = item.get("id")
                    sid = str(item.get("subheading_id") or "__unknown__")
                    if key in seen or per_subheading[sid] >= HYBRID_PER_SUBHEADING:
                        continue
                    selected.append(item)
                    seen.add(key)
                    per_subheading[sid] += 1
                    if len(selected) >= GLOBAL_MAX_RELEVANT_CHUNKS:
                        break
            if not selected:
                selected = self._select_diverse_by_heading(candidates)
            coverage = {
                "scan_complete": True,
                "scanned_chunks": len(all_items),
                "matched_chunks": len(candidates),
                "selected_chunks": len(selected),
                "match_set_complete": False,
                "required_facets": facets,
                "missing_facets": missing_facets,
                "constraint": {"amount_idr": amount} if amount is not None else None,
                "selection": "facet_aware_hybrid_scan",
            }
            return selected[:GLOBAL_MAX_RELEVANT_CHUNKS], coverage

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

        ranked = sorted(
            relevant,
            key=lambda c: -(c["score"] if c.get("score") is not None else -1),
        )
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

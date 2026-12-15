"""Mengenali jenis pertanyaan: specific / global / multi_entity / hybrid, lengkap dengan facet dan nominal biaya."""

import re
from retrival.pipeline.markers import (
    COST_MARKERS,
    DOMAIN_MARKERS,
    FACET_QUERY_MARKERS,
    GLOBAL_BROAD_CROSS_MARKERS,
    GLOBAL_CROSS_MARKERS,
    GLOBAL_LIST_MARKERS,
    GLOBAL_SERVICE_LIST_MARKERS,
    MULTI_ENTITY_COMPARE_MARKERS,
    MULTI_ENTITY_CONNECTORS,
)
from retrival.pipeline.helpers import (
    _MONEY_RE,
    _parse_number_token,
)


class QueryScopeMixin:
    """Mengenali jenis pertanyaan: specific / global / multi_entity / hybrid, lengkap dengan facet dan nominal biaya."""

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
            has_cost_context = QueryScopeMixin._contains_marker(nearby, COST_MARKERS)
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

    @staticmethod
    def _normalize_entity_match_text(value):
        """Normalisasi ringan untuk menemukan nama heading/alias di query asli."""
        value = str(value or "").casefold()
        value = re.sub(r"[^\w\s]", " ", value, flags=re.UNICODE)
        return re.sub(r"\s+", " ", value).strip()

    @classmethod
    def _explicit_entity_mention_groups(cls, question, catalog):
        """Temukan sebutan heading/alias yang benar-benar tertulis di pertanyaan.

        Catalog.find_all_explicit() juga mengembalikan kecocokan parsial dan
        token unik. Kecocokan itu berguna untuk entity resolution, tetapi tidak
        cukup untuk menyimpulkan bahwa pengguna meminta beberapa layanan.
        Di sini hanya nama/alias yang muncul sebagai frasa utuh yang dihitung.
        Pola yang saling tumpang-tindih digabung agar satu sebutan (misalnya
        nama heading beserta alias pendeknya) tidak dihitung sebagai dua entity.
        """
        query = cls._normalize_entity_match_text(question)
        if not query:
            return [], query

        compact_chars = []
        compact_to_original = []
        for position, char in enumerate(query):
            if not char.isspace():
                compact_chars.append(char)
                compact_to_original.append(position)
        compact_query = "".join(compact_chars)
        if not compact_query:
            return [], query

        hits = []
        cjk_pattern = re.compile(
            r"[\u3000-\u9fff\uf900-\ufaff\u3040-\u30ff]"
        )
        for heading_id, raw_pattern in (getattr(catalog, "patterns", None) or []):
            pattern = cls._normalize_entity_match_text(raw_pattern)
            if not pattern or len(pattern.replace(" ", "")) < 2:
                continue

            if cjk_pattern.search(pattern):
                # CJK tidak selalu memiliki batas kata/spasi. Cocokkan pada teks
                # kompak, lalu petakan rentangnya kembali ke query ternormalisasi.
                compact_pattern = "".join(pattern.split())
                cursor = 0
                while True:
                    found = compact_query.find(compact_pattern, cursor)
                    if found < 0:
                        break
                    finish = found + len(compact_pattern)
                    original_start = compact_to_original[found]
                    original_end = compact_to_original[finish - 1] + 1
                    hits.append((original_start, original_end, str(heading_id)))
                    cursor = found + 1
            else:
                # Latin menggunakan batas kata pada query asli agar pola pendek
                # seperti ITAS tidak cocok di tengah KITAS.
                latin_pattern = r"\s+".join(
                    re.escape(part) for part in pattern.split()
                )
                for match in re.finditer(latin_pattern, query, flags=re.UNICODE):
                    before = query[match.start() - 1] if match.start() > 0 else ""
                    after = query[match.end()] if match.end() < len(query) else ""
                    before_is_cjk = bool(before and re.search(
                        r"[\u3000-\u9fff\uf900-\ufaff\u3040-\u30ff]", before
                    ))
                    after_is_cjk = bool(after and re.search(
                        r"[\u3000-\u9fff\uf900-\ufaff\u3040-\u30ff]", after
                    ))
                    left_ok = (not before or not (before.isalnum() or before == "_")
                               or before_is_cjk)
                    right_ok = (not after or not (after.isalnum() or after == "_")
                                or after_is_cjk)
                    if left_ok and right_ok:
                        hits.append((match.start(), match.end(), str(heading_id)))

        if not hits:
            return [], query

        # Gabungkan pola yang overlap/bersarang. Satu substring query yang sama
        # dapat cocok dengan heading dan beberapa alias; itu tetap satu mention.
        hits.sort(key=lambda item: (item[0], -item[1], item[2]))
        groups = []
        for start, end, heading_id in hits:
            if groups and start < groups[-1]["end"]:
                groups[-1]["end"] = max(groups[-1]["end"], end)
                groups[-1]["heading_ids"].add(heading_id)
            else:
                groups.append({
                    "start": start,
                    "end": end,
                    "heading_ids": {heading_id},
                })
        return groups, query

    @classmethod
    def _multi_entity_heading_ids(cls, question, catalog, has_cross_intent=False,
                                  normalized_question=None):
        """Kembalikan ID hanya bila ada dua mention layanan yang independen.

        Syaratnya:
        - dua frasa heading/alias yang tidak overlap;
        - masing-masing menunjuk ke kelompok heading yang berbeda; dan
        - ada konektor/perbandingan lintas entitas di antara keduanya, atau
          pertanyaan secara eksplisit memakai frasa cross-service.

        Teks normalized juga diperiksa untuk menangkap ejaan yang dibetulkan
        query normalizer. Ini mencegah alias/partial match lemah dari satu
        layanan otomatis mengubah pertanyaan spesifik menjadi multi_entity.
        """
        candidate_texts = [question]
        if normalized_question and normalized_question != question:
            candidate_texts.append(normalized_question)

        for candidate in candidate_texts:
            groups, normalized_query = cls._explicit_entity_mention_groups(
                candidate, catalog
            )
            if len(groups) < 2:
                continue

            is_compare = has_cross_intent or cls._contains_marker(
                normalized_query, MULTI_ENTITY_COMPARE_MARKERS
            )
            selected_ids = []
            for left_index, left in enumerate(groups):
                for right in groups[left_index + 1:]:
                    left_ids = set(left["heading_ids"])
                    right_ids = set(right["heading_ids"])
                    if (not left_ids or not right_ids
                            or not left_ids.isdisjoint(right_ids)):
                        continue

                    gap = normalized_query[left["end"]:right["start"]]
                    connected = is_compare or cls._contains_marker(
                        gap, MULTI_ENTITY_CONNECTORS
                    )
                    if connected:
                        for heading_id in sorted(left_ids | right_ids):
                            if heading_id not in selected_ids:
                                selected_ids.append(heading_id)
            if len(selected_ids) >= 2:
                return selected_ids

        return []

    def _query_scope(self, question, normalized, catalog, previous_question=None,
                     previous_context=None):
        texts = [str(question or "").casefold(), str(normalized or "").casefold()]

        # find_all_explicit tetap berguna sebagai bukti diagnostik, tetapi jumlah
        # seluruh hasilnya TIDAK lagi dipakai sendirian untuk menentukan multi_entity.
        all_explicit_ids, _ = catalog.find_all_explicit(texts)
        all_explicit_ids = list(dict.fromkeys(str(h) for h in all_explicit_ids))

        # Untuk query satu layanan, gunakan kandidat eksplisit terkuat. Ini juga
        # mencegah partial alias yang lemah mengubah routing hybrid/global.
        try:
            strongest_explicit_ids, _ = catalog.find_explicit(texts)
        except (AttributeError, TypeError):
            strongest_explicit_ids = all_explicit_ids[:1]
        strongest_explicit_ids = list(dict.fromkeys(
            str(h) for h in (strongest_explicit_ids or [])
        ))

        amount = self._extract_amount_constraint(
            question, previous_question, previous_context
        )
        facets = self._extract_facets(" ".join(texts))

        has_list_intent = self._contains_marker(question, GLOBAL_LIST_MARKERS)
        has_cross_intent = self._contains_marker(question, GLOBAL_CROSS_MARKERS)
        has_domain_term = self._contains_marker(question, DOMAIN_MARKERS)
        has_cost_term = self._contains_marker(question, COST_MARKERS)
        has_broad_cross_intent = self._contains_marker(
            question, GLOBAL_BROAD_CROSS_MARKERS
        )

        service_list_intent = (
            has_list_intent
            and has_domain_term
            and not facets
            and self._contains_marker(question, GLOBAL_SERVICE_LIST_MARKERS)
        )

        multi_entity_ids = self._multi_entity_heading_ids(
            question,
            catalog,
            has_cross_intent=has_cross_intent,
            normalized_question=normalized,
        )

        # Hirarki routing:
        # multi_entity hanya untuk >=2 nama layanan yang disebut secara independen;
        # hybrid untuk satu entity dengan >=2 facet; global untuk permintaan lintas
        # layanan/katalog/nominal; selain itu pertahankan jalur specific.
        if len(multi_entity_ids) >= 2:
            scope = "multi_entity"
            explicit_ids = multi_entity_ids
        elif len(strongest_explicit_ids) == 1 and len(facets) >= 2:
            scope = "hybrid"
            explicit_ids = strongest_explicit_ids
        elif amount is not None and has_cost_term and (
                not strongest_explicit_ids or has_cross_intent):
            scope = "global"
            explicit_ids = []
        elif has_list_intent and has_domain_term and (
                not strongest_explicit_ids or has_cross_intent):
            scope = "global"
            explicit_ids = []
        elif has_broad_cross_intent and has_domain_term and not facets:
            scope = "global"
            explicit_ids = []
        else:
            scope = "specific"
            explicit_ids = strongest_explicit_ids

        return {
            "query_scope": scope,
            "explicit_heading_ids": explicit_ids,
            "all_explicit_heading_ids": all_explicit_ids,
            "strongest_explicit_heading_ids": strongest_explicit_ids,
            "multi_entity_evidence_ids": multi_entity_ids,
            "amount_constraint": amount,
            "required_facets": facets,
            "has_list_intent": has_list_intent,
            "has_cross_intent": has_cross_intent,
            "has_broad_cross_intent": has_broad_cross_intent,
            "service_list_intent": service_list_intent,
        }

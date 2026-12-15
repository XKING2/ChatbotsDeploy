"""Jalur pencarian lintas layanan: ringkasan per heading, pemilihan beragam, dan global/hybrid scan."""

from collections import defaultdict
from retrival.pipeline.settings import (
    GLOBAL_MAX_RELEVANT_CHUNKS,
    GLOBAL_PER_HEADING,
    GLOBAL_SCAN_BATCH_SIZE,
    HYBRID_CONTENT_FALLBACK_PER_SUBHEADING,
    HYBRID_CONTENT_SUPPORT_PER_SUBHEADING,
    HYBRID_MAX_CHUNKS_PER_SUBHEADING,
    HYBRID_MAX_CONTENT_SUPPORT_PER_FACET,
    HYBRID_MAX_CONTEXTS_PER_FACET,
    HYBRID_MAX_TOTAL_CONTEXTS,
    MAX_SERVICE_OVERVIEW_CHUNKS_PER_HEADING,
    MAX_SERVICE_OVERVIEW_SUBHEADINGS_FOR_MULTI_TOPIC_HEADING,
    SERVICE_LIST_MULTI_OVERVIEW_MIN_SUBHEADINGS,
)
from retrival.pipeline.markers import (
    SERVICE_LIST_EXCLUDED_HEADING_MARKERS,
    SERVICE_LIST_GROUP_HEADING_MARKERS,
)
from retrival.pipeline.result_rows import ResultRowsMixin


class GlobalScanMixin:
    """Jalur pencarian lintas layanan: ringkasan per heading, pemilihan beragam, dan global/hybrid scan."""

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
                ResultRowsMixin._order(c),
                str(c.get("id")),
            ))
            selected.extend(group[:per_heading])

        selected.sort(key=lambda c: (
            -(c.get("score") if c.get("score") is not None else -1.0),
            str(c.get("heading_id") or ""),
            ResultRowsMixin._order(c),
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

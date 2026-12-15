"""Alur utama retrieve(): embedding -> analisis konteks -> pilih chunk -> rerank -> hasil akhir."""

from userquery.query_embedding import create_query_embedding
from userquery.query_normalizer import normalize_query
import time
from retrival.pipeline.settings import (
    ALIAS_TOP_K,
    CHUNK_TOP_K,
    FACET_SUBHEADING_ENABLED,
    HEADING_CHUNK_TOP_K,
    HEADING_TOP_K,
    RERANK_MODE,
    SUBHEADING_TOP_K,
)
from retrival.pipeline.markers import (
    FACET_SUBHEADING_MARKERS,
)


class RetrieveFlowMixin:
    """Alur utama retrieve(): embedding -> analisis konteks -> pilih chunk -> rerank -> hasil akhir."""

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
        self._last_local_rerank_diagnostics = {
            "local_rerank_enabled": RERANK_MODE == "local",
            "local_rerank_attempted": False,
            "local_rerank_applied": False,
            "local_rerank_status": (
                "skipped_non_specific_scope" if query_scope != "specific"
                else "not_called_no_candidate"
            ) if RERANK_MODE == "local" else "disabled_by_mode",
            "local_rerank_model": None,
            "local_rerank_candidate_count": 0,
            "local_rerank_ranked_candidate_count": 0,
            "local_rerank_changed_position_count": 0,
            "local_rerank_order_changed": False,
            "local_rerank_position_changes": [],
            "local_rerank_error": "",
        }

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
            requested_facets=(scope_info.get("required_facets") or []) if FACET_SUBHEADING_ENABLED else [],
            facet_subheading_markers=FACET_SUBHEADING_MARKERS,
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
                    facet_selected = context.get("subheading_match_type") == "facet_subheading"
                    relevant = self._rescue(
                        relevant,
                        scoped_chunks(heading_id),
                        chunk_results,
                        required_facets=scope_info.get("required_facets") or [],
                        facet_only=facet_selected,
                        selected_heading_id=heading_id,
                    )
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
                relevant = self._local_rerank(question, relevant, search_errors)
                relevant = self._llm_rerank(question, relevant, search_errors)
                relevant = self._demote_generic(relevant, context)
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
            "local_rerank_diagnostics": dict(self._last_local_rerank_diagnostics),
            "candidate_diagnostics": {
                "query_scope": query_scope,
                "required_facets": scope_info.get("required_facets") or [],
                "facet_aware_subheading": context.get("subheading_match_type") == "facet_subheading",
                "selected_subheading": context.get("subheading"),
                "selected_subheading_id": context.get("subheading_id"),
                "selected_subheading_facets": context.get("selected_subheading_facets") or [],
                "facet_matched_subheading_count": sum(
                    1 for candidate in (context.get("subheading_candidates") or [])
                    if candidate.get("facet_match")
                ),
                "final_relevant_chunk_count": len(relevant),
            },
        }


from __future__ import annotations

import os
import time

from .reranker import LocalReranker
from .semantic_query_understanding import SemanticQueryUnderstanding
from .semantic_retriever import SemanticRetriever

# Dibaca oleh collector evaluasi (sys.modules[...].RERANK_MODE dst.)
RERANK_MODE = os.getenv("RETRIEVAL_RERANK", "local").strip().lower()   # local | none
LLM_RERANK_ENABLED = False
LLM_RERANK_TOP_N = 0
DEMOTE_GENERIC = os.getenv("RETRIEVAL_DEMOTE_GENERIC", "1").strip().lower() in {"1", "true", "yes"}
GENERIC_HEADING_MARKERS = ("layanan keimigrasian bagi", "informasi tambahan")


def _is_generic(name):
    name = str(name or "").casefold()
    return any(marker in name for marker in GENERIC_HEADING_MARKERS)


class RetrievalPipeline:
    def __init__(
        self,
        heading_collection=None,
        chunk_collection=None,
        embedding_fn=None,
        normalizer_fn=None,
        reranker=None,
        top_k: int = 12,
        intent_references=None,
        intent_min_similarity: float = 0.55,
        intent_min_margin: float = 0.01,
        entity_min_similarity: float = 0.30,
        facet_min_similarity: float = 0.25,
        intent_cache_path=None,
        retriever_options=None,
        storage_backend: str = "sqlite",
    ):
        if heading_collection is None and chunk_collection is None:
            storage_backend = str(storage_backend or "sqlite").strip().lower()
            if storage_backend == "sqlite":
                from .sqlite_collections import (
                    SQLiteChunkCollection,
                    SQLiteHeadingCollection,
                )
                heading_collection = SQLiteHeadingCollection()
                chunk_collection = SQLiteChunkCollection()
            elif storage_backend == "chroma":
                # Legacy diagnostic/fallback only; production defaults to SQLite.
                from database.chroma_db import heading_collection as db_headings
                from database.chroma_db import chunk_collection as db_chunks
                heading_collection = db_headings
                chunk_collection = db_chunks
            else:
                raise ValueError("storage_backend harus 'sqlite' atau 'chroma'.")
        elif heading_collection is None or chunk_collection is None:
            raise ValueError(
                "heading_collection dan chunk_collection harus diberikan berpasangan."
            )
        else:
            # Collection injection tetap dipertahankan untuk unit test/eksperimen.
            storage_backend = "custom"
        if embedding_fn is None:
            from userquery.query_embedding import create_query_embedding
            embedding_fn = create_query_embedding
        if normalizer_fn is None:
            from userquery.query_normalizer import normalize_query
            normalizer_fn = normalize_query

        self.embedding_fn = embedding_fn
        self.normalizer_fn = normalizer_fn
        self.heading_collection = heading_collection
        self.chunk_collection = chunk_collection
        self.storage_backend = storage_backend
        self.understanding = SemanticQueryUnderstanding(
            heading_collection=heading_collection,
            embedding_fn=embedding_fn,
            intent_references=intent_references,
            intent_min_similarity=intent_min_similarity,
            intent_min_margin=intent_min_margin,
            entity_min_similarity=entity_min_similarity,
            facet_min_similarity=facet_min_similarity,
            intent_cache_path=intent_cache_path,
        )
        self.retriever = SemanticRetriever(chunk_collection, top_k=top_k, **(retriever_options or {}))
        self.reranker = reranker or LocalReranker(top_n=self.retriever.pool_cap)
        self.top_k = int(top_k)

    # ----------------------------------------------------------- reranker
    def warmup_reranker(self):
        warmup = getattr(self.reranker, "warmup", None)
        return warmup() if callable(warmup) else {"status": "not_supported"}

    def preflight_local_reranker(self):
        """Dipanggil collector sebelum batch: gagal di sini lebih baik daripada diam-diam fallback."""
        if RERANK_MODE != "local":
            return {"enabled": False, "model": ""}
        status = self.warmup_reranker()
        return {"enabled": True, "model": status.get("name") or status.get("status", "")}

    @staticmethod
    def _local_diagnostics(rerank, model_name):
        status = rerank.get("status", "not_executed")
        return {
            "local_rerank_enabled": RERANK_MODE == "local",
            "local_rerank_attempted": bool(rerank.get("attempted")),
            "local_rerank_applied": bool(rerank.get("applied")),
            "local_rerank_status": status,
            "local_rerank_model": model_name,
            "local_rerank_candidate_count": rerank.get("candidate_count", 0),
            "local_rerank_ranked_candidate_count": rerank.get("model_top_n", 0) if rerank.get("applied") else 0,
            "local_rerank_changed_position_count": rerank.get("changed_position_count", 0),
            "local_rerank_order_changed": bool(rerank.get("changed_position_count")),
            "local_rerank_position_changes": rerank.get("position_changes", []),
            "local_rerank_error": rerank.get("error") or "",
        }

    # ----------------------------------------------------------- hasil
    @staticmethod
    def _context(plan, ranked):
        entities = plan.get("entities") or []
        facets = plan.get("facets") or []
        single = entities[0] if len(entities) == 1 else None
        first_facet = facets[0] if facets else None
        catalog = next((i for i in ranked if i.get("type") == "heading_catalog"), None)
        return {
            "query_scope": plan.get("query_scope"),
            "resolution_reason": plan.get("resolution_reason"),
            "predicted_intent": plan.get("predicted_intent"),
            "intent_uncertain": plan.get("uncertain_intent", False),
            "heading_id": single.get("heading_id") if single else None,
            "heading": single.get("heading") if single else None,
            "explicit_heading": single.get("heading") if single else None,
            "subheading_id": first_facet.get("subheading_id") if first_facet else None,
            "subheading": first_facet.get("facet") if first_facet else None,
            "explicit_heading_ids": plan.get("entity_ids") or [],
            "selected_headings": list(dict.fromkeys(e.get("heading") for e in entities if e.get("heading"))),
            "heading_catalog_count": catalog.get("heading_count", 0) if catalog else 0,
            "required_facets": plan.get("facet_names") or [],
            "domain_relevant": bool(entities or ranked),
            "is_followup": False,
        }

    @staticmethod
    def _empty(status, timings=None, errors=None, query_plan=None):
        return {
            "found": False, "status": status, "domain_relevant": False,
            "retrieval_found": False,
            "query_scope": (query_plan or {}).get("query_scope", "broad"),
            "query_plan": query_plan, "scope_info": query_plan, "context": None,
            "relevant_chunks": [], "results": [], "top3": [], "best_candidate": None,
            "raw_results": [], "search_errors": errors or [], "timings": timings or {},
        }

    @staticmethod
    def _demote_generic(items, plan):
        """Heading FAQ/umum ke belakang bila satu layanan spesifik sudah terkonfirmasi."""
        if not DEMOTE_GENERIC or plan.get("query_scope") != "specific":
            return items
        entities = plan.get("entities") or []
        if not entities or _is_generic(entities[0].get("heading")):
            return items
        front = [i for i in items if not _is_generic(i.get("heading"))]
        back = [i for i in items if _is_generic(i.get("heading"))]
        return front + back if front and back else items

    def retrieve(self, question, previous_heading=None, previous_heading_id=None,
                 top_k=None, previous_question=None, previous_context=None):
        if not isinstance(question, str) or not question.strip():
            return self._empty("empty_query")
        requested_top_k = self.top_k if top_k is None else top_k
        if not isinstance(requested_top_k, int) or requested_top_k < 1:
            raise ValueError("top_k harus berupa integer minimal 1.")

        clock = time.perf_counter
        started, timings, errors = clock(), {}, []
        if not self.normalizer_fn(question):
            return self._empty("empty_query")

        # Perubahan dari panel Admin harus terlihat tanpa restart Flask.
        refresh_heading = getattr(self.heading_collection, "refresh_if_changed", None)
        if callable(refresh_heading) and refresh_heading():
            self.understanding.refresh_records()

        mark = clock()
        query_embedding = self.embedding_fn(question)
        timings["embedding"] = clock() - mark
        if query_embedding is None:
            timings["retrieval_total"] = clock() - started
            return self._empty("embedding_failed", timings)

        # 2. probe global (sekali; dipakai understanding dan retriever)
        mark = clock()
        try:
            probe = self.retriever.probe(query_embedding)
        except Exception as exc:
            timings["retrieval_total"] = clock() - started
            return self._empty("search_error", timings, [f"probe: {type(exc).__name__}: {exc}"])
        timings["probe"] = clock() - mark

        # 3. pemahaman query
        mark = clock()
        try:
            plan = self.understanding.analyze(question, query_embedding, chunk_probe=probe)
        except Exception as exc:
            timings["retrieval_total"] = clock() - started
            return self._empty("understanding_error", timings, [f"{type(exc).__name__}: {exc}"])
        timings["query_understanding"] = clock() - mark

        # 4. kandidat
        mark = clock()
        try:
            candidates = self.retriever.search(query_embedding, plan, probe=probe)
        except Exception as exc:
            timings["retrieval_total"] = clock() - started
            return self._empty("search_error", timings, [f"{type(exc).__name__}: {exc}"], plan)
        timings["semantic_retrieval"] = clock() - mark

        catalog_items = [i for i in candidates if i.get("type") == "heading_catalog"]
        chunks = [i for i in candidates if i.get("type") != "heading_catalog"]

        # 5. rerank (pertanyaan ASLI: cross-encoder multibahasa membaca kata aslinya)
        mark = clock()
        if RERANK_MODE == "local":
            ranked_chunks, rerank = self.reranker.rank(question, chunks)
        else:
            ranked_chunks = chunks
            rerank = {"status": "disabled", "candidate_count": len(chunks)}
        timings["reranking"] = clock() - mark
        if rerank.get("error"):
            errors.append(f"local_rerank: {rerank['error']}")

        # 6. turunkan chunk FAQ/umum
        ranked_chunks = self._demote_generic(ranked_chunks, plan)

        remaining = max(0, requested_top_k - len(catalog_items))
        ranked = catalog_items[:requested_top_k] + ranked_chunks[:remaining]
        context = self._context(plan, ranked)
        found = bool(ranked)
        timings["retrieval_total"] = clock() - started

        diagnostics = {
            "query_scope": plan.get("query_scope"),
            "resolution_reason": plan.get("resolution_reason"),
            "predicted_intent": plan.get("predicted_intent"),
            "intent_similarity": plan.get("intent_similarity"),
            "intent_margin": plan.get("intent_margin"),
            "uncertain_intent": plan.get("uncertain_intent"),
            "uncertainty_reasons": plan.get("uncertainty_reasons"),
            "scope_warning": plan.get("scope_warning"),
            "heading_ranking": [
                {k: row[k] for k in ("heading", "rrf_score", "channel_ranks", "agreeing_channels")}
                for row in plan.get("heading_ranking") or []
            ],
            "entity_count": len(plan.get("entities") or []),
            "required_facets": plan.get("facet_names") or [],
            "probe_count": len(probe),
            "candidate_count": len(chunks),
            "rescued_count": sum(1 for i in chunks if i.get("selection_role") == "global_rescue"),
            "final_relevant_chunk_count": len(ranked),
            "final_chunk_count": sum(1 for i in ranked if i.get("type") == "chunk"),
            "intent_cache": plan.get("intent_cache"),
            "thresholds": plan.get("thresholds"),
        }
        model_name = ""
        try:
            from .local_reranker import MODEL_NAME as model_name
        except Exception:
            pass
        best_chunk = next((i for i in ranked if i.get("type") == "chunk"), None)
        return {
            "found": found, "status": "found" if found else "not_found",
            "domain_relevant": bool(context["domain_relevant"]),
            "retrieval_found": bool(chunks), "context": context,
            "query_scope": plan.get("query_scope"), "query_plan": plan, "scope_info": plan,
            "relevant_chunks": ranked, "results": ranked, "top3": ranked[:3],
            "best_candidate": best_chunk or (ranked[0] if ranked else None),
            "raw_results": candidates, "search_errors": errors, "timings": timings,
            "rerank_diagnostics": rerank,
            "local_rerank_diagnostics": self._local_diagnostics(rerank, model_name),
            "candidate_diagnostics": diagnostics,
        }

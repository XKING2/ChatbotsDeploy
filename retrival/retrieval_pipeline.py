
from __future__ import annotations

import os
import time

from .semantic_query_understanding import SemanticQueryUnderstanding
from .semantic_retriever import SemanticRetriever
from .domain_relevance import SemanticDomainGate
from util.terminal_report import terminal_debug, terminal_detail, terminal_note, terminal_section, terminal_stage

# Compatibility constants for older evaluation scripts. Reranking is removed.
RERANK_MODE = "none"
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
        top_k: int = 12,
        intent_references=None,
        intent_min_similarity: float = 0.55,
        intent_min_margin: float = 0.01,
        entity_min_similarity: float | None = None,
        facet_min_similarity: float | None = None,
        intent_cache_path=None,
        retriever_options=None,
        storage_backend: str = "sqlite",
        domain_heading_margin: float | None = None,
        domain_gate=None,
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
        # The collection adapter keeps its historical SQLite class/API name,
        # but the underlying database is PostgreSQL on Vercel.
        is_vercel = os.getenv("VERCEL", "").strip().lower() in {"1", "true", "yes"}
        self.storage_backend = "postgres" if is_vercel else storage_backend
        self.domain_gate = (
            domain_gate
            if domain_gate is not None
            else SemanticDomainGate(embedding_fn=embedding_fn)
        )
        self.retriever = SemanticRetriever(
            chunk_collection, top_k=top_k, **(retriever_options or {})
        )
        self.understanding = SemanticQueryUnderstanding(
            heading_collection=heading_collection,
            embedding_fn=embedding_fn,
            intent_references=intent_references,
            intent_min_similarity=intent_min_similarity,
            intent_min_margin=intent_min_margin,
            entity_min_similarity=entity_min_similarity,
            facet_min_similarity=facet_min_similarity,
            chunk_min_similarity=self.retriever.min_score_threshold,
            domain_heading_margin=domain_heading_margin,
            intent_cache_path=intent_cache_path,
        )

        # A query vector cannot be compared safely when Heading metadata and
        # Chunk vectors were selected from different embedding models.
        heading_diagnostics = getattr(heading_collection, "diagnostics", None)
        chunk_diagnostics = getattr(chunk_collection, "diagnostics", None)
        if callable(heading_diagnostics) and callable(chunk_diagnostics):
            heading_models = set(heading_diagnostics().get("embedding_models") or [])
            chunk_models = set(chunk_diagnostics().get("embedding_models") or [])
            if heading_models and chunk_models and heading_models != chunk_models:
                raise RuntimeError(
                    "Model embedding indeks Heading dan Chunk tidak konsisten: "
                    f"Heading={sorted(heading_models)}, Chunk={sorted(chunk_models)}. "
                    "Jangan jalankan retrieval sebelum seluruh vector dibuat ulang "
                    "dengan model embedding yang sama."
                )
        self.top_k = int(top_k)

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
            "domain_relevant": plan.get("domain_status") in {"IN_DOMAIN", "IN_DOMAIN_WITH_UNCERTAINTY"},
            "domain_uncertain_with_heading_evidence": bool(plan.get("domain_uncertain_with_heading_evidence")),
            "uncertain_intent": bool(plan.get("uncertain_intent")),
            "is_followup": False,
        }

    @staticmethod
    def _empty(status, timings=None, errors=None, query_plan=None,
               candidate_diagnostics=None):
        return {
            "found": False, "status": status, "domain_relevant": False,
            "retrieval_found": False,
            "query_scope": (query_plan or {}).get("query_scope", "broad"),
            "query_plan": query_plan, "scope_info": query_plan, "context": None,
            "relevant_chunks": [], "results": [], "top3": [], "best_candidate": None,
            "raw_results": [], "search_errors": errors or [], "timings": timings or {},
            "candidate_diagnostics": candidate_diagnostics or {},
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
            terminal_note("Pertanyaan kosong; pencarian tidak dijalankan.", level="warning")
            return self._empty("empty_query")
        requested_top_k = self.top_k if top_k is None else top_k
        if not isinstance(requested_top_k, int) or requested_top_k < 1:
            raise ValueError("top_k harus berupa integer minimal 1.")

        clock = time.perf_counter
        started, timings, errors = clock(), {}, []

        terminal_section(
            "Input Pertanyaan & Query Embedding",
            "Kelompok ini memvalidasi pertanyaan, merapikan teks, menyiapkan instruksi embedding, lalu mengubah pertanyaan menjadi vektor makna.",
        )
        terminal_detail("Input pertanyaan user", question)
        terminal_detail("Backend Knowledge Base", self.storage_backend.upper())

        # 1. Pemeriksaan dan normalisasi pertanyaan.
        mark = clock()
        try:
            with terminal_stage(
                "Validasi dan normalisasi pertanyaan",
                "Memastikan teks tidak kosong, membersihkan format penulisan, dan mempertahankan bahasa asli pengguna.",
                component="RetrievalPipeline.retrieve() -> normalizer_fn",
            ):
                normalized_question = self.normalizer_fn(question)
                terminal_detail("Pertanyaan siap diproses", normalized_question or "(kosong)")
        except Exception as exc:
            timings["normalization"] = clock() - mark
            timings["retrieval_total"] = clock() - started
            return self._empty(
                "normalization_error", timings,
                [f"{type(exc).__name__}: {exc}"],
            )
        if not normalized_question:
            timings["normalization"] = clock() - mark
            timings["retrieval_total"] = clock() - started
            terminal_note("Pertanyaan tidak berisi teks yang dapat dicari.", level="warning")
            return self._empty("empty_query", timings)
        timings["normalization"] = clock() - mark

        # Perubahan dari panel Admin harus terlihat tanpa restart Flask.
        refresh_heading = getattr(self.heading_collection, "refresh_if_changed", None)
        if callable(refresh_heading) and refresh_heading():
            self.understanding.refresh_records()
            terminal_note("Perubahan struktur Knowledge Base dimuat ulang dari SQLite.")

        # 2. Buat query embedding dari teks yang telah dinormalisasi.
        mark = clock()
        try:
            with terminal_stage(
                "Generate query embedding",
                "Mengubah pertanyaan yang sudah dinormalisasi menjadi vektor makna untuk dibandingkan dengan referensi domain dan indeks Knowledge Base.",
                component="RetrievalPipeline.retrieve() -> embedding_fn",
                group=True,
            ):
                query_embedding = self.embedding_fn(normalized_question)
                if query_embedding is None:
                    terminal_note("Embedding tidak berhasil dibuat.", level="warning")
        except Exception as exc:
            timings["embedding"] = clock() - mark
            timings["retrieval_total"] = clock() - started
            return self._empty(
                "embedding_failed", timings,
                [f"{type(exc).__name__}: {exc}"],
            )
        timings["embedding"] = clock() - mark
        if query_embedding is None:
            timings["retrieval_total"] = clock() - started
            return self._empty("embedding_failed", timings)

        terminal_section(
            "Retrieval & Semantic Understanding",
            "Domain Gate dijalankan sebelum pencarian Chunk. Pertanyaan yang jelas berada di luar domain dihentikan; pertanyaan yang belum pasti harus memperoleh bukti domain tambahan sebelum konteks boleh dikirim ke LLM.",
        )

        # 3. Domain Gate harus memeriksa pertanyaan saat ini sebelum retrieval.
        # Riwayat percakapan tidak boleh mengubah pertanyaan OOD menjadi IN_DOMAIN.
        mark = clock()
        try:
            with terminal_stage(
                "Semantic domain relevance gate",
                "Membandingkan query saat ini dengan referensi semantic keimigrasian dan non-keimigrasian sebelum membaca kandidat Chunk.",
                component="SemanticDomainGate.classify()",
            ):
                domain_result = self.domain_gate.classify(query_embedding)
                terminal_detail("Domain status query saat ini", domain_result.get("status"))
                terminal_detail("Immigration prototype score", domain_result.get("domain_score"))
                terminal_detail("Non-immigration prototype score", domain_result.get("out_domain_score"))
                terminal_detail("Domain margin", domain_result.get("domain_margin"))
                terminal_detail("Best immigration reference", domain_result.get("matched_domain_reference"))
                terminal_detail("Best non-immigration reference", domain_result.get("matched_out_domain_reference"))
        except Exception as exc:
            # Kegagalan classifier tidak pernah dianggap sebagai bukti IN_DOMAIN.
            domain_result = {
                "status": "UNCERTAIN",
                "error": f"{type(exc).__name__}: {exc}",
                "source": "domain_gate_error",
            }
            terminal_note(
                "Domain pertanyaan belum dapat dipastikan. Sistem tidak akan menganggapnya otomatis sebagai pertanyaan keimigrasian.",
                level="warning",
            )

        raw_domain_result = dict(domain_result or {})
        raw_domain_status = str(raw_domain_result.get("status") or "UNCERTAIN").upper()
        contextualized_followup = False
        contextualized_question = normalized_question

        # 3a. Resolusi pertanyaan lanjutan hanya untuk query yang belum pasti.
        # Query OOD yang eksplisit selalu ditolak di bawah, walaupun ada Heading
        # dari percakapan sebelumnya. Jawaban sebelumnya tidak dipakai sebagai bukti.
        previous_heading_text = str(previous_heading or "").strip()
        if not previous_heading_text and previous_heading_id:
            for record in self.understanding._records.get("entity", []):
                if (
                    str(record.get("heading_id") or "") == str(previous_heading_id)
                    and record.get("record_type") == "heading"
                ):
                    previous_heading_text = str(record.get("name") or "").strip()
                    break

        if (
            raw_domain_status == "UNCERTAIN"
            and previous_heading_text
            and (previous_question or previous_heading_id)
        ):
            contextualized_question = (
                f"Topik layanan keimigrasian: {previous_heading_text}. "
                f"Pertanyaan sebelumnya: {str(previous_question or previous_heading_text).strip()}. "
                f"Pertanyaan lanjutan saat ini: {normalized_question}"
            )
            followup_mark = clock()
            try:
                with terminal_stage(
                    "Resolusi semantic pertanyaan lanjutan",
                    "Pertanyaan yang belum jelas secara mandiri diperkaya dengan Heading dan pertanyaan pengguna sebelumnya. Query yang eksplisit OOD tidak pernah melewati pemeriksaan awal.",
                    component="RetrievalPipeline.retrieve() -> contextual follow-up embedding",
                ):
                    followup_embedding = self.embedding_fn(contextualized_question)
                    if followup_embedding is not None:
                        followup_domain = self.domain_gate.classify(followup_embedding)
                        terminal_detail("Domain status setelah resolusi", followup_domain.get("status"))
                        if str(followup_domain.get("status") or "").upper() == "IN_DOMAIN":
                            query_embedding = followup_embedding
                            domain_result = dict(followup_domain)
                            domain_result["source"] = "contextual_follow_up"
                            domain_result["raw_query_domain_status"] = raw_domain_status
                            contextualized_followup = True
                            terminal_note("Rujukan pertanyaan lanjutan berhasil dikaitkan dengan Heading sebelumnya.")
                        else:
                            # Konteks lama tidak boleh menjadi suara positif otomatis.
                            domain_result["contextual_followup_status"] = followup_domain.get("status")
                    else:
                        domain_result["contextual_followup_error"] = "embedding_failed"
            except Exception as exc:
                domain_result["contextual_followup_error"] = f"{type(exc).__name__}: {exc}"
                terminal_note(
                    "Resolusi konteks lanjutan gagal; sistem akan tetap memakai status domain awal yang konservatif.",
                    level="warning",
                )
            timings["followup_resolution"] = clock() - followup_mark

        timings["domain_detection"] = clock() - mark

        # 3b. OUT_OF_DOMAIN berhenti di sini: tidak ada probe, Heading search,
        # Chunk search, ataupun konteks yang dapat diteruskan ke LLM.
        domain_status = str(domain_result.get("status") or "UNCERTAIN").upper()
        if domain_status == "OUT_OF_DOMAIN":
            ood_plan = {
                "query_scope": "out_of_domain",
                "entities": [],
                "entity_ids": [],
                "facets": [],
                "facet_names": [],
                "heading_ranking": [],
                "heading_catalog": [],
                "domain_status": "OUT_OF_DOMAIN",
                "domain_status_source": domain_result.get("source", "semantic_domain_prototypes"),
                "domain_rejection_reason": "semantic_domain_prototypes_reject_query",
                "domain_relevance": domain_result,
                "raw_query_domain_status": raw_domain_status,
                "contextualized_followup": contextualized_followup,
            }
            timings["domain_validation"] = timings.get("domain_detection", 0.0)
            timings["probe"] = 0.0
            timings["semantic_retrieval"] = 0.0
            timings["retrieval_total"] = clock() - started
            diagnostics = {
                "query_scope": "out_of_domain",
                "domain_relevance": domain_result,
                "raw_query_domain_status": raw_domain_status,
                "domain_rejection_reason": ood_plan["domain_rejection_reason"],
                "probe_executed": False,
                "probe_count": 0,
                "semantic_search_executed": False,
                "semantic_search_scope": None,
                "semantic_search_candidate_count": 0,
                "candidate_count": 0,
                "final_chunk_count": 0,
                "rejected_candidate_count": 0,
                "heading_ranking_skipped": True,
                "heading_validation": "NOT_RUN_OUT_OF_DOMAIN",
            }
            rejected = self._empty(
                "out_of_domain",
                timings,
                query_plan=ood_plan,
                candidate_diagnostics=diagnostics,
            )
            rejected["domain_relevant"] = False
            rejected["retrieval_found"] = False
            rejected["raw_results"] = []
            rejected["audit_candidates"] = []
            return rejected

        # 4. Hanya pertanyaan IN_DOMAIN atau UNCERTAIN yang boleh menjalankan
        # probe. Untuk UNCERTAIN, hasilnya tetap ditahan sampai bukti domain dan
        # bukti jawaban selesai divalidasi.
        mark = clock()
        try:
            with terminal_stage(
                "Probe awal ke seluruh chunk",
                f"Mencari hingga {getattr(self.retriever, 'probe_k', 'beberapa')} Chunk setelah Domain Gate mengizinkan pemeriksaan lanjutan. Probe menjadi salah satu kanal bukti Heading.",
                component="SemanticRetriever.probe() -> SemanticRetriever._query() -> SQLiteChunkCollection.query()",
            ):
                probe = self.retriever.probe(query_embedding)
                terminal_detail("Database pencarian", self.storage_backend.upper())
                terminal_detail("Batas probe", getattr(self.retriever, "probe_k", "-"))
                terminal_detail("Kandidat awal ditemukan", len(probe))
                if probe:
                    top = probe[0]
                    terminal_detail(
                        "Kandidat teratas",
                        " > ".join(str(top.get(k)) for k in ("heading", "subheading") if top.get(k)) or top.get("id"),
                    )
                    terminal_debug("Skor kandidat teratas", top.get("score"))
        except Exception as exc:
            timings["probe"] = clock() - mark
            timings["retrieval_total"] = clock() - started
            return self._empty(
                "search_error", timings,
                [f"probe: {type(exc).__name__}: {exc}"],
            )
        timings["probe"] = clock() - mark

        valid_probe_scores = [
            float(item["score"]) for item in probe if item.get("score") is not None
        ]
        best_probe_score = max(valid_probe_scores) if valid_probe_scores else None
        chunk_threshold = self.retriever.min_score_threshold

        # 5. Pahami maksud pertanyaan dan tentukan cakupan pencarian.
        mark = clock()
        try:
            with terminal_stage(
                "Semantic query understanding",
                "Menjalankan analisis semantic secara bertahap: klasifikasi intent, pencocokan Heading/Alias, penentuan scope, dan pencocokan Subheading.",
                component="SemanticQueryUnderstanding.analyze()",
                group=True,
            ):
                plan = self.understanding.analyze(
                    contextualized_question, query_embedding, chunk_probe=probe
                )
                if plan.get("scope_warning"):
                    terminal_note(
                        "Heading belum cukup meyakinkan; sistem menggunakan cakupan pencarian yang lebih luas.",
                        level="warning",
                    )
        except Exception as exc:
            timings["query_understanding"] = clock() - mark
            timings["retrieval_total"] = clock() - started
            return self._empty(
                "understanding_error", timings,
                [f"{type(exc).__name__}: {exc}"],
            )
        timings["query_understanding"] = clock() - mark

        plan = dict(plan)
        plan["domain_relevance"] = domain_result
        plan["raw_query_domain_status"] = raw_domain_status
        plan["contextualized_followup"] = contextualized_followup
        plan["retrieval_query_used"] = contextualized_question
        if str(domain_result.get("status") or "").upper() == "IN_DOMAIN":
            plan["domain_status"] = "IN_DOMAIN"
            plan["domain_status_source"] = domain_result.get("source", "semantic_domain_prototypes")
        elif plan.get("domain_confident"):
            # Prototype yang borderline boleh dikonfirmasi oleh Heading dan kanal
            # detail hanya jika semua threshold absolut serta margin terpenuhi.
            plan["domain_status"] = "IN_DOMAIN"
            plan["domain_status_source"] = "threshold_confirmed_heading"
        else:
            plan["domain_status"] = "UNCERTAIN"
            plan["domain_status_source"] = "insufficient_domain_evidence"

        # 6. Ambil kandidat sesuai cakupan yang telah dipilih.
        mark = clock()
        try:
            with terminal_stage(
                "Mencari chunk sesuai scope",
                "Mengambil potongan informasi dari SQLite sesuai cakupan yang sudah diputuskan. Scope spesifik memusatkan pencarian pada Heading terpilih; scope global menjangkau beberapa Heading.",
                component="SemanticRetriever.search() -> _specific() / _multi_entity() / _query()",
            ):
                candidates = self.retriever.search(
                    query_embedding, plan, probe=probe
                )
                catalog_items = [
                    item for item in candidates if item.get("type") == "heading_catalog"
                ]
                chunks = [
                    item for item in candidates if item.get("type") != "heading_catalog"
                ]
                terminal_detail("Strategi pencarian", {
                    "specific": "Pencarian chunk difokuskan pada Heading terpilih, dengan rescue kandidat global.",
                    "multi_entity": "Pencarian dilakukan per Heading yang terkonfirmasi.",
                    "global": "Pencarian lintas Heading dengan pembatasan sebaran hasil per Heading.",
                    "broad": "Pencarian global tanpa filter Heading yang dipastikan.",
                    "hybrid": "Pencarian berdasarkan cakupan semantic yang terdeteksi.",
                }.get(plan.get("query_scope"), "Pencarian semantic mengikuti query plan."))
                terminal_detail("Database", self.storage_backend.upper())
                terminal_detail("Kandidat chunk ditemukan", len(chunks))
                terminal_detail("Indeks Heading disertakan", "Ya" if catalog_items else "Tidak")
                terminal_debug("ID kandidat", [item.get("id") for item in chunks[:20]])
        except Exception as exc:
            timings["semantic_retrieval"] = clock() - mark
            timings["retrieval_total"] = clock() - started
            return self._empty(
                "search_error", timings,
                [f"{type(exc).__name__}: {exc}"], plan,
            )
        timings["semantic_retrieval"] = clock() - mark

        # 7. Candidates are cosine-ranked and threshold-filtered by SemanticRetriever.search().
        mark = clock()
        with terminal_stage(
            "Ranking semantic dan score threshold",
            "Menggunakan urutan cosine similarity dari SQLite. Chunk di bawah minimum score sudah dikeluarkan di SemanticRetriever.search(); tidak ada model cross-encoder tambahan.",
            component="SemanticRetriever.search() -> cosine ranking + minimum score",
        ):
            ranked_chunks = self._demote_generic(chunks, plan)
            terminal_detail("Minimum cosine score", self.retriever.min_score_threshold)
            terminal_detail("Chunk lolos threshold", len(ranked_chunks))
            terminal_detail("Urutan kandidat", "Cosine similarity tertinggi ke terendah")
        timings["score_filtering"] = clock() - mark

        # A borderline Domain Gate is not by itself a rejection. Allow a
        # conservative evidence path only when the current query has a confirmed
        # Heading (Heading/Alias + an independent detail channel) and chunks that
        # pass the strict 0.70 cosine floor. Otherwise preserve the old closed gate.
        if plan.get("domain_status") == "UNCERTAIN":
            confirmed_entities = [
                row for row in (plan.get("entities") or [])
                if row.get("heading_confirmed")
            ]
            confirmed_ids = {
                str(row.get("heading_id")) for row in confirmed_entities
                if row.get("heading_id")
            }
            uncertain_evidence = [
                item for item in ranked_chunks
                if str(item.get("heading_id") or "") in confirmed_ids
                and item.get("content")
            ]
            if uncertain_evidence:
                plan = dict(plan)
                plan["domain_uncertain_with_heading_evidence"] = True
                plan["domain_status_source"] = "uncertain_domain_confirmed_heading_and_chunk"
                plan["query_scope_before_uncertain_resolution"] = plan.get("query_scope")
                # Keep only the confirmed Heading(s). The model can describe what
                # the source actually says without claiming that the user's entire
                # question has been resolved.
                ranked_chunks = uncertain_evidence[: min(requested_top_k, 4)]
                plan["query_scope"] = (
                    "specific" if len(confirmed_entities) == 1 else "multi_entity"
                )
                plan["domain_status"] = "IN_DOMAIN_WITH_UNCERTAINTY"
                terminal_note(
                    "Domain Gate masih borderline, tetapi Heading terkonfirmasi dan bukti Chunk lolos threshold. Jawaban dibatasi pada temuan dokumen tersebut.",
                    level="warning",
                )
            else:
                resolved_scope = plan.get("query_scope")
                plan = dict(plan)
                plan["resolved_scope_before_domain_gate"] = resolved_scope
                plan["query_scope"] = "domain_uncertain"
                timings["domain_validation"] = timings.get("domain_detection", 0.0)
                timings["retrieval_total"] = clock() - started
                diagnostics = {
                    "query_scope": "domain_uncertain",
                    "domain_relevance": domain_result,
                    "domain_status_source": plan.get("domain_status_source"),
                    "best_probe_score": best_probe_score,
                    "min_chunk_score": chunk_threshold,
                    "probe_count": len(probe),
                    "semantic_search_executed": True,
                    "semantic_search_scope": resolved_scope,
                    "semantic_search_candidate_count": len(ranked_chunks),
                    "candidate_count": len(chunks),
                    "score_filtered_candidate_count": len(ranked_chunks),
                    "final_chunk_count": 0,
                    "rejected_candidate_count": len(ranked_chunks),
                    "heading_ranking": plan.get("heading_ranking") or [],
                    "heading_validation": "NOT_CONFIRMED",
                }
                uncertain = self._empty(
                    "domain_uncertain",
                    timings,
                    query_plan=plan,
                    candidate_diagnostics=diagnostics,
                )
                uncertain["raw_results"] = candidates
                uncertain["retrieval_found"] = bool(ranked_chunks)
                return uncertain

        # Heading/facets in the final context must describe the evidence actually
        # selected, not just semantic plan candidates. This matters for uncertain
        # intent/domain queries where the confirmed heading is evidence-led.
        selected_heading_rows = []
        seen_heading_ids = set()
        for item in ranked_chunks:
            hid = str(item.get("heading_id") or "")
            if not hid or hid in seen_heading_ids:
                continue
            seen_heading_ids.add(hid)
            selected_heading_rows.append({
                "heading_id": hid,
                "heading": item.get("heading"),
            })
        plan = dict(plan)
        plan["entities"] = selected_heading_rows or (plan.get("entities") or [])
        plan["entity_ids"] = [row["heading_id"] for row in selected_heading_rows] or (plan.get("entity_ids") or [])

        # 8. FAQ/informasi umum diturunkan bila layanan spesifik sudah terkonfirmasi.
        with terminal_stage(
            "Seleksi bukti dan provenance",
            "Sistem menetapkan chunk akhir, menerapkan batas jumlah hasil, serta mempertahankan asal dokumen, Heading, Subheading, nomor chunk, dan halaman.",
            component="RetrievalPipeline._demote_generic() + RetrievalPipeline._context()",
        ):
            before_demote = len(ranked_chunks)
            ranked_chunks = self._demote_generic(ranked_chunks, plan)
            if len(ranked_chunks) < before_demote:
                terminal_detail("Penyesuaian hasil", "Informasi umum ditempatkan setelah layanan spesifik")
            remaining = max(0, requested_top_k - len(catalog_items))
            ranked = catalog_items[:requested_top_k] + ranked_chunks[:remaining]
            selected_chunks = [
                item for item in ranked if item.get("type") == "chunk"
            ]
            context = self._context(plan, ranked)
            # A synthetic heading catalog is metadata, not evidence.
            found = bool(selected_chunks)
            terminal_detail("Potongan informasi terpilih", len(selected_chunks))
            terminal_debug("Diagnostik kandidat", {
                "probe_count": len(probe),
                "candidate_count": len(chunks),
                "rescued_count": sum(1 for item in chunks if item.get("selection_role") == "global_rescue"),
                "final_chunk_count": len(selected_chunks),
            })
            for index, item in enumerate(selected_chunks[:3], start=1):
                location = " > ".join(
                    str(item.get(key)).strip()
                    for key in ("heading", "subheading")
                    if item.get(key)
                )
                chunk_index = item.get("chunk_index")
                page_start = item.get("page_start")
                page_end = item.get("page_end")
                extra = []
                if chunk_index is not None:
                    extra.append(f"potongan {chunk_index}")
                if page_start is not None:
                    page = str(page_start)
                    if page_end is not None and str(page_end) != page:
                        page += f"-{page_end}"
                    extra.append(f"halaman {page}")
                if item.get("source"):
                    extra.append(f"sumber {item.get('source')}")
                if extra:
                    location = f"{location} ({', '.join(extra)})" if location else ", ".join(extra)
                if location:
                    terminal_detail(f"Bukti teratas #{index}", location)
            if not selected_chunks:
                terminal_note("Tidak ada chunk yang memenuhi minimum cosine score.", level="warning")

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
            "domain_relevance": domain_result,
            "domain_status": plan.get("domain_status"),
            "domain_status_source": plan.get("domain_status_source"),
            "heading_ranking": [
                {k: row[k] for k in ("heading", "rrf_score", "channel_ranks", "agreeing_channels")}
                for row in plan.get("heading_ranking") or []
            ],
            "entity_count": len(plan.get("entities") or []),
            "required_facets": plan.get("facet_names") or [],
            "probe_executed": True,
            "probe_count": len(probe),
            "raw_query_domain_status": raw_domain_status,
            "contextualized_followup": contextualized_followup,
            "semantic_search_executed": True,
            "semantic_search_scope": plan.get("query_scope"),
            "semantic_search_candidate_count": len(chunks),
            "candidate_count": len(chunks),
            "rescued_count": sum(1 for i in chunks if i.get("selection_role") == "global_rescue"),
            "final_relevant_chunk_count": len(ranked),
            "final_chunk_count": sum(1 for i in ranked if i.get("type") == "chunk"),
            "intent_cache": plan.get("intent_cache"),
            "thresholds": plan.get("thresholds"),
            "min_score_threshold": self.retriever.min_score_threshold,
            "global_rescue_enabled": self.retriever.enable_global_rescue,
            "best_probe_score": best_probe_score,
            "probe_below_threshold_count": sum(
                1 for item in probe
                if item.get("score") is not None
                and float(item["score"]) < self.retriever.min_score_threshold
            ),
            "score_filtered_candidate_count": len(chunks),
        }
        best_chunk = next((i for i in ranked if i.get("type") == "chunk"), None)
        return {
            "found": found, "status": "found" if found else "not_found",
            "domain_relevant": bool(context["domain_relevant"]),
            "retrieval_found": bool(chunks), "context": context,
            "query_scope": plan.get("query_scope"), "query_plan": plan, "scope_info": plan,
            "relevant_chunks": ranked, "results": ranked, "top3": ranked[:3],
            "best_candidate": best_chunk or (ranked[0] if ranked else None),
            "raw_results": candidates, "search_errors": errors, "timings": timings,
            "candidate_diagnostics": diagnostics,
        }

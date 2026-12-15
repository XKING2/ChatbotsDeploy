"""Urutan akhir konteks: bonus kata kunci, cross-encoder lokal, rerank LLM opsional, dan penurunan chunk FAQ/umum."""

from retrival.pipeline.settings import (
    DEMOTE_GENERIC,
    LLM_RERANK_ENABLED,
    LLM_RERANK_TOP_N,
    RERANK_LEXICAL_WEIGHT,
    RERANK_MIN_QUERY_TERMS,
    RERANK_MODE,
    RERANK_TOP_N,
)
from retrival.pipeline.markers import (
    GENERIC_HEADING_MARKERS,
    _QUERY_STOPWORDS,
)
from retrival.pipeline.helpers import (
    _LATIN_TERM,
)


class RerankMixin:
    """Urutan akhir konteks: bonus kata kunci, cross-encoder lokal, rerank LLM opsional, dan penurunan chunk FAQ/umum."""

    def preflight_local_reranker(self):
        """Muat model Local Cross-Encoder lebih awal sebelum batch evaluasi."""
        if RERANK_MODE != "local":
            return {"enabled": False, "status": "not_required", "model": None}
        try:
            try:
                from retrival.local_reranker import load_model, MODEL_NAME
            except ImportError:
                from local_reranker import load_model, MODEL_NAME
            load_model()
            return {"enabled": True, "status": "ready", "model": MODEL_NAME}
        except Exception as exc:
            raise RuntimeError(
                "Local reranker tidak siap. Pastikan sentence-transformers terpasang, "
                "model dapat dimuat, dan memori cukup. Detail: "
                f"{type(exc).__name__}: {exc}"
            ) from exc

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

    def _local_rerank(self, question, items, search_errors):
        """Cross-encoder lokal; catat kandidat dan perubahan ranking secara eksplisit."""
        items = list(items or [])
        enabled = RERANK_MODE == "local"
        diag = {
            "local_rerank_enabled": enabled,
            "local_rerank_attempted": False,
            "local_rerank_applied": False,
            "local_rerank_status": "disabled_by_mode" if not enabled else "not_started",
            "local_rerank_model": None,
            "local_rerank_candidate_count": 0,
            "local_rerank_ranked_candidate_count": 0,
            "local_rerank_changed_position_count": 0,
            "local_rerank_order_changed": False,
            "local_rerank_position_changes": [],
            "local_rerank_error": "",
        }
        if not enabled:
            self._last_local_rerank_diagnostics = diag
            return items
        if len(items) < 2:
            diag["local_rerank_status"] = "skipped_insufficient_candidates"
            self._last_local_rerank_diagnostics = diag
            return items
        if self._local_rerank_failed:
            diag["local_rerank_status"] = "previous_error_cached"
            diag["local_rerank_error"] = self._local_rerank_error
            self._last_local_rerank_diagnostics = diag
            return items

        before_ids = [str(item.get("id") or "") for item in items]
        try:
            try:
                from retrival.local_reranker import local_rerank, MODEL_NAME
            except ImportError:
                from local_reranker import local_rerank, MODEL_NAME

            diag["local_rerank_attempted"] = True
            diag["local_rerank_model"] = MODEL_NAME
            diag["local_rerank_candidate_count"] = min(len(items), RERANK_TOP_N)
            reranked = local_rerank(question, items, RERANK_TOP_N)
            after_ids = [str(item.get("id") or "") for item in reranked]
            marked = [item for item in reranked if item.get("local_rerank_position") is not None]
            before_rank = {chunk_id: rank for rank, chunk_id in enumerate(before_ids, 1) if chunk_id}
            changes = []
            for after_rank, item in enumerate(reranked, 1):
                chunk_id = str(item.get("id") or "")
                prior_rank = before_rank.get(chunk_id)
                if prior_rank is not None and prior_rank != after_rank:
                    changes.append({"chunk_id": chunk_id, "before": prior_rank, "after": after_rank})

            expected = min(len(items), max(1, RERANK_TOP_N))
            applied = len(marked) == expected and expected >= 2
            diag.update({
                "local_rerank_applied": applied,
                "local_rerank_status": "success" if applied else "incomplete_or_skipped",
                "local_rerank_ranked_candidate_count": len(marked),
                "local_rerank_changed_position_count": len(changes),
                "local_rerank_order_changed": bool(changes),
                "local_rerank_position_changes": changes,
            })
            self._last_local_rerank_diagnostics = diag
            return reranked
        except Exception as exc:  # reranker gagal tidak boleh merusak hasil retrieval
            error = f"{type(exc).__name__}: {exc}"
            self._local_rerank_failed = True
            self._local_rerank_error = error
            diag["local_rerank_status"] = "error"
            diag["local_rerank_error"] = error
            search_errors.append(f"local_rerank: {error}")
            self._last_local_rerank_diagnostics = diag
            return items

    @staticmethod
    def _is_generic_heading(name):
        name = str(name or "").casefold()
        return any(m in name for m in GENERIC_HEADING_MARKERS)

    def _demote_generic(self, items, context):
        """Pindahkan chunk heading FAQ/umum ke belakang bila heading terpilih adalah layanan."""
        if not DEMOTE_GENERIC or len(items) < 2:
            return items
        if not context.get("heading") or self._is_generic_heading(context.get("heading")):
            return items
        front = [i for i in items if not self._is_generic_heading(i.get("heading"))]
        back = [i for i in items if self._is_generic_heading(i.get("heading"))]
        return front + back if front and back else items

    def _llm_rerank(self, question, items, search_errors):
        if not LLM_RERANK_ENABLED or len(items) < 2:
            return items
        try:
            if self._rerank_generate is None:
                from LLM.generator import generate_answer
                self._rerank_generate = generate_answer
            try:
                from retrival.llm_reranker import llm_rerank
            except ImportError:
                from llm_reranker import llm_rerank
            result = llm_rerank(question, items, self._rerank_generate, LLM_RERANK_TOP_N)
            if result and "llm_rerank_position" not in result[0]:
                search_errors.append("llm_rerank: respons LLM tidak valid / gagal, urutan asli dipakai")
            return result
        except Exception as exc:  # rerank tidak boleh menggagalkan retrieval
            search_errors.append(f"llm_rerank: {type(exc).__name__}: {exc}")
            return items

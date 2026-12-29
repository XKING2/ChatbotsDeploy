"""Reranker lokal: cross-encoder + penggabungan dengan urutan semantik (cosine)."""
from __future__ import annotations

import os

RERANK_K = int(os.getenv("RERANK_FUSION_K", "10"))
COSINE_WEIGHT = float(os.getenv("RERANK_COSINE_WEIGHT", "0.3"))


def fuse_orders(cross_encoder_order, semantic_order, k=RERANK_K, cosine_weight=COSINE_WEIGHT):
    """Gabungkan dua urutan dengan Reciprocal Rank Fusion berbobot.

    cross_encoder_order / semantic_order: daftar id (terbaik dulu).
    Cross-encoder dominan (bobot 1.0); cosine (bobot kecil) menahan lonjakan akibat skor
    cross-encoder yang keliru, terutama untuk pertanyaan non-Latin terhadap KB berbahasa Indonesia.
    """
    ce_rank = {cid: i for i, cid in enumerate(cross_encoder_order, start=1)}
    sem_rank = {cid: i for i, cid in enumerate(semantic_order, start=1)}
    score = {cid: 1.0 / (k + ce_rank[cid]) + cosine_weight / (k + sem_rank.get(cid, len(sem_rank) + 1))
             for cid in ce_rank}
    return sorted(score, key=lambda cid: (-score[cid], sem_rank.get(cid, 10 ** 6)))


class LocalReranker:
    def __init__(self, rerank_fn=None, top_n: int = 16, cosine_weight: float = COSINE_WEIGHT):
        self.rerank_fn = rerank_fn
        self.top_n = max(1, int(top_n))
        self.cosine_weight = float(cosine_weight)
        self._resolved_rerank_fn = rerank_fn

    def _get_rerank_fn(self):
        if self._resolved_rerank_fn is None:
            from .local_reranker import local_rerank
            self._resolved_rerank_fn = local_rerank
        return self._resolved_rerank_fn

    def warmup(self):
        """Muat cross-encoder sekarang agar pertanyaan pertama tidak menanggung waktu muat."""
        if self.rerank_fn is not None:
            return {"status": "custom_reranker", "loaded": True}
        from .local_reranker import load_model, model_status
        load_model()
        return model_status()

    def rank(self, question, candidates):
        """Kembalikan (kandidat terurut, diagnostik)."""
        candidates = list(candidates or [])
        before = [c["id"] for c in candidates]
        diagnostics = {
            "enabled": True, "attempted": False, "applied": False,
            "candidate_count": len(candidates),
            "model_top_n": min(self.top_n, len(candidates)),
            "cosine_weight": self.cosine_weight,
            "error": None, "status": "not_executed",
            "changed_position_count": 0, "position_changes": [],
        }
        if len(candidates) < 2:
            diagnostics["status"] = "skipped_insufficient_candidates"
            return candidates, diagnostics
        try:
            diagnostics["attempted"] = True
            head = candidates[: self.top_n]
            tail = candidates[self.top_n:]
            scored = self._get_rerank_fn()(question, head, len(head))
            if not isinstance(scored, list) or len(scored) != len(head):
                raise RuntimeError("Reranker mengembalikan bentuk hasil yang tidak valid.")
            by_id = {c["id"]: c for c in scored}
            order = fuse_orders([c["id"] for c in scored], [c["id"] for c in head],
                                cosine_weight=self.cosine_weight)
            ranked = []
            for position, cid in enumerate(order, start=1):
                item = dict(by_id[cid])
                item["local_rerank_position"] = position
                ranked.append(item)
            ranked += tail
            after = [c["id"] for c in ranked]
            changes = [{"chunk_id": cid, "before": before.index(cid) + 1, "after": after.index(cid) + 1}
                       for cid in after if before.index(cid) != after.index(cid)]
            diagnostics.update(applied=True, status="success",
                               changed_position_count=len(changes), position_changes=changes)
            return ranked, diagnostics
        except Exception as exc:
            diagnostics["error"] = f"{type(exc).__name__}: {exc}"
            diagnostics["status"] = "error"
            return candidates, diagnostics

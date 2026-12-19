
from __future__ import annotations

import math
import os
from collections import defaultdict


class SemanticRetriever:
    def __init__(
        self,
        chunk_collection,
        top_k: int = 12,
        probe_k: int = 30,
        scoped_k: int = 24,
        rescue_rank: int = 6,
        rescue_margin: float = 0.05,
        rescue_max: int = 4,
        pool_cap: int = 16,
        global_max_per_heading: int = 1,
        broad_max_per_heading: int = 2,
        per_entity_k: int = 4,
        min_score_threshold: float | None = None,
        enable_global_rescue: bool | None = None,
    ):
        if not isinstance(top_k, int) or top_k < 1:
            raise ValueError("top_k harus minimal 1.")
        self.collection = chunk_collection
        self.top_k = int(top_k)
        self.probe_k = max(1, int(probe_k))          # jumlah chunk global yang dipindai
        self.scoped_k = max(1, int(scoped_k))        # jumlah chunk dalam heading terpilih
        self.rescue_rank = max(0, int(rescue_rank))  # chunk global peringkat <= ini ikut
        self.rescue_margin = float(rescue_margin)    # ...atau skornya dekat chunk terbaik
        self.rescue_max = max(0, int(rescue_max))
        self.pool_cap = max(1, int(pool_cap))        # batas kandidat semantic setelah score filtering
        self.global_max_per_heading = max(1, int(global_max_per_heading))
        self.broad_max_per_heading = max(1, int(broad_max_per_heading))
        self.per_entity_k = max(1, int(per_entity_k))
        if min_score_threshold is None:
            raw_threshold = os.getenv("RETRIEVAL_MIN_CHUNK_SCORE", "0.55").strip()
            try:
                min_score_threshold = float(raw_threshold)
            except ValueError as exc:
                raise ValueError(
                    "RETRIEVAL_MIN_CHUNK_SCORE harus berupa angka antara -1 dan 1."
                ) from exc
        threshold = float(min_score_threshold)
        if not math.isfinite(threshold) or not -1.0 <= threshold <= 1.0:
            raise ValueError(
                "min_score_threshold harus berupa angka finite antara -1 dan 1."
            )
        self.min_score_threshold = threshold
        if enable_global_rescue is None:
            raw_rescue = os.getenv("RETRIEVAL_ENABLE_GLOBAL_RESCUE", "0").strip().lower()
            enable_global_rescue = raw_rescue in {"1", "true", "yes", "on"}
        self.enable_global_rescue = bool(enable_global_rescue)

    # ---------------------------------------------------------- dasar
    @staticmethod
    def _row(record_id, document, metadata, distance, rank, role):
        metadata = metadata or {}
        distance_value = float(distance) if distance is not None else None
        return {
            "id": str(record_id),
            "type": "chunk",
            "content": document or "",
            "heading_id": str(metadata.get("heading_id") or ""),
            "heading": metadata.get("heading"),
            "subheading_id": str(metadata.get("subheading_id") or ""),
            "subheading": metadata.get("subheading"),
            "chunk_index": metadata.get("chunk_index"),
            "category": metadata.get("category"),
            "source": metadata.get("document") or metadata.get("source_file") or metadata.get("source"),
            "page_start": metadata.get("page_start", metadata.get("page")),
            "page_end": metadata.get("page_end"),
            "score": 1.0 - distance_value if distance_value is not None else None,
            "distance": distance_value,
            "retrieval_rank": rank,
            "selection_role": role,
            "metadata": metadata,
        }

    def _query(self, query_embedding, n_results, where=None, role="probe"):
        try:
            total = int(self.collection.count())
        except Exception:
            total = 0
        if total > 0:
            n_results = min(n_results, total)
        kwargs = {
            "query_embeddings": [list(query_embedding)],
            "n_results": n_results,
            "include": ["documents", "metadatas", "distances"],
        }
        if where:
            kwargs["where"] = where
        response = self.collection.query(**kwargs)
        ids = (response.get("ids") or [[]])[0]
        documents = (response.get("documents") or [[]])[0]
        metadatas = (response.get("metadatas") or [[]])[0]
        distances = (response.get("distances") or [[]])[0]
        rows = []
        for index, record_id in enumerate(ids):
            rows.append(self._row(
                record_id,
                documents[index] if index < len(documents) else "",
                metadatas[index] if index < len(metadatas) else {},
                distances[index] if index < len(distances) else None,
                index + 1, role))
        return rows

    @staticmethod
    def _by_score(rows):
        return sorted(rows, key=lambda r: (-(r["score"] if r["score"] is not None else -1.0),
                                           r.get("retrieval_rank") or 0, r["id"]))

    @staticmethod
    def _diversify(rows, max_per_heading):
        counts, out = defaultdict(int), []
        for item in rows:
            key = item.get("heading_id") or "__unknown__"
            if counts[key] >= max_per_heading:
                continue
            counts[key] += 1
            out.append(item)
        return out

    def _apply_score_threshold(self, rows):
        """Keep only chunks whose cosine score meets the configured minimum.

        Synthetic non-chunk records (for example the global heading catalog)
        are preserved; they are not evidence chunks and are handled separately.
        """
        eligible = []
        for item in rows or []:
            if item.get("type") != "chunk":
                eligible.append(item)
                continue
            try:
                score = float(item.get("score"))
            except (TypeError, ValueError):
                continue
            if math.isfinite(score) and score >= self.min_score_threshold:
                eligible.append(item)
        return eligible

    # ---------------------------------------------------------- probe
    def probe(self, query_embedding):
        """Top-N chunk global tanpa filter. Dipakai sebagai kanal ke-3 penentuan heading
        DAN sebagai sumber chunk rescue (tidak perlu query ulang)."""
        if query_embedding is None:
            return []
        return self._query(query_embedding, self.probe_k, None, "probe")

    # ---------------------------------------------------------- katalog
    @staticmethod
    def _catalog_context(heading_catalog):
        unique = {}
        for item in heading_catalog or []:
            heading_id = str(item.get("heading_id") or "").strip()
            heading = str(item.get("heading") or "").strip()
            if heading_id and heading:
                unique.setdefault(heading_id, heading)
        if not unique:
            return None
        names = list(unique.values())
        content = (
            "Indeks heading utama yang tercatat dalam knowledge base SOP. "
            "Daftar ini berasal dari tabel headings pada SQLite Knowledge Base; "
            "heading adalah bagian utama dokumen dan "
            "tidak selalu berarti satu layanan publik yang terpisah.\n"
            + "\n".join(f"- {name}" for name in names)
        )
        return {
            "id": "__retrieval_v2_heading_catalog__", "type": "heading_catalog",
            "content": content, "heading_id": None,
            "heading": "Indeks heading utama knowledge base",
            "subheading_id": None, "subheading": "Daftar heading",
            "score": None, "distance": None, "retrieval_rank": 0, "synthetic": True,
            "heading_count": len(names), "heading_ids": list(unique.keys()),
            "metadata": {"source": "knowledge_headings", "synthetic": True},
        }

    # ---------------------------------------------------------- per scope
    def _specific(self, query_embedding, heading_id, probe):
        scoped = self._query(
            query_embedding, self.scoped_k,
            {"heading_id": heading_id}, "scoped"
        )
        scoped = self._by_score(self._apply_score_threshold(scoped))
        if not self.enable_global_rescue or not scoped or self.rescue_max <= 0:
            return scoped

        # Cross-heading rescue is opt-in. A rank-only match is never enough:
        # rescued evidence must be close to the best scoped chunk AND inside
        # the configured probe rank window.
        have = {row["id"] for row in scoped}
        best = scoped[0]["score"]
        rescued = []
        for item in probe or []:
            if item["id"] in have:
                continue
            score = item.get("score")
            if score is None or item.get("retrieval_rank", 10**9) > self.rescue_rank:
                continue
            if float(score) < self.min_score_threshold:
                continue
            if float(score) < float(best) - self.rescue_margin:
                continue
            item = dict(item)
            item["selection_role"] = "global_rescue"
            rescued.append(item)
        rescued = self._by_score(rescued)[: self.rescue_max]
        return self._by_score(scoped + rescued)

    def _multi_entity(self, query_embedding, heading_ids, probe):
        # Each selected service is searched independently. Do not inject arbitrary
        # global top chunks into a multi-service result.
        rows = []
        for heading_id in heading_ids:
            part = self._query(
                query_embedding, self.per_entity_k,
                {"heading_id": heading_id}, "entity_scoped"
            )
            rows.extend(part)
        return self._by_score(self._apply_score_threshold(rows))

    def search(self, query_embedding, query_plan: dict, probe=None):
        """Kembalikan kandidat (terurut cosine). Heading katalog (jika ada) di posisi pertama."""
        if query_embedding is None:
            return []
        scope = query_plan.get("query_scope", "broad")
        if probe is None:
            probe = self.probe(query_embedding)
        entity_ids = list(dict.fromkeys(query_plan.get("entity_ids") or []))

        if scope == "specific" and entity_ids:
            rows = self._specific(query_embedding, entity_ids[0], probe)
            return self._apply_score_threshold(rows)[: self.pool_cap]
        if scope == "multi_entity" and entity_ids:
            rows = self._multi_entity(query_embedding, entity_ids, probe)
            return self._apply_score_threshold(rows)[: self.pool_cap]

        # Filter before diversification and top-k selection so low-score chunks
        # cannot occupy slots that would otherwise be sent downstream.
        ordered = self._apply_score_threshold(self._by_score(probe))
        if scope == "global":
            chunks = self._diversify(ordered, self.global_max_per_heading)
            catalog = self._catalog_context(query_plan.get("heading_catalog"))
            chunks = chunks[: max(0, self.top_k - (1 if catalog else 0))]
            return ([catalog] if catalog else []) + chunks
        return self._diversify(ordered, self.broad_max_per_heading)[: self.pool_cap]

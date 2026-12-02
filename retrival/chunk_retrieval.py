"""Retrieval chunk untuk pencarian terarah dan pemindaian lintas heading."""

from typing import Iterator, Optional

import numpy as np

from database.chroma_db import chunk_collection
from retrival.semantic_search import semantic_search

CHUNK_TOP_K = 5
GLOBAL_SCAN_BATCH_SIZE = 500


class ChunkRetrieval:
    def __init__(self):
        self.collection = chunk_collection

    @staticmethod
    def build_where(heading_id=None, subheading_id=None):
        conditions = []

        for field, value in (("heading_id", heading_id),
                             ("subheading_id", subheading_id)):
            if isinstance(value, (list, tuple, set)):
                values = list(dict.fromkeys(v for v in value if v))
                if len(values) == 1:
                    conditions.append({field: values[0]})
                elif values:
                    conditions.append({field: {"$in": values}})
            elif value:
                conditions.append({field: value})

        if not conditions:
            return None
        return conditions[0] if len(conditions) == 1 else {"$and": conditions}

    def count(self, heading_id=None, subheading_id=None):
        where = self.build_where(heading_id, subheading_id)
        if where is None:
            return self.collection.count()
        return len(self.collection.get(where=where, include=[]).get("ids") or [])

    def retrieve(self, query_embedding, heading_id=None, subheading_id=None,
                 top_k=CHUNK_TOP_K, min_score=None):
        return semantic_search(
            query_embedding=query_embedding,
            collection=self.collection,
            where=self.build_where(heading_id, subheading_id),
            top_k=top_k,
            result_type="chunk",
            min_score=min_score,
        )

    def get_all(self, heading_id=None, subheading_id=None):
        """Semua chunk yang dibatasi heading/subheading; urut sesuai dokumen.

        Perilaku tanpa filter sengaja tetap [] demi kompatibilitas. Untuk scan
        seluruh knowledge base, gunakan iter_all_scored_global().
        Mengembalikan [(id, dokumen, metadata)].
        """
        where = self.build_where(heading_id, subheading_id)
        if where is None:
            return []

        data = self.collection.get(
            where=where, include=["documents", "metadatas"])
        rows = list(zip(data.get("ids") or [], data.get("documents") or [],
                        data.get("metadatas") or []))
        rows.sort(key=lambda r: (
            (r[2] or {}).get("chunk_index") is None,
            (r[2] or {}).get("chunk_index") or 0,
        ))
        return rows

    @staticmethod
    def _cosine(query_embedding, vector):
        if query_embedding is None or vector is None:
            return None
        query = np.asarray(query_embedding, dtype=np.float32).reshape(-1)
        candidate = np.asarray(vector, dtype=np.float32).reshape(-1)
        if query.size == 0 or candidate.size == 0 or query.size != candidate.size:
            return None
        query_norm = float(np.linalg.norm(query))
        candidate_norm = float(np.linalg.norm(candidate))
        if query_norm == 0.0 or candidate_norm == 0.0:
            return None
        return float(np.dot(query, candidate) / (query_norm * candidate_norm))

    def get_all_scored(self, query_embedding, heading_id=None, subheading_id=None):
        """Semua chunk dalam scope beserta cosine score lokal."""
        where = self.build_where(heading_id, subheading_id)
        if where is None:
            return []

        data = self.collection.get(
            where=where,
            include=["documents", "metadatas", "embeddings"],
        )
        ids = data.get("ids") or []
        docs = data.get("documents") or []
        metas = data.get("metadatas") or []
        embeddings = data.get("embeddings")
        embeddings = [] if embeddings is None else embeddings

        rows = []
        for index, (rid, doc, meta) in enumerate(zip(ids, docs, metas)):
            vector = embeddings[index] if index < len(embeddings) else None
            rows.append((rid, doc, meta, self._cosine(query_embedding, vector)))

        rows.sort(key=lambda r: (
            (r[2] or {}).get("chunk_index") is None,
            (r[2] or {}).get("chunk_index") or 0,
        ))
        return rows

    def iter_all_scored_global(
        self,
        query_embedding,
        batch_size: int = GLOBAL_SCAN_BATCH_SIZE,
    ) -> Iterator[tuple]:
        """Iterasi seluruh chunk lintas heading dengan cosine score lokal.

        Pemindaian dipaginasi agar tidak perlu memuat seluruh embedding sekaligus.
        Menghasilkan (id, dokumen, metadata, score). Metode ini penting untuk
        query global/berkriteria yang tidak boleh terpotong oleh Top-K global.
        """
        if not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("batch_size harus berupa integer minimal 1.")

        total = self.collection.count()
        for offset in range(0, total, batch_size):
            data = self.collection.get(
                limit=batch_size,
                offset=offset,
                include=["documents", "metadatas", "embeddings"],
            )
            ids = data.get("ids") or []
            docs = data.get("documents") or []
            metas = data.get("metadatas") or []
            embeddings = data.get("embeddings")
            embeddings = [] if embeddings is None else embeddings

            if not ids:
                break

            for index, (rid, doc, meta) in enumerate(zip(ids, docs, metas)):
                vector = embeddings[index] if index < len(embeddings) else None
                yield (
                    rid,
                    doc or "",
                    meta or {},
                    self._cosine(query_embedding, vector),
                )

    def get_all_scored_global(self, query_embedding, batch_size=GLOBAL_SCAN_BATCH_SIZE):
        """Versi list dari iter_all_scored_global() untuk integrasi sederhana."""
        rows = list(self.iter_all_scored_global(query_embedding, batch_size))
        rows.sort(key=lambda r: (
            str((r[2] or {}).get("heading_id") or ""),
            str((r[2] or {}).get("subheading_id") or ""),
            (r[2] or {}).get("chunk_index") is None,
            (r[2] or {}).get("chunk_index") or 0,
        ))
        return rows

    def retrieve_all(self, query_embedding, heading_id=None, subheading_id=None):
        """Semua chunk scoped beserta skor Chroma (kompatibilitas lama)."""
        total = self.count(heading_id, subheading_id)
        if total == 0:
            return {"ids": [[]], "documents": [[]], "metadatas": [[]],
                    "distances": [[]]}
        return self.retrieve(
            query_embedding, heading_id, subheading_id,
            top_k=total, min_score=0.0,
        )

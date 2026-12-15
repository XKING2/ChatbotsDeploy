"""Mengubah hasil mentah Chroma menjadi daftar dict (heading, subheading, chunk) dan mengurutkan chunk menurut skor."""

from retrival.semantic_search import semantic_search
from retrival.pipeline.helpers import (
    _score,
)


class ResultRowsMixin:
    """Mengubah hasil mentah Chroma menjadi daftar dict (heading, subheading, chunk) dan mengurutkan chunk menurut skor."""

    # KONVERSI HASIL CHROMA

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

    @staticmethod
    def _chunk_rank_key(item):
        """Urutkan chunk berdasarkan cosine similarity tertinggi terlebih dahulu."""
        score = item.get("score")
        try:
            score = float(score) if score is not None else -1.0
        except (TypeError, ValueError):
            score = -1.0
        return (
            -score,
            ResultRowsMixin._order(item),
            str(item.get("id") or ""),
        )

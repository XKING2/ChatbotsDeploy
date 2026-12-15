"""Membuat hasil kosong dan menggabungkan hasil tanpa duplikat."""

class ResultBuildersMixin:
    """Membuat hasil kosong dan menggabungkan hasil tanpa duplikat."""

    # ---------------------------------------------------------
    # HASIL
    # ---------------------------------------------------------

    @staticmethod
    def _empty_result(status="not_found", context=None, search_errors=None,
                      timings=None):
        return {
            "found": False, "status": status, "domain_relevant": False,
            "retrieval_found": False, "context": context,
            "heading_results": [], "subheading_results": [],
            "chunk_results": [], "alias_hits": [],
            "relevant_chunks": [], "results": [], "top3": [],
            "best_candidate": None, "raw_results": [],
            "query_scope": "specific", "coverage": None,
            "global_chunk_results": [],
            "search_errors": search_errors or [], "timings": timings or {},
        }

    @staticmethod
    def _unique(*groups):
        seen, out = set(), []
        for group in groups:
            for item in group:
                key = (item.get("type"), item.get("id"))
                if key not in seen:
                    seen.add(key)
                    out.append(item)
        return out

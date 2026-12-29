"""Serialize RetrievalPipeline results as compact, traceable JSON for the LLM."""

import json
from typing import Any


def _as_list(value):
    """Accept a flat list or Chroma's one-query nested-list format."""
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        value = list(value)
        if value and isinstance(value[0], (list, tuple)):
            return list(value[0])
        return value
    return []


def _page_value(metadata):
    metadata = metadata or {}
    page_start = metadata.get("page_start", metadata.get("page"))
    page_end = metadata.get("page_end")
    if page_start is None:
        return None
    if page_end is not None and str(page_start) != str(page_end):
        return f"{page_start}-{page_end}"
    return page_start


def _json_safe(value):
    """Convert common non-JSON metadata values into serializable values."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(v) for v in value]
    return str(value)


def _result_metadata(retrieval_result, context_meta, query_scope):
    scope_info = retrieval_result.get("scope_info") or {}
    coverage = retrieval_result.get("coverage") or context_meta.get("coverage")

    # Selected headings is the important replacement for a single resolved
    # heading on global/multi-entity results.
    selected_headings = (
        context_meta.get("selected_headings")
        or retrieval_result.get("selected_headings")
        or []
    )

    payload = {
        "query_scope": query_scope,
        "resolved_heading": (
            context_meta.get("heading")
            if query_scope == "specific" else None
        ),
        "selected_headings": selected_headings,
    }
    # Carry the evidence-qualified uncertain state through to the prompt.
    # It is a routing hint only; per-chunk content remains the factual evidence.
    if context_meta.get("domain_uncertain_with_heading_evidence"):
        payload["domain_uncertain_with_heading_evidence"] = True
    if context_meta.get("uncertain_intent"):
        payload["uncertain_intent"] = True

    if scope_info:
        # Whitelist: plan lengkap dari pipeline (ranking heading, ambang, katalog) hanya
        # menambah token dan bukan bukti faktual untuk LLM.
        payload["scope_info"] = {
            key: scope_info[key]
            for key in ("query_scope", "resolution_reason", "required_facets", "explicit_heading_ids")
            if scope_info.get(key) not in (None, "", [])
        }
    if coverage is not None:
        payload["coverage"] = coverage
        if isinstance(coverage, dict) and "match_set_complete" in coverage:
            # True hanya berarti hasil kandidat tidak terpotong oleh batas
            # jumlah konteks pada pipeline; bukan bukti bahwa ekstraksi atau
            # isi dokumen sumber bebas dari kesalahan.
            payload["completeness"] = (
                "not_truncated_by_context_limit"
                if coverage.get("match_set_complete") is True
                else "not_guaranteed"
            )

    return _json_safe(payload)


def format_context(retrieval_result):
    """Format new RetrievalPipeline results or legacy Chroma results as JSON.

    Important behaviour:
    - `specific` results can be restricted to their resolved heading.
    - `global`, `hybrid`, and `multi_entity` results must retain chunks from
      every heading selected by RetrievalPipeline.
    - Heading/subheading provenance is kept per chunk so the LLM can avoid
      mixing facts from different services.
    - Retrieval coverage is passed through so the LLM does not claim a list
      is exhaustive when the pipeline cannot guarantee completeness.
    """
    if not retrieval_result:
        return json.dumps(
            {
                "found": False,
                "query_scope": "unknown",
                "contexts": [],
                "message": "Tidak ada informasi yang relevan.",
            },
            ensure_ascii=False,
            separators=(",", ":"),
        )

    # New RetrievalPipeline result shape.
    if "found" in retrieval_result or "chunk_results" in retrieval_result:
        context_meta = retrieval_result.get("context") or {}
        query_scope = (
            retrieval_result.get("query_scope")
            or context_meta.get("query_scope")
            or "specific"
        )

        metadata_payload = _result_metadata(
            retrieval_result, context_meta, query_scope
        )

        if not retrieval_result.get("found", False):
            payload = {
                "found": False,
                **metadata_payload,
                "contexts": [],
                "message": (
                    "Tidak ada informasi yang relevan ditemukan dalam "
                    "basis pengetahuan."
                ),
            }
            return json.dumps(
                _json_safe(payload), ensure_ascii=False, separators=(",", ":")
            )

        chunks = retrieval_result.get("relevant_chunks")
        # Keep the old safety behaviour: do not fall back to raw candidates if
        # the pipeline explicitly returned an empty relevant_chunks list.
        if chunks is None:
            chunks = retrieval_result.get("chunk_results") or []

        # Only apply the single-heading restriction to the legacy specific
        # route. Global/multi-entity results intentionally have no single
        # resolved heading and must never be collapsed to one heading here.
        resolved_heading_id = context_meta.get("heading_id")
        # Chunk "global_rescue" sengaja berasal dari heading lain (mis. FAQ) karena jawabannya
        # sering di sana; jangan dibuang di sini, hanya chunk non-rescue yang difilter.
        if query_scope == "specific" and resolved_heading_id:
            chunks = [
                item for item in chunks
                if str(item.get("heading_id")) == str(resolved_heading_id)
                or item.get("selection_role") == "global_rescue"
                or item.get("type") == "heading_catalog"
            ]

        normalized = []
        for item in chunks:
            item = item or {}
            content = item.get("content") or item.get("document")
            if not content:
                continue

            # Do not inherit one global heading for every chunk. Each global
            # context must carry its own heading/subheading provenance.
            heading = item.get("heading")
            heading_id = item.get("heading_id")
            subheading = item.get("subheading")
            subheading_id = item.get("subheading_id")

            if query_scope == "specific":
                heading = heading or context_meta.get("heading")
                heading_id = heading_id or resolved_heading_id

            entry = {
                "heading": heading,
                "heading_id": heading_id,
                "subheading": subheading,
                "subheading_id": subheading_id,
                "category": item.get("category"),
                "source": item.get("document") or item.get("source"),
                "page": _page_value(item),
                "content": content,
            }

            # Preserve useful retrieval annotations for constrained/global
            # results. Similarity scores are deliberately omitted from the
            # language context because they are not factual evidence.
            if item.get("selection_role") == "global_rescue":
                entry["match_type"] = "related_other_heading"
            if item.get("match_type"):
                entry["match_type"] = item["match_type"]
            if item.get("matched_amount_idr") is not None:
                entry["matched_amount_idr"] = item["matched_amount_idr"]

            normalized.append({
                key: value for key, value in entry.items()
                if value not in (None, "", [])
            })

        payload = {
            "found": bool(normalized),
            **metadata_payload,
            "contexts": normalized,
        }
        if not normalized:
            payload["message"] = (
                "Tidak ada informasi yang relevan ditemukan dalam "
                "basis pengetahuan."
            )

        return json.dumps(
            _json_safe(payload), ensure_ascii=False, separators=(",", ":")
        )

    # Legacy Chroma result shape.
    documents = _as_list(retrieval_result.get("documents"))
    metadatas = _as_list(retrieval_result.get("metadatas"))
    distances = _as_list(retrieval_result.get("distances"))
    contexts = []

    for i, doc in enumerate(documents):
        meta = metadatas[i] or {} if i < len(metadatas) else {}
        score = None
        if i < len(distances):
            try:
                score = 1.0 - float(distances[i])
            except (TypeError, ValueError):
                pass

        row = {
            "heading": meta.get("heading"),
            "heading_id": meta.get("heading_id"),
            "subheading": meta.get("subheading"),
            "subheading_id": meta.get("subheading_id"),
            "category": meta.get("category"),
            "source": meta.get("document") or meta.get("source"),
            "page": _page_value(meta),
            "similarity_score": score,
            "content": doc,
        }
        contexts.append({k: v for k, v in row.items() if v is not None and v != ""})

    return json.dumps(
        {
            "found": bool(contexts),
            "query_scope": "legacy",
            "resolved_heading": None,
            "selected_headings": [],
            "contexts": contexts,
        },
        ensure_ascii=False,
        separators=(",", ":"),
    )
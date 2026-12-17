from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import traceback
from typing import Any


DEFAULT_QUESTION = "apa saja layanan yang ada di kantor imigrasi"


def print_separator(title: str) -> None:
    print("\n" + "=" * 92)
    print(title)
    print("=" * 92)


def clip(value: Any, limit: int = 180) -> str:
    text = " ".join(str(value or "").split())
    return text if len(text) <= limit else text[:limit] + "..."


def fmt(value: Any, digits: int = 6) -> str:
    if value is None:
        return "-"
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def safe_count(collection, label: str) -> str:
    try:
        return str(collection.count())
    except Exception as exc:  # pragma: no cover - depends on live ChromaDB
        return f"ERROR: {type(exc).__name__}: {exc}"


def print_entity_matches(understanding, query_embedding, limit: int = 12) -> None:
    """Tampilkan kecocokan heading/alias sebelum keputusan scope."""
    print_separator("TOP HEADING / ALIAS MATCHES — BEFORE SCOPE DECISION")
    records = understanding._records.get("entity", [])
    best_by_heading = {}
    for record in records:
        score = understanding.cosine_similarity(
            query_embedding, record.get("embedding")
        )
        if score is None:
            continue
        heading_id = record.get("heading_id")
        current = best_by_heading.get(heading_id)
        if current is None or score > current["similarity"]:
            best_by_heading[heading_id] = {
                "heading_id": heading_id,
                "heading": record.get("name"),
                "matched_text": record.get("matched_text"),
                "matched_by": record.get("record_type"),
                "similarity": score,
            }
    rows = sorted(
        best_by_heading.values(), key=lambda row: row["similarity"], reverse=True
    )[:limit]
    if not rows:
        print("Tidak ada record heading/alias yang dapat dibandingkan.")
        return
    for index, row in enumerate(rows, start=1):
        print(
            f"{index:>2}. similarity={fmt(row['similarity'], 5)} "
            f"| type={row['matched_by']} | heading_id={row['heading_id']}"
        )
        print(f"    heading      : {clip(row['heading'], 100)}")
        print(f"    matched text : {clip(row['matched_text'], 150)}")


def print_facet_matches(
    understanding, query_embedding, allowed_heading_ids=None, limit: int = 15
) -> None:
    """Tampilkan kecocokan subheading sebelum threshold/filter."""
    print_separator("TOP SUBHEADING / FACET MATCHES — BEFORE SCOPE FILTER")
    allowed = set(allowed_heading_ids or [])
    rows_by_key = {}
    for record in understanding._records.get("facet", []):
        if allowed and record.get("heading_id") not in allowed:
            continue
        score = understanding.cosine_similarity(
            query_embedding, record.get("embedding")
        )
        if score is None:
            continue
        key = (record.get("heading_id"), record.get("subheading_id"))
        current = rows_by_key.get(key)
        if current is None or score > current["similarity"]:
            rows_by_key[key] = {
                "heading_id": record.get("heading_id"),
                "subheading_id": record.get("subheading_id"),
                "facet": record.get("name"),
                "similarity": score,
            }
    rows = sorted(
        rows_by_key.values(), key=lambda row: row["similarity"], reverse=True
    )[:limit]
    if not rows:
        print("Tidak ada subheading yang dapat dibandingkan pada heading terpilih.")
        return
    for index, row in enumerate(rows, start=1):
        print(
            f"{index:>2}. similarity={fmt(row['similarity'], 5)} "
            f"| heading_id={row['heading_id']} "
            f"| subheading_id={row['subheading_id']}"
        )
        print(f"    facet        : {clip(row['facet'], 130)}")


def print_heading_ranking(plan: dict) -> None:
    print_separator("HEADING RANKING — RRF 3 CHANNELS")
    rows = plan.get("heading_ranking") or []
    if not rows:
        print("Tidak ada ranking heading dalam query plan.")
        return
    for index, row in enumerate(rows, start=1):
        print(
            f"{index:>2}. RRF={fmt(row.get('rrf_score'), 6)} "
            f"| cosine={fmt(row.get('similarity'), 5)} "
            f"| name_cosine={fmt(row.get('name_similarity'), 5)} "
            f"| agreeing_channels={row.get('agreeing_channels')}"
        )
        print(
            f"    heading={clip(row.get('heading'), 100)} "
            f"| heading_id={row.get('heading_id')}"
        )
        print(
            f"    channel_ranks={row.get('channel_ranks')} "
            f"| matched_by={row.get('matched_by')}"
        )


def print_chunk_list(title: str, items: list[dict], limit: int = 12) -> None:
    print_separator(title)
    if not items:
        print("Tidak ada chunk.")
        return
    for index, item in enumerate(items[:limit], start=1):
        print(
            f"{index:>2}. cosine_score={fmt(item.get('score'), 5)} "
            f"| distance={fmt(item.get('distance'), 5)} "
            f"| retrieval_rank={item.get('retrieval_rank', '-')} "
            f"| role={item.get('selection_role', item.get('type', '-'))}"
        )
        rerank_score = item.get("local_rerank_score")
        rerank_position = item.get("local_rerank_position")
        if rerank_score is not None or rerank_position is not None:
            print(
                f"    rerank_score={fmt(rerank_score, 5)} "
                f"| rerank_position={rerank_position}"
            )
        print(f"    id           : {item.get('id')}")
        print(f"    heading      : {clip(item.get('heading'), 110)}")
        print(f"    heading_id   : {item.get('heading_id')}")
        print(f"    subheading   : {clip(item.get('subheading'), 110)}")
        print(f"    subheading_id: {item.get('subheading_id')}")
        if item.get("type") == "heading_catalog":
            print(f"    heading_count: {item.get('heading_count')}")
        print(f"    content      : {clip(item.get('content'), 340)}")


def print_plan(plan: dict, result: dict) -> None:
    print_separator("SEMANTIC QUERY UNDERSTANDING — QUERY PLAN")
    print(f"Predicted scope     : {result.get('query_scope')}")
    print(f"Resolution reason   : {plan.get('resolution_reason')}")
    print(f"Predicted intent    : {plan.get('predicted_intent')}")
    print(f"Intent similarity   : {fmt(plan.get('intent_similarity'), 5)}")
    print(f"Intent margin       : {fmt(plan.get('intent_margin'), 5)}")
    print(f"Intent uncertain    : {plan.get('uncertain_intent')}")
    print(f"Uncertainty reasons : {plan.get('uncertainty_reasons')}")
    print(f"Scope warning       : {plan.get('scope_warning')}")
    print(f"Thresholds          : {plan.get('thresholds')}")

    print_separator("INTENT SIMILARITY SCORES")
    intent_scores = plan.get("intent_scores") or {}
    if not intent_scores:
        print("Skor intent tidak tersedia.")
    else:
        for intent, score in sorted(
            intent_scores.items(),
            key=lambda pair: pair[1]
            if pair[1] is not None
            else float("-inf"),
            reverse=True,
        ):
            print(f"{intent:<14} : {fmt(score, 6)}")

    print_heading_ranking(plan)

    print_separator("SELECTED ENTITIES / SERVICES")
    entities = plan.get("entities") or []
    if not entities:
        print("Tidak ada heading layanan yang dikonfirmasi.")
    for index, entity in enumerate(entities, start=1):
        print(
            f"{index}. {entity.get('heading')} | id={entity.get('heading_id')} "
            f"| similarity={fmt(entity.get('similarity'), 5)} "
            f"| matched_by={entity.get('matched_by')} "
            f"| agreeing_channels={entity.get('agreeing_channels')}"
        )

    print_separator("SELECTED FACETS / SUBHEADINGS")
    facets = plan.get("facets") or []
    if not facets:
        print("Tidak ada subheading yang dipilih.")
    for index, facet in enumerate(facets, start=1):
        print(
            f"{index}. {facet.get('facet')} "
            f"| heading_id={facet.get('heading_id')} "
            f"| subheading_id={facet.get('subheading_id')} "
            f"| similarity={fmt(facet.get('similarity'), 5)}"
        )


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Diagnostic runner satu pertanyaan untuk Retrieval V2 Fixed. "
            "Script ini mengikuti interface RetrievalPipeline pada paket terbaru."
        )
    )
    parser.add_argument(
        "question", nargs="*", help="Pertanyaan yang diuji. Gunakan tanda kutip."
    )
    parser.add_argument("--top-k", type=int, default=12)
    parser.add_argument(
        "--no-rerank",
        action="store_true",
        help="Nonaktifkan reranker melalui RETRIEVAL_RERANK=none sebelum pipeline di-import.",
    )
    parser.add_argument(
        "--show-probe",
        type=int,
        default=12,
        help="Jumlah kandidat probe global yang ditampilkan (default: 12).",
    )
    parser.add_argument(
        "--traceback",
        action="store_true",
        help="Tampilkan traceback lengkap saat terjadi error.",
    )
    parser.add_argument(
        "--show-vector-norm",
        action="store_true",
        help="Tampilkan norm embedding query (vektor lengkap tidak dicetak).",
    )
    args = parser.parse_args()

    if args.top_k < 1:
        parser.error("--top-k harus minimal 1")
    if args.show_probe < 0:
        parser.error("--show-probe tidak boleh negatif")

    question = " ".join(args.question).strip() or DEFAULT_QUESTION

    # Harus diset SEBELUM retrieval_pipeline di-import karena RERANK_MODE
    # dibaca sebagai konstanta modul saat import.
    if args.no_rerank:
        os.environ["RETRIEVAL_RERANK"] = "none"

    try:
        from database.chroma_db import heading_collection, chunk_collection
        import retrival.retrieval_pipeline as pipeline_module
        from retrival.retrieval_pipeline import RetrievalPipeline
    except Exception as exc:
        print(f"[IMPORT ERROR] {type(exc).__name__}: {exc}")
        print("Jalankan script dari root project KanimChat dan pastikan dependensi tersedia.")
        if args.traceback:
            traceback.print_exc()
        return 2

    print_separator("RETRIEVAL V2 FIXED — SINGLE QUESTION DIAGNOSTIC")
    print(f"Question          : {question}")
    print(f"Requested top-k   : {args.top_k}")
    print(f"Reranker mode     : {pipeline_module.RERANK_MODE}")
    print(f"Heading records   : {safe_count(heading_collection, 'heading')}")
    print(f"Chunk records     : {safe_count(chunk_collection, 'chunk')}")

    try:
        pipeline = RetrievalPipeline(
            heading_collection=heading_collection,
            chunk_collection=chunk_collection,
            top_k=args.top_k,
        )
    except Exception as exc:
        print(f"[PIPELINE INIT ERROR] {type(exc).__name__}: {exc}")
        if args.traceback:
            traceback.print_exc()
        return 3

    # Instrument embedding calls without changing the retrieval algorithm.
    original_embedding_fn = pipeline.embedding_fn
    embedding_events: list[dict] = []
    captured_query_embedding = {"value": None}
    query_embedding_seen = {"value": False}

    def traced_embedding(text: str):
        started = time.perf_counter()
        vector = original_embedding_fn(text)
        elapsed = time.perf_counter() - started
        is_query = text == question and not query_embedding_seen["value"]
        if is_query:
            query_embedding_seen["value"] = True
            captured_query_embedding["value"] = vector
            label = "USER_QUERY"
        else:
            label = "INTENT_REFERENCE"
        embedding_events.append(
            {
                "label": label,
                "text": text,
                "seconds": elapsed,
                "dimension": len(vector) if vector is not None else None,
                "success": vector is not None,
            }
        )
        return vector

    pipeline.embedding_fn = traced_embedding
    pipeline.understanding.embedding_fn = traced_embedding

    # Capture the exact global probe used by the pipeline (no extra Chroma query).
    original_probe = pipeline.retriever.probe
    captured_probe = {"rows": []}

    def traced_probe(query_embedding):
        rows = original_probe(query_embedding)
        captured_probe["rows"] = rows
        return rows

    pipeline.retriever.probe = traced_probe

    # Compatible with Retrieval_V2_Fixed: normalizer_fn is the public callable;
    # this version intentionally does not expose the old pipeline._normalize().
    print_separator("QUERY PREPARATION")
    print(f"Original question  : {question}")
    try:
        normalized = pipeline.normalizer_fn(question)
        print(f"Normalized query   : {normalized}")
        print("Embedding input    : original question (pipeline.retrieve embeds question as received)")
    except Exception as exc:
        print(f"[NORMALIZATION ERROR] {type(exc).__name__}: {exc}")
        if args.traceback:
            traceback.print_exc()
        return 4

    started = time.perf_counter()
    try:
        result = pipeline.retrieve(question, top_k=args.top_k)
    except Exception as exc:
        print(f"[RETRIEVE ERROR] {type(exc).__name__}: {exc}")
        if args.traceback:
            traceback.print_exc()
        return 5
    wall_time = time.perf_counter() - started

    query_embedding = captured_query_embedding["value"]
    print_separator("EMBEDDING CALLS")
    if not embedding_events:
        print("Tidak ada pemanggilan embedding yang tertangkap.")
    for index, event in enumerate(embedding_events, start=1):
        print(
            f"{index}. {event['label']} | success={event['success']} "
            f"| dimension={event['dimension']} | time={event['seconds']:.3f}s"
        )
        if event["label"] == "INTENT_REFERENCE":
            print(f"   reference: {clip(event['text'], 220)}")
    if query_embedding is not None:
        print(f"Query embedding dimension: {len(query_embedding)}")
        if args.show_vector_norm:
            norm = math.sqrt(sum(float(value) ** 2 for value in query_embedding))
            print(f"Query embedding L2 norm  : {norm:.6f}")
    else:
        print("Query embedding: FAILED / None")

    plan = result.get("query_plan") or {}
    print_plan(plan, result)

    if query_embedding is not None:
        print_entity_matches(pipeline.understanding, query_embedding)
        print_facet_matches(
            pipeline.understanding,
            query_embedding,
            allowed_heading_ids=plan.get("entity_ids") or [],
        )

    print_chunk_list(
        "GLOBAL PROBE — TOP CHUNKS BEFORE SCOPE SELECTION",
        captured_probe["rows"],
        limit=args.show_probe,
    )

    candidates = result.get("raw_results") or []
    relevant = result.get("relevant_chunks") or []
    print_chunk_list(
        "RAW RETRIEVAL CANDIDATES — BEFORE RERANK",
        candidates,
        limit=max(args.top_k * 2, args.show_probe),
    )
    print_chunk_list(
        "FINAL RETRIEVED CONTEXTS / RAGAS",
        relevant,
        limit=args.top_k,
    )

    print_separator("FINAL RETRIEVED CONTEXT SUMMARY")
    total_chars = 0
    for index, item in enumerate(relevant, start=1):
        content = str(item.get("content") or "")
        total_chars += len(content)
        print(
            f"{index}. type={item.get('type', 'chunk')} "
            f"| {clip(item.get('heading'), 55)} "
            f"| {clip(item.get('subheading'), 55)} "
            f"| chunk_id={item.get('id')} | chars={len(content)}"
        )
    print(f"Total contexts={len(relevant)} | total characters={total_chars}")

    best = result.get("best_candidate")
    print_separator("BEST CANDIDATE")
    if best:
        print(f"ID         : {best.get('id')}")
        print(f"Type       : {best.get('type', 'chunk')}")
        print(f"Score      : {fmt(best.get('score'), 6)}")
        print(f"Rerank     : {fmt(best.get('local_rerank_score'), 6)}")
        print(f"Heading    : {best.get('heading')}")
        print(f"Subheading : {best.get('subheading')}")
        print(f"Content    : {clip(best.get('content'), 600)}")
    else:
        print("Tidak ada best candidate.")

    print_separator("RERANK DIAGNOSTICS")
    print(json.dumps(result.get("rerank_diagnostics") or {}, ensure_ascii=False, indent=2))
    print("\nLOCAL RERANK DIAGNOSTICS")
    print(json.dumps(result.get("local_rerank_diagnostics") or {}, ensure_ascii=False, indent=2))

    print_separator("CANDIDATE DIAGNOSTICS")
    diagnostics = result.get("candidate_diagnostics") or {}
    print(json.dumps(diagnostics, ensure_ascii=False, indent=2))

    print_separator("FINAL STATUS & TIMINGS")
    print(f"Found             : {result.get('found')}")
    print(f"Status            : {result.get('status')}")
    print(f"Domain relevant   : {result.get('domain_relevant')}")
    print(f"Retrieval found   : {result.get('retrieval_found')}")
    print(f"Search errors     : {result.get('search_errors')}")
    for name, seconds in (result.get("timings") or {}).items():
        print(f"{name:<22}: {float(seconds):.3f}s")
    print(f"Total wall time      : {wall_time:.3f}s")

    print_separator("END — ONE QUESTION TEST")
    print("Simpan/copy output ini untuk audit query ini sebelum lanjut ke pertanyaan berikutnya.")
    return 0 if result.get("status") in {"found", "not_found"} else 6


if __name__ == "__main__":
    raise SystemExit(main())

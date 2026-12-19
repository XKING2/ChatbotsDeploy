from __future__ import annotations

import argparse
import json
import math
import os
import time
import traceback
from typing import Any


DEFAULT_QUESTION = "apa saja layanan yang ada di kantor imigrasi"


def print_separator(title: str) -> None:
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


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
    except Exception as exc:  # pragma: no cover - depends on live SQLite/ChromaDB
        return f"ERROR: {type(exc).__name__}: {exc}"


def chunk_items(items: list[dict] | None) -> list[dict]:
    return [
        item for item in (items or [])
        if isinstance(item, dict) and item.get("type") == "chunk"
    ]


def print_retrieval_summary(question: str, result: dict, wall_time: float) -> None:
    """Cetak hasil utama retrieval dalam tiga blok yang mudah dibaca."""
    plan = result.get("query_plan") or {}
    diagnostics = result.get("candidate_diagnostics") or {}
    status = str(result.get("status") or "unknown").lower()
    ranking = plan.get("heading_ranking") or []
    entities = plan.get("entities") or []
    is_out_of_domain = (
        status == "out_of_domain"
        or str(plan.get("domain_status") or "").upper() == "OUT_OF_DOMAIN"
        or bool(diagnostics.get("domain_rejection_reason"))
    )

    print_separator("RETRIEVAL TEST RESULT")
    print(f"Query                : {question}")

    print("\nHEADING SEMANTIC SEARCH")
    print("-" * 56)
    print("Top Heading Candidate  :")
    if ranking:
        for index, row in enumerate(ranking[:3], start=1):
            score = row.get("raw_name_similarity")
            if score is None:
                score = row.get("name_similarity")
            if score is None:
                score = row.get("similarity")
            print(
                f"{index}. {clip(row.get('heading') or row.get('heading_id'), 58)}"
                f" | cosine={fmt(score, 5)}"
            )
    elif plan.get("top_heading"):
        print(
            f"1. {clip(plan.get('top_heading'), 58)}"
            f" | cosine={fmt(plan.get('top_heading_similarity'), 5)}"
        )
    else:
        print("Tidak ada kandidat Heading.")

    print("\nHEADING VALIDATION")
    print("-" * 56)
    if is_out_of_domain:
        selected_heading = "NONE"
        validation = "REJECTED"
        domain_relevance = "OUT-OF-DOMAIN"
    elif entities:
        selected_heading = " | ".join(
            str(item.get("heading") or item.get("heading_id") or "-")
            for item in entities
        )
        validation = "CONFIRMED"
        domain_relevance = "IN-DOMAIN"
    else:
        selected_heading = "NONE"
        validation = "NOT CONFIRMED"
        domain_relevance = (
            "IN-DOMAIN"
            if result.get("domain_relevant") is True
            else "NOT CONFIRMED"
        )

    print(f"Selected Heading     : {selected_heading}")
    print(f"Validation           : {validation}")
    print(f"Domain Relevance     : {domain_relevance}")
    domain_result = plan.get("domain_relevance") or diagnostics.get("domain_relevance") or {}
    if domain_result:
        print(f"Domain Gate Status   : {domain_result.get('status', '-')}")
        print(f"Immigration Score    : {fmt(domain_result.get('domain_score'), 5)}")
        print(f"Non-Immigration Score: {fmt(domain_result.get('out_domain_score'), 5)}")
        print(f"Domain Margin        : {fmt(domain_result.get('domain_margin'), 5)}")

    reason = (
        diagnostics.get("domain_rejection_reason")
        or plan.get("domain_rejection_reason")
        or plan.get("resolution_reason_label")
        or plan.get("resolution_reason")
    )
    if reason:
        print(f"Validation Reason    : {reason}")

    print("\nCHUNK SEMANTIC SEARCH")
    print("-" * 56)
    scope = result.get("query_scope") or plan.get("query_scope") or "-"
    if is_out_of_domain:
        previous_scope = plan.get("resolved_scope_before_domain_gate")
        if previous_scope:
            scope = f"OUT_OF_DOMAIN (candidate scope: {previous_scope})"
        else:
            scope = "OUT_OF_DOMAIN"

    retrieved_count = diagnostics.get("score_filtered_candidate_count")
    if retrieved_count is None:
        retrieved_count = diagnostics.get("semantic_search_candidate_count")
    if retrieved_count is None:
        retrieved_count = diagnostics.get("candidate_count")
    if retrieved_count is None:
        retrieved_count = len(chunk_items(result.get("raw_results")))

    final_context_count = len(chunk_items(result.get("relevant_chunks")))
    if not result.get("relevant_chunks"):
        final_context_count = int(diagnostics.get("final_chunk_count") or 0)

    print(f"Search Scope         : {str(scope).upper()}")
    print(f"Retrieved Chunks     : {retrieved_count}")
    print(f"Final Context        : {final_context_count}")
    print(f"Retrieval Status     : {status.upper()}")
    print(f"Total Time           : {wall_time:.3f}s")


def print_entity_matches(understanding, query_embedding, limit: int = 12) -> None:
    """Tampilkan kecocokan heading/alias berdasarkan cosine sebelum validasi."""
    print_separator("TOP HEADING / ALIAS MATCHES — VERBOSE")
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
    print_separator("TOP SUBHEADING / FACET MATCHES — VERBOSE")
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
    print_separator("HEADING RANKING — RRF 3 CHANNELS — VERBOSE")
    rows = plan.get("heading_ranking") or []
    if not rows:
        print("Tidak ada ranking heading dalam query plan.")
        return
    for index, row in enumerate(rows, start=1):
        print(
            f"{index:>2}. RRF={fmt(row.get('rrf_score'), 6)} "
            f"| cosine={fmt(row.get('similarity'), 5)} "
            f"| qualified_name_cosine={fmt(row.get('name_similarity'), 5)} "
            f"| raw_name_cosine={fmt(row.get('raw_name_similarity'), 5)} "
            f"| agreeing_channels={row.get('agreeing_channels')} "
            f"| confirmed={row.get('heading_confirmed')}"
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
        print(f"    id           : {item.get('id')}")
        print(f"    heading      : {clip(item.get('heading'), 110)}")
        print(f"    heading_id   : {item.get('heading_id')}")
        print(f"    subheading   : {clip(item.get('subheading'), 110)}")
        print(f"    subheading_id: {item.get('subheading_id')}")
        if item.get("type") == "heading_catalog":
            print(f"    heading_count: {item.get('heading_count')}")
        print(f"    content      : {clip(item.get('content'), 340)}")


def print_verbose_diagnostics(
    pipeline,
    result: dict,
    query_embedding,
    embedding_events: list[dict],
    captured_probe: list[dict],
    args,
    wall_time: float,
) -> None:
    """Cetak rincian lama hanya ketika opsi --verbose digunakan."""
    print_separator("VERBOSE RETRIEVAL DIAGNOSTICS")
    print(f"Heading records   : {safe_count(pipeline.heading_collection, 'heading')}")
    print(f"Chunk records     : {safe_count(pipeline.chunk_collection, 'chunk')}")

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
    domain_result = plan.get("domain_relevance") or {}
    print_separator("SEMANTIC DOMAIN GATE")
    if not domain_result:
        print("Domain gate tidak mengembalikan diagnostik.")
    else:
        for key in (
            "status", "domain_score", "out_domain_score", "domain_margin",
            "matched_domain_reference", "matched_out_domain_reference",
            "min_domain_similarity", "min_out_domain_similarity", "min_margin",
            "source", "error", "cache",
        ):
            if key in domain_result:
                print(f"{key:<28}: {domain_result.get(key)}")

    print_heading_ranking(plan)
    print_separator("SEMANTIC QUERY UNDERSTANDING — QUERY PLAN")
    print(f"Predicted scope     : {result.get('query_scope')}")
    print(f"Resolution reason   : {plan.get('resolution_reason')}")
    print(f"Predicted intent    : {plan.get('predicted_intent')}")
    print(f"Intent similarity   : {fmt(plan.get('intent_similarity'), 5)}")
    print(f"Intent margin       : {fmt(plan.get('intent_margin'), 5)}")
    print(f"Intent uncertain    : {plan.get('uncertain_intent')}")
    print(f"Uncertainty reasons : {plan.get('uncertainty_reasons')}")
    print(f"Thresholds          : {plan.get('thresholds')}")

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

    if query_embedding is not None and str(plan.get("domain_status") or "").upper() != "OUT_OF_DOMAIN":
        print_entity_matches(pipeline.understanding, query_embedding)
        print_facet_matches(
            pipeline.understanding,
            query_embedding,
            allowed_heading_ids=plan.get("entity_ids") or [],
        )
    elif str(plan.get("domain_status") or "").upper() == "OUT_OF_DOMAIN":
        print_separator("HEADING / ALIAS DETAIL — SKIPPED")
        print("Pencocokan Heading dan Alias dilewati karena domain gate menetapkan OUT_OF_DOMAIN.")

    print_chunk_list(
        "GLOBAL PROBE — TOP CHUNKS BEFORE SCOPE SELECTION",
        captured_probe,
        limit=args.show_probe,
    )
    print_chunk_list(
        "SEMANTIC CANDIDATES — AFTER SCORE THRESHOLD",
        result.get("audit_candidates") or result.get("raw_results") or [],
        limit=max(args.top_k * 2, args.show_probe),
    )
    print_chunk_list(
        "FINAL RETRIEVED CONTEXTS / RAGAS",
        result.get("relevant_chunks") or [],
        limit=args.top_k,
    )

    print_separator("SCORE THRESHOLD DIAGNOSTICS")
    diagnostics = result.get("candidate_diagnostics") or {}
    print(f"Minimum score threshold : {fmt(diagnostics.get('min_score_threshold'), 5)}")
    print(f"Best global probe score : {fmt(diagnostics.get('best_probe_score'), 5)}")
    print(f"Chunks after filtering  : {diagnostics.get('score_filtered_candidate_count', '-')}")
    print(json.dumps(diagnostics, ensure_ascii=False, indent=2))

    print_separator("FINAL STATUS & TIMINGS")
    print(f"Found             : {result.get('found')}")
    print(f"Status            : {result.get('status')}")
    print(f"Domain relevant   : {result.get('domain_relevant')}")
    print(f"Retrieval found   : {result.get('retrieval_found')}")
    print(f"Search errors     : {result.get('search_errors')}")
    for name, seconds in (result.get("timings") or {}).items():
        print(f"{name:<28}: {float(seconds):.3f}s")
    print(f"Total wall time      : {wall_time:.3f}s")


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Diagnostic runner satu pertanyaan untuk Retrieval V2. "
            "Output utama ringkas; gunakan --verbose untuk detail audit."
        )
    )
    parser.add_argument(
        "question", nargs="*", help="Pertanyaan yang diuji. Gunakan tanda kutip."
    )
    parser.add_argument("--top-k", type=int, default=12)
    parser.add_argument(
        "--show-probe",
        type=int,
        default=12,
        help="Jumlah kandidat probe global yang ditampilkan saat --verbose.",
    )
    parser.add_argument(
        "--traceback",
        action="store_true",
        help="Tampilkan traceback lengkap saat terjadi error.",
    )
    parser.add_argument(
        "--show-vector-norm",
        action="store_true",
        help="Tampilkan norm embedding query (vektor lengkap tidak dicetak); gunakan dengan --verbose.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Tampilkan seluruh diagnostik teknis retrieval setelah ringkasan utama.",
    )
    args = parser.parse_args()

    if args.top_k < 1:
        parser.error("--top-k harus minimal 1")
    if args.show_probe < 0:
        parser.error("--show-probe tidak boleh negatif")

    question = " ".join(args.question).strip() or DEFAULT_QUESTION

    try:
        from retrival.retrieval_pipeline import RetrievalPipeline
    except Exception as exc:
        print(f"[IMPORT ERROR] {type(exc).__name__}: {exc}")
        print("Jalankan script dari root project KanimChat dan pastikan dependensi tersedia.")
        if args.traceback:
            traceback.print_exc()
        return 2

    try:
        pipeline = RetrievalPipeline(top_k=args.top_k, storage_backend="sqlite")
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

    # Capture the exact global probe used by the pipeline (no extra database query).
    original_probe = pipeline.retriever.probe
    captured_probe = {"rows": []}

    def traced_probe(query_embedding):
        rows = original_probe(query_embedding)
        captured_probe["rows"] = rows
        return rows

    pipeline.retriever.probe = traced_probe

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
    print_retrieval_summary(question, result, wall_time)

    if args.verbose:
        print_verbose_diagnostics(
            pipeline=pipeline,
            result=result,
            query_embedding=query_embedding,
            embedding_events=embedding_events,
            captured_probe=captured_probe["rows"],
            args=args,
            wall_time=wall_time,
        )

    print_separator("END — ONE QUESTION TEST")
    if args.verbose:
        print("Output ringkas di atas dapat dipakai untuk laporan; bagian verbose menyimpan detail audit.")
    else:
        print("Gunakan --verbose untuk melihat kandidat, chunk, skor, dan diagnostik lengkap.")
    return 0 if result.get("status") in {"found", "not_found", "out_of_domain", "domain_uncertain"} else 6


if __name__ == "__main__":
    raise SystemExit(main())

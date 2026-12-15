from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd
from dotenv import load_dotenv


# ============================================================
# PATHS + CONFIGURATION
# ============================================================

_DEFAULT_PROJECT_ROOT = (
    Path(__file__).resolve().parents[1]
    if "__file__" in globals()
    else Path.cwd()
)
PROJECT_ROOT = Path(os.getenv("RAGAS_PROJECT_ROOT", str(_DEFAULT_PROJECT_ROOT))).expanduser().resolve()
ENV_FILE = Path(os.getenv("RAGAS_ENV_FILE", str(PROJECT_ROOT / ".env"))).expanduser()
if ENV_FILE.exists():
    load_dotenv(ENV_FILE, override=False)
else:
    load_dotenv(override=False)

# Re-read project root after .env loading only when the environment supplied it.
PROJECT_ROOT = Path(os.getenv("RAGAS_PROJECT_ROOT", str(PROJECT_ROOT))).expanduser().resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

EXCEL_DIR = PROJECT_ROOT / "data" / "Excel"
INPUT_FILE = Path(os.getenv("RAGAS_SOURCE_DATASET", str(EXCEL_DIR / "Dataset_Ragas_Validz_v2.xlsx"))).expanduser()
OUTPUT_FILE = Path(os.getenv("RAGAS_RETRIEVAL_OUTPUT_XLSX", str(EXCEL_DIR / "ragas_dataset_retrieved_vXI.xlsx"))).expanduser()
JSONL_FILE = Path(os.getenv("RAGAS_RETRIEVAL_OUTPUT_JSONL", str(EXCEL_DIR / "ragas_dataset_retrieved_vXI.jsonl"))).expanduser()
CHECKPOINT_FILE = Path(os.getenv("RAGAS_RETRIEVAL_CHECKPOINT", str(EXCEL_DIR / "ragas_dataset_retrieval_checkpoint_vXI.xlsx"))).expanduser()

INPUT_SHEETS = {
    "Indonesia": "Indonesian",
    "English": "English",
    "Chinese": "Chinese",
    "Japanese": "Japanese",
    "Russian": "Russian",
}
LANGUAGE_PREFIXES = {
    "Indonesian": "IDN",
    "English": "ENG",
    "Chinese": "CHN",
    "Japanese": "JPN",
    "Russian": "RUS",
}

MAX_CONTEXTS = int(os.getenv("RAGAS_MAX_CONTEXTS", "10"))
DELAY_SECONDS = float(os.getenv("RAGAS_RETRIEVAL_DELAY_SECONDS", "0.2"))
CHECKPOINT_EVERY = max(1, int(os.getenv("RAGAS_CHECKPOINT_EVERY", "5")))
CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
WHITESPACE = re.compile(r"\s+")
RETRYABLE_STATUSES = {"exception", "embedding_failed", "search_error", "partial_search_error"}

if MAX_CONTEXTS < 1 or MAX_CONTEXTS > 50:
    raise ValueError("RAGAS_MAX_CONTEXTS harus antara 1 dan 50.")


# ============================================================
# UTILITIES
# ============================================================

def clean_text(value: Any) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    return str(value).strip()


def question_hash(question: str) -> str:
    normalized = WHITESPACE.sub(" ", clean_text(question)).casefold()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def canonical_question_id(question_id: str, language: str) -> str:
    """Keep the full language-prefixed ID.

    Numeric suffixes are row ordinals, not proof that questions in different
    languages are translations of one another. Therefore IDN-001 and ENG-001
    must not be collapsed into the same canonical question ID.
    """
    return clean_text(question_id)


def parse_json_list(value: Any) -> list:
    if isinstance(value, list):
        return value
    raw = clean_text(value)
    if not raw:
        return []
    try:
        parsed = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return []
    return parsed if isinstance(parsed, list) else []


def numeric_or_none(value: Any):
    try:
        if value is None or value == "":
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _metadata_from_context(text: str, key: str) -> str:
    match = re.search(rf"^{re.escape(key)}:\s*(.+)$", text, flags=re.MULTILINE)
    return match.group(1).strip() if match else ""


def is_retryable_status(status: str) -> bool:
    value = clean_text(status).lower()
    return value in RETRYABLE_STATUSES or any(token in value for token in RETRYABLE_STATUSES)


# ============================================================
# LOAD + VALIDATE SOURCE DATASET
# ============================================================

def _normalize_language(value: Any) -> str:
    raw = clean_text(value)
    aliases = {
        "indonesia": "Indonesian",
        "indonesian": "Indonesian",
        "english": "English",
        "inggris": "English",
        "chinese": "Chinese",
        "mandarin": "Chinese",
        "cina": "Chinese",
        "japanese": "Japanese",
        "jepang": "Japanese",
        "russian": "Russian",
        "rusia": "Russian",
    }
    normalized = aliases.get(raw.casefold())
    if not normalized:
        raise ValueError(
            f"Bahasa tidak dikenal pada dataset: {raw!r}. "
            f"Nilai yang didukung: {sorted(set(INPUT_SHEETS.values()))}."
        )
    return normalized


def _read_jsonl_dataset(path: Path) -> pd.DataFrame:
    """Read one JSON object per line, preserving the vXI source fields."""
    records = []
    with path.open("r", encoding="utf-8-sig") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            if not raw_line.strip():
                continue
            try:
                item = json.loads(raw_line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"JSONL tidak valid pada baris {line_number}: {exc.msg}."
                ) from exc
            if not isinstance(item, dict):
                raise ValueError(
                    f"Baris JSONL {line_number} harus berupa object JSON, "
                    f"bukan {type(item).__name__}."
                )
            records.append(item)
    if not records:
        raise ValueError(f"Dataset JSONL kosong: {path}")
    return pd.DataFrame(records)


def _read_excel_dataset(path: Path) -> pd.DataFrame:
    """Read either the vXI combined workbook or the legacy per-language workbook."""
    excel = pd.ExcelFile(path)

    # The generated vXI workbook stores the table in one combined sheet.
    # Its column names are on Excel row 4 (zero-based header=3).
    if "Dataset Gabungan vXI" in excel.sheet_names:
        frame = pd.read_excel(excel, sheet_name="Dataset Gabungan vXI", header=3)
        frame.columns = [str(column).strip() for column in frame.columns]
        return frame

    # Backward compatibility: older workbooks use one sheet per language.
    missing_sheets = [sheet for sheet in INPUT_SHEETS if sheet not in excel.sheet_names]
    if missing_sheets:
        raise ValueError(
            f"Sheet bahasa tidak ditemukan: {missing_sheets}. "
            "Untuk workbook vXI gunakan sheet 'Dataset Gabungan vXI', "
            "atau gunakan file JSONL vXI sebagai input."
        )

    frames = []
    for sheet, language in INPUT_SHEETS.items():
        frame = pd.read_excel(excel, sheet_name=sheet)
        frame.columns = [str(column).strip() for column in frame.columns]
        if "language" not in frame.columns:
            frame["language"] = language
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def load_questions() -> pd.DataFrame:
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"File dataset pertanyaan tidak ditemukan: {INPUT_FILE}")

    suffix = INPUT_FILE.suffix.lower()
    if suffix in {".jsonl", ".ndjson"}:
        source = _read_jsonl_dataset(INPUT_FILE)
        print(f"[INFO] Format input terdeteksi: JSONL ({len(source)} record)")
    elif suffix in {".xlsx", ".xlsm", ".xls"}:
        source = _read_excel_dataset(INPUT_FILE)
        print(f"[INFO] Format input terdeteksi: Excel ({len(source)} record sebelum validasi)")
    else:
        raise ValueError(
            f"Format dataset tidak didukung: {INPUT_FILE.suffix}. "
            "Gunakan .jsonl, .ndjson, .xlsx, .xlsm, atau .xls."
        )

    source.columns = [str(column).strip() for column in source.columns]
    if "question" not in source.columns and "user_input" in source.columns:
        source = source.rename(columns={"user_input": "question"})

    required = {"question_id", "topic", "question", "language"}
    missing = required - set(source.columns)
    if missing:
        raise ValueError(
            f"Dataset kehilangan kolom wajib: {sorted(missing)}. "
            f"Kolom yang ditemukan: {list(source.columns)}"
        )

    if "reference" not in source.columns and "ground_truth" not in source.columns:
        raise ValueError(
            "Dataset tidak memiliki kolom reference atau ground_truth. "
            "Reference wajib tersedia; collector tidak membuat reference otomatis."
        )

    prepared_rows = []
    for row_number, (_, source_row) in enumerate(source.iterrows(), start=1):
        qid = clean_text(source_row.get("question_id"))
        topic = clean_text(source_row.get("topic"))
        question = clean_text(source_row.get("question"))
        language = _normalize_language(source_row.get("language"))

        ref_value = clean_text(source_row.get("reference"))
        gt_value = clean_text(source_row.get("ground_truth"))
        if ref_value and gt_value and ref_value != gt_value:
            raise ValueError(
                f"Baris dataset {row_number}: reference dan ground_truth berbeda. "
                "Pilih satu jawaban acuan agar evaluasi tidak ambigu."
            )
        reference = ref_value or gt_value

        if not qid and not topic and not question and not reference:
            continue
        missing_values = [name for name, value in (
            ("question_id", qid), ("topic", topic),
            ("question", question), ("reference", reference),
        ) if not value]
        if missing_values:
            raise ValueError(
                f"Baris dataset {row_number} tidak lengkap: {', '.join(missing_values)}."
            )

        prepared_rows.append({
            "question_id": qid,
            "canonical_question_id": canonical_question_id(qid, language),
            "topic": topic,
            "question": question,
            "reference": reference,
            "language": language,
        })

    if not prepared_rows:
        raise ValueError(f"Tidak ada baris pertanyaan valid pada dataset: {INPUT_FILE}")

    result = pd.DataFrame(prepared_rows)
    duplicated = result.duplicated(subset=["question_id", "language"], keep=False)
    if duplicated.any():
        sample = result.loc[duplicated, ["question_id", "language"]].to_dict("records")[:10]
        raise ValueError(f"question_id duplikat pada bahasa yang sama: {sample}")

    result.insert(0, "row_id", range(1, len(result) + 1))
    result["question_hash"] = result["question"].map(question_hash)
    return result[[
        "row_id", "question_id", "canonical_question_id", "language", "topic",
        "question", "reference", "question_hash",
    ]]


def build_alignment_report(questions: pd.DataFrame) -> pd.DataFrame:
    """Report dataset coverage by language without assuming ordinal IDs are translations."""
    rows = []
    for language, group in questions.groupby("language", dropna=False, sort=False):
        rows.append({
            "language": language,
            "question_count": len(group),
            "unique_question_id_count": int(group["question_id"].nunique()),
            "duplicate_question_id_count": int(group["question_id"].duplicated().sum()),
            "topic_count": int(group["topic"].nunique()),
            "topics_present": " | ".join(sorted(group["topic"].dropna().astype(str).unique())),
            "id_semantics": "ID berurutan per bahasa; bukan pasangan terjemahan lintas bahasa.",
        })
    return pd.DataFrame(rows)


# ============================================================
# PIPELINE SIGNATURE + SAFE CHECKPOINT
# ============================================================

def pipeline_signature() -> str:
    digest = hashlib.sha256()
    own_file = Path(__file__).resolve()
    if own_file.exists():
        digest.update(own_file.read_bytes())

    # Include retrieval implementation, model/config code and active Chroma generation.
    for folder_name in ("retrival", "retrieval", "LLM", "database"):
        folder = PROJECT_ROOT / folder_name
        if folder.exists():
            for path in sorted(folder.rglob("*.py")):
                digest.update(str(path.relative_to(PROJECT_ROOT)).encode("utf-8"))
                digest.update(path.read_bytes())
    for candidate in (PROJECT_ROOT / "config.py", PROJECT_ROOT / "config" / "__init__.py"):
        if candidate.exists():
            digest.update(candidate.read_bytes())

    digest.update(f"max_contexts={MAX_CONTEXTS}".encode("utf-8"))
    for env_key in sorted(os.environ):
        if env_key.startswith(("EMBEDDING_", "RETRIEVAL_", "CHROMA_", "RAG_")) and "API_KEY" not in env_key:
            digest.update(env_key.encode("utf-8"))
            digest.update(os.environ[env_key].encode("utf-8"))
    try:
        from database.chroma_db import get_active_generation
        digest.update(str(get_active_generation()).encode("utf-8"))
    except Exception as exc:
        digest.update(f"generation-unavailable:{type(exc).__name__}".encode("utf-8"))
    return digest.hexdigest()[:20]


def read_evaluation_sheet(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_excel(path, sheet_name="Dataset Evaluasi")
    except Exception as exc:
        print(f"[WARNING] Tidak dapat membaca checkpoint {path.name}: {type(exc).__name__}: {exc}")
        return pd.DataFrame()


def reusable_checkpoint(path: Path, questions: pd.DataFrame, signature: str) -> tuple[pd.DataFrame, set]:
    saved = read_evaluation_sheet(path)
    if saved.empty:
        return pd.DataFrame(), set()

    required = {"question_id", "language", "question_hash", "pipeline_signature", "retrieval_status"}
    if not required <= set(saved.columns):
        print("[INFO] Checkpoint tidak memiliki fingerprint lengkap; retrieval akan diulang.")
        return pd.DataFrame(), set()

    current = {
        (clean_text(row.question_id), clean_text(row.language)): row
        for row in questions.itertuples(index=False)
    }
    keep = []
    for _, old in saved.iterrows():
        key = (clean_text(old.get("question_id")), clean_text(old.get("language")))
        if key not in current:
            continue
        if clean_text(old.get("pipeline_signature")) != signature:
            continue
        if clean_text(old.get("question_hash")) != clean_text(current[key].question_hash):
            continue
        if is_retryable_status(old.get("retrieval_status")):
            continue
        # If context_count > 0 but Excel stores only a preview marker, re-retrieve
        # this row instead of reusing an incomplete checkpoint. The final JSONL
        # always stores the full context strings.
        if int(old.get("context_count", 0) or 0) > 0 and not parse_json_list(old.get("retrieved_contexts")):
            continue
        keep.append(old.to_dict())

    if not keep:
        return pd.DataFrame(), set()

    refreshed = []
    for item in keep:
        key = (clean_text(item["question_id"]), clean_text(item["language"]))
        current_row = current[key]._asdict()
        for field in (
            "row_id", "canonical_question_id", "topic", "question", "reference", "question_hash"
        ):
            item[field] = current_row[field]
        item["_contexts"] = parse_json_list(item.get("retrieved_contexts"))
        refreshed.append(item)

    reused = pd.DataFrame(refreshed)
    done = {(clean_text(row.question_id), clean_text(row.language)) for row in reused.itertuples(index=False)}
    return reused, done


# ============================================================
# LLM RERANK DIAGNOSTICS + CONTEXT EXTRACTION
# ============================================================

def _pipeline_llm_rerank_config(pipeline) -> tuple[bool, int]:
    """Read the actual constants loaded by the RetrievalPipeline module."""
    module = sys.modules.get(type(pipeline).__module__)

    enabled = getattr(module, "LLM_RERANK_ENABLED", None) if module else None
    if enabled is None:
        enabled = os.getenv("RETRIEVAL_LLM_RERANK", "1").strip().lower() in {
            "1", "true", "yes"
        }

    top_n = getattr(module, "LLM_RERANK_TOP_N", None) if module else None
    if top_n is None:
        try:
            top_n = int(os.getenv("RETRIEVAL_LLM_RERANK_TOP_N", "12"))
        except (TypeError, ValueError):
            top_n = 12

    return bool(enabled), max(1, int(top_n))


def _chunk_pre_llm_sort_key(chunk: dict, use_lexical_score: bool):
    """Rebuild the order immediately before LLM reranking.

    RetrievalPipeline first sorts by cosine, then optionally by rerank_score
    (cosine + lexical bonus). This mirrors those tie-break rules so the collector
    can measure how many final positions were changed by the LLM stage.
    """
    cosine = numeric_or_none(chunk.get("score"))
    cosine = cosine if cosine is not None else -1.0

    chunk_index = chunk.get("chunk_index")
    if chunk_index is not None:
        try:
            chunk_index = float(chunk_index)
        except (TypeError, ValueError):
            chunk_index = None

    base_key = (
        -cosine,
        chunk_index is None,
        chunk_index if chunk_index is not None else 0,
        str(chunk.get("id") or ""),
    )

    if use_lexical_score:
        lexical = numeric_or_none(chunk.get("rerank_score"))
        lexical = lexical if lexical is not None else -1.0
        return (-lexical, *base_key)
    return base_key


def _pre_llm_ranks(chunks: list[dict], query_scope: str) -> dict[str, int]:
    """Infer pre-LLM positions for a specific-scope result without changing it."""
    if query_scope != "specific":
        return {}

    valid_chunks = [chunk for chunk in chunks if isinstance(chunk, dict)]
    if not valid_chunks:
        return {}

    # _rerank adds rerank_score to every candidate when lexical reranking runs.
    use_lexical_score = all(
        numeric_or_none(chunk.get("rerank_score")) is not None
        for chunk in valid_chunks
    )
    ordered = sorted(
        valid_chunks,
        key=lambda chunk: _chunk_pre_llm_sort_key(chunk, use_lexical_score),
    )

    ranks = {}
    for rank, chunk in enumerate(ordered, start=1):
        chunk_id = clean_text(chunk.get("id"))
        if chunk_id and chunk_id not in ranks:
            ranks[chunk_id] = rank
    return ranks


def _ranks_from_ids(chunk_ids: list[str]) -> dict[str, int]:
    ranks = {}
    for rank, chunk_id in enumerate(chunk_ids, start=1):
        chunk_id = clean_text(chunk_id)
        if chunk_id and chunk_id not in ranks:
            ranks[chunk_id] = rank
    return ranks


def retrieve_with_llm_rerank_trace(pipeline, **kwargs) -> tuple[dict, dict]:
    """Temporarily trace the exact input/output order at the LLM rerank stage.

    This wraps the existing pipeline method only for the duration of one
    retrieval call. It does not alter ranking logic or candidate contents.
    """
    trace = {"tracking_available": False, "stage_invoked": False,
             "before_ids": [], "after_ids": []}
    original = getattr(pipeline, "_llm_rerank", None)
    if not callable(original):
        return pipeline.retrieve(**kwargs), trace

    had_instance_override = "_llm_rerank" in getattr(pipeline, "__dict__", {})
    previous_override = getattr(pipeline, "__dict__", {}).get("_llm_rerank")

    def traced_llm_rerank(question, items, search_errors):
        trace["stage_invoked"] = True
        before_items = list(items or [])
        trace["before_ids"] = [clean_text(item.get("id")) for item in before_items]
        ranked = original(question, items, search_errors)
        trace["after_ids"] = [
            clean_text(item.get("id")) for item in (ranked or [])
            if isinstance(item, dict)
        ]
        return ranked

    try:
        setattr(pipeline, "_llm_rerank", traced_llm_rerank)
        trace["tracking_available"] = True
    except Exception:
        return pipeline.retrieve(**kwargs), trace

    try:
        result = pipeline.retrieve(**kwargs)
    finally:
        if had_instance_override:
            setattr(pipeline, "_llm_rerank", previous_override)
        else:
            try:
                delattr(pipeline, "_llm_rerank")
            except AttributeError:
                pass

    return result, trace


def collect_llm_rerank_diagnostics(
    retrieval_result: dict, pipeline, rerank_trace: dict | None = None
) -> dict:
    """Determine whether LLM reranking ran, succeeded, or fell back for one query."""
    result = retrieval_result or {}
    chunks = result.get("relevant_chunks") or []
    if not isinstance(chunks, list):
        chunks = []
    chunks = [chunk for chunk in chunks if isinstance(chunk, dict)]

    context_meta = result.get("context") or {}
    if not isinstance(context_meta, dict):
        context_meta = {}

    query_scope = clean_text(
        result.get("query_scope") or context_meta.get("query_scope") or "unknown"
    ).lower()
    enabled, top_n = _pipeline_llm_rerank_config(pipeline)

    raw_errors = result.get("search_errors") or []
    if isinstance(raw_errors, str):
        raw_errors = [raw_errors]
    rerank_errors = [
        str(error) for error in raw_errors
        if "llm_rerank" in str(error).lower()
    ]

    marked = [
        chunk for chunk in chunks
        if chunk.get("llm_rerank_position") is not None
    ]
    expected_ranked = min(len(chunks), top_n)
    marker_positions = [
        chunk.get("llm_rerank_position") for chunk in marked
    ]
    markers_complete = (
        len(marked) == expected_ranked
        and sorted(marker_positions) == list(range(1, expected_ranked + 1))
    ) if expected_ranked else False

    if not enabled:
        status = "disabled"
    elif query_scope != "specific":
        status = "skipped_non_specific_scope"
    elif len(chunks) < 2:
        status = "skipped_insufficient_candidates"
    elif markers_complete:
        status = "success"
    elif marked:
        status = "incomplete_rank_metadata"
    elif rerank_errors:
        status = "fallback_error_or_invalid_response"
    else:
        status = "not_confirmed"

    trace = rerank_trace or {}
    stage_invoked = bool(trace.get("stage_invoked"))
    attempted = bool(
        enabled and query_scope == "specific" and len(chunks) >= 2 and stage_invoked
    )
    applied = status == "success"

    # Use the exact order captured immediately before _llm_rerank, not a
    # reconstructed order from rounded scores. This makes movement counts exact.
    before_ids = trace.get("before_ids") or []
    pre_ranks = _ranks_from_ids(before_ids) if trace.get("tracking_available") else {}
    final_ranks = {
        clean_text(chunk.get("id")): rank
        for rank, chunk in enumerate(chunks, start=1)
        if clean_text(chunk.get("id"))
    }

    changes = []
    can_compare_order = bool(trace.get("tracking_available") and before_ids)
    if can_compare_order:
        for chunk_id, final_rank in final_ranks.items():
            original_rank = pre_ranks.get(chunk_id)
            if original_rank is not None and original_rank != final_rank:
                changes.append({
                    "chunk_id": chunk_id,
                    "before": original_rank,
                    "after": final_rank,
                })

    return {
        "llm_rerank_enabled": enabled,
        "llm_rerank_attempted": attempted,
        "llm_rerank_applied": applied,
        "llm_rerank_status": status,
        "llm_rerank_query_scope": query_scope,
        "llm_rerank_top_n": top_n,
        "llm_rerank_total_candidate_count": len(chunks),
        "llm_rerank_input_candidate_count": expected_ranked if (
            enabled and query_scope == "specific" and len(chunks) >= 2
        ) else 0,
        "llm_rerank_stage_invoked": stage_invoked,
        "llm_rerank_ranked_candidate_count": len(marked),
        "llm_rerank_changed_position_count": len(changes) if can_compare_order else None,
        "llm_rerank_order_changed": bool(changes) if can_compare_order else None,
        "llm_rerank_position_changes": json.dumps(changes, ensure_ascii=False),
        "llm_rerank_errors": json.dumps(rerank_errors, ensure_ascii=False),
        "_pre_llm_ranks": pre_ranks,
    }


def extract_context_records(
    retrieval_result: dict, pre_llm_ranks: dict[str, int] | None = None
) -> list[dict]:
    """Extract final pipeline order and retain LLM rerank audit fields."""
    retrieval_result = retrieval_result or {}
    chunks = retrieval_result.get("relevant_chunks") or []
    if not isinstance(chunks, list):
        raise TypeError("retrieval_result['relevant_chunks'] harus berupa list.")

    context_meta = retrieval_result.get("context") or {}
    query_scope = clean_text(
        retrieval_result.get("query_scope")
        or (context_meta.get("query_scope") if isinstance(context_meta, dict) else "")
        or "unknown"
    ).lower()
    pre_ranks = pre_llm_ranks or _pre_llm_ranks(chunks, query_scope)

    records = []
    for rank, chunk in enumerate(chunks, start=1):
        if not isinstance(chunk, dict):
            continue
        raw_text = chunk.get("content")
        if raw_text is None:
            raw_text = chunk.get("text")
        if raw_text is None:
            raw_text = chunk.get("page_content")
        text = CONTROL_CHARS.sub("", str(raw_text or "")).strip()
        if not text:
            continue

        chunk_id = clean_text(chunk.get("id"))
        records.append({
            "context_rank": rank,
            "pre_llm_rank": pre_ranks.get(chunk_id),
            "llm_rerank_position": chunk.get("llm_rerank_position"),
            "chunk_id": chunk_id,
            "chunk_index": chunk.get("chunk_index"),
            "rerank_score": numeric_or_none(chunk.get("rerank_score")),
            "local_rerank_score": numeric_or_none(chunk.get("local_rerank_score")),
            "local_rerank_position": chunk.get("local_rerank_position"),
            "selection_role": clean_text(chunk.get("selection_role")),
            "match_type": clean_text(chunk.get("match_type")),
            "matched_facets": json.dumps(chunk.get("matched_facets") or [], ensure_ascii=False),
            "retrieved_context": text,
            "score": numeric_or_none(chunk.get("score")),
            "heading": clean_text(chunk.get("heading")) or _metadata_from_context(text, "Heading"),
            "subheading": clean_text(chunk.get("subheading")) or _metadata_from_context(text, "Subheading"),
            "source": clean_text(chunk.get("source") or chunk.get("document")),
            "page": clean_text(chunk.get("page") or chunk.get("page_number")),
        })
    return records


def select_ragas_contexts(records: list[dict]) -> list[dict]:
    # Keep original retriever rank. No filtering, deduplication, or score-based resorting.
    return records[:MAX_CONTEXTS]


def _empty_result(base: dict, status: str, error: str = "") -> dict:
    return {
        **base,
        "retrieved_contexts": "[]",
        "context_count": 0,
        "context_count_total": 0,
        "contexts_excluded_by_top_k": 0,
        "retrieval_found": False,
        "retrieval_status": status,
        "domain_relevant": False,
        "resolved_heading": "",
        "resolved_heading_id": "",
        "resolved_subheading": "",
        "resolved_subheading_id": "",
        "resolution_reason": "",
        "is_followup": False,
        "explicit_heading": "",
        "context_subheadings": "[]",
        "context_scores": "[]",
        "context_ranks": "[]",
        "pre_llm_context_ranks": "[]",
        "llm_rerank_context_positions": "[]",
        "llm_rerank_enabled": None,
        "llm_rerank_attempted": False,
        "llm_rerank_stage_invoked": False,
        "llm_rerank_applied": False,
        "llm_rerank_status": "not_executed",
        "llm_rerank_query_scope": "",
        "llm_rerank_top_n": None,
        "llm_rerank_total_candidate_count": 0,
        "llm_rerank_input_candidate_count": 0,
        "llm_rerank_ranked_candidate_count": 0,
        "llm_rerank_changed_position_count": None,
        "llm_rerank_order_changed": None,
        "llm_rerank_position_changes": "[]",
        "llm_rerank_errors": "[]",
        "local_rerank_enabled": None,
        "local_rerank_attempted": False,
        "local_rerank_applied": False,
        "local_rerank_status": "not_executed",
        "local_rerank_model": "",
        "local_rerank_candidate_count": 0,
        "local_rerank_ranked_candidate_count": 0,
        "local_rerank_changed_position_count": 0,
        "local_rerank_order_changed": False,
        "local_rerank_position_changes": "[]",
        "local_rerank_error": "",
        "query_scope": "",
        "required_facets": "[]",
        "facet_aware_subheading": False,
        "candidate_diagnostics": "{}",
        "facet_matched_subheading_count": 0,
        "final_relevant_chunk_count": 0,
        "retrieval_error": error,
        "search_errors": "[]",
        "_contexts": [],
        "_context_records": [],
    }


def retrieve_row(pipeline, row, signature: str) -> dict:
    base = {
        "row_id": int(row["row_id"]),
        "question_id": clean_text(row["question_id"]),
        "canonical_question_id": clean_text(row["canonical_question_id"]),
        "language": clean_text(row["language"]),
        "topic": clean_text(row["topic"]),
        "question": clean_text(row["question"]),
        "reference": clean_text(row["reference"]),
        "question_hash": clean_text(row["question_hash"]),
        "pipeline_signature": signature,
        "evaluation_top_k": MAX_CONTEXTS,
    }
    try:
        result, rerank_trace = retrieve_with_llm_rerank_trace(
            pipeline,
            question=base["question"],
            previous_heading=None,
            previous_heading_id=None,
        )
        if not isinstance(result, dict):
            raise TypeError(f"pipeline.retrieve mengembalikan {type(result).__name__}, bukan dict.")
    except Exception as exc:
        return _empty_result(base, "exception", f"{type(exc).__name__}: {exc}")

    context_meta = result.get("context") or {}
    if not isinstance(context_meta, dict):
        context_meta = {}
    rerank_diagnostics = collect_llm_rerank_diagnostics(result, pipeline, rerank_trace)
    local_rerank_diagnostics = result.get("local_rerank_diagnostics") or {}
    candidate_diagnostics = result.get("candidate_diagnostics") or {}
    if not isinstance(local_rerank_diagnostics, dict):
        local_rerank_diagnostics = {}
    if not isinstance(candidate_diagnostics, dict):
        candidate_diagnostics = {}
    try:
        all_records = extract_context_records(
            result, pre_llm_ranks=rerank_diagnostics.get("_pre_llm_ranks")
        )
    except Exception as exc:
        return _empty_result(base, "invalid_result", f"{type(exc).__name__}: {exc}")

    selected = select_ragas_contexts(all_records)
    contexts = [record["retrieved_context"] for record in selected]
    serialized = json.dumps(contexts, ensure_ascii=False)
    excel_context_value = serialized if len(serialized) <= 32_000 else "[FULL CONTEXTS STORED IN JSONL; EXCEL CELL OMITTED]"

    raw_status = clean_text(result.get("status"))
    raw_search_errors = result.get("search_errors") or []
    if isinstance(raw_search_errors, str):
        raw_search_errors = [raw_search_errors]
    search_errors = [str(error) for error in raw_search_errors if error]
    normalized_raw_status = raw_status.lower()
    if normalized_raw_status in RETRYABLE_STATUSES:
        status = normalized_raw_status
    elif search_errors and not contexts:
        status = "search_error"
    elif search_errors and contexts:
        status = "partial_search_error"
    elif not contexts:
        status = "no_context"
    else:
        status = raw_status or "success"

    return {
        **base,
        "retrieved_contexts": excel_context_value,
        "context_count": len(contexts),
        "context_count_total": len(all_records),
        "contexts_excluded_by_top_k": len(all_records) - len(selected),
        "retrieval_found": bool(contexts),
        "retrieval_status": status,
        "pipeline_reported_status": raw_status,
        "domain_relevant": bool(result.get("domain_relevant", False)),
        "resolved_heading": clean_text(context_meta.get("heading")),
        "resolved_heading_id": clean_text(context_meta.get("heading_id")),
        "resolved_subheading": clean_text(context_meta.get("subheading")),
        "resolved_subheading_id": clean_text(context_meta.get("subheading_id")),
        "resolution_reason": clean_text(context_meta.get("resolution_reason")),
        "is_followup": bool(context_meta.get("is_followup", False)),
        "explicit_heading": clean_text(context_meta.get("explicit_heading")),
        "context_subheadings": json.dumps([record["subheading"] for record in selected], ensure_ascii=False),
        "context_scores": json.dumps([round(record["score"], 8) if record["score"] is not None else None for record in selected]),
        "context_ranks": json.dumps([record["context_rank"] for record in selected]),
        "pre_llm_context_ranks": json.dumps([record["pre_llm_rank"] for record in selected]),
        "llm_rerank_context_positions": json.dumps([record["llm_rerank_position"] for record in selected]),
        **{key: value for key, value in rerank_diagnostics.items() if not key.startswith("_")},
        "local_rerank_enabled": local_rerank_diagnostics.get("local_rerank_enabled"),
        "local_rerank_attempted": bool(local_rerank_diagnostics.get("local_rerank_attempted", False)),
        "local_rerank_applied": bool(local_rerank_diagnostics.get("local_rerank_applied", False)),
        "local_rerank_status": clean_text(local_rerank_diagnostics.get("local_rerank_status")) or "not_reported",
        "local_rerank_model": clean_text(local_rerank_diagnostics.get("local_rerank_model")),
        "local_rerank_candidate_count": int(local_rerank_diagnostics.get("local_rerank_candidate_count") or 0),
        "local_rerank_ranked_candidate_count": int(local_rerank_diagnostics.get("local_rerank_ranked_candidate_count") or 0),
        "local_rerank_changed_position_count": int(local_rerank_diagnostics.get("local_rerank_changed_position_count") or 0),
        "local_rerank_order_changed": bool(local_rerank_diagnostics.get("local_rerank_order_changed", False)),
        "local_rerank_position_changes": json.dumps(local_rerank_diagnostics.get("local_rerank_position_changes") or [], ensure_ascii=False),
        "local_rerank_error": clean_text(local_rerank_diagnostics.get("local_rerank_error")),
        "query_scope": clean_text(candidate_diagnostics.get("query_scope") or result.get("query_scope")),
        "required_facets": json.dumps(candidate_diagnostics.get("required_facets") or (result.get("scope_info") or {}).get("required_facets") or [], ensure_ascii=False),
        "facet_aware_subheading": bool(candidate_diagnostics.get("facet_aware_subheading", False)),
        "candidate_diagnostics": json.dumps(candidate_diagnostics, ensure_ascii=False),
        "facet_matched_subheading_count": int(candidate_diagnostics.get("facet_matched_subheading_count") or 0),
        "final_relevant_chunk_count": int(candidate_diagnostics.get("final_relevant_chunk_count") or len(all_records)),
        "retrieval_error": "",
        "search_errors": json.dumps(search_errors, ensure_ascii=False),
        "_contexts": contexts,
        "_context_records": selected,
    }


# ============================================================
# EXPORT
# ============================================================

def contexts_of(row) -> list[str]:
    value = row.get("_contexts")
    if isinstance(value, list):
        return [str(item) for item in value if str(item).strip()]
    return [str(item) for item in parse_json_list(row.get("retrieved_contexts")) if str(item).strip()]


def records_of(row) -> list[dict]:
    records = row.get("_context_records")
    if isinstance(records, list):
        return records
    contexts = contexts_of(row)
    scores = parse_json_list(row.get("context_scores"))
    subheadings = parse_json_list(row.get("context_subheadings"))
    ranks = parse_json_list(row.get("context_ranks"))
    rebuilt = []
    for index, text in enumerate(contexts):
        rebuilt.append({
            "context_rank": int(ranks[index]) if index < len(ranks) and ranks[index] else index + 1,
            "pre_llm_rank": None,
            "llm_rerank_position": None,
            "chunk_id": "",
            "chunk_index": None,
            "rerank_score": None,
            "local_rerank_score": None,
            "local_rerank_position": None,
            "selection_role": "",
            "match_type": "",
            "matched_facets": "[]",
            "retrieved_context": text,
            "score": numeric_or_none(scores[index]) if index < len(scores) else None,
            "heading": _metadata_from_context(text, "Heading"),
            "subheading": (clean_text(subheadings[index]) if index < len(subheadings) else "") or _metadata_from_context(text, "Subheading"),
            "source": "",
            "page": "",
        })
    return rebuilt


def build_context_rows(df: pd.DataFrame) -> pd.DataFrame:
    output = []
    for _, row in df.iterrows():
        for record in records_of(row):
            output.append({
                "row_id": row["row_id"],
                "question_id": row["question_id"],
                "canonical_question_id": row["canonical_question_id"],
                "language": row["language"],
                "topic": row["topic"],
                "question": row["question"],
                "context_rank": record["context_rank"],
                "pre_llm_rank": record.get("pre_llm_rank"),
                "llm_rerank_position": record.get("llm_rerank_position"),
                "chunk_id": record.get("chunk_id", ""),
                "chunk_index": record.get("chunk_index"),
                "retrieval_score": record["score"],
                "lexical_rerank_score": record.get("rerank_score"),
                "local_rerank_score": record.get("local_rerank_score"),
                "local_rerank_position": record.get("local_rerank_position"),
                "selection_role": record.get("selection_role", ""),
                "match_type": record.get("match_type", ""),
                "matched_facets": record.get("matched_facets", "[]"),
                "heading": record["heading"],
                "subheading": record["subheading"],
                "source": record["source"],
                "page": record["page"],
                "retrieved_context": (
                    record["retrieved_context"]
                    if len(record["retrieved_context"]) <= 32_000
                    else record["retrieved_context"][:31_800] + "\n[TRUNCATED IN EXCEL PREVIEW; FULL TEXT IN JSONL]"
                ),
            })
    return pd.DataFrame(output)


def build_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []

    def add(label: str, group: pd.DataFrame):
        status = group["retrieval_status"].astype(str).str.lower()
        rows.append({
            "group": label,
            "question_count": len(group),
            "questions_with_context": int(group["context_count"].gt(0).sum()),
            "questions_without_context": int(group["context_count"].eq(0).sum()),
            "retryable_or_error": int(status.map(is_retryable_status).sum()),
            "domain_relevant_false": int((~group["domain_relevant"].astype(bool)).sum()),
            "avg_contexts_sent_to_ragas": round(group["context_count"].mean(), 2),
            "avg_contexts_returned_by_pipeline": round(group["context_count_total"].mean(), 2),
            "llm_rerank_attempted": int(group.get("llm_rerank_attempted", pd.Series(index=group.index, dtype=bool)).fillna(False).sum()),
            "llm_rerank_stage_invoked": int(group.get("llm_rerank_stage_invoked", pd.Series(index=group.index, dtype=bool)).fillna(False).sum()),
            "llm_rerank_success": int((group.get("llm_rerank_status", pd.Series(index=group.index, dtype=str)) == "success").sum()),
            "llm_rerank_fallback": int((group.get("llm_rerank_status", pd.Series(index=group.index, dtype=str)) == "fallback_error_or_invalid_response").sum()),
            "llm_rerank_skipped_or_disabled": int(group.get("llm_rerank_status", pd.Series(index=group.index, dtype=str)).isin([
                "disabled", "skipped_non_specific_scope", "skipped_insufficient_candidates", "not_confirmed", "not_executed"
            ]).sum()),
            "avg_llm_rerank_changed_positions": (
                round(group["llm_rerank_changed_position_count"].dropna().mean(), 2)
                if "llm_rerank_changed_position_count" in group.columns
                and group["llm_rerank_changed_position_count"].notna().any()
                else None
            ),
            "local_rerank_attempted": int(group.get("local_rerank_attempted", pd.Series(index=group.index, dtype=bool)).fillna(False).sum()),
            "local_rerank_success": int((group.get("local_rerank_status", pd.Series(index=group.index, dtype=str)) == "success").sum()),
            "local_rerank_error": int((group.get("local_rerank_status", pd.Series(index=group.index, dtype=str)) == "error").sum()),
            "facet_aware_subheading_count": int(group.get("facet_aware_subheading", pd.Series(index=group.index, dtype=bool)).fillna(False).sum()),
            "avg_local_rerank_changed_positions": (
                round(group["local_rerank_changed_position_count"].dropna().mean(), 2)
                if "local_rerank_changed_position_count" in group.columns
                and group["local_rerank_changed_position_count"].notna().any()
                else None
            ),
        })

    add("Overall", df)
    for language, group in df.groupby("language", dropna=False):
        add(f"Language: {language}", group)
    for topic, group in df.groupby("topic", dropna=False):
        add(f"Topic: {topic}", group)
    return pd.DataFrame(rows)


def save_excel(df: pd.DataFrame, path: Path, alignment: pd.DataFrame) -> None:
    from openpyxl.styles import Alignment, Font, PatternFill
    path.parent.mkdir(parents=True, exist_ok=True)

    evaluation_columns = [
        "row_id", "question_id", "canonical_question_id", "language", "topic", "question", "reference",
        "retrieved_contexts", "context_count", "context_count_total", "contexts_excluded_by_top_k",
        "evaluation_top_k", "retrieval_status", "retrieval_found", "domain_relevant",
    ]
    diagnostic_columns = [
        "row_id", "question_id", "canonical_question_id", "language", "topic", "question", "reference",
        "retrieval_status", "pipeline_reported_status", "retrieval_found", "domain_relevant",
        "resolved_heading", "resolved_heading_id", "resolved_subheading", "resolved_subheading_id",
        "resolution_reason", "is_followup", "explicit_heading", "context_count", "context_count_total",
        "contexts_excluded_by_top_k", "context_scores", "context_ranks",
        "pre_llm_context_ranks", "llm_rerank_context_positions",
        "llm_rerank_enabled", "llm_rerank_attempted", "llm_rerank_stage_invoked",
        "llm_rerank_applied", "llm_rerank_status",
        "llm_rerank_query_scope", "llm_rerank_top_n",
        "llm_rerank_total_candidate_count", "llm_rerank_input_candidate_count",
        "llm_rerank_ranked_candidate_count", "llm_rerank_changed_position_count",
        "llm_rerank_order_changed", "llm_rerank_position_changes", "llm_rerank_errors",
        "local_rerank_enabled", "local_rerank_attempted", "local_rerank_applied",
        "local_rerank_status", "local_rerank_model", "local_rerank_candidate_count",
        "local_rerank_ranked_candidate_count", "local_rerank_changed_position_count",
        "local_rerank_order_changed", "local_rerank_position_changes", "local_rerank_error",
        "query_scope", "required_facets", "facet_aware_subheading",
        "facet_matched_subheading_count", "final_relevant_chunk_count", "candidate_diagnostics",
        "retrieval_error", "search_errors", "question_hash", "pipeline_signature",
    ]

    evaluation = df[[col for col in evaluation_columns if col in df.columns]].copy()
    if "retrieved_contexts" in evaluation.columns:
        evaluation["retrieved_contexts"] = evaluation["retrieved_contexts"].map(
            lambda value: value if len(clean_text(value)) <= 32_000
            else "[FULL CONTEXTS STORED IN JSONL; EXCEL CELL OMITTED]"
        )
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        evaluation.to_excel(writer, index=False, sheet_name="Dataset Evaluasi")
        build_context_rows(df).to_excel(writer, index=False, sheet_name="Context per Baris")
        df[[col for col in diagnostic_columns if col in df.columns]].to_excel(writer, index=False, sheet_name="Diagnostik Retrieval")
        build_summary(df).to_excel(writer, index=False, sheet_name="Ringkasan Retrieval")
        alignment.to_excel(writer, index=False, sheet_name="Audit Multilingual")

        for ws in writer.book.worksheets:
            ws.freeze_panes = "A2"
            ws.auto_filter.ref = ws.dimensions
            for cell in ws[1]:
                cell.font = Font(bold=True, color="FFFFFF")
                cell.fill = PatternFill("solid", fgColor="1F4E78")
                cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
            for column in ws.columns:
                header = str(column[0].value or "")
                if header in {"question", "reference", "retrieved_context", "retrieved_contexts"}:
                    width = 62
                elif header in {"search_errors", "retrieval_error"}:
                    width = 44
                elif header in {"topic", "resolved_heading", "resolved_subheading", "subheading"}:
                    width = 34
                else:
                    width = min(max(len(header) + 3, 12), 28)
                ws.column_dimensions[column[0].column_letter].width = width
            for row in ws.iter_rows(min_row=2):
                for cell in row:
                    cell.alignment = Alignment(vertical="top", wrap_text=True)


def save_jsonl(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for _, row in df.iterrows():
            payload = {
                "row_id": int(row["row_id"]),
                "question_id": clean_text(row["question_id"]),
                "canonical_question_id": clean_text(row["canonical_question_id"]),
                "language": clean_text(row["language"]),
                "topic": clean_text(row["topic"]),
                "user_input": clean_text(row["question"]),
                "reference": clean_text(row["reference"]),
                "retrieved_contexts": contexts_of(row),
                "retrieval_status": clean_text(row["retrieval_status"]),
                "retrieval_found": bool(row["retrieval_found"]),
                "retrieval_diagnostics": {
                    key: row.get(key)
                    for key in (
                        "llm_rerank_enabled", "llm_rerank_attempted", "llm_rerank_stage_invoked",
                        "llm_rerank_applied",
                        "llm_rerank_status", "llm_rerank_query_scope", "llm_rerank_top_n",
                        "llm_rerank_total_candidate_count", "llm_rerank_input_candidate_count",
                        "llm_rerank_ranked_candidate_count", "llm_rerank_changed_position_count",
                        "llm_rerank_order_changed", "llm_rerank_position_changes",
                        "llm_rerank_errors",
                        "local_rerank_enabled", "local_rerank_attempted", "local_rerank_applied",
                        "local_rerank_status", "local_rerank_model", "local_rerank_candidate_count",
                        "local_rerank_ranked_candidate_count", "local_rerank_changed_position_count",
                        "local_rerank_order_changed", "local_rerank_position_changes", "local_rerank_error",
                        "query_scope", "required_facets", "facet_aware_subheading",
                        "facet_matched_subheading_count", "final_relevant_chunk_count", "candidate_diagnostics",
                    )
                },
                "pipeline_signature": clean_text(row["pipeline_signature"]),
            }
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")


def combine(frames: list[pd.DataFrame]) -> pd.DataFrame:
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    df = df.drop_duplicates(subset=["question_id", "language"], keep="last")
    return df.sort_values("row_id").reset_index(drop=True)


# ============================================================
# MAIN
# ============================================================

def main() -> None:
    parser = argparse.ArgumentParser(description="Collect ranked retrieval contexts for RAGAS-style evaluation.")
    parser.add_argument("--fresh", action="store_true", help="Ignore checkpoint and retrieve every selected row again.")
    parser.add_argument("--ids", type=str, default="", help="Comma-separated question IDs for a targeted test, e.g. IDN-021,JPN-026.")
    parser.add_argument("--limit", type=int, default=0, help="Limit rows after --ids filtering; 0 means all selected rows.")
    args, _unknown = parser.parse_known_args()  # safe when launched from a Colab notebook

    questions = load_questions()
    if args.ids.strip():
        requested_ids = {part.strip().upper() for part in args.ids.split(",") if part.strip()}
        available_ids = set(questions["question_id"].astype(str).str.upper())
        unknown_ids = sorted(requested_ids - available_ids)
        if unknown_ids:
            raise ValueError(f"Question ID tidak ditemukan di dataset vXI: {unknown_ids}")
        questions = questions[questions["question_id"].astype(str).str.upper().isin(requested_ids)].copy()
    if args.limit:
        if args.limit < 1:
            raise ValueError("--limit harus 0 (semua) atau integer positif.")
        questions = questions.head(args.limit).copy()
    if questions.empty:
        raise ValueError("Tidak ada pertanyaan yang dipilih untuk retrieval.")
    alignment = build_alignment_report(questions)
    signature = pipeline_signature()

    print("=" * 78)
    print("RETRIEVAL CONTEXT COLLECTION — DENPASAR IMMIGRATION KNOWLEDGE BASE")
    print("=" * 78)
    print(f"Project root       : {PROJECT_ROOT}")
    print(f"Input dataset      : {INPUT_FILE}")
    print(f"Total pertanyaan   : {len(questions)}")
    print(f"Mode pengujian     : {'ID terpilih' if args.ids.strip() else ('limit' if args.limit else 'full dataset')}")
    print(f"Bahasa             : {questions['language'].nunique()}")
    print(f"Batas konteks      : Top-{MAX_CONTEXTS}")
    print(f"Pipeline signature : {signature}")
    print(f"Output XLSX        : {OUTPUT_FILE}")
    print(f"Output JSONL       : {JSONL_FILE}")
    print("Distribusi dataset per bahasa:")
    for item in alignment.itertuples(index=False):
        print(
            f"  - {item.language}: {item.question_count} pertanyaan, "
            f"{item.topic_count} topik, {item.unique_question_id_count} ID unik"
        )
    print("[INFO] Suffix ID antarbahasa diperlakukan sebagai nomor urut, bukan pasangan terjemahan.")
    print("Topic tetap metadata; tidak ditambahkan ke query retrieval agar pengujian tetap mengukur pertanyaan asli.")
    print("-" * 78)

    from LLM.chatbot import ImmigrationChatbot
    pipeline = ImmigrationChatbot().retrieval_pipeline

    preflight = getattr(pipeline, "preflight_local_reranker", None)
    if callable(preflight):
        preflight_result = preflight()
        if preflight_result.get("enabled"):
            print(
                f"Local reranker     : READY | Model={preflight_result.get('model')}"
            )
        else:
            print("Local reranker     : tidak diwajibkan oleh konfigurasi")
    else:
        pipeline_module = sys.modules.get(type(pipeline).__module__)
        mode = getattr(pipeline_module, "RERANK_MODE", os.getenv("RETRIEVAL_RERANK", "local"))
        if mode == "local":
            raise RuntimeError(
                "Pipeline belum memiliki preflight_local_reranker(). "
                "Pasang retrieval_pipeline_facet_vXI.py terlebih dahulu."
            )

    rerank_enabled, rerank_top_n = _pipeline_llm_rerank_config(pipeline)
    print(f"LLM reranker       : {'ON' if rerank_enabled else 'OFF'} | Top-N={rerank_top_n}")

    if args.fresh:
        saved, done = pd.DataFrame(), set()
    else:
        saved, done = reusable_checkpoint(CHECKPOINT_FILE, questions, signature)
        print(f"Checkpoint dapat dipakai: {len(saved)} baris")

    pending = questions[[
        (clean_text(qid), clean_text(language)) not in done
        for qid, language in zip(questions["question_id"], questions["language"])
    ]]
    print(f"Belum diproses      : {len(pending)}")

    frames = [saved] if not saved.empty else []
    for count, (_, row) in enumerate(pending.iterrows(), start=1):
        output = retrieve_row(pipeline, row, signature)
        frames.append(pd.DataFrame([output]))
        status = output["retrieval_status"]
        marker = "OK" if output["retrieval_found"] else ("ERR" if is_retryable_status(status) else "NOCTX")
        print(
            f"[{marker}] {output['question_id']:<12} | {output['language']:<10} | "
            f"{output['context_count']:>2} konteks dikirim / {output['context_count_total']:>2} ditemukan | {status}"
            f" | LLM-rerank={output.get('llm_rerank_status', 'unknown')}"
            f" | Local-rerank={output.get('local_rerank_status', 'unknown')}"
            + (f" (berubah posisi: {output['local_rerank_changed_position_count']})"
               if output.get("local_rerank_changed_position_count") else "")
            + (f" | {output['retrieval_error']}" if output["retrieval_error"] else "")
        )

        if count % CHECKPOINT_EVERY == 0:
            partial = combine(frames)
            save_excel(partial, CHECKPOINT_FILE, alignment)
        if DELAY_SECONDS > 0:
            time.sleep(DELAY_SECONDS)

    final = combine(frames)
    if final.empty:
        raise RuntimeError("Tidak ada hasil retrieval untuk disimpan.")

    # Validate question/reference, but NEVER reject an empty retrieved_contexts list.
    invalid = final[final["question"].map(clean_text).eq("") | final["reference"].map(clean_text).eq("")]
    if not invalid.empty:
        sample = invalid[["question_id", "language", "retrieval_status"]].head(10)
        raise RuntimeError(f"Ada {len(invalid)} baris tanpa question/reference:\n{sample.to_string(index=False)}")

    save_excel(final, OUTPUT_FILE, alignment)
    save_excel(final, CHECKPOINT_FILE, alignment)
    save_jsonl(final, JSONL_FILE)

    print("\n" + "=" * 78)
    print("COLLECTION SELESAI")
    print("=" * 78)
    print(f"Total baris              : {len(final)}")
    print(f"Pertanyaan dengan konteks: {int(final['context_count'].gt(0).sum())}")
    print(f"Pertanyaan tanpa konteks : {int(final['context_count'].eq(0).sum())}")
    print(f"Baris error/retryable    : {int(final['retrieval_status'].map(is_retryable_status).sum())}")
    print(f"Rata-rata konteks Top-K  : {final['context_count'].mean():.2f}")
    if "llm_rerank_status" in final.columns:
        print("Status LLM Reranker:")
        for rerank_status, count in final["llm_rerank_status"].value_counts(dropna=False).items():
            print(f"  - {rerank_status}: {count}")
        successful = final[final["llm_rerank_status"] == "success"]
        if not successful.empty:
            changed = successful["llm_rerank_changed_position_count"].dropna()
            print(f"  - Rata-rata konteks berubah posisi pada query sukses: {changed.mean():.2f}" if not changed.empty else "  - Perubahan posisi: tidak tersedia")
    print(f"Excel                    : {OUTPUT_FILE}")
    print(f"JSONL                    : {JSONL_FILE}")
    print("JSONL menjadi input utama evaluator. Baris tanpa konteks sengaja dipertahankan agar recall failure tidak tersembunyi.")


if __name__ == "__main__":
    main()

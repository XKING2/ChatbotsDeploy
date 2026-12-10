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
INPUT_FILE = Path(os.getenv("RAGAS_SOURCE_DATASET", str(EXCEL_DIR / "Datasets_Ragas_multi.xlsx"))).expanduser()
OUTPUT_FILE = Path(os.getenv("RAGAS_RETRIEVAL_OUTPUT_XLSX", str(EXCEL_DIR / "ragas_dataset_retrieved_validzIV.xlsx"))).expanduser()
JSONL_FILE = Path(os.getenv("RAGAS_RETRIEVAL_OUTPUT_JSONL", str(EXCEL_DIR / "ragas_dataset_retrieved_validzIV.jsonl"))).expanduser()
CHECKPOINT_FILE = Path(os.getenv("RAGAS_RETRIEVAL_CHECKPOINT", str(EXCEL_DIR / "ragas_dataset_retrieval_checkpoint_v3.xlsx"))).expanduser()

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
    """Map language-prefixed IDs (IDN-001 / ENG-001) to shared ID 001."""
    qid = clean_text(question_id)
    prefix = LANGUAGE_PREFIXES.get(clean_text(language))
    if prefix:
        return re.sub(rf"^{re.escape(prefix)}[-_]", "", qid, flags=re.IGNORECASE)
    return qid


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

def load_questions() -> pd.DataFrame:
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"File dataset pertanyaan tidak ditemukan: {INPUT_FILE}")

    excel = pd.ExcelFile(INPUT_FILE)
    missing_sheets = [sheet for sheet in INPUT_SHEETS if sheet not in excel.sheet_names]
    if missing_sheets:
        raise ValueError(
            f"Sheet bahasa tidak ditemukan: {missing_sheets}. "
            "Proses dihentikan agar tidak ada bahasa yang diam-diam terlewat."
        )

    frames = []
    for sheet, language in INPUT_SHEETS.items():
        df = pd.read_excel(excel, sheet_name=sheet)
        df.columns = [str(column).strip() for column in df.columns]
        required = {"question_id", "topic", "question"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"Sheet '{sheet}' kehilangan kolom wajib: {sorted(missing)}")

        if "reference" not in df.columns and "ground_truth" not in df.columns:
            raise ValueError(
                f"Sheet '{sheet}' tidak memiliki kolom reference atau ground_truth. "
                "Reference wajib diisi pada sumber dataset; collector tidak mengambil reference lama secara otomatis."
            )
        ref_series = df["reference"] if "reference" in df.columns else pd.Series("", index=df.index)
        gt_series = df["ground_truth"] if "ground_truth" in df.columns else pd.Series("", index=df.index)

        prepared_rows = []
        for excel_row, (_, source_row) in enumerate(df.iterrows(), start=2):
            qid = clean_text(source_row.get("question_id"))
            topic = clean_text(source_row.get("topic"))
            question = clean_text(source_row.get("question"))
            reference = clean_text(ref_series.loc[source_row.name]) or clean_text(gt_series.loc[source_row.name])
            ref_value = clean_text(ref_series.loc[source_row.name])
            gt_value = clean_text(gt_series.loc[source_row.name])
            if ref_value and gt_value and ref_value != gt_value:
                raise ValueError(
                    f"Sheet '{sheet}' baris {excel_row}: reference dan ground_truth berbeda. "
                    "Pilih satu jawaban acuan agar evaluasi tidak ambigu."
                )
            if not question and not qid and not topic and not reference:
                continue
            missing_values = [name for name, value in (
                ("question_id", qid), ("topic", topic), ("question", question), ("reference", reference)
            ) if not value]
            if missing_values:
                raise ValueError(
                    f"Sheet '{sheet}' baris {excel_row} tidak lengkap: {', '.join(missing_values)}."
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
            raise ValueError(f"Sheet '{sheet}' tidak memiliki baris pertanyaan valid.")
        frames.append(pd.DataFrame(prepared_rows))

    result = pd.concat(frames, ignore_index=True)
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
    rows = []
    expected_languages = set(INPUT_SHEETS.values())
    for canonical_id, group in questions.groupby("canonical_question_id", dropna=False):
        languages = sorted(set(group["language"]))
        topics = sorted(set(group["topic"]))
        rows.append({
            "canonical_question_id": canonical_id,
            "language_count": len(languages),
            "languages_present": ", ".join(languages),
            "all_languages_present": set(languages) == expected_languages,
            "topic_variant_count": len(topics),
            "topics_present": " | ".join(topics),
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
# CONTEXT EXTRACTION — PRESERVE PIPELINE ORDER
# ============================================================

def extract_context_records(retrieval_result: dict) -> list[dict]:
    """Extract pipeline chunks in their original returned order; never rerank here."""
    chunks = (retrieval_result or {}).get("relevant_chunks") or []
    if not isinstance(chunks, list):
        raise TypeError("retrieval_result['relevant_chunks'] harus berupa list.")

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
        records.append({
            "context_rank": rank,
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
        result = pipeline.retrieve(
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
    try:
        all_records = extract_context_records(result)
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
                "retrieval_score": record["score"],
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
        "contexts_excluded_by_top_k", "context_scores", "context_ranks", "retrieval_error", "search_errors",
        "question_hash", "pipeline_signature",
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
    parser.add_argument("--fresh", action="store_true", help="Ignore checkpoint and retrieve every row again.")
    args, _unknown = parser.parse_known_args()  # safe when launched from a Colab notebook

    questions = load_questions()
    alignment = build_alignment_report(questions)
    signature = pipeline_signature()

    print("=" * 78)
    print("RETRIEVAL CONTEXT COLLECTION — DENPASAR IMMIGRATION KNOWLEDGE BASE")
    print("=" * 78)
    print(f"Project root       : {PROJECT_ROOT}")
    print(f"Input dataset      : {INPUT_FILE}")
    print(f"Total pertanyaan   : {len(questions)}")
    print(f"Bahasa             : {questions['language'].nunique()}")
    print(f"Batas konteks      : Top-{MAX_CONTEXTS}")
    print(f"Pipeline signature : {signature}")
    print(f"Output XLSX        : {OUTPUT_FILE}")
    print(f"Output JSONL       : {JSONL_FILE}")
    incomplete_alignment = alignment[~alignment["all_languages_present"]]
    print(f"Canonical ID tidak muncul di semua bahasa: {len(incomplete_alignment)}")
    if not incomplete_alignment.empty:
        print("[WARNING] Periksa sheet 'Audit Multilingual'; baris ini tidak memiliki lima terjemahan.")
    topic_variants = int((alignment["topic_variant_count"] > 1).sum())
    if topic_variants:
        print(f"[INFO] {topic_variants} canonical ID memiliki label topik berbeda antarbahasa; ditampilkan untuk audit, tidak mengubah query.")
    print("Topic tetap metadata; tidak ditambahkan ke query retrieval agar pengujian tetap mengukur pertanyaan asli.")
    print("-" * 78)

    from LLM.chatbot import ImmigrationChatbot
    pipeline = ImmigrationChatbot().retrieval_pipeline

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
    print(f"Excel                    : {OUTPUT_FILE}")
    print(f"JSONL                    : {JSONL_FILE}")
    print("JSONL menjadi input utama evaluator. Baris tanpa konteks sengaja dipertahankan agar recall failure tidak tersembunyi.")


if __name__ == "__main__":
    main()

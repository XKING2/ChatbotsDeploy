"""Evaluate RAG retrieval with RAGAS Non-LLM Context Precision and Recall.

This script uses RAGAS' built-in NonLLMContextPrecisionWithReference and
NonLLMContextRecall metrics. It does not configure an LLM, API key, or judge prompt.

Default input:
    ragas_dataset_with_reference_contexts.xlsx
    Sheet: Dataset Evaluasi

Required columns:
    retrieved_contexts : JSON/list of retrieved source chunks, preserving rank order
    reference_contexts : JSON/list of gold/source SOP chunks for the question

Run:
    python ragas_non_llm_retrieval_fixed.py
    python ragas_non_llm_retrieval_fixed.py --validate-only
    python ragas_non_llm_retrieval_fixed.py --limit 5 --output test_results.xlsx

Output includes a detailed language summary and a separate question-level sheet for each language.

Important:
    Non-LLM RAGAS compares text similarity. It is not an LLM semantic judge.
    The default RAGAS similarity threshold is 0.50.
"""
from __future__ import annotations

import argparse
import ast
import asyncio
import json
import logging
import math
import os
import re
import sys
import warnings
from pathlib import Path
from typing import Any

import pandas as pd

try:
    from . import ragas_runner as base
except ImportError:
    import ragas_runner as base

# ---------------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------------

SCRIPT_DIR = Path(__file__).resolve().parent

DEFAULT_INPUT_FILE = SCRIPT_DIR / "ragas_dataset_retrieved_validzII.xlsx"
DEFAULT_OUTPUT_FILE = SCRIPT_DIR / "ragas_non_llm_retrieval_resultsII.xlsx"

# Environment variables can override defaults. CLI options override both.
EXCEL_DIR = base.EXCEL_DIR
INPUT_FILE = Path(os.getenv("RAGAS_GENERATION_INPUT_FILE",
                            str(EXCEL_DIR / "ragas_dataset_retrieved_validzII.xlsx"))).expanduser()
OUTPUT_FILE = Path(os.getenv("RAGAS_GENERATION_OUTPUT_FILE",
                             str(EXCEL_DIR / "Hasil_Evaluasi_RAGAS_II.xlsx"))).expanduser()
INPUT_SHEET = os.getenv("RAGAS_INPUT_SHEET", "Dataset Evaluasi")

RETRIEVED_CONTEXTS_COLUMN = "retrieved_contexts"
REFERENCE_CONTEXTS_COLUMN = "reference_contexts"

SIMILARITY_THRESHOLD = float(os.getenv("RAGAS_SIMILARITY_THRESHOLD", "0.50"))
LOG_LEVEL = os.getenv("RAGAS_LOG_LEVEL", "INFO").upper()

GROUP_COLUMNS = ["language", "topic", "canonical_question_id"]
VALID_EVALUATION_STATUSES = {"success", "scored_empty_retrieval"}


# ---------------------------------------------------------------------------
# LOGGING
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.INFO),
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("ragas_non_llm_retrieval")


# ---------------------------------------------------------------------------
# INPUT HELPERS
# ---------------------------------------------------------------------------

def is_missing(value: Any) -> bool:
    """Return True for scalar NA values without breaking on lists/dicts."""
    if value is None:
        return True
    if isinstance(value, str):
        return not value.strip()
    if isinstance(value, (list, tuple, dict, set)):
        return False

    try:
        missing = pd.isna(value)
    except (TypeError, ValueError):
        return False

    if isinstance(missing, bool):
        return missing
    # Covers numpy.bool_ without importing NumPy directly.
    if hasattr(missing, "item"):
        try:
            return bool(missing.item())
        except (TypeError, ValueError):
            return False
    return False


def parse_text_list(value: Any, column_name: str, row_number: int) -> list[str]:
    """Parse list-like Excel/CSV/JSONL cells into a clean list of strings."""
    if is_missing(value):
        return []

    parsed: Any = value
    if isinstance(value, str):
        raw = value.strip()
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            try:
                parsed = ast.literal_eval(raw)
            except (ValueError, SyntaxError):
                # A regular sentence is one context. Malformed list/object syntax
                # must not silently turn into one giant context.
                if raw.startswith(("[", "{")):
                    raise ValueError(
                        f"Isi '{column_name}' pada baris {row_number} tampak seperti "
                        "JSON/list tetapi formatnya tidak valid. Periksa tanda kutip "
                        "dan karakter escape pada sel tersebut."
                    )
                parsed = [raw]

    if isinstance(parsed, str):
        parsed = [parsed]

    if not isinstance(parsed, (list, tuple)):
        raise ValueError(
            f"Kolom '{column_name}' pada baris {row_number} harus berupa list teks, "
            "contoh: [\"chunk acuan 1\", \"chunk acuan 2\"]."
        )

    cleaned: list[str] = []
    for item_index, item in enumerate(parsed, start=1):
        if item is None:
            continue
        if not isinstance(item, str):
            raise ValueError(
                f"Item ke-{item_index} di '{column_name}' baris {row_number} "
                f"bukan teks (tipe: {type(item).__name__})."
            )
        text = item.strip()
        if text:
            cleaned.append(text)

    return cleaned


def resolve_input_sheet(path: Path, requested_sheet: str) -> str | int:
    """Validate the configured Excel sheet and return its exact name."""
    if path.suffix.lower() not in {".xlsx", ".xlsm"}:
        return 0

    try:
        excel_file = pd.ExcelFile(path)
    except Exception as exc:
        raise RuntimeError(f"Tidak dapat membuka workbook Excel '{path}': {exc}") from exc

    sheet_names = excel_file.sheet_names
    if requested_sheet in sheet_names:
        return requested_sheet

    # Helpful fallback only when the workbook has a single sheet.
    if len(sheet_names) == 1:
        logger.warning(
            "Sheet '%s' tidak ditemukan. Workbook hanya memiliki satu sheet '%s'; sheet tersebut digunakan.",
            requested_sheet,
            sheet_names[0],
        )
        return sheet_names[0]

    raise ValueError(
        f"Sheet '{requested_sheet}' tidak ditemukan pada workbook. "
        f"Sheet yang tersedia: {', '.join(sheet_names)}. "
        "Atur INPUT_SHEET atau gunakan parameter --sheet."
    )


def load_input(path: Path, sheet_name: str) -> pd.DataFrame:
    """Load the requested dataset sheet or supported flat-file format."""
    path = path.expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(
            f"File input tidak ditemukan: {path}\n"
            "Pastikan file Excel berada satu folder dengan script, atau jalankan "
            "script dengan --input <path_file>."
        )

    suffix = path.suffix.lower()
    if suffix in {".xlsx", ".xlsm"}:
        actual_sheet = resolve_input_sheet(path, sheet_name)
        df = pd.read_excel(path, sheet_name=actual_sheet, engine="openpyxl")
    elif suffix == ".csv":
        df = pd.read_csv(path, encoding="utf-8-sig")
    elif suffix == ".jsonl":
        records: list[dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"JSONL tidak valid pada baris {line_number}: {exc}"
                    ) from exc
                if not isinstance(record, dict):
                    raise ValueError(
                        f"JSONL baris {line_number} harus berupa object JSON, bukan {type(record).__name__}."
                    )
                records.append(record)
        df = pd.DataFrame(records)
    else:
        raise ValueError("Format input harus .xlsx, .xlsm, .csv, atau .jsonl.")

    if df.empty:
        raise ValueError("Dataset kosong. Tidak ada baris untuk dievaluasi.")

    # Trim accidental spaces in Excel header cells.
    df.columns = [str(column).strip() for column in df.columns]
    return df


def normalize_rows(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Validate fields and parse context arrays while retaining row metadata."""
    if RETRIEVED_CONTEXTS_COLUMN not in df.columns:
        alternative = next(
            (name for name in ("contexts", "retrieved_context") if name in df.columns),
            None,
        )
        if alternative:
            logger.warning(
                "Kolom '%s' tidak ditemukan; menggunakan kolom '%s'.",
                RETRIEVED_CONTEXTS_COLUMN,
                alternative,
            )
            df = df.rename(columns={alternative: RETRIEVED_CONTEXTS_COLUMN})
        else:
            raise ValueError(
                f"Kolom wajib '{RETRIEVED_CONTEXTS_COLUMN}' tidak ditemukan. "
                f"Kolom yang tersedia: {list(df.columns)}"
            )

    if REFERENCE_CONTEXTS_COLUMN not in df.columns:
        raise ValueError(
            f"Kolom wajib '{REFERENCE_CONTEXTS_COLUMN}' tidak ditemukan. "
            "Gunakan workbook yang sudah dilengkapi reference_contexts."
        )

    normalized: list[dict[str, Any]] = []
    for position, (_, row) in enumerate(df.iterrows(), start=1):
        item = row.to_dict()
        try:
            retrieved = parse_text_list(
                item.get(RETRIEVED_CONTEXTS_COLUMN), RETRIEVED_CONTEXTS_COLUMN, position + 1
            )
            reference_contexts = parse_text_list(
                item.get(REFERENCE_CONTEXTS_COLUMN), REFERENCE_CONTEXTS_COLUMN, position + 1
            )
        except ValueError as exc:
            raise ValueError(str(exc)) from exc

        item[RETRIEVED_CONTEXTS_COLUMN] = retrieved
        item[REFERENCE_CONTEXTS_COLUMN] = reference_contexts
        item["_source_row"] = position + 1

        if is_missing(item.get("row_id")):
            fallback_id = item.get("question_id")
            item["row_id"] = str(fallback_id) if not is_missing(fallback_id) else f"ROW-{position:04d}"

        normalized.append(item)

    if not any(item[REFERENCE_CONTEXTS_COLUMN] for item in normalized):
        raise ValueError(
            "Kolom 'reference_contexts' ditemukan, tetapi seluruh baris kosong. "
            "Isi konteks acuan SOP terlebih dahulu."
        )

    return normalized


def validate_configuration() -> None:
    if not 0.0 <= SIMILARITY_THRESHOLD <= 1.0:
        raise ValueError(
            f"SIMILARITY_THRESHOLD harus berada pada rentang 0 sampai 1; saat ini {SIMILARITY_THRESHOLD}."
        )


def print_dataset_diagnostics(rows: list[dict[str, Any]]) -> None:
    total = len(rows)
    no_retrieved = sum(not row[RETRIEVED_CONTEXTS_COLUMN] for row in rows)
    no_reference = sum(not row[REFERENCE_CONTEXTS_COLUMN] for row in rows)

    logger.info("Jumlah baris dataset          : %s", total)
    logger.info("Baris tanpa retrieved context : %s", no_retrieved)
    logger.info("Baris tanpa reference context : %s", no_reference)

    for column in ("language", "topic"):
        groups = sorted(
            {
                str(row.get(column)).strip()
                for row in rows
                if not is_missing(row.get(column))
            }
        )
        if groups:
            logger.info("%s (%s): %s", column, len(groups), ", ".join(groups))

    status_counts: dict[str, int] = {}
    for row in rows:
        status = row.get("reference_context_status")
        if not is_missing(status):
            key = str(status).strip()
            status_counts[key] = status_counts.get(key, 0) + 1
    if status_counts:
        logger.info("Status reference context: %s", status_counts)


# ---------------------------------------------------------------------------
# RAGAS METRIC LOADING AND SCORING
# ---------------------------------------------------------------------------

def load_ragas_components():
    """Import the RAGAS Non-LLM metrics with an actionable dependency message."""
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=DeprecationWarning)
            try:
                from ragas import SingleTurnSample
            except ImportError:
                from ragas.dataset_schema import SingleTurnSample

            from ragas.metrics import (
                NonLLMContextPrecisionWithReference,
                NonLLMContextRecall,
            )
    except ImportError as exc:
        raise RuntimeError(
            "Dependency RAGAS belum siap. Instal dependency menggunakan:\n"
            "python -m pip install -r requirements_ragas_non_llm.txt\n"
            "Pastikan rapidfuzz ikut terpasang untuk metric Non-LLM."
        ) from exc

    return SingleTurnSample, NonLLMContextPrecisionWithReference, NonLLMContextRecall


def safe_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    return numeric if math.isfinite(numeric) else None


async def evaluate_dataset(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Evaluate every row; isolate metric failures so other rows continue."""
    SingleTurnSample, PrecisionMetric, RecallMetric = load_ragas_components()

    precision_metric = PrecisionMetric(threshold=SIMILARITY_THRESHOLD)
    recall_metric = RecallMetric(threshold=SIMILARITY_THRESHOLD)

    output_rows: list[dict[str, Any]] = []
    total = len(rows)

    for position, item in enumerate(rows, start=1):
        retrieved_contexts = item[RETRIEVED_CONTEXTS_COLUMN]
        reference_contexts = item[REFERENCE_CONTEXTS_COLUMN]

        result = {
            key: value
            for key, value in item.items()
            if not key.startswith("_")
        }
        result["retrieved_context_count_parsed"] = len(retrieved_contexts)
        result["reference_context_count_parsed"] = len(reference_contexts)
        result["context_precision"] = None
        result["context_recall"] = None
        result["evaluation_status"] = "pending"
        result["evaluation_error"] = None

        if not reference_contexts:
            result["evaluation_status"] = "skipped_missing_reference_contexts"
            result["evaluation_error"] = (
                "reference_contexts kosong; metrik Non-LLM membutuhkan konteks acuan SOP."
            )
            output_rows.append(result)
            logger.warning(
                "[%s/%s] %s dilewati: reference_contexts kosong",
                position, total, result.get("row_id"),
            )
            continue

        # Explicit convention for a failed retrieval: no retrieved chunks means
        # no relevant chunk was retrieved, so both scores are recorded as 0.
        if not retrieved_contexts:
            result["context_precision"] = 0.0
            result["context_recall"] = 0.0
            result["evaluation_status"] = "scored_empty_retrieval"
            result["evaluation_error"] = None
            output_rows.append(result)
            logger.info(
                "[%s/%s] %s | retrieval kosong -> CP=0.0000, CR=0.0000",
                position, total, result.get("row_id"),
            )
            continue

        try:
            sample = SingleTurnSample(
                retrieved_contexts=retrieved_contexts,
                reference_contexts=reference_contexts,
            )
        except Exception as exc:
            result["evaluation_status"] = "error_sample_creation"
            result["evaluation_error"] = f"{type(exc).__name__}: {exc}"
            output_rows.append(result)
            logger.exception(
                "[%s/%s] Gagal membuat SingleTurnSample untuk %s",
                position, total, result.get("row_id"),
            )
            continue

        metric_errors: list[str] = []

        try:
            cp_value = await precision_metric.single_turn_ascore(sample)
            result["context_precision"] = safe_float(cp_value)
            if result["context_precision"] is None:
                metric_errors.append("Context Precision mengembalikan nilai kosong/NaN.")
        except Exception as exc:
            metric_errors.append(f"Context Precision: {type(exc).__name__}: {exc}")
            logger.exception(
                "[%s/%s] Context Precision gagal pada %s",
                position, total, result.get("row_id"),
            )

        try:
            cr_value = await recall_metric.single_turn_ascore(sample)
            result["context_recall"] = safe_float(cr_value)
            if result["context_recall"] is None:
                metric_errors.append("Context Recall mengembalikan nilai kosong/NaN.")
        except Exception as exc:
            metric_errors.append(f"Context Recall: {type(exc).__name__}: {exc}")
            logger.exception(
                "[%s/%s] Context Recall gagal pada %s",
                position, total, result.get("row_id"),
            )

        if not metric_errors:
            result["evaluation_status"] = "success"
            result["evaluation_error"] = None
        elif result["context_precision"] is not None or result["context_recall"] is not None:
            result["evaluation_status"] = "partial_error"
            result["evaluation_error"] = " | ".join(metric_errors)
        else:
            result["evaluation_status"] = "error"
            result["evaluation_error"] = " | ".join(metric_errors)

        output_rows.append(result)
        logger.info(
            "[%s/%s] %s | CP=%s | CR=%s | status=%s",
            position,
            total,
            result.get("row_id"),
            result["context_precision"],
            result["context_recall"],
            result["evaluation_status"],
        )

    return output_rows


# ---------------------------------------------------------------------------
# SUMMARY AND EXCEL REPORT
# ---------------------------------------------------------------------------

def results_dataframe(results: list[dict[str, Any]]) -> pd.DataFrame:
    df = pd.DataFrame(results)
    for column in (RETRIEVED_CONTEXTS_COLUMN, REFERENCE_CONTEXTS_COLUMN):
        if column in df.columns:
            df[column] = df[column].apply(
                lambda value: json.dumps(value, ensure_ascii=False) if isinstance(value, (list, tuple)) else value
            )
    return df


def valid_results(results_df: pd.DataFrame) -> pd.DataFrame:
    if results_df.empty:
        return results_df.copy()
    return results_df[results_df["evaluation_status"].isin(VALID_EVALUATION_STATUSES)].copy()


def build_overall_summary(results_df: pd.DataFrame) -> pd.DataFrame:
    valid = valid_results(results_df)
    records: list[dict[str, Any]] = []

    for metric in ("context_precision", "context_recall"):
        values = pd.to_numeric(valid.get(metric, pd.Series(dtype=float)), errors="coerce").dropna()
        records.append(
            {
                "metric": metric,
                "evaluated_rows": int(values.count()),
                "mean": float(values.mean()) if not values.empty else None,
                "median": float(values.median()) if not values.empty else None,
                "std": float(values.std(ddof=1)) if len(values) > 1 else (0.0 if len(values) == 1 else None),
                "minimum": float(values.min()) if not values.empty else None,
                "maximum": float(values.max()) if not values.empty else None,
            }
        )

    return pd.DataFrame(records)


def build_group_summary(results_df: pd.DataFrame, group_columns: list[str]) -> pd.DataFrame:
    available = [column for column in group_columns if column in results_df.columns]
    if not available:
        return pd.DataFrame()

    valid = valid_results(results_df)
    if valid.empty:
        return pd.DataFrame()

    aggregations: dict[str, tuple[str, str]] = {
        "evaluated_rows": ("row_id", "count"),
        "context_precision_mean": ("context_precision", "mean"),
        "context_recall_mean": ("context_recall", "mean"),
        "context_precision_median": ("context_precision", "median"),
        "context_recall_median": ("context_recall", "median"),
    }

    grouped = valid.groupby(available, dropna=False).agg(**aggregations).reset_index()
    return grouped


def build_diagnostics(results_df: pd.DataFrame) -> pd.DataFrame:
    if results_df.empty:
        return pd.DataFrame(columns=["evaluation_status", "row_count"])
    return (
        results_df.groupby("evaluation_status", dropna=False)
        .size()
        .reset_index(name="row_count")
        .sort_values("evaluation_status")
    )


def apply_workbook_formatting(writer: pd.ExcelWriter) -> None:
    """Apply consistent styling and readable column widths to all report sheets."""
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    score_names = {
        "context_precision", "context_recall", "mean", "median", "std",
        "minimum", "maximum", "context_precision_mean", "context_recall_mean",
        "context_precision_median", "context_recall_median",
        "CP_mean", "CP_median", "CP_std", "CP_min", "CP_max",
        "CR_mean", "CR_median", "CR_std", "CR_min", "CR_max", "share",
    }

    for worksheet in writer.book.worksheets:
        worksheet.freeze_panes = "A2"
        worksheet.auto_filter.ref = worksheet.dimensions

        for cell in worksheet[1]:
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = PatternFill("solid", fgColor="243B53")
            cell.alignment = Alignment(vertical="center", horizontal="center", wrap_text=True)
        worksheet.row_dimensions[1].height = 32

        for column_index, column_cells in enumerate(worksheet.columns, start=1):
            header = str(column_cells[0].value or "")
            sample_values = [
                str(cell.value) if cell.value is not None else ""
                for cell in list(column_cells)[1: min(len(column_cells), 80)]
            ]
            max_length = max([len(header), *(len(value) for value in sample_values)], default=12)
            width = min(max(max_length + 2, 12), 52)

            if header in {RETRIEVED_CONTEXTS_COLUMN, REFERENCE_CONTEXTS_COLUMN, "evaluation_error"}:
                width = 55
            elif header in {"question", "reference", "reference_source_section"}:
                width = 42
            elif header in {"source_quality_note", "audit_note"}:
                width = 48

            worksheet.column_dimensions[get_column_letter(column_index)].width = width

        header_map = {cell.value: cell.column for cell in worksheet[1]}
        for score_name in score_names:
            if score_name in header_map:
                column_index = header_map[score_name]
                for row_index in range(2, worksheet.max_row + 1):
                    worksheet.cell(row=row_index, column=column_index).number_format = "0.00%"

        # Keep long context payloads wrapped in detail output.
        for header_name in (RETRIEVED_CONTEXTS_COLUMN, REFERENCE_CONTEXTS_COLUMN, "evaluation_error"):
            if header_name in header_map:
                column_index = header_map[header_name]
                for row_index in range(2, worksheet.max_row + 1):
                    worksheet.cell(row=row_index, column=column_index).alignment = Alignment(
                        vertical="top", wrap_text=True
                    )


def _score_distribution(values: pd.Series) -> dict[str, int]:
    numeric = pd.to_numeric(values, errors="coerce").dropna()
    return {
        "zero": int((numeric <= 1e-9).sum()),
        "gt0_lt50": int(((numeric > 1e-9) & (numeric < 0.50)).sum()),
        "ge50_lt80": int(((numeric >= 0.50) & (numeric < 0.80)).sum()),
        "ge80_lt100": int(((numeric >= 0.80) & (numeric < 0.999999)).sum()),
        "approx100": int((numeric >= 0.999999).sum()),
    }


def build_language_detailed_summary(results_df: pd.DataFrame) -> pd.DataFrame:
    valid = valid_results(results_df)
    if valid.empty or "language" not in valid.columns:
        return pd.DataFrame()
    records: list[dict[str, Any]] = []
    for language, group in valid.groupby("language", dropna=False, sort=True):
        record: dict[str, Any] = {"language": str(language), "evaluated_questions": int(len(group))}
        for metric, prefix in (("context_precision", "CP"), ("context_recall", "CR")):
            values = pd.to_numeric(group[metric], errors="coerce").dropna()
            record[f"{prefix}_valid_scores"] = int(values.count())
            record[f"{prefix}_mean"] = float(values.mean()) if not values.empty else None
            record[f"{prefix}_median"] = float(values.median()) if not values.empty else None
            record[f"{prefix}_std"] = float(values.std(ddof=1)) if len(values) > 1 else (0.0 if len(values) == 1 else None)
            record[f"{prefix}_min"] = float(values.min()) if not values.empty else None
            record[f"{prefix}_max"] = float(values.max()) if not values.empty else None
            bands = _score_distribution(values)
            record[f"{prefix}_zero"] = bands["zero"]
            record[f"{prefix}_gt0_lt50"] = bands["gt0_lt50"]
            record[f"{prefix}_50_to_lt80"] = bands["ge50_lt80"]
            record[f"{prefix}_80_to_lt100"] = bands["ge80_lt100"]
            record[f"{prefix}_approximately_100"] = bands["approx100"]
        records.append(record)
    return pd.DataFrame(records)


def build_language_topic_detailed(results_df: pd.DataFrame) -> pd.DataFrame:
    valid = valid_results(results_df)
    if valid.empty or not {"language", "topic"}.issubset(valid.columns):
        return pd.DataFrame()
    records: list[dict[str, Any]] = []
    for (language, topic), group in valid.groupby(["language", "topic"], dropna=False, sort=True):
        cp = pd.to_numeric(group["context_precision"], errors="coerce").dropna()
        cr = pd.to_numeric(group["context_recall"], errors="coerce").dropna()
        records.append({
            "language": str(language), "topic": str(topic), "question_count": int(len(group)),
            "CP_mean": float(cp.mean()) if not cp.empty else None,
            "CP_median": float(cp.median()) if not cp.empty else None,
            "CP_min": float(cp.min()) if not cp.empty else None,
            "CP_max": float(cp.max()) if not cp.empty else None,
            "CP_zero_count": int((cp <= 1e-9).sum()),
            "CP_below_80_count": int((cp < 0.80).sum()),
            "CR_mean": float(cr.mean()) if not cr.empty else None,
            "CR_median": float(cr.median()) if not cr.empty else None,
            "CR_min": float(cr.min()) if not cr.empty else None,
            "CR_max": float(cr.max()) if not cr.empty else None,
            "CR_zero_count": int((cr <= 1e-9).sum()),
            "CR_below_100_count": int((cr < 0.999999).sum()),
        })
    return pd.DataFrame(records)


def build_score_distribution_report(results_df: pd.DataFrame) -> pd.DataFrame:
    valid = valid_results(results_df)
    if valid.empty or "language" not in valid.columns:
        return pd.DataFrame()
    bands = [
        ("0%", lambda x: x <= 1e-9),
        (">0% to <50%", lambda x: 1e-9 < x < 0.50),
        ("50% to <80%", lambda x: 0.50 <= x < 0.80),
        ("80% to <100%", lambda x: 0.80 <= x < 0.999999),
        ("approximately 100%", lambda x: x >= 0.999999),
    ]
    records: list[dict[str, Any]] = []
    for language, group in valid.groupby("language", dropna=False, sort=True):
        for metric, label in (("context_precision", "Context Precision"), ("context_recall", "Context Recall")):
            values = pd.to_numeric(group[metric], errors="coerce").dropna().tolist()
            for band_name, predicate in bands:
                count = sum(1 for value in values if predicate(float(value)))
                records.append({
                    "language": str(language), "metric": label, "score_band": band_name,
                    "question_count": int(count), "share": count / len(values) if values else None,
                })
    return pd.DataFrame(records)


def build_low_score_audit(results_df: pd.DataFrame) -> pd.DataFrame:
    valid = valid_results(results_df).copy()
    if valid.empty:
        return pd.DataFrame()
    cp = pd.to_numeric(valid["context_precision"], errors="coerce")
    cr = pd.to_numeric(valid["context_recall"], errors="coerce")
    low = valid[(cp < 0.80) | (cr < 0.999999)].copy()
    low["audit_reason"] = low.apply(
        lambda row: "; ".join(reason for reason, condition in (
            ("Context Precision < 80%", pd.notna(row.get("context_precision")) and float(row["context_precision"]) < 0.80),
            ("Context Recall < 100%", pd.notna(row.get("context_recall")) and float(row["context_recall"]) < 0.999999),
        ) if condition), axis=1,
    )
    preferred = [
        "language", "question_id", "canonical_question_id", "topic", "question",
        "context_precision", "context_recall", "context_count", "reference_context_count",
        "reference_source_pages", "reference_source_section", "audit_reason",
        RETRIEVED_CONTEXTS_COLUMN, REFERENCE_CONTEXTS_COLUMN,
    ]
    columns = [column for column in preferred if column in low.columns]
    sort_columns = [column for column in ("language", "context_precision", "context_recall") if column in low.columns]
    return low[columns].sort_values(sort_columns)


def _language_sheet_name(language: Any) -> str:
    text = str(language or "Unknown").strip()
    aliases = {
        "Indonesian": "Detail Indonesian", "English": "Detail English",
        "Chinese": "Detail Chinese", "Japanese": "Detail Japanese", "Russian": "Detail Russian",
    }
    if text in aliases:
        return aliases[text]
    safe = re.sub(r"[\\/*?:\[\]]", "_", text)
    return ("Detail " + safe)[:31]


def write_report(results: list[dict[str, Any]], output_path: Path) -> None:
    output_path = output_path.expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    detail_df = results_dataframe(results)
    raw_df = pd.DataFrame(results)
    overall_summary = build_overall_summary(raw_df)
    by_language = build_group_summary(raw_df, ["language"])
    by_topic = build_group_summary(raw_df, ["topic"])
    by_language_topic = build_group_summary(raw_df, ["language", "topic"])
    by_canonical_question = build_group_summary(raw_df, ["canonical_question_id"])
    diagnostics = build_diagnostics(raw_df)

    language_detailed = build_language_detailed_summary(raw_df)
    language_topic_detailed = build_language_topic_detailed(raw_df)
    score_distribution = build_score_distribution_report(raw_df)
    low_score_audit = build_low_score_audit(detail_df)

    error_statuses = {"partial_error", "error", "error_sample_creation", "skipped_missing_reference_contexts"}
    errors_df = detail_df[detail_df["evaluation_status"].isin(error_statuses)].copy()
    metadata_df = pd.DataFrame([
        {"setting": "metric_framework", "value": "RAGAS built-in Non-LLM metrics"},
        {"setting": "ragas_metrics", "value": "NonLLMContextPrecisionWithReference; NonLLMContextRecall"},
        {"setting": "llm_judge", "value": "Not used"},
        {"setting": "similarity_threshold", "value": SIMILARITY_THRESHOLD},
        {"setting": "input_sheet", "value": INPUT_SHEET},
        {"setting": "aggregation", "value": "Macro-average across successfully evaluated rows"},
        {"setting": "empty_retrieval_policy", "value": "CP=0 and CR=0 when reference contexts exist but retrieved contexts are empty"},
        {"setting": "reference_context_requirement", "value": "Non-empty source/SOP text chunks"},
        {"setting": "score_bands", "value": "0; >0-<0.50; 0.50-<0.80; 0.80-<0.999999; >=0.999999 treated as approximately 100%"},
        {"setting": "language_detail_sheets", "value": "A separate question-level detail sheet is created for each language."},
    ])

    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        detail_df.to_excel(writer, sheet_name="RAGAS Results", index=False)
        overall_summary.to_excel(writer, sheet_name="RAGAS Summary", index=False)
        if not by_language.empty:
            by_language.to_excel(writer, sheet_name="By Language", index=False)
        if not language_detailed.empty:
            language_detailed.to_excel(writer, sheet_name="Language Summary Detailed", index=False)
        if not by_topic.empty:
            by_topic.to_excel(writer, sheet_name="By Topic", index=False)
        if not by_language_topic.empty:
            by_language_topic.to_excel(writer, sheet_name="By Language Topic", index=False)
        if not language_topic_detailed.empty:
            language_topic_detailed.to_excel(writer, sheet_name="Language Topic Detail", index=False)
        if not by_canonical_question.empty:
            by_canonical_question.to_excel(writer, sheet_name="By Canonical Question", index=False)
        if not score_distribution.empty:
            score_distribution.to_excel(writer, sheet_name="Score Distribution", index=False)
        if not low_score_audit.empty:
            low_score_audit.to_excel(writer, sheet_name="Low Score Audit", index=False)

        if "language" in detail_df.columns:
            valid_detail = detail_df[detail_df["evaluation_status"].isin(VALID_EVALUATION_STATUSES)].copy()
            for language, language_df in valid_detail.groupby("language", dropna=False, sort=True):
                sort_columns = [c for c in ("canonical_question_id", "question_id") if c in language_df.columns]
                if sort_columns:
                    language_df = language_df.sort_values(sort_columns)
                language_df.to_excel(writer, sheet_name=_language_sheet_name(language), index=False)

        diagnostics.to_excel(writer, sheet_name="Evaluation Diagnostics", index=False)
        errors_df.to_excel(writer, sheet_name="Errors and Skipped", index=False)
        metadata_df.to_excel(writer, sheet_name="Run Metadata", index=False)
        apply_workbook_formatting(writer)

    logger.info("Laporan tersimpan: %s", output_path)


# ---------------------------------------------------------------------------
# COMMAND LINE / MAIN
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate retrieval using RAGAS built-in Non-LLM Context Precision and Context Recall."
    )
    parser.add_argument("--input", type=Path, default=INPUT_FILE, help="Path dataset Excel/CSV/JSONL.")
    parser.add_argument("--sheet", default=INPUT_SHEET, help="Nama sheet Excel; default: Dataset Evaluasi.")
    parser.add_argument("--output", type=Path, default=OUTPUT_FILE, help="Path file hasil .xlsx.")
    parser.add_argument("--limit", type=int, default=None, help="Batasi jumlah baris untuk uji coba awal.")
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Periksa struktur dataset tanpa memanggil metric RAGAS.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    try:
        validate_configuration()
        logger.info("Memulai pemeriksaan dataset evaluasi retrieval.")
        logger.info("Input  : %s", args.input.expanduser().resolve())
        logger.info("Sheet  : %s", args.sheet)
        logger.info("Output : %s", args.output.expanduser().resolve())
        logger.info("Metric : RAGAS Non-LLM Context Precision + Context Recall")
        logger.info("Threshold kemiripan teks: %.2f", SIMILARITY_THRESHOLD)
        logger.info("LLM/API key: tidak digunakan")

        raw_df = load_input(args.input, args.sheet)
        rows = normalize_rows(raw_df)

        if args.limit is not None:
            if args.limit < 1:
                raise ValueError("--limit harus berupa bilangan positif.")
            rows = rows[: args.limit]

        print_dataset_diagnostics(rows)

        if args.validate_only:
            logger.info("VALIDASI BERHASIL. Dataset siap diproses oleh metric RAGAS.")
            return 0

        logger.info("Menghitung metric untuk %s baris...", len(rows))
        evaluated = asyncio.run(evaluate_dataset(rows))
        write_report(evaluated, args.output)

        success_count = sum(row["evaluation_status"] == "success" for row in evaluated)
        empty_count = sum(row["evaluation_status"] == "scored_empty_retrieval" for row in evaluated)
        partial_count = sum(row["evaluation_status"] == "partial_error" for row in evaluated)
        error_count = sum(
            row["evaluation_status"] in {"error", "error_sample_creation"}
            for row in evaluated
        )
        skipped_count = sum(
            row["evaluation_status"] == "skipped_missing_reference_contexts"
            for row in evaluated
        )

        logger.info("=" * 64)
        logger.info("SELESAI")
        logger.info("Berhasil dinilai       : %s", success_count)
        logger.info("Retrieval kosong (0)   : %s", empty_count)
        logger.info("Sebagian metric error  : %s", partial_count)
        logger.info("Error                  : %s", error_count)
        logger.info("Dilewati               : %s", skipped_count)
        logger.info("File hasil             : %s", args.output.expanduser().resolve())
        logger.info("=" * 64)
        return 0 if error_count == 0 and partial_count == 0 else 2

    except Exception as exc:
        logger.error("Program dihentikan: %s: %s", type(exc).__name__, exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

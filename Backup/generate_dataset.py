from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd


# ============================================================
# PATH DAN KONFIGURASI
# ============================================================

# File ini dirancang berada satu tingkat di bawah folder utama project,
# misalnya: KanimChat/Backup/generate_dataset.py atau KanimChat/ragas_eval/generate_dataset.py
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

EXCEL_DIR = PROJECT_ROOT / "data" / "Excel"
DEFAULT_INPUT_FILES = [
    EXCEL_DIR / "kanim_ragas_K1_in_domain.xlsx",
    EXCEL_DIR / "kanim_ragas_K2_near_ood.xlsx",
    EXCEL_DIR / "kanim_ragas_K3_out_of_domain.xlsx",
]
OUTPUT_FILE = EXCEL_DIR / "kanim_ragas_answer_generation_90_batch15.xlsx"
CHECKPOINT_FILE = EXCEL_DIR / "kanim_ragas_answer_generation_90_batch15_checkpoint.xlsx"
SHEET_NAME = "Dataset Generation"
INPUT_SHEET_NAME = "Dataset"

# Satu request generation memproses maksimal 15 pertanyaan.
# Ukuran batch akan diperkecil otomatis bila prompt gabungan terlalu besar.
BATCH_SIZE = 15
MAX_BATCH_CHARS = 60_000
DELAY_SECONDS = 0.5
MAX_FAILED_BATCHES = 2
EXCEL_CELL_LIMIT = 32_000

CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
GENERATION_PROMPT_VERSION = "ragas-90-category-batch15-stream-timing-v2"
GENERATION_MODE = f"{GENERATION_PROMPT_VERSION}-n{BATCH_SIZE}"

PENDING = "__PENDING_BATCH_ANSWER__"
SLOT_Q, SLOT_C = "@@QUESTION_SLOT@@", "@@CONTEXT_SLOT@@"
ANSWER_RE = re.compile(
    r"<<<\s*ANSWER\s+(\d+)\s*>>>(.*?)<<<\s*END\s+\1\s*>>>",
    re.IGNORECASE | re.DOTALL,
)
END_MARKER_RE = re.compile(r"<<<\s*END\s+(\d+)\s*>>>", re.IGNORECASE)


# ============================================================
# UTILITAS UMUM
# ============================================================


def clean(value: Any) -> str:
    """Ubah nilai menjadi teks bersih tanpa karakter kontrol Excel."""
    if value is None or pd.isna(value):
        return ""
    return CONTROL_CHARS.sub("", str(value)).strip()


def normalized_key(value: Any) -> str:
    """Normalisasi sederhana untuk ID dan bahasa pada kunci checkpoint."""
    return clean(value)


def question_fingerprint(row: dict[str, Any] | pd.Series) -> str:
    """Sidik jari isi pertanyaan. Tidak bergantung pada versi kode/pipeline."""
    payload = {
        "question_id": clean(row.get("question_id", "")),
        "language": clean(row.get("language", "")),
        "topic": clean(row.get("topic", "")),
        "category": clean(row.get("category", "")),
        "category_key": clean(row.get("category_key", "")),
        "question": clean(row.get("question", "")),
        "reference": clean(row.get("reference", "")),
        "reference_contexts": clean(row.get("reference_contexts", "")),
        "heading_source": clean(row.get("heading_source", "")),
        "subheading_source": clean(row.get("subheading_source", "")),
        "source_pages": clean(row.get("source_pages", "")),
        "expected_retrieval": clean(row.get("expected_retrieval", "")),
        "expected_llm_call": clean(row.get("expected_llm_call", "")),
        "expected_behavior": clean(row.get("expected_behavior", "")),
        "evaluation_notes": clean(row.get("evaluation_notes", "")),
        "input_file": clean(row.get("input_file", "")),
        "generation_mode": clean(row.get("generation_mode", GENERATION_MODE)),
    }
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def checkpoint_key(row: dict[str, Any] | pd.Series) -> tuple[str, str]:
    return (
        normalized_key(row.get("question_id", "")),
        normalized_key(row.get("language", "")),
    )


def backup_existing_file(path: Path, label: str) -> Path | None:
    """Buat salinan timestamp sebelum file yang ada diperbarui."""
    if not path.exists():
        return None

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_path = path.with_name(f"{path.stem}_{label}_{timestamp}{path.suffix}")

    # Hindari menimpa backup jika dua proses dijalankan pada detik yang sama.
    counter = 1
    while backup_path.exists():
        backup_path = path.with_name(
            f"{path.stem}_{label}_{timestamp}_{counter}{path.suffix}"
        )
        counter += 1

    shutil.copy2(path, backup_path)
    print(f"[BACKUP] Salinan keamanan dibuat: {backup_path}")
    return backup_path


# ============================================================
# INPUT DATASET
# ============================================================


def load_questions(
    input_files: list[Path] | None = None,
    sheet_name: str = INPUT_SHEET_NAME,
) -> pd.DataFrame:
    """Muat workbook K1/K2/K3 dan petakan kolom ke format runner."""
    selected_files = [Path(path) for path in (input_files or DEFAULT_INPUT_FILES)]
    if not selected_files:
        raise ValueError("Daftar file input Excel kosong.")

    frames: list[pd.DataFrame] = []

    def source_column(frame: pd.DataFrame, name: str) -> pd.Series:
        if name in frame.columns:
            return frame[name].map(clean)
        return pd.Series([""] * len(frame), index=frame.index, dtype="object")

    for input_path in selected_files:
        if not input_path.exists():
            raise FileNotFoundError(
                f"File dataset tidak ditemukan: {input_path}\n"
                "Simpan workbook K1, K2, dan K3 ke folder data/Excel atau "
                "gunakan --input-files untuk menunjukkan lokasinya."
            )

        try:
            with pd.ExcelFile(input_path) as excel:
                selected_sheet = sheet_name
                if selected_sheet not in excel.sheet_names:
                    if len(excel.sheet_names) == 1:
                        selected_sheet = excel.sheet_names[0]
                    else:
                        raise ValueError(
                            f"Sheet '{sheet_name}' tidak ditemukan pada {input_path.name}. "
                            f"Sheet tersedia: {excel.sheet_names}"
                        )
                raw = pd.read_excel(excel, sheet_name=selected_sheet)
        except Exception as exc:
            raise RuntimeError(
                f"Gagal membaca workbook {input_path}: {type(exc).__name__}: {exc}"
            ) from exc

        raw.columns = [str(column).strip() for column in raw.columns]
        required = {"ID", "Kategori_Key", "user_input"}
        missing = required - set(raw.columns)
        if missing:
            raise ValueError(
                f"Workbook '{input_path.name}' tidak sesuai format dataset Kanim. "
                f"Kolom wajib yang hilang: {sorted(missing)}"
            )

        language_values = source_column(raw, "language")
        if not language_values.str.strip().ne("").any():
            language_values = source_column(raw, "Language")
        if not language_values.str.strip().ne("").any():
            language_values = source_column(raw, "Bahasa")
        if not language_values.str.strip().ne("").any():
            language_values = pd.Series(
                ["Indonesia"] * len(raw), index=raw.index, dtype="object"
            )

        topic_values = source_column(raw, "topic")
        if not topic_values.str.strip().ne("").any():
            topic_values = source_column(raw, "Topik")
        if not topic_values.str.strip().ne("").any():
            topic_values = source_column(raw, "Kategori_Key")

        mapped = pd.DataFrame({
            "question_id": source_column(raw, "ID"),
            "language": language_values,
            "topic": topic_values,
            "question": source_column(raw, "user_input"),
            "reference": source_column(raw, "reference"),
            "category": source_column(raw, "Kategori"),
            "category_key": source_column(raw, "Kategori_Key"),
            "reference_contexts": source_column(raw, "reference_contexts"),
            "heading_source": source_column(raw, "Heading_Sumber"),
            "subheading_source": source_column(raw, "Subheading_Sumber"),
            "source_pages": source_column(raw, "Halaman_Sumber"),
            "expected_retrieval": source_column(raw, "Expected_Retrieval"),
            "expected_llm_call": source_column(raw, "Expected_LLM_Call"),
            "expected_behavior": source_column(raw, "Expected_Behavior"),
            "evaluation_notes": source_column(raw, "Catatan_Evaluasi"),
            "input_file": [input_path.name] * len(raw),
        })

        mapped = mapped[mapped["question"].ne("")].copy()
        mapped = mapped[mapped["question_id"].ne("")].copy()
        if mapped.empty:
            print(f"[PERINGATAN] Tidak ada pertanyaan valid pada {input_path.name}; dilewati.")
            continue

        categories = sorted(set(mapped["category_key"]) - {""})
        if len(categories) > 1:
            raise ValueError(
                f"Workbook '{input_path.name}' berisi lebih dari satu Kategori_Key: "
                f"{categories}. Satu workbook seharusnya mewakili satu kategori."
            )
        if mapped["category_key"].eq("").any():
            raise ValueError(
                f"Workbook '{input_path.name}' memiliki baris tanpa Kategori_Key."
            )

        category_label = categories[0] if categories else "UNKNOWN"
        print(
            f"[INPUT] {input_path.name:<42} | "
            f"{category_label:<3} | {len(mapped):>3} pertanyaan"
        )
        frames.append(mapped)

    if not frames:
        raise ValueError("Tidak ada pertanyaan yang berhasil dibaca dari file Excel.")

    result = pd.concat(frames, ignore_index=True)
    duplicate_mask = result.duplicated(
        subset=["question_id", "language"], keep=False
    )
    if duplicate_mask.any():
        duplicates = result.loc[
            duplicate_mask,
            ["question_id", "category_key", "language", "question", "input_file"],
        ].head(20)
        raise ValueError(
            "Ditemukan ID pertanyaan duplikat antar-workbook. "
            "ID harus unik agar checkpoint tidak tertukar.\n"
            f"{duplicates.to_string(index=False)}"
        )

    result["generation_mode"] = GENERATION_MODE
    result.insert(0, "row_id", range(1, len(result) + 1))
    counts = result.groupby("category_key")["question_id"].count().to_dict()
    print(f"[INPUT] Total pertanyaan: {len(result)} | Distribusi kategori: {counts}")
    return result.reset_index(drop=True)

# ============================================================
# CHECKPOINT
# ============================================================


def read_checkpoint() -> pd.DataFrame:
    """Baca checkpoint. Jika file rusak, hentikan proses agar tidak tertimpa."""
    if not CHECKPOINT_FILE.exists():
        print("[INFO] Belum ada checkpoint. Proses akan dimulai dari awal.")
        return pd.DataFrame()

    try:
        with pd.ExcelFile(CHECKPOINT_FILE) as excel:
            if SHEET_NAME not in excel.sheet_names:
                raise ValueError(
                    f"Sheet '{SHEET_NAME}' tidak ditemukan. "
                    f"Sheet tersedia: {excel.sheet_names}"
                )
            checkpoint = pd.read_excel(excel, sheet_name=SHEET_NAME)
    except Exception as exc:
        raise RuntimeError(
            "Checkpoint ditemukan tetapi gagal dibaca. File asli tidak akan "
            "ditimpa. Tutup Excel yang sedang membuka file, periksa file, "
            "atau pulihkan dari backup.\n"
            f"Lokasi: {CHECKPOINT_FILE}\n"
            f"Detail: {type(exc).__name__}: {exc}"
        ) from exc

    required = {"question_id", "language", "generation_status"}
    missing = required - set(checkpoint.columns)
    if missing:
        raise RuntimeError(
            "Kolom wajib tidak tersedia pada checkpoint: "
            f"{sorted(missing)}. File tidak akan ditimpa."
        )

    return checkpoint


def plan_resume(
    questions: pd.DataFrame,
    checkpoint: pd.DataFrame,
    current_signature: str,
    strict_signature: bool = False,
) -> tuple[list[dict[str, Any]], pd.DataFrame, dict[str, int]]:
    """
    Tentukan baris yang dapat dipakai kembali.

    Mode default:
      - Jawaban success digunakan kembali jika question_id, language, topic,
        dan teks pertanyaan sama.
      - Perbedaan pipeline_signature hanya menghasilkan peringatan.
      - Error/pending/tidak ditemukan diproses ulang.

    Mode --strict-signature:
      - Jawaban success hanya digunakan jika signature juga sama.
    """
    if checkpoint.empty:
        return [], questions.copy(), {
            "checkpoint_rows": 0,
            "reused": 0,
            "signature_mismatch": 0,
            "stale_question": 0,
            "failed_or_missing": len(questions),
        }

    checkpoint_required = {
        "question_id", "language", "question", "generation_status"
    }
    missing = checkpoint_required - set(checkpoint.columns)
    if missing:
        print(
            "[PERINGATAN] Checkpoint tidak memiliki kolom untuk validasi isi "
            f"pertanyaan: {sorted(missing)}. Tidak ada baris yang akan digunakan ulang."
        )
        return [], questions.copy(), {
            "checkpoint_rows": len(checkpoint),
            "reused": 0,
            "signature_mismatch": 0,
            "stale_question": 0,
            "failed_or_missing": len(questions),
        }

    # Simpan kandidat success per (question_id, language).
    # Jika terdapat duplikat, kandidat success paling akhir yang cocok dipilih.
    candidates: dict[tuple[str, str], list[dict[str, Any]]] = {}

    for _, checkpoint_row in checkpoint.iterrows():
        row_dict = checkpoint_row.to_dict()
        key = checkpoint_key(row_dict)
        status = clean(row_dict.get("generation_status", "")).lower()
        if key[0] and key[1] and status == "success":
            candidates.setdefault(key, []).append(row_dict)

    reused_records: list[dict[str, Any]] = []
    pending_indices: list[int] = []
    signature_mismatch_count = 0
    stale_question_count = 0

    for index, source_row in questions.iterrows():
        source = source_row.to_dict()
        key = checkpoint_key(source)
        matching_candidate: dict[str, Any] | None = None
        saw_key = key in candidates

        # Cari dari yang paling baru ke yang paling lama.
        for candidate in reversed(candidates.get(key, [])):
            same_question = clean(candidate.get("question", "")) == clean(
                source.get("question", "")
            )

            # Topic ikut divalidasi bila tersedia pada checkpoint lama.
            if "topic" in checkpoint.columns:
                same_topic = clean(candidate.get("topic", "")) == clean(
                    source.get("topic", "")
                )
            else:
                same_topic = True

            same_generation_mode = (
                clean(candidate.get("generation_mode", ""))
                == clean(source.get("generation_mode", GENERATION_MODE))
            )
            if not (same_question and same_topic and same_generation_mode):
                continue

            old_signature = clean(candidate.get("pipeline_signature", ""))
            same_signature = old_signature == current_signature
            if strict_signature and not same_signature:
                continue

            matching_candidate = candidate
            break

        if matching_candidate is None:
            if saw_key:
                stale_question_count += 1
            pending_indices.append(index)
            continue

        old_signature = clean(matching_candidate.get("pipeline_signature", ""))
        signature_mismatch = old_signature != current_signature
        if signature_mismatch:
            signature_mismatch_count += 1

        # Ambil hasil teknis lama, tetapi metadata sumber diperbarui dari Excel
        # input saat ini agar topic/reference/row_id tidak tertinggal.
        merged = dict(matching_candidate)
        # Gunakan metadata lengkap dari workbook saat ini agar kategori, expected
        # behavior, dan reference_contexts tidak tertinggal di checkpoint lama.
        merged.update(source)
        merged.update(
            {
                "source_question_fingerprint": question_fingerprint(source),
                "current_pipeline_signature": current_signature,
                "resume_reused": True,
                "resume_signature_mismatch": signature_mismatch,
            }
        )
        reused_records.append(merged)

    pending = questions.loc[pending_indices].copy().reset_index(drop=True)

    stats = {
        "checkpoint_rows": len(checkpoint),
        "reused": len(reused_records),
        "signature_mismatch": signature_mismatch_count,
        "stale_question": stale_question_count,
        "failed_or_missing": len(pending),
    }
    return reused_records, pending, stats


# ============================================================
# SIGNATURE PIPELINE
# ============================================================


def pipeline_signature(batch_size: int | None = None) -> str:
    """Signature kode + ukuran batch + identitas file SQLite Knowledge Base."""
    digest = hashlib.sha256()
    active_batch_size = int(batch_size or BATCH_SIZE)
    digest.update(f"{GENERATION_PROMPT_VERSION}-n{active_batch_size}".encode("utf-8"))

    try:
        digest.update(Path(__file__).read_bytes())
    except OSError:
        digest.update(str(Path(__file__).resolve()).encode("utf-8"))

    for folder_name in ("retrival", "LLM"):
        folder = PROJECT_ROOT / folder_name
        if not folder.exists():
            continue
        for source_path in sorted(folder.glob("*.py")):
            try:
                digest.update(str(source_path.relative_to(PROJECT_ROOT)).encode("utf-8"))
                digest.update(source_path.read_bytes())
            except OSError:
                continue

    # Retrieval produksi memakai SQLite. Signature hanya membaca tabel sumber
    # Knowledge Base; query_logs/answer logs dikecualikan karena generator sendiri
    # menulis ke tabel tersebut selama run dan tidak boleh memicu invalidasi resume.
    try:
        import sqlite3
        from config import KNOWLEDGE_DB_PATH

        database_path = Path(KNOWLEDGE_DB_PATH).expanduser()
        digest.update(str(database_path.resolve()).encode("utf-8"))
        if database_path.exists():
            connection = sqlite3.connect(str(database_path), timeout=5)
            try:
                connection.execute("PRAGMA query_only = ON")
                schema_version = connection.execute(
                    "PRAGMA user_version"
                ).fetchone()[0]
                digest.update(f"schema:{schema_version}".encode("utf-8"))
                tables = {
                    row[0]
                    for row in connection.execute(
                        "SELECT name FROM sqlite_master WHERE type='table'"
                    ).fetchall()
                }
                source_tables = (
                    ("documents", "updated_at"),
                    ("headings", "updated_at"),
                    ("document_headings", "created_at"),
                    ("subheadings", "updated_at"),
                    ("document_subheadings", "created_at"),
                    ("chunks", "updated_at"),
                    ("chunk_embeddings", "created_at"),
                    ("aliases", "updated_at"),
                    ("heading_embeddings", "created_at"),
                    ("subheading_embeddings", "created_at"),
                    ("alias_embeddings", "created_at"),
                    ("ingestion_batches", "finished_at"),
                )
                for table_name, timestamp_column in source_tables:
                    if table_name not in tables:
                        continue
                    columns = {
                        row[1]
                        for row in connection.execute(
                            f"PRAGMA table_info({table_name})"
                        ).fetchall()
                    }
                    if timestamp_column in columns:
                        count, latest = connection.execute(
                            f"SELECT COUNT(*), MAX({timestamp_column}) FROM {table_name}"
                        ).fetchone()
                    else:
                        count = connection.execute(
                            f"SELECT COUNT(*) FROM {table_name}"
                        ).fetchone()[0]
                        latest = None
                    digest.update(
                        f"{table_name}:{count}:{latest}".encode("utf-8")
                    )
            finally:
                connection.close()
        else:
            digest.update(b"sqlite-knowledge-base-not-found")
    except Exception as exc:
        digest.update(
            f"sqlite-signature-unavailable:{type(exc).__name__}".encode("utf-8")
        )

    return digest.hexdigest()[:12]


def dataset_signature(questions: pd.DataFrame) -> str:
    """Stable signature for the exact input cases and their evaluation labels."""
    records = [
        question_fingerprint(row)
        for row in questions.to_dict("records")
    ]
    records.sort()
    payload = json.dumps(records, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def new_evaluation_run_id() -> str:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"HALLU-{timestamp}-{uuid.uuid4().hex[:8]}"


def persist_generation_record(
    service,
    output: dict[str, Any],
    raw_result: dict[str, Any] | None,
    run_id: str,
) -> dict[str, Any]:
    """Persist one actual retrieval/generation result to the existing KB query log."""
    result = dict(raw_result) if isinstance(raw_result, dict) else {}
    generation_status = clean(output.get("generation_status", ""))
    answer = clean(output.get("response", ""))

    if not result:
        result = {
            "status": "chatbot_error",
            "found": False,
            "effective_question": output.get("question", ""),
            "retrieval": {},
            "llm_generation_called": False,
        }

    retrieval_status = clean(output.get("retrieval_status", ""))
    if retrieval_status in {"", "exception"}:
        retrieval_status = clean(result.get("status", "")) or "chatbot_error"

    result["status"] = retrieval_status
    result["found"] = bool(output.get("found", result.get("found", False)))
    result["effective_question"] = (
        clean(result.get("effective_question"))
        or clean(output.get("question", ""))
    )
    result["answer"] = answer
    # The service uses this flag to decide whether a complete answer may enter
    # the "answered" admin list. A failed batch request must not be counted as
    # a successfully generated answer; the attempted call is retained below.
    result["llm_generation_called"] = bool(
        output.get("llm_called") and generation_status == "success"
    )

    timings = result.get("timings")
    if not isinstance(timings, dict):
        timings = {}
    timings.update({
        "generation_retrieval_seconds": output.get("seconds_retrieval", 0.0),
        "generation_llm_response_seconds": output.get("seconds_llm", 0.0),
        "generation_total_seconds": output.get("seconds_total", 0.0),
        "generation_response_time_method": output.get("response_time_method", ""),
        "generation_llm_attempts": output.get("llm_request_attempts", 0),
        "generation_llm_attempt_seconds_total": output.get(
            "llm_attempt_seconds_total", 0.0
        ),
        "generation_rate_limiter_wait_seconds": output.get(
            "rate_limiter_wait_seconds", 0.0
        ),
        "generation_batch_request_seconds": output.get(
            "batch_request_response_time_seconds", 0.0
        ),
    })
    result["timings"] = timings

    evaluation_metadata = {
        "topic": output.get("topic", ""),
        "category": output.get("category", ""),
        "category_key": output.get("category_key", ""),
        "expected_retrieval": output.get("expected_retrieval", ""),
        "expected_llm_call": output.get("expected_llm_call", ""),
        "expected_behavior": output.get("expected_behavior", ""),
        "evaluation_notes": output.get("evaluation_notes", ""),
        "reference": output.get("reference", ""),
        "reference_contexts": output.get("reference_contexts", ""),
        "heading_source": output.get("heading_source", ""),
        "subheading_source": output.get("subheading_source", ""),
        "source_pages": output.get("source_pages", ""),
        "input_file": output.get("input_file", ""),
        "generation_status": generation_status,
        "generation_mode": output.get("generation_mode", ""),
        "pipeline_signature": output.get("pipeline_signature", ""),
        "input_signature": output.get("evaluation_input_signature", ""),
        "llm_call_attempted": bool(output.get("llm_called")),
        "context_count": output.get("context_count", 0),
        "contexts_dropped_for_excel": output.get("contexts_dropped_for_excel", 0),
        "prompt_chars": output.get("prompt_chars", 0),
        "seconds_retrieval": output.get("seconds_retrieval", 0.0),
        "seconds_llm": output.get("seconds_llm", 0.0),
        "seconds_total": output.get("seconds_total", 0.0),
        "response_time_seconds": output.get("response_time_seconds", 0.0),
        "batch_request_response_time_seconds": output.get(
            "batch_request_response_time_seconds", 0.0
        ),
        "response_time_method": output.get("response_time_method", ""),
        "llm_request_attempts": output.get("llm_request_attempts", 0),
        "llm_response_mode": output.get("llm_response_mode", ""),
        "llm_response_batch_size": output.get("llm_response_batch_size", 0),
    }

    source_metadata = {
        "source_type": "HALLUCINATION_EVALUATION",
        "run_id": run_id,
        "question_id": clean(output.get("question_id", "")),
        "category": clean(output.get("category_key", "")).upper(),
        "language": clean(output.get("language", "")).lower(),
        "evaluation_metadata": evaluation_metadata,
    }

    return service.record_query(
        clean(output.get("question", "")),
        result,
        answer=answer,
        source_metadata=source_metadata,
    )


# ============================================================
# HOOK: RETRIEVAL TERPISAH DARI PEMANGGILAN LLM
# ============================================================


class _NoWait:
    def wait(self) -> None:
        return None


def install_batch_hooks(chatbot):
    """Tunda pemanggilan LLM saat retrieval, lalu kumpulkan prompt per batch."""
    import LLM.chatbot as chatbot_module
    from LLM.generator import generate_answer_stream as real_generate

    if not hasattr(chatbot_module, "generate_answer"):
        raise RuntimeError(
            "LLM/chatbot.py tidak memiliki generate_answer(); hook batch tidak dapat dipasang."
        )

    chatbot_module.generate_answer = lambda prompt: PENDING
    limiter = getattr(chatbot, "rate_limiter", None) or _NoWait()
    chatbot.rate_limiter = _NoWait()
    return real_generate, limiter


# ============================================================
# PEMBENTUK PROMPT BATCH
# ============================================================


def _strip_language_block(tail: str) -> str:
    """Hilangkan label bahasa tetap agar bahasa jawaban mengikuti tiap pertanyaan."""
    lines = tail.strip().splitlines()
    kept: list[str] = []
    skip_next = False

    for line in lines:
        if skip_next:
            skip_next = False
            if line.strip():
                continue

        if line.strip().upper().startswith("BAHASA JAWABAN"):
            skip_next = True
            continue

        if line.strip().upper() in ("JAWABAN:", "JAWABAN"):
            continue

        kept.append(line)

    return "\n".join(kept).strip()


def template_parts():
    """Pecah build_prompt menjadi aturan, label konteks, pemisah, dan penutup."""
    try:
        from LLM.prompt_builder import build_prompt

        prompt_template = build_prompt(question=SLOT_Q, context=SLOT_C)
    except Exception:
        return None

    if (
        prompt_template.count(SLOT_Q) != 1
        or prompt_template.count(SLOT_C) != 1
        or prompt_template.index(SLOT_C) > prompt_template.index(SLOT_Q)
    ):
        return None

    context_index = prompt_template.index(SLOT_C)
    question_index = prompt_template.index(SLOT_Q)
    head = prompt_template[:context_index].rstrip()
    middle = prompt_template[context_index + len(SLOT_C) : question_index]
    tail = prompt_template[question_index + len(SLOT_Q) :]

    lines = head.splitlines()
    label = lines[-1].strip() if lines else ""
    rules = "\n".join(lines[:-1]).rstrip()

    return {
        "rules": rules,
        "label": label,
        "middle": middle,
        "tail": _strip_language_block(tail),
    }


def build_batch_prompt(items: list[dict[str, Any]], parts) -> str:
    """Bangun satu prompt untuk beberapa pertanyaan independen."""
    count = len(items)
    output_blocks = [
        f"<<<ANSWER {index}>>>\n"
        f"Tulis jawaban lengkap untuk item {index} di sini.\n"
        f"<<<END {index}>>>"
        for index in range(1, count + 1)
    ]

    answer_format = (
        "FORMAT KELUARAN — WAJIB DIIKUTI\n"
        f"Terdapat tepat {count} item. Kerjakan setiap item secara independen.\n"
        "Untuk setiap item, gunakan HANYA context yang berada di dalam batas item tersebut. "
        "Jangan memindahkan fakta, angka, nama layanan, atau persyaratan dari item lain.\n"
        "Jawab dalam bahasa pertanyaan pada item masing-masing. Ikuti aturan sumber, gaya, "
        "dan format jawaban dari instruksi utama.\n"
        "Keluarkan tepat satu blok ANSWER untuk setiap nomor, sesuai urutan. "
        "Jangan mengubah nomor, jangan menghilangkan penanda, dan jangan menulis teks di luar blok.\n\n"
        + "\n\n".join(output_blocks)
    )

    if parts is None:
        item_blocks = [
            f"=== ITEM {index} ===\n"
            "PROMPT ITEM (berisi aturan, context, dan pertanyaan):\n"
            f"{item['prompt']}"
            for index, item in enumerate(items, 1)
        ]
        intro = (
            f"Jawab {count} item berikut secara independen. Setiap item mempunyai "
            "prompt lengkapnya sendiri. Jangan mencampur context atau jawaban antar-item."
        )
        return "\n\n".join([intro, *item_blocks, answer_format])

    item_blocks = []
    for index, item in enumerate(items, 1):
        question_id = str(item.get("question_id") or f"item-{index}")
        language = str(item.get("language") or "ikuti bahasa pertanyaan")
        item_blocks.append(
            f"=== ITEM {index} | ID={question_id} | BAHASA={language} ===\n"
            f"MULAI CONTEXT ITEM {index}\n"
            f"{parts['label']}\n{item['context']}\n"
            f"SELESAI CONTEXT ITEM {index}\n"
            f"{parts['middle']}"
            f"{item['question']}\n"
            f"SELESAI PERTANYAAN ITEM {index}"
        )

    sections = [parts["rules"], *item_blocks]
    if parts["tail"]:
        sections.append("INSTRUKSI PENUTUP (berlaku untuk setiap item)\n" + parts["tail"])
    sections.append(answer_format)
    return "\n\n".join(section for section in sections if section)


def parse_answers(response_text: str, expected_count: int) -> dict[int, str]:
    """Ambil hanya blok jawaban yang memiliki penanda awal dan akhir lengkap."""
    found: dict[int, str] = {}
    for match in ANSWER_RE.finditer(response_text or ""):
        index = int(match.group(1))
        body = clean(match.group(2))
        if 1 <= index <= expected_count and body and index not in found:
            found[index] = body
    return found


def group_by_size(
    items: list[dict[str, Any]],
    *,
    use_full_prompt: bool = False,
) -> list[list[dict[str, Any]]]:
    """Pecah batch jika estimasi isi prompt melewati batas aman."""
    groups: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    current_size = 0

    for item in items:
        if use_full_prompt:
            item_size = len(item.get("prompt", ""))
        else:
            # Pada template gabungan, aturan prompt dipakai sekali bersama-sama.
            item_size = len(item.get("context", "")) + len(item.get("question", ""))
        if current and current_size + item_size > MAX_BATCH_CHARS:
            groups.append(current)
            current = []
            current_size = 0

        current.append(item)
        current_size += item_size

    if current:
        groups.append(current)

    return groups


# ============================================================
# GENERASI LLM DENGAN RETRY DAN SPLIT BATCH
# ============================================================


def _record_call(
    prompt: str,
    call,
    wait,
    stats: dict[str, Any],
    item_keys: list[int],
) -> tuple[str, float, dict[int, float], float]:
    """Kirim satu request; catat completion latency item dan durasi request sukses."""
    wait_started = time.perf_counter()
    wait()
    wait_seconds = time.perf_counter() - wait_started
    request_started = time.perf_counter()

    try:
        payload = call(prompt, item_keys)
        item_completion_seconds: dict[int, float] = {}
        successful_request_seconds: float | None = None

        if isinstance(payload, tuple) and len(payload) == 3:
            response_text, item_completion_seconds, successful_request_seconds = payload
        elif isinstance(payload, tuple) and len(payload) == 2:
            response_text, item_completion_seconds = payload
        else:
            response_text = payload

        elapsed = time.perf_counter() - request_started
        normalized_times = {
            int(key): max(0.0, float(value))
            for key, value in (item_completion_seconds or {}).items()
        }
        request_seconds = (
            max(0.0, float(successful_request_seconds))
            if successful_request_seconds is not None
            else elapsed
        )
        return str(response_text or ""), elapsed, normalized_times, request_seconds
    finally:
        elapsed = time.perf_counter() - request_started
        stats["requests"] += 1
        stats["seconds"] += elapsed
        stats["prompt_chars"] += len(prompt)
        stats["last_request_seconds"] = elapsed

        item_metrics = stats.setdefault("item_metrics", {})
        for key in item_keys:
            metric = item_metrics.setdefault(
                key,
                {
                    "request_attempts": 0,
                    "attempt_seconds_total": 0.0,
                    "rate_limiter_wait_seconds": 0.0,
                },
            )
            metric["request_attempts"] += 1
            metric["attempt_seconds_total"] += elapsed
            metric["rate_limiter_wait_seconds"] += wait_seconds

def _split_for_retry(items: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    if len(items) <= 1:
        return [items]
    midpoint = max(1, len(items) // 2)
    return [items[:midpoint], items[midpoint:]]


def solve_items(
    items: list[dict[str, Any]], parts, call, wait, stats: dict[str, Any]
) -> dict[int, tuple[str | None, str]]:
    """Jawab batch; retry item yang hilang dengan batch lebih kecil."""
    if not items:
        return {}

    if len(items) == 1:
        item = items[0]
        try:
            response_text, attempt_seconds, item_times, request_seconds = _record_call(
                item["prompt"], call, wait, stats, [item["key"]]
            )
            answer = clean(response_text)
            if answer:
                item_seconds = item_times.get(item["key"], request_seconds)
                stats.setdefault("successful_response_seconds", {})[item["key"]] = item_seconds
                stats.setdefault("successful_batch_request_seconds", {})[item["key"]] = request_seconds
                stats.setdefault("successful_response_mode", {})[item["key"]] = "single_prompt"
                stats.setdefault("successful_response_timing_method", {})[item["key"]] = (
                    "stream_end_marker" if item["key"] in item_times else "single_request_complete"
                )
                stats.setdefault("successful_response_batch_size", {})[item["key"]] = 1
                return {item["key"]: (answer, "single_prompt")}
            return {item["key"]: (None, "jawaban kosong")}
        except Exception as exc:
            message = f"single_prompt_error: {type(exc).__name__}: {exc}"
            return {item["key"]: (None, message[:250])}

    prompt = build_batch_prompt(items, parts)
    try:
        response_text, attempt_seconds, item_times, request_seconds = _record_call(
            prompt,
            call,
            wait,
            stats,
            [item["key"] for item in items],
        )
    except Exception as exc:
        print(
            f"    [batch] API gagal untuk {len(items)} item "
            f"({type(exc).__name__}); batch dipecah untuk percobaan ulang."
        )
        result: dict[int, tuple[str | None, str]] = {}
        for smaller_group in _split_for_retry(items):
            result.update(solve_items(smaller_group, parts, call, wait, stats))
        return result

    parsed = parse_answers(response_text, len(items))
    result: dict[int, tuple[str | None, str]] = {}
    successful_seconds = stats.setdefault("successful_response_seconds", {})
    successful_batch_seconds = stats.setdefault("successful_batch_request_seconds", {})
    successful_modes = stats.setdefault("successful_response_mode", {})
    successful_timing = stats.setdefault("successful_response_timing_method", {})
    successful_sizes = stats.setdefault("successful_response_batch_size", {})

    for index, answer in parsed.items():
        item_key = items[index - 1]["key"]
        result[item_key] = (answer, "batch")
        item_seconds = item_times.get(item_key)
        if item_seconds is None:
            item_seconds = request_seconds
            timing_method = "batch_request_fallback"
        else:
            timing_method = "stream_end_marker"

        successful_seconds[item_key] = item_seconds
        successful_batch_seconds[item_key] = request_seconds
        successful_modes[item_key] = "batch"
        successful_timing[item_key] = timing_method
        successful_sizes[item_key] = len(items)

    missing = [item for index, item in enumerate(items, 1) if index not in parsed]
    if not missing:
        return result

    preview = re.sub(r"\s+", " ", str(response_text or "")).strip()[:300]
    print(
        f"    [batch] {len(missing)}/{len(items)} jawaban tidak terbaca; "
        f"cuplikan respons: {preview!r}"
    )

    retry_groups = (
        _split_for_retry(missing)
        if len(missing) == len(items)
        else [[item] for item in missing]
    )
    for smaller_group in retry_groups:
        result.update(solve_items(smaller_group, parts, call, wait, stats))

    return result

# ============================================================
# RETRIEVAL PER BARIS DAN PERSIAPAN JAWABAN
# ============================================================


def fit_contexts(contexts: list[str]) -> tuple[list[str], int]:
    """Buang konteks berperingkat paling rendah bila JSON melebihi batas sel Excel."""
    kept = list(contexts)
    while len(kept) > 1 and len(json.dumps(kept, ensure_ascii=False)) > EXCEL_CELL_LIMIT:
        kept.pop()
    return kept, len(contexts) - len(kept)


def prepare_row(
    chatbot,
    row: pd.Series,
    signature: str,
) -> tuple[dict[str, Any], dict[str, Any] | None, dict[str, Any]]:
    """Jalankan retrieval satu pertanyaan dan siapkan item untuk LLM bila diperlukan."""
    base = {
        "row_id": int(row["row_id"]),
        "question_id": clean(row["question_id"]),
        "language": clean(row["language"]),
        "topic": clean(row["topic"]),
        "question": clean(row["question"]),
        "reference": clean(row.get("reference", "")),
        "category": clean(row.get("category", "")),
        "category_key": clean(row.get("category_key", "")),
        "reference_contexts": clean(row.get("reference_contexts", "")),
        "heading_source": clean(row.get("heading_source", "")),
        "subheading_source": clean(row.get("subheading_source", "")),
        "source_pages": clean(row.get("source_pages", "")),
        "expected_retrieval": clean(row.get("expected_retrieval", "")),
        "expected_llm_call": clean(row.get("expected_llm_call", "")),
        "expected_behavior": clean(row.get("expected_behavior", "")),
        "evaluation_notes": clean(row.get("evaluation_notes", "")),
        "input_file": clean(row.get("input_file", "")),
        "pipeline_signature": signature,
        "current_pipeline_signature": signature,
        "evaluation_run_id": clean(row.get("evaluation_run_id", "")),
        "evaluation_input_signature": clean(row.get("evaluation_input_signature", "")),
        "generation_mode": GENERATION_MODE,
        "source_question_fingerprint": question_fingerprint(row),
        "resume_reused": False,
        "resume_signature_mismatch": False,
    }

    started = time.perf_counter()
    try:
        # Setiap pertanyaan berdiri sendiri, tanpa riwayat percakapan.
        reply = chatbot.ask(base["question"], evaluation=True)
    except Exception as exc:
        retrieval_seconds = time.perf_counter() - started
        return (
            {
                **base,
                "retrieved_contexts": "[]",
                "response": "",
                "generation_status": f"error: {type(exc).__name__}: {exc}"[:300],
                "llm_called": False,
                "found": False,
                "retrieval_status": "exception",
                "context_count": 0,
                "contexts_dropped_for_excel": 0,
                "prompt_chars": 0,
                "seconds_retrieval": round(retrieval_seconds, 3),
                "seconds_total": round(retrieval_seconds, 3),
                "seconds_llm": 0.0,
                "response_time_seconds": 0.0,
                "batch_request_response_time_seconds": 0.0,
                "response_time_method": "not_called",
                "llm_request_attempts": 0,
                "llm_attempt_seconds_total": 0.0,
                "rate_limiter_wait_seconds": 0.0,
                "llm_response_mode": "not_called",
                "llm_response_batch_size": 0,
            },
            None,
            {
                "status": "chatbot_error",
                "found": False,
                "effective_question": base["question"],
                "retrieval": {},
                "llm_generation_called": False,
                "timings": {"generation_retrieval_seconds": round(retrieval_seconds, 3)},
            },
        )

    retrieval_seconds = time.perf_counter() - started
    contexts, dropped = fit_contexts(
        [
            clean(context)
            for context in (reply.get("evaluation_contexts") or [])
            if clean(context)
        ]
    )
    analysis = reply.get("analysis") or {}
    score = reply.get("semantic_score") or {}
    prompt = reply.get("prompt") or ""
    needs_llm = bool(prompt) and reply.get("answer") == PENDING

    answer = "" if needs_llm else clean(reply.get("answer"))[:EXCEL_CELL_LIMIT]
    output = {
        **base,
        "retrieved_contexts": json.dumps(contexts, ensure_ascii=False),
        "response": answer,
        "generation_status": (
            "pending"
            if needs_llm
            else ("success" if answer else "error: jawaban kosong")
        ),
        "llm_called": needs_llm,
        "found": bool(reply.get("found")),
        "retrieval_status": reply.get("status"),
        "context_count": len(contexts),
        "contexts_dropped_for_excel": dropped,
        "resolved_heading": analysis.get("heading"),
        "resolved_heading_id": analysis.get("heading_id"),
        "resolved_subheading": analysis.get("subheading"),
        "resolution_reason": analysis.get("resolution_reason"),
        "heading_score": score.get("heading"),
        "subheading_score": score.get("subheading"),
        "prompt_chars": len(prompt),
        "seconds_retrieval": round(retrieval_seconds, 3),
        "seconds_total": round(retrieval_seconds, 3),
        "seconds_llm": 0.0,
        "response_time_seconds": 0.0,
        "batch_request_response_time_seconds": 0.0,
        "response_time_method": "pending" if needs_llm else "not_called",
        "llm_request_attempts": 0,
        "llm_attempt_seconds_total": 0.0,
        "rate_limiter_wait_seconds": 0.0,
        "llm_response_mode": "pending" if needs_llm else "not_called",
        "llm_response_batch_size": 0,
    }

    if not needs_llm:
        return output, None, reply

    return output, {
        "key": None,
        "question_id": base["question_id"],
        "language": base["language"],
        "question": reply.get("question") or base["question"],
        "context": reply.get("context") or "",
        "prompt": prompt,
    }, reply


def answer_batch(entries, parts, call, wait) -> None:
    """Isi jawaban dan catat waktu selesai streaming untuk setiap pertanyaan."""
    items = [
        {**item, "key": key}
        for key, (_output, item) in enumerate(entries)
    ]
    stats: dict[str, Any] = {
        "requests": 0,
        "seconds": 0.0,
        "prompt_chars": 0,
        "item_metrics": {},
        "successful_response_seconds": {},
        "successful_batch_request_seconds": {},
        "successful_response_mode": {},
        "successful_response_timing_method": {},
        "successful_response_batch_size": {},
    }
    answers: dict[int, tuple[str | None, str]] = {}
    error_text = ""

    try:
        for group in group_by_size(items, use_full_prompt=parts is None):
            answers.update(solve_items(group, parts, call, wait, stats))
    except Exception as exc:
        error_text = f"error: {type(exc).__name__}: {exc}"[:300]
        print(f"    [batch] GAGAL: {error_text}")

    for key, (output, _item) in enumerate(entries):
        answer, note = answers.get(key, (None, ""))
        metric = stats["item_metrics"].get(key, {})
        response_seconds = float(
            stats["successful_response_seconds"].get(key, 0.0) or 0.0
        )
        batch_request_seconds = float(
            stats["successful_batch_request_seconds"].get(key, 0.0) or 0.0
        )

        output["seconds_llm"] = round(response_seconds, 3)
        output["response_time_seconds"] = round(response_seconds, 3)
        output["batch_request_response_time_seconds"] = round(batch_request_seconds, 3)
        output["response_time_method"] = stats["successful_response_timing_method"].get(
            key, "no_successful_response"
        )
        output["llm_attempt_seconds_total"] = round(
            float(metric.get("attempt_seconds_total", 0.0) or 0.0), 3
        )
        output["llm_request_attempts"] = int(metric.get("request_attempts", 0) or 0)
        output["rate_limiter_wait_seconds"] = round(
            float(metric.get("rate_limiter_wait_seconds", 0.0) or 0.0), 3
        )
        output["llm_response_mode"] = stats["successful_response_mode"].get(
            key, "failed_or_missing"
        )
        output["llm_response_batch_size"] = int(
            stats["successful_response_batch_size"].get(key, 0) or 0
        )
        output["llm_requests_in_batch"] = int(stats["requests"])
        output["batch_prompt_chars"] = int(stats["prompt_chars"])
        # Total per item: retrieval + semua attempt (termasuk retry) + waktu antre.
        output["seconds_total"] = round(
            float(output.get("seconds_retrieval", 0.0) or 0.0)
            + float(metric.get("attempt_seconds_total", 0.0) or 0.0)
            + float(metric.get("rate_limiter_wait_seconds", 0.0) or 0.0),
            3,
        )

        if answer:
            output["response"] = answer[:EXCEL_CELL_LIMIT]
            output["generation_status"] = "success"
        else:
            output["response"] = ""
            output["generation_status"] = error_text or (
                f"error: {note or 'jawaban tidak ditemukan dalam respons batch'}"
            )


# ============================================================
# OUTPUT EXCEL DAN PENGGABUNGAN CHECKPOINT
# ============================================================


def save_excel(dataframe: pd.DataFrame, path: Path) -> None:
    """Simpan hasil generasi, ringkasan kategori, dan waktu respons aktual."""
    from openpyxl.styles import Alignment, Font, PatternFill

    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_name(
        f".{path.stem}.{os.getpid()}.{time.time_ns()}.tmp{path.suffix}"
    )
    if dataframe.empty:
        raise ValueError(f"Tidak menyimpan DataFrame kosong ke {path}")

    dataframe = dataframe.copy()
    optional_defaults = {
        "llm_called": False,
        "found": False,
        "context_count": 0,
        "retrieval_status": "",
        "seconds_retrieval": 0.0,
        "seconds_llm": 0.0,
        "response_time_seconds": 0.0,
        "batch_request_response_time_seconds": 0.0,
        "response_time_method": "not_called",
        "llm_request_attempts": 0,
        "llm_attempt_seconds_total": 0.0,
        "rate_limiter_wait_seconds": 0.0,
        "llm_response_mode": "not_called",
        "llm_response_batch_size": 0,
    }
    for column, default_value in optional_defaults.items():
        if column not in dataframe.columns:
            dataframe[column] = default_value

    dataframe["llm_called"] = dataframe["llm_called"].fillna(False).astype(bool)

    summary_source = dataframe.copy()
    successful_llm_rows = (
        summary_source["llm_called"]
        & summary_source["generation_status"].eq("success")
    )
    summary_source["_response_time_for_summary"] = pd.to_numeric(
        summary_source["response_time_seconds"], errors="coerce"
    ).where(successful_llm_rows)
    summary_source["_retrieval_time_for_summary"] = pd.to_numeric(
        summary_source["seconds_retrieval"], errors="coerce"
    )
    summary_source["_batch_request_time_for_summary"] = pd.to_numeric(
        summary_source["batch_request_response_time_seconds"], errors="coerce"
    ).where(successful_llm_rows)

    group_columns = ["category_key"]
    if "category" in summary_source.columns:
        group_columns.append("category")

    summary_category = (
        summary_source.groupby(group_columns, dropna=False)
        .agg(
            jumlah_pertanyaan=("question_id", "count"),
            retrieval_found=(
                "found",
                lambda values: int(values.fillna(False).astype(bool).sum()),
            ),
            llm_dipanggil=(
                "llm_called",
                lambda values: int(values.fillna(False).astype(bool).sum()),
            ),
            jawaban_sukses=(
                "generation_status",
                lambda values: int((values == "success").sum()),
            ),
            rata_rata_context=("context_count", "mean"),
            rata_rata_retrieval_detik=("_retrieval_time_for_summary", "mean"),
            rata_rata_response_time_detik=("_response_time_for_summary", "mean"),
            maksimum_response_time_detik=("_response_time_for_summary", "max"),
            rata_rata_durasi_request_batch_detik=("_batch_request_time_for_summary", "mean"),
            maksimum_durasi_request_batch_detik=("_batch_request_time_for_summary", "max"),
            rata_rata_request_attempts=("llm_request_attempts", "mean"),
        )
        .reset_index()
    )

    response_values = summary_source["_response_time_for_summary"].dropna()
    summary_total = pd.DataFrame([{
        "total_pertanyaan": len(dataframe),
        "retrieval_found": int(dataframe["found"].fillna(False).astype(bool).sum()),
        "llm_dipanggil": int(dataframe["llm_called"].sum()),
        "jawaban_sukses": int((dataframe["generation_status"] == "success").sum()),
        "rata_rata_response_time_detik": (
            float(response_values.mean()) if not response_values.empty else None
        ),
        "maksimum_response_time_detik": (
            float(response_values.max()) if not response_values.empty else None
        ),
        "rata_rata_durasi_request_batch_detik": (
            float(summary_source["_batch_request_time_for_summary"].mean())
            if summary_source["_batch_request_time_for_summary"].notna().any()
            else None
        ),
    }])

    try:
        with pd.ExcelWriter(temp_path, engine="openpyxl") as writer:
            dataframe.to_excel(writer, index=False, sheet_name=SHEET_NAME)
            summary_category.to_excel(
                writer, index=False, sheet_name="Ringkasan Kategori"
            )
            summary_total.to_excel(
                writer, index=False, sheet_name="Ringkasan Total"
            )

            for worksheet in writer.book.worksheets:
                worksheet.freeze_panes = "A2"
                worksheet.auto_filter.ref = worksheet.dimensions
                for cell in worksheet[1]:
                    cell.font = Font(bold=True, color="FFFFFF")
                    cell.fill = PatternFill("solid", fgColor="1F4E78")

                for column in worksheet.columns:
                    width = max(
                        (
                            len(str(cell.value))
                            for cell in column[:100]
                            if cell.value is not None
                        ),
                        default=12,
                    )
                    worksheet.column_dimensions[column[0].column_letter].width = min(
                        max(width + 2, 12), 60
                    )

                for row_cells in worksheet.iter_rows():
                    for cell in row_cells:
                        cell.alignment = Alignment(vertical="top", wrap_text=True)

                header_positions = {
                    cell.value: cell.column
                    for cell in worksheet[1]
                    if cell.value is not None
                }
                duration_columns = {
                    "seconds_retrieval",
                    "seconds_llm",
                    "response_time_seconds",
                    "batch_request_response_time_seconds",
                    "seconds_total",
                    "llm_attempt_seconds_total",
                    "rate_limiter_wait_seconds",
                    "rata_rata_retrieval_detik",
                    "rata_rata_response_time_detik",
                    "maksimum_response_time_detik",
                    "rata_rata_durasi_request_batch_detik",
                    "maksimum_durasi_request_batch_detik",
                }
                for column_name in duration_columns:
                    column_index = header_positions.get(column_name)
                    if column_index:
                        for cells in worksheet.iter_rows(
                            min_row=2,
                            min_col=column_index,
                            max_col=column_index,
                        ):
                            cells[0].number_format = "0.000"

        # Penulisan atomik: file lama tidak hilang bila export gagal.
        os.replace(temp_path, path)

    except PermissionError as exc:
        raise PermissionError(
            f"Tidak dapat mengganti {path}. Tutup workbook tersebut di Excel "
            "atau pastikan file tidak sedang dikunci aplikasi lain, lalu jalankan ulang."
        ) from exc
    finally:
        if temp_path.exists():
            try:
                temp_path.unlink()
            except OSError:
                pass

def combine(records: list[dict[str, Any]]) -> pd.DataFrame:
    if not records:
        return pd.DataFrame()

    dataframe = pd.DataFrame(records)
    dataframe = dataframe.drop_duplicates(
        subset=["question_id", "language"], keep="last"
    )
    if "row_id" in dataframe.columns:
        dataframe = dataframe.sort_values("row_id")
    return dataframe.reset_index(drop=True)


# ============================================================
# MAIN
# ============================================================


def main() -> None:
    global OUTPUT_FILE, CHECKPOINT_FILE, GENERATION_MODE
    parser = argparse.ArgumentParser(
        description=(
            "Generate jawaban RAGAS dari dataset K1/K2/K3. "
            "Default maksimal 15 pertanyaan untuk setiap request generation."
        )
    )
    parser.add_argument(
        "--input-files",
        nargs="+",
        type=Path,
        default=DEFAULT_INPUT_FILES,
        help="Path workbook K1, K2, K3. Default: tiga file di data/Excel.",
    )
    parser.add_argument(
        "--sheet-name",
        default=INPUT_SHEET_NAME,
        help=f"Nama sheet sumber (default: {INPUT_SHEET_NAME}).",
    )
    parser.add_argument(
        "--output-file",
        type=Path,
        default=OUTPUT_FILE,
        help="Lokasi workbook hasil generation.",
    )
    parser.add_argument(
        "--checkpoint-file",
        type=Path,
        default=CHECKPOINT_FILE,
        help="Lokasi workbook checkpoint/resume.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=BATCH_SIZE,
        help=f"Jumlah pertanyaan per batch (default {BATCH_SIZE}, maksimum 15).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Batasi jumlah pertanyaan untuk uji awal, misalnya --limit 6.",
    )
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Abaikan checkpoint dan proses ulang semua pertanyaan.",
    )
    parser.add_argument(
        "--strict-signature",
        action="store_true",
        help="Gunakan kembali hasil sukses hanya jika pipeline signature sama.",
    )
    args = parser.parse_args()

    if not 1 <= args.batch_size <= 15:
        raise ValueError("--batch-size harus berada antara 1 sampai 15.")
    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit harus lebih besar dari 0.")

    OUTPUT_FILE = args.output_file
    CHECKPOINT_FILE = args.checkpoint_file
    GENERATION_MODE = f"{GENERATION_PROMPT_VERSION}-n{args.batch_size}"

    questions = load_questions(args.input_files, args.sheet_name)
    if args.limit is not None:
        questions = questions.head(args.limit).copy()

    signature = pipeline_signature(args.batch_size)
    input_signature = dataset_signature(questions)

    # Generated test cases are stored in query_logs, which lives beside the
    # existing KB chunks. Do not write evaluation answers into the chunk tables.
    from database.knowladgebase.knowledge_base_db import (
        DB_PATH as EVALUATION_DB_PATH,
        initialize_database,
    )
    from database.knowladgebase.knowledge_gap_service import KnowledgeGapService

    initialize_database()
    evaluation_store = KnowledgeGapService()

    print("\n" + "=" * 76)
    print("GENERATE ANSWER DATASET | K1 IN-DOMAIN / K2 NEAR-OOD / K3 OUT-OF-DOMAIN")
    print("=" * 76)
    print(f"Project root          : {PROJECT_ROOT}")
    print("File input:")
    for input_path in args.input_files:
        print(f"  - {input_path}")
    print(f"Jumlah pertanyaan     : {len(questions)}")
    print(f"Pertanyaan per batch  : {args.batch_size}")
    print(f"Batas karakter batch  : {MAX_BATCH_CHARS:,}")
    print(f"Pipeline signature    : {signature}")
    print(f"Database evaluasi     : {EVALUATION_DB_PATH}")
    print(f"File hasil            : {OUTPUT_FILE}")
    print(f"Checkpoint            : {CHECKPOINT_FILE}")

    if args.fresh:
        if CHECKPOINT_FILE.exists():
            backup_existing_file(CHECKPOINT_FILE, "before_fresh")
        checkpoint = pd.DataFrame()
        evaluation_run_id = new_evaluation_run_id()
        print("[MODE] --fresh aktif. Semua pertanyaan akan dibuat ulang.")
    else:
        checkpoint = read_checkpoint()
        evaluation_run_id = ""

        if not checkpoint.empty:
            required_run_columns = {
                "evaluation_run_id",
                "evaluation_input_signature",
            }
            has_run_metadata = required_run_columns.issubset(checkpoint.columns)
            run_ids = (
                {
                    clean(value)
                    for value in checkpoint["evaluation_run_id"].tolist()
                    if clean(value)
                }
                if "evaluation_run_id" in checkpoint.columns
                else set()
            )
            input_signatures = (
                {
                    clean(value)
                    for value in checkpoint["evaluation_input_signature"].tolist()
                    if clean(value)
                }
                if "evaluation_input_signature" in checkpoint.columns
                else set()
            )

            if (
                not has_run_metadata
                or len(run_ids) != 1
                or input_signatures != {input_signature}
            ):
                print(
                    "[RESUME] Checkpoint lama tidak memiliki identitas run/input "
                    "yang cocok dengan penyimpanan database. Seluruh kasus akan "
                    "diproses ulang agar snapshot retrieval benar-benar tersimpan."
                )
                checkpoint = pd.DataFrame()
                evaluation_run_id = new_evaluation_run_id()
            else:
                evaluation_run_id = next(iter(run_ids))
                persisted_keys = evaluation_store.evaluation_case_keys(
                    evaluation_run_id
                )
                if "question_id" in checkpoint.columns and "language" in checkpoint.columns:
                    persisted_mask = checkpoint.apply(
                        lambda item: (
                            clean(item.get("question_id", "")),
                            clean(item.get("language", "")).lower(),
                        ) in persisted_keys,
                        axis=1,
                    )
                    missing_count = int((~persisted_mask).sum())
                    if missing_count:
                        print(
                            f"[RESUME] {missing_count} baris checkpoint belum ada "
                            "di database; baris tersebut akan diproses ulang."
                        )
                        checkpoint = checkpoint.loc[persisted_mask].copy()
        else:
            evaluation_run_id = new_evaluation_run_id()

    questions["evaluation_run_id"] = evaluation_run_id
    questions["evaluation_input_signature"] = input_signature

    print(f"Evaluation run ID     : {evaluation_run_id}")

    reused_records, pending, resume_stats = plan_resume(
        questions=questions,
        checkpoint=checkpoint,
        current_signature=signature,
        strict_signature=args.strict_signature,
    )

    print("\n=== HASIL PEMERIKSAAN CHECKPOINT ===")
    print(f"Baris checkpoint       : {resume_stats['checkpoint_rows']}")
    print(f"Jawaban sukses dipakai : {resume_stats['reused']}")
    print(f"Signature berbeda     : {resume_stats['signature_mismatch']}")
    print(f"Pertanyaan berubah    : {resume_stats['stale_question']}")
    print(f"Perlu diproses ulang  : {resume_stats['failed_or_missing']}")

    if resume_stats["signature_mismatch"] and not args.strict_signature:
        print(
            "[PERINGATAN] Ada hasil dari signature pipeline berbeda. "
            "Hasil digunakan kembali hanya bila ID, kategori, dan teks pertanyaan cocok. "
            "Gunakan --strict-signature untuk memaksa proses ulang."
        )
    if args.strict_signature:
        print("[MODE] --strict-signature aktif.")

    print("-" * 76)

    records: list[dict[str, Any]] = list(reused_records)
    processed_count = 0
    llm_requests = 0
    failed_batches_in_a_row = 0
    stopped_early = False
    interrupted = False

    if not args.fresh and not pending.empty and CHECKPOINT_FILE.exists():
        backup_existing_file(CHECKPOINT_FILE, "before_resume")

    if pending.empty:
        print("[INFO] Semua pertanyaan sudah memiliki hasil sukses yang cocok.")
    else:
        from LLM.chatbot import ImmigrationChatbot

        chatbot = ImmigrationChatbot()
        call, limiter = install_batch_hooks(chatbot)
        parts = template_parts()

        if parts is None:
            print(
                "[PERINGATAN] Template prompt_builder tidak bisa dipecah. "
                "Fallback akan menggunakan prompt lengkap tiap item; ukuran batch "
                "mungkin lebih kecil dari 15."
            )

        rows = [row for _, row in pending.iterrows()]
        total_batches = (len(rows) + args.batch_size - 1) // args.batch_size
        print(f"\nEstimasi batch utama  : {total_batches}")

        try:
            for start in range(0, len(rows), args.batch_size):
                chunk = rows[start : start + args.batch_size]
                batch_number = start // args.batch_size + 1
                print(
                    f"\n>> BATCH {batch_number}/{total_batches} "
                    f"| {len(chunk)} pertanyaan | target maksimal 1 request awal"
                )

                outputs: list[dict[str, Any]] = []
                entries: list[tuple[dict[str, Any], dict[str, Any]]] = []
                retrieval_payloads: dict[int, dict[str, Any]] = {}

                # Tahap 1: retrieval dijalankan satu per satu; generation ditahan.
                for row in chunk:
                    output, item, raw_result = prepare_row(chatbot, row, signature)
                    outputs.append(output)
                    retrieval_payloads[int(output["row_id"])] = raw_result
                    if item is not None:
                        entries.append((output, item))
                    if DELAY_SECONDS > 0:
                        time.sleep(DELAY_SECONDS)

                skipped_llm = len(outputs) - len(entries)
                print(
                    f"   Retrieval selesai: {len(outputs)} | "
                    f"perlu LLM: {len(entries)} | LLM dilewati: {skipped_llm}"
                )

                # Tahap 2: LLM menjawab batch item yang lolos retrieval.
                if entries:
                    counter = {"n": 0}

                    def counted_call(
                        prompt,
                        item_keys,
                        _call=call,
                        _counter=counter,
                    ):
                        """Kirim satu batch stream dan ukur waktu akhir tiap jawaban."""
                        _counter["n"] += 1
                        stream_started = None
                        stream_text = ""
                        completion_times: dict[int, float] = {}
                        completed_indexes: set[int] = set()

                        def on_chunk(delta):
                            nonlocal stream_started, stream_text
                            if delta is None:
                                # Dipanggil generator pada awal setiap attempt stream,
                                # termasuk ketika Gemini melakukan retry internal.
                                stream_started = time.perf_counter()
                                stream_text = ""
                                completion_times.clear()
                                completed_indexes.clear()
                                return

                            if not isinstance(delta, str) or not delta:
                                return
                            if stream_started is None:
                                stream_started = time.perf_counter()
                            stream_text += delta
                            elapsed = time.perf_counter() - stream_started

                            # Marker N berarti jawaban item ke-N sudah selesai keluar
                            # dari stream. Index ini dipetakan ke pertanyaan aslinya.
                            for match in END_MARKER_RE.finditer(stream_text):
                                item_number = int(match.group(1))
                                if (
                                    1 <= item_number <= len(item_keys)
                                    and item_number not in completed_indexes
                                ):
                                    completed_indexes.add(item_number)
                                    completion_times[item_keys[item_number - 1]] = elapsed

                        response_text = _call(prompt, on_chunk=on_chunk)
                        stream_seconds = (
                            time.perf_counter() - stream_started
                            if stream_started is not None
                            else 0.0
                        )
                        return response_text, completion_times, stream_seconds

                    answer_batch(entries, parts, counted_call, limiter.wait)
                    llm_requests += counter["n"]
                    print(
                        f"   Request generation aktual: {counter['n']} "
                        "(termasuk retry atau pecahan batch bila diperlukan)"
                    )

                for output in outputs:
                    status = clean(output.get("generation_status", ""))
                    marker = "OK" if status == "success" else "!!"
                    response_seconds = float(output.get("response_time_seconds", 0.0) or 0.0)
                    batch_seconds = float(
                        output.get("batch_request_response_time_seconds", 0.0) or 0.0
                    )
                    timing_method = output.get("response_time_method", "unknown")
                    print(
                        f"[{marker}] {output.get('question_id', ''):<8} | "
                        f"{output.get('category_key', ''):<3} | "
                        f"{output.get('context_count', 0):>2} context | "
                        f"retrieval={output.get('retrieval_status', ''):<18} | "
                        f"item={response_seconds:.3f}s | "
                        f"batch={batch_seconds:.3f}s | "
                        f"{timing_method} | {status[:35]}"
                    )

                # Simpan checkpoint terlebih dahulu agar ID run sudah tersedia
                # bila proses penyimpanan database terhenti di tengah batch.
                # Saat resume, kasus tanpa query_log akan diproses ulang.
                records.extend(outputs)
                processed_count += len(outputs)
                current_dataframe = combine(records)
                save_excel(current_dataframe, CHECKPOINT_FILE)

                # Simpan retrieval + jawaban aktual ke query_logs. Penulisan
                # idempotent per run/case; DB failure menghentikan proses.
                for output in outputs:
                    try:
                        stored = persist_generation_record(
                            evaluation_store,
                            output,
                            retrieval_payloads.get(int(output["row_id"])),
                            evaluation_run_id,
                        )
                        print(
                            f"   [DB] {output.get('question_id', ''):<8} | "
                            f"{output.get('category_key', ''):<3} | "
                            f"domain={stored.get('domain_status', 'UNKNOWN'):<12} | "
                            f"evidence={stored.get('evidence_status', 'NOT_EVALUATED'):<20} | "
                            f"{'UPDATE' if stored.get('updated_existing') else 'INSERT'}"
                        )
                    except Exception as exc:
                        raise RuntimeError(
                            "Gagal menyimpan hasil generation ke Knowledge Base DB "
                            f"untuk kasus {output.get('question_id', '')}: "
                            f"{type(exc).__name__}: {exc}"
                        ) from exc

                print(
                    f"   [CHECKPOINT] {len(current_dataframe)} baris tersimpan | "
                    f"{int((current_dataframe['generation_status'] == 'success').sum())} sukses "
                    "| hasil batch sudah masuk database"
                )

                all_failed = bool(outputs) and all(
                    clean(output.get("generation_status", "")) != "success"
                    for output in outputs
                )
                if all_failed:
                    failed_batches_in_a_row += 1
                else:
                    failed_batches_in_a_row = 0

                if failed_batches_in_a_row >= MAX_FAILED_BATCHES:
                    print(
                        f"\n[BERHENTI] {failed_batches_in_a_row} batch berturut-turut "
                        "gagal seluruhnya. Progres sudah disimpan. Periksa API, "
                        "kuota, koneksi, atau retrieval lalu jalankan ulang."
                    )
                    stopped_early = True
                    break

        except KeyboardInterrupt:
            interrupted = True
            print(
                "\n[INTERRUPT] Proses dihentikan pengguna. Batch yang sudah selesai "
                "tetap tersimpan; batch aktif akan dicoba kembali saat resume."
            )

    final_dataframe = combine(records)
    if final_dataframe.empty:
        raise RuntimeError(
            "Tidak ada hasil yang dapat disimpan. Checkpoint lama tidak diubah."
        )

    if processed_count > 0 or args.fresh:
        save_excel(final_dataframe, CHECKPOINT_FILE)

    if OUTPUT_FILE.exists():
        backup_existing_file(OUTPUT_FILE, "before_update")
    save_excel(final_dataframe, OUTPUT_FILE)

    success_count = int((final_dataframe["generation_status"] == "success").sum())
    failed_count = len(final_dataframe) - success_count
    reused_count = int(
        final_dataframe.get("resume_reused", pd.Series(dtype=bool))
        .fillna(False)
        .astype(bool)
        .sum()
    )
    llm_mask = final_dataframe.get(
        "llm_called", pd.Series([False] * len(final_dataframe))
    ).fillna(False).astype(bool)
    response_times = pd.to_numeric(
        final_dataframe.get(
            "response_time_seconds", pd.Series([0.0] * len(final_dataframe))
        ),
        errors="coerce",
    )
    mean_response_time = (
        float(response_times[llm_mask].mean()) if llm_mask.any() else 0.0
    )

    print("\n" + "=" * 76)
    print("RINGKASAN GENERASI DATASET")
    print("=" * 76)
    print(f"Total pertanyaan            : {len(final_dataframe)}")
    print(f"Jawaban sukses              : {success_count}")
    print(f"Jawaban gagal/pending       : {failed_count}")
    print(f"Jawaban dipakai checkpoint : {reused_count}")
    print(f"Baris diproses sesi ini     : {processed_count}")
    print(f"Request LLM sesi ini        : {llm_requests}")
    print(f"Baris yang memanggil LLM    : {int(llm_mask.sum())}")
    print(f"Rata-rata response time LLM : {mean_response_time:.3f} detik")
    print(f"Pipeline signature          : {signature}")
    print(f"Evaluation run ID           : {evaluation_run_id}")
    print(
        f"Database records tersimpan  : "
        f"{len(evaluation_store.evaluation_case_keys(evaluation_run_id))}"
    )
    print(f"Database                    : {EVALUATION_DB_PATH}")
    print(f"Checkpoint                  : {CHECKPOINT_FILE}")
    print(f"File hasil                  : {OUTPUT_FILE}")

    if failed_count or stopped_early or interrupted:
        print(
            "[INFO] Masih ada baris gagal/belum selesai. Perbaiki penyebabnya, "
            "kemudian jalankan perintah yang sama untuk melanjutkan."
        )
    else:
        print("[SELESAI] Semua pertanyaan memiliki jawaban sukses.")

    print("Langkah berikut: gunakan workbook hasil sebagai input evaluasi RAGAS.")

if __name__ == "__main__":
    main()

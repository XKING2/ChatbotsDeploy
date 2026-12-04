from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd


# ============================================================
# PATH DAN KONFIGURASI
# File ini diletakkan di: Chatbot/ragas_eval/retrieve_dataset.py
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

EXCEL_DIR = PROJECT_ROOT / "data" / "Excel"
INPUT_FILE = EXCEL_DIR / "Dataset_Ragas_Valid.xlsx"
OUTPUT_FILE = EXCEL_DIR / "ragas_dataset_retrieved_valid.xlsx"
JSONL_FILE = EXCEL_DIR / "ragas_dataset_retrieved_valid.jsonl"
CHECKPOINT_FILE = EXCEL_DIR / "ragas_dataset_retrieval_checkpoint.xlsx"

# Nama sheet pada Excel sumber -> label bahasa yang konsisten untuk evaluasi.
INPUT_SHEETS = {
    "Indonesia": "Indonesian",
    "English": "English",
    "Chinese": "Chinese",
    "Japanese": "Japanese",
    "Russian": "Russian",
}

# Jumlah konteks teratas yang dikirim ke RAGAS. Gunakan bilangan bulat >= 1.
# Nilai 10 menjaga ukuran JSON dalam satu sel Excel tetap terkendali.
MAX_CONTEXTS = 10

DELAY_SECONDS = 0.2
CHECKPOINT_EVERY = 5
RETRYABLE = {"exception", "embedding_failed", "search_error"}
CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
WHITESPACE = re.compile(r"\s+")


# ============================================================
# UTILITAS
# ============================================================

def clean_text(value: Any) -> str:
    """Konversi nilai Excel menjadi teks; NaN/None menjadi string kosong."""
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    return str(value).strip()


def question_hash(question: str) -> str:
    """Sidik jari pertanyaan agar checkpoint lama tidak dipakai untuk teks baru."""
    normalized = WHITESPACE.sub(" ", clean_text(question)).casefold()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def parse_json_list(value: Any) -> list:
    """Baca kolom JSON-list dari Excel/checkpoint dengan validasi tipe."""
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


# ============================================================
# INPUT QUESTIONS
# ============================================================

def load_questions() -> pd.DataFrame:
    """
    Baca seluruh sheet bahasa.

    Mendukung kolom reference maupun ground_truth. Jika dua-duanya tersedia,
    nilai yang terisi harus sama supaya tidak ada jawaban acuan yang ambigu.
    """
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"File dataset tidak ditemukan: {INPUT_FILE}")

    excel = pd.ExcelFile(INPUT_FILE)
    missing_sheets = [sheet for sheet in INPUT_SHEETS if sheet not in excel.sheet_names]
    if missing_sheets:
        raise ValueError(
            "Sheet bahasa berikut tidak ditemukan: "
            f"{missing_sheets}. Proses dihentikan agar dataset tidak diam-diam "
            "berkurang dari jumlah yang seharusnya."
        )

    frames = []

    for sheet, language in INPUT_SHEETS.items():
        df = pd.read_excel(excel, sheet_name=sheet)
        df.columns = [str(c).strip() for c in df.columns]

        required = {"question_id", "topic", "question"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(
                f"Sheet '{sheet}' kehilangan kolom wajib: {sorted(missing)}"
            )

        reference_col = df["reference"] if "reference" in df.columns else pd.Series("", index=df.index)
        ground_truth_col = (
            df["ground_truth"] if "ground_truth" in df.columns
            else pd.Series("", index=df.index)
        )

        references = []
        for row_index, (ref_value, gt_value) in enumerate(
            zip(reference_col, ground_truth_col), start=2
        ):
            ref = clean_text(ref_value)
            gt = clean_text(gt_value)
            if ref and gt and ref != gt:
                raise ValueError(
                    f"Sheet '{sheet}' baris {row_index}: kolom 'reference' dan "
                    "'ground_truth' berisi nilai berbeda. Tentukan satu jawaban "
                    "acuan agar RAGAS tidak menilai referensi yang ambigu."
                )
            references.append(ref or gt)

        prepared = pd.DataFrame({
            "question_id": df["question_id"].map(clean_text),
            "topic": df["topic"].map(clean_text),
            "question": df["question"].map(clean_text),
            "reference": references,
            "language": language,
        })

        # Baris kosong sepenuhnya boleh dilewati; baris setengah terisi ditolak.
        prepared = prepared[prepared["question"].ne("")].copy()
        incomplete = prepared[
            prepared["question_id"].eq("") | prepared["topic"].eq("")
        ]
        if not incomplete.empty:
            bad_rows = (incomplete.index + 2).tolist()[:10]
            raise ValueError(
                f"Sheet '{sheet}' memiliki question_id/topic kosong pada "
                f"baris Excel: {bad_rows}"
            )

        frames.append(prepared)

    result = pd.concat(frames, ignore_index=True)

    duplicated = result.duplicated(
        subset=["question_id", "language"], keep=False
    )
    if duplicated.any():
        bad = result.loc[duplicated, ["question_id", "language"]].to_dict("records")
        raise ValueError(
            "Ditemukan question_id ganda dalam bahasa yang sama: "
            f"{bad[:10]}"
        )

    result.insert(0, "row_id", range(1, len(result) + 1))
    result["question_hash"] = result["question"].map(question_hash)
    return result[
        [
            "row_id", "question_id", "language", "topic", "question",
            "reference", "question_hash",
        ]
    ]


def read_evaluation_sheet(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_excel(path, sheet_name="Dataset Evaluasi")
    except Exception as exc:
        print(f"[PERINGATAN] {path.name} tidak dapat dibaca: {exc}")
        return pd.DataFrame()


def existing_references() -> dict:
    """
    Ambil reference manual lama hanya sebagai fallback dan hanya bila
    question_id, bahasa, serta teks pertanyaannya identik.
    """
    refs = {}

    for path in (CHECKPOINT_FILE, OUTPUT_FILE):
        df = read_evaluation_sheet(path)
        if df.empty or not {"question_id", "language", "question"} <= set(df.columns):
            continue

        reference_col = (
            "reference" if "reference" in df.columns
            else "ground_truth" if "ground_truth" in df.columns
            else None
        )
        if reference_col is None:
            continue

        for _, row in df.iterrows():
            ref = clean_text(row.get(reference_col))
            qid = clean_text(row.get("question_id"))
            language = clean_text(row.get("language"))
            qhash = question_hash(clean_text(row.get("question")))
            if ref and qid and language and qhash:
                refs[(qid, language, qhash)] = ref

    return refs


def apply_reference_fallback(questions: pd.DataFrame) -> pd.DataFrame:
    old_refs = existing_references()
    questions = questions.copy()

    resolved = []
    for _, row in questions.iterrows():
        current = clean_text(row["reference"])
        key = (
            clean_text(row["question_id"]),
            clean_text(row["language"]),
            clean_text(row["question_hash"]),
        )
        resolved.append(current or old_refs.get(key, ""))

    questions["reference"] = resolved

    missing = questions[questions["reference"].map(clean_text).eq("")]
    if not missing.empty:
        samples = missing[["question_id", "language", "question"]].head(10)
        raise ValueError(
            f"Ada {len(missing)} pertanyaan tanpa reference/ground_truth. "
            "Pengumpulan dihentikan supaya baris kosong tidak lolos ke RAGAS.\n"
            f"Contoh:\n{samples.to_string(index=False)}"
        )

    return questions


# ============================================================
# SIGNATURE PIPELINE + CHECKPOINT
# ============================================================

def pipeline_signature() -> str:
    """
    Hash skrip collector, kode retrieval utama, koneksi database, dan generation
    aktif. Perubahan pada collector atau pipeline membuat checkpoint lama invalid.
    """
    digest = hashlib.sha256()

    own_file = Path(__file__).resolve()
    if own_file.exists():
        digest.update(own_file.read_bytes())

    for folder_name in ("retrival", "LLM", "database"):
        folder = PROJECT_ROOT / folder_name
        if folder.exists():
            for path in sorted(folder.rglob("*.py")):
                digest.update(str(path.relative_to(PROJECT_ROOT)).encode("utf-8"))
                digest.update(path.read_bytes())

    config_file = PROJECT_ROOT / "config.py"
    if config_file.exists():
        digest.update(config_file.read_bytes())

    try:
        from database.chroma_db import get_active_generation
        digest.update(str(get_active_generation()).encode("utf-8"))
    except Exception as exc:
        # Signature tetap dapat dibuat, tetapi catat bahwa generation tidak terbaca.
        digest.update(f"generation-unavailable:{type(exc).__name__}".encode("utf-8"))

    return digest.hexdigest()[:16]


def reusable_checkpoint(path: Path, questions: pd.DataFrame, signature: str):
    saved = read_evaluation_sheet(path)
    if saved.empty:
        return pd.DataFrame(), set()

    required = {
        "question_id", "language", "question_hash",
        "pipeline_signature", "retrieval_status",
    }
    if not required <= set(saved.columns):
        print("[INFO] Checkpoint lama tidak memiliki fingerprint lengkap; semua baris diproses ulang.")
        return pd.DataFrame(), set()

    current_keys = {
        (clean_text(r["question_id"]), clean_text(r["language"]))
        for _, r in questions.iterrows()
    }

    valid_mask = (
        saved["pipeline_signature"].astype(str).eq(signature)
        & saved["retrieval_status"].astype(str).isin(RETRYABLE).eq(False)
    )

    current_hash = {
        (clean_text(r["question_id"]), clean_text(r["language"])): clean_text(r["question_hash"])
        for _, r in questions.iterrows()
    }

    keep_indices = []
    for index, row in saved.iterrows():
        key = (clean_text(row.get("question_id")), clean_text(row.get("language")))
        if key not in current_keys or not bool(valid_mask.loc[index]):
            continue
        if clean_text(row.get("question_hash")) != current_hash.get(key):
            continue
        keep_indices.append(index)

    if not keep_indices:
        return pd.DataFrame(), set()

    saved = saved.loc[keep_indices].copy()

    # Refresh metadata/reference dari input terbaru; konteks boleh dipakai ulang
    # hanya karena fingerprint pertanyaannya sama.
    current_by_key = {
        (clean_text(r["question_id"]), clean_text(r["language"])): r.to_dict()
        for _, r in questions.iterrows()
    }

    refreshed = []
    for _, old in saved.iterrows():
        item = old.to_dict()
        key = (clean_text(item["question_id"]), clean_text(item["language"]))
        current = current_by_key[key]
        for field in (
            "row_id", "topic", "question", "reference", "question_hash"
        ):
            item[field] = current[field]
        item["_contexts"] = parse_json_list(item.get("retrieved_contexts"))
        refreshed.append(item)

    reused = pd.DataFrame(refreshed)
    done = {
        (clean_text(r["question_id"]), clean_text(r["language"]))
        for _, r in reused.iterrows()
    }
    return reused, done


# ============================================================
# CONTEXT EXTRACTION
# ============================================================

def extract_context_records(retrieval_result: dict) -> list[dict]:
    """
    Ambil relevant_chunks persis sesuai urutan yang dikembalikan retrieval pipeline.

    Tidak diurutkan ulang berdasarkan score: urutan list dari pipeline adalah
    ranking yang hendak dinilai oleh Context Precision.
    """
    chunks = (retrieval_result or {}).get("relevant_chunks") or []
    records = []

    for rank, chunk in enumerate(chunks, start=1):
        if not isinstance(chunk, dict):
            continue

        text = CONTROL_CHARS.sub("", str(chunk.get("content") or "")).strip()
        if not text:
            continue

        records.append({
            "context_rank": rank,
            "retrieved_context": text,
            "score": numeric_or_none(chunk.get("score")),
            "heading": clean_text(chunk.get("heading")) or _metadata_from_context(text, "Heading"),
            "subheading": clean_text(chunk.get("subheading")) or _metadata_from_context(text, "Subheading"),
            "source": clean_text(chunk.get("source")),
            "page": clean_text(chunk.get("page")),
        })

    return records


def select_ragas_contexts(records: list[dict]) -> list[dict]:
    return records[:MAX_CONTEXTS]


def retrieve_row(pipeline, row, signature: str) -> dict:
    base = {
        "row_id": int(row["row_id"]),
        "question_id": clean_text(row["question_id"]),
        "language": clean_text(row["language"]),
        "topic": clean_text(row["topic"]),
        "question": clean_text(row["question"]),
        "reference": clean_text(row["reference"]),
        "question_hash": clean_text(row["question_hash"]),
        "pipeline_signature": signature,
        "evaluation_top_k": MAX_CONTEXTS,
    }

    try:
        # Setiap pertanyaan dievaluasi secara independen; tidak membawa memori
        # heading dari pertanyaan lain.
        result = pipeline.retrieve(
            question=base["question"],
            previous_heading=None,
            previous_heading_id=None,
        )
    except Exception as exc:
        return {
            **base,
            "retrieved_contexts": "[]",
            "context_count": 0,
            "context_count_total": 0,
            "contexts_excluded_by_top_k": 0,
            "retrieval_found": False,
            "retrieval_status": "exception",
            "domain_relevant": False,
            "resolved_heading": None,
            "resolved_heading_id": None,
            "resolved_subheading": None,
            "resolved_subheading_id": None,
            "resolution_reason": None,
            "is_followup": False,
            "context_subheadings": "[]",
            "context_scores": "[]",
            "retrieval_error": f"{type(exc).__name__}: {exc}",
            "search_errors": "[]",
            "_contexts": [],
        }

    context = result.get("context") or {}
    all_records = extract_context_records(result)
    selected_records = select_ragas_contexts(all_records)
    contexts = [r["retrieved_context"] for r in selected_records]

    # Excel menyimpan JSON string; file JSONL yang dibuat di akhir menyimpan
    # retrieved_contexts sebagai list asli tanpa masalah batas panjang sel.
    serialized_contexts = json.dumps(contexts, ensure_ascii=False)
    if len(serialized_contexts) > 32_000:
        raise ValueError(
            f"{base['question_id']}: JSON Top-{MAX_CONTEXTS or 'ALL'} melebihi "
            "batas sel Excel. Turunkan MAX_CONTEXTS; hasil JSONL tidak akan "
            "dipotong secara diam-diam."
        )

    return {
        **base,
        "retrieved_contexts": serialized_contexts,
        "context_count": len(contexts),
        "context_count_total": len(all_records),
        "contexts_excluded_by_top_k": len(all_records) - len(selected_records),
        "retrieval_found": bool(contexts),
        "retrieval_status": clean_text(result.get("status")) or "unknown",
        "domain_relevant": bool(result.get("domain_relevant")),
        "resolved_heading": context.get("heading"),
        "resolved_heading_id": context.get("heading_id"),
        "resolved_subheading": context.get("subheading"),
        "resolved_subheading_id": context.get("subheading_id"),
        "resolution_reason": context.get("resolution_reason"),
        "is_followup": bool(context.get("is_followup")),
        "explicit_heading": context.get("explicit_heading"),
        "context_subheadings": json.dumps(
            [r["subheading"] for r in selected_records], ensure_ascii=False
        ),
        "context_scores": json.dumps(
            [round(r["score"], 6) if r["score"] is not None else None
             for r in selected_records]
        ),
        "retrieval_error": "",
        "search_errors": json.dumps(
            [str(e) for e in result.get("search_errors") or [] if e],
            ensure_ascii=False,
        ),
        "_contexts": contexts,
        "_context_records": selected_records,
    }


# ============================================================
# OUTPUT HELPERS
# ============================================================

def contexts_of(row) -> list[str]:
    value = row.get("_contexts")
    if isinstance(value, list):
        return [str(x) for x in value if str(x).strip()]
    return [str(x) for x in parse_json_list(row.get("retrieved_contexts")) if str(x).strip()]


def _metadata_from_context(text: str, key: str) -> str:
    match = re.search(rf"^{re.escape(key)}:\\s*(.+)$", text, flags=re.MULTILINE)
    return match.group(1).strip() if match else ""


def records_of(row) -> list[dict]:
    records = row.get("_context_records")
    if isinstance(records, list):
        return records

    # Checkpoint Excel tidak menyimpan object Python; bangun kembali metadata
    # dari teks konteks agar sheet Context per Baris tetap lengkap saat resume.
    contexts = contexts_of(row)
    scores = parse_json_list(row.get("context_scores"))
    subheadings = parse_json_list(row.get("context_subheadings"))

    rebuilt = []
    for i, text in enumerate(contexts, start=1):
        score = numeric_or_none(scores[i - 1]) if i - 1 < len(scores) else None
        subheading = (
            clean_text(subheadings[i - 1])
            if i - 1 < len(subheadings) else ""
        )
        rebuilt.append({
            "context_rank": i,
            "retrieved_context": text,
            "score": score,
            "heading": _metadata_from_context(text, "Heading"),
            "subheading": subheading or _metadata_from_context(text, "Subheading"),
            "source": "",
            "page": "",
        })
    return rebuilt


def build_context_rows(df: pd.DataFrame) -> pd.DataFrame:
    rows_out = []
    for _, row in df.iterrows():
        for record in records_of(row):
            rows_out.append({
                "row_id": row["row_id"],
                "question_id": row["question_id"],
                "language": row["language"],
                "topic": row["topic"],
                "question": row["question"],
                "context_rank": record["context_rank"],
                "retrieval_score": record["score"],
                "heading": record["heading"],
                "subheading": record["subheading"],
                "retrieved_context": record["retrieved_context"],
            })
    return pd.DataFrame(rows_out)


def build_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows_out = []

    def add(label: str, group: pd.DataFrame):
        rows_out.append({
            "group": label,
            "question_count": len(group),
            "questions_with_context": int(group["context_count"].gt(0).sum()),
            "avg_contexts_sent_to_ragas": round(group["context_count"].mean(), 2),
            "avg_contexts_returned_by_pipeline": round(group["context_count_total"].mean(), 2),
            "questions_with_wrong_or_unresolved_domain": int(
                ((~group["domain_relevant"].astype(bool)) | group["resolved_heading"].isna()).sum()
            ),
        })

    add("Overall", df)
    for language, group in df.groupby("language", dropna=False):
        add(f"Language: {language}", group)
    for topic, group in df.groupby("topic", dropna=False):
        add(f"Topic: {topic}", group)

    return pd.DataFrame(rows_out)


def save_excel(df: pd.DataFrame, path: Path) -> None:
    from openpyxl.styles import Alignment, Font, PatternFill

    path.parent.mkdir(parents=True, exist_ok=True)

    evaluation_columns = [
        "row_id", "question_id", "language", "topic", "question", "reference",
        "retrieved_contexts", "context_count", "context_count_total",
        "contexts_excluded_by_top_k", "evaluation_top_k", "retrieval_status",
        "retrieval_found", "domain_relevant",
    ]
    diagnostic_columns = [
        "row_id", "question_id", "language", "topic", "question", "reference",
        "retrieval_status", "retrieval_found", "domain_relevant",
        "resolved_heading", "resolved_heading_id", "resolved_subheading",
        "resolved_subheading_id", "resolution_reason", "is_followup",
        "explicit_heading", "context_count", "context_count_total",
        "contexts_excluded_by_top_k", "context_scores", "retrieval_error",
        "search_errors", "question_hash", "pipeline_signature",
    ]

    evaluation = df[[c for c in evaluation_columns if c in df.columns]].copy()
    diagnostics = df[[c for c in diagnostic_columns if c in df.columns]].copy()
    per_context = build_context_rows(df)
    summary = build_summary(df)

    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        evaluation.to_excel(writer, index=False, sheet_name="Dataset Evaluasi")
        per_context.to_excel(writer, index=False, sheet_name="Context per Baris")
        diagnostics.to_excel(writer, index=False, sheet_name="Diagnostik Retrieval")
        summary.to_excel(writer, index=False, sheet_name="Ringkasan")

        for ws in writer.book.worksheets:
            ws.freeze_panes = "A2"
            ws.auto_filter.ref = ws.dimensions

            for cell in ws[1]:
                cell.font = Font(bold=True, color="FFFFFF")
                cell.fill = PatternFill("solid", fgColor="1F4E78")
                cell.alignment = Alignment(
                    horizontal="center", vertical="center", wrap_text=True
                )

            # Lebar kolom dibatasi supaya workbook tetap mudah dibaca.
            for column in ws.columns:
                header = str(column[0].value or "")
                if header in {"question", "reference", "retrieved_context", "retrieved_contexts"}:
                    width = 62
                elif header in {"search_errors", "retrieval_error"}:
                    width = 42
                elif header in {"topic", "resolved_heading", "resolved_subheading", "subheading"}:
                    width = 34
                elif header in {"context_scores"}:
                    width = 28
                else:
                    width = min(max(len(header) + 3, 12), 26)
                ws.column_dimensions[column[0].column_letter].width = width

            for row_cells in ws.iter_rows(min_row=2):
                for cell in row_cells:
                    cell.alignment = Alignment(vertical="top", wrap_text=True)

            if ws.title == "Dataset Evaluasi":
                ws.row_dimensions[1].height = 32
            elif ws.title == "Context per Baris":
                ws.row_dimensions[1].height = 32


def save_jsonl(df: pd.DataFrame, path: Path) -> None:
    """
    File JSONL adalah sumber input RAGAS yang paling aman:
    retrieved_contexts benar-benar berupa list[str], bukan JSON-string Excel.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for _, row in df.iterrows():
            payload = {
                "question_id": clean_text(row["question_id"]),
                "language": clean_text(row["language"]),
                "topic": clean_text(row["topic"]),
                "user_input": clean_text(row["question"]),
                "retrieved_contexts": contexts_of(row),
                "reference": clean_text(row["reference"]),
            }
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")


def combine(frames: list[pd.DataFrame]) -> pd.DataFrame:
    df = pd.concat(frames, ignore_index=True)
    df = df.drop_duplicates(
        subset=["question_id", "language"], keep="last"
    )
    return df.sort_values("row_id").reset_index(drop=True)


# ============================================================
# MAIN
# ============================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Kumpulkan konteks retrieval untuk evaluasi RAGAS."
    )
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="abaikan checkpoint dan proses semua pertanyaan dari awal",
    )
    args = parser.parse_args()

    questions = apply_reference_fallback(load_questions())
    signature = pipeline_signature()

    print("=" * 76)
    print("RETRIEVAL DATASET UNTUK RAGAS - KANTOR IMIGRASI DENPASAR")
    print("=" * 76)
    print(f"Pertanyaan          : {len(questions)}")
    print(f"Reference terisi    : {int(questions['reference'].ne('').sum())}")
    print(f"Bahasa              : {questions['language'].nunique()}")
    print(f"Batas konteks RAGAS : Top-{MAX_CONTEXTS}")
    print(f"Pipeline signature  : {signature}")
    print("Topic hanya disimpan sebagai metadata; tidak ditambahkan ke query retrieval.")
    print("-" * 76)

    from LLM.chatbot import ImmigrationChatbot
    pipeline = ImmigrationChatbot().retrieval_pipeline

    if args.fresh:
        saved, done = pd.DataFrame(), set()
    else:
        saved, done = reusable_checkpoint(CHECKPOINT_FILE, questions, signature)
        print(f"Checkpoint dipakai  : {len(saved)} baris")

    pending = questions[
        [
            (clean_text(q), clean_text(lang)) not in done
            for q, lang in zip(questions["question_id"], questions["language"])
        ]
    ]
    print(f"Belum diproses      : {len(pending)}")
    print("-" * 76)

    result_frames = [saved] if not saved.empty else []

    for count, (_, row) in enumerate(pending.iterrows(), start=1):
        output = retrieve_row(pipeline, row, signature)
        result_frames.append(pd.DataFrame([output]))

        print(
            f"[{'OK' if output['retrieval_found'] else '--'}] "
            f"{output['question_id']:<8} | {output['language']:<10} | "
            f"{output['context_count']:>2} konteks RAGAS / "
            f"{output['context_count_total']:>2} hasil pipeline | "
            f"{output['retrieval_status']}"
            + (f" | {output['retrieval_error']}" if output["retrieval_error"] else "")
        )

        if count % CHECKPOINT_EVERY == 0:
            partial = combine(result_frames)
            save_excel(partial, CHECKPOINT_FILE)

        time.sleep(DELAY_SECONDS)

    if not result_frames:
        raise RuntimeError("Tidak ada hasil retrieval yang dapat disimpan.")

    final = combine(result_frames)

    # Validasi akhir: jangan membuat file evaluasi bila ada referensi/konteks kosong.
    invalid = final[
        final["question"].map(clean_text).eq("")
        | final["reference"].map(clean_text).eq("")
        | final["retrieved_contexts"].map(lambda x: len(parse_json_list(x))).eq(0)
    ]
    if not invalid.empty:
        sample = invalid[["question_id", "language", "retrieval_status"]].head(10)
        raise RuntimeError(
            f"Ada {len(invalid)} baris tidak valid untuk RAGAS. "
            f"Periksa hasil retrieval berikut:\n{sample.to_string(index=False)}"
        )

    save_excel(final, OUTPUT_FILE)
    save_excel(final, CHECKPOINT_FILE)
    save_jsonl(final, JSONL_FILE)

    print("\n" + "=" * 76)
    print("SELESAI")
    print("=" * 76)
    print(f"Total pertanyaan      : {len(final)}")
    print(f"Reference kosong      : {int(final['reference'].map(clean_text).eq('').sum())}")
    print(f"Tanpa konteks RAGAS   : {int(final['context_count'].eq(0).sum())}")
    print(f"Rata-rata konteks RAGAS: {final['context_count'].mean():.2f}")
    print(f"Rata-rata konteks total: {final['context_count_total'].mean():.2f}")
    print(f"Excel                 : {OUTPUT_FILE}")
    print(f"JSONL RAGAS           : {JSONL_FILE}")
    print("\nGunakan JSONL sebagai input utama bila ingin menghindari batas karakter sel Excel.")


if __name__ == "__main__":
    main()

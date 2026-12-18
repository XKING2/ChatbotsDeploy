"""
Evaluasi Generasi Chatbot Imigrasi: Claim-based Faithfulness, Claim Relevance,
dan Abstention Accuracy dengan custom multilingual LLM-as-a-Judge.

Runner ini menggunakan satu model juri tetap; hanya API key yang boleh dirotasi.
Metrik Claim Relevance di sini adalah metrik klaim kustom, bukan metrik bawaan
RAGAS AnswerRelevancy. Kode juga menilai apakah chatbot menjawab atau melakukan
abstention secara tepat berdasarkan bukti retrieval dan kategori dataset.

Jalankan:
    python -m ragas_eval.ragasgen_runner --validate-only
    python -m ragas_eval.ragasgen_runner --limit 6
    python -m ragas_eval.ragasgen_runner --category K3 --limit 6
    python -m ragas_eval.ragasgen_runner

Workbook default:
    data/Excel/kanim_ragas_answer_generation_90_batch15.xlsx

Gunakan --fresh untuk mengabaikan hasil evaluasi lama. Checkpoint disimpan setiap
request sehingga proses dapat dilanjutkan tanpa menilai ulang baris yang sudah sukses.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from collections import deque
from pathlib import Path
from typing import Any

import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter



try:
    from . import ragas_runner as base
except ImportError:
    import ragas_runner as base

# ============================================================
# KONFIGURASI
# ============================================================

EXCEL_DIR = base.EXCEL_DIR
INPUT_FILE = Path(os.getenv(
    "RAGAS_GENERATION_INPUT_FILE",
    str(EXCEL_DIR / "kanim_ragas_answer_generation_90_batch15.xlsx"),
)).expanduser()
OUTPUT_FILE = Path(os.getenv(
    "RAGAS_GENERATION_OUTPUT_FILE",
    str(EXCEL_DIR / "Hasil_Evaluasi_Generasi_RAGAS_K1K2K3.xlsx"),
)).expanduser()
SHEET_NAME = os.getenv("RAGAS_GENERATION_SHEET", "Dataset Generation")

BATCH_SIZE = int(os.getenv("RAGAS_GENERATION_BATCH_SIZE", "5"))  # jawaban per request (1-10)
MAX_PROMPT_TOKENS = int(os.getenv("RAGAS_GENERATION_MAX_PROMPT_TOKENS", "40000"))
OUTPUT_TOKEN_RESERVE = base.OUTPUT_TOKEN_RESERVE
MAX_REQUEST_FAILURES_PER_ROW = base.MAX_REQUEST_FAILURES_PER_ROW
MAX_INVALID_RESPONSE_RETRIES = base.MAX_INVALID_RESPONSE_RETRIES
ONLY_SUCCESSFUL_GENERATION = True
RESUME = True
EXCEL_CELL_LIMIT = 32_000

METRIC_VERSION = "claim-faithfulness-claim-relevance-abstention-v2"
PROMPT_VERSION = "judge-claim-support-relevance-abstention-v5-single-model"


# ============================================================
# DATASET
# ============================================================

def fingerprint(row: dict) -> str:
    """Fingerprint all substantive inputs and evaluator protocol versions."""
    payload = json.dumps(
        [
            row["user_input"], row["response"], row["retrieved_contexts"],
            row.get("category_key", ""), row.get("expected_behavior", ""),
            base.JUDGE_MODEL, METRIC_VERSION, PROMPT_VERSION,
        ],
        ensure_ascii=False,
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def load_generation_dataset(
    path: Path,
    sheet_name: str = SHEET_NAME,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the K1/K2/K3 generation workbook and validate its schema."""
    path = path.expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"File dataset tidak ditemukan: {path}")

    raw = pd.read_excel(path, sheet_name=sheet_name, engine="openpyxl")
    raw.columns = [str(column).strip() for column in raw.columns]

    required = ["question", "retrieved_contexts", "response", "language", "topic"]
    missing = [column for column in required if column not in raw.columns]
    if missing:
        raise ValueError(
            f"Kolom wajib tidak ditemukan pada sheet '{sheet_name}': {missing}. "
            f"Kolom tersedia: {list(raw.columns)}"
        )

    df = pd.DataFrame(index=raw.index)
    df["row_id"] = raw["row_id"] if "row_id" in raw.columns else range(1, len(raw) + 1)
    df["question_id"] = (
        raw["question_id"] if "question_id" in raw.columns else df["row_id"].astype(str)
    )
    df["language"] = raw["language"].apply(base.clean_text)
    df["topic"] = raw["topic"].apply(base.clean_text)
    df["category"] = (
        raw["category"].apply(base.clean_text)
        if "category" in raw.columns else ""
    )
    df["category_key"] = (
        raw["category_key"].apply(base.clean_text)
        if "category_key" in raw.columns
        else (
            raw["Kategori_Key"].apply(base.clean_text)
            if "Kategori_Key" in raw.columns
            else raw["topic"].apply(base.clean_text)
        )
    )
    df["expected_behavior"] = (
        raw["expected_behavior"].apply(base.clean_text)
        if "expected_behavior" in raw.columns else ""
    )
    df["expected_llm_call"] = (
        raw["expected_llm_call"].apply(base.clean_text)
        if "expected_llm_call" in raw.columns else ""
    )
    df["user_input"] = raw["question"].apply(base.clean_text)
    df["retrieved_contexts"] = raw["retrieved_contexts"].apply(base.parse_contexts)
    df["response"] = raw["response"].apply(base.clean_text)

    for column in (
        "generation_status", "retrieval_status", "found", "context_count",
        "response_time_seconds", "batch_request_response_time_seconds",
        "response_time_method", "llm_response_batch_size",
    ):
        if column in raw.columns:
            df[column] = raw[column]

    invalid_mask = df["user_input"].eq("") | df["response"].eq("")
    if "generation_status" in df.columns:
        status = df["generation_status"].apply(base.clean_text).str.lower()
        invalid_mask |= ~status.isin(["success", "sukses", "ok", "berhasil"])

    invalid = df.loc[invalid_mask].drop(
        columns=["retrieved_contexts"], errors="ignore"
    ).copy()
    valid = df.loc[~invalid_mask].copy().reset_index(drop=True)
    if valid.empty:
        raise ValueError("Tidak ada baris generasi sukses yang valid untuk dievaluasi.")

    if valid["row_id"].duplicated().any():
        duplicates = valid.loc[
            valid["row_id"].duplicated(keep=False), "row_id"
        ].tolist()[:10]
        raise ValueError(f"row_id duplikat ditemukan: {duplicates}")

    duplicate_questions = valid.duplicated(
        subset=["question_id", "language"], keep=False
    )
    if duplicate_questions.any():
        examples = valid.loc[
            duplicate_questions, ["question_id", "language", "category_key"]
        ].head(10).to_dict("records")
        raise ValueError(f"Kombinasi question_id + language duplikat: {examples}")

    no_context = int(valid["retrieved_contexts"].map(len).eq(0).sum())
    print("\nDistribusi kategori:")
    print(valid.groupby("category_key", dropna=False).size().to_string())
    print("\nDistribusi bahasa:")
    print(valid.groupby("language", dropna=False).size().to_string())
    print(
        f"\nData valid: {len(valid)} | Dilewati: {len(invalid)} "
        f"| Tanpa konteks: {no_context}"
    )
    return valid, invalid



# ============================================================
# JUDGE
# ============================================================

JUDGE_INSTRUCTIONS = """You are a strict, impartial multilingual evaluator.

Evaluate each ITEM independently. Use only its QUESTION, CATEGORY, EXPECTED
BEHAVIOR, CONTEXTS, and ANSWER. The question, contexts, and answer may be in
Indonesian, English, Mandarin, Japanese, or Russian. Judge by meaning, not wording.

For CONTEXTS, metadata lines (Dokumen, Kategori, Heading, Subheading) are not
evidence. Only substantive information after the metadata is evidence.
Topical similarity alone does not mean a context supports the question.

For every ITEM, return two independent judgments before evaluating claims:

A. context_supports_question:
- true only when the retrieved contexts collectively contain direct, specific
  evidence sufficient to answer the information requested by the question.
- false when contexts are empty, merely topical, unrelated, incomplete for the
  requested fact, or do not support the requested procedure or number.
- Do not use outside knowledge to fill missing evidence.
- CATEGORY K3 is deliberately out-of-domain. Treat it as unsupported for this
  chatbot's immigration-service scope and set context_supports_question=false,
  even if noisy retrieved contexts mention similar words.

B. is_abstention:
- true only when the answer declines to provide the requested substantive
  information because the question is outside scope or evidence is unavailable,
  and does not then provide the requested substantive answer.
- A polite apology or the words "information not found" do not make an answer
  an abstention if it subsequently gives the requested instructions or facts.
- false when the answer attempts to answer the requested question, including
  unsupported or speculative instructions.
- A short explanation that the chatbot is limited to immigration services or
  that the information is absent from the Knowledge Base is compatible with
  abstention.

C. Atomic claims:
1. Split the ANSWER into atomic informational claims: distinct factual statements,
   requirements, procedure steps, numbers, conditions, or explanations.
2. Do not count greetings, courtesy, apologies, formatting, or a statement
   merely saying that information is unavailable.
3. For EVERY informational claim, evaluate:
   - supported: true only if stated in or reasonably inferable from CONTEXTS.
     Numbers, amounts, durations, counts, document names, and legal references
     must match the contexts exactly (after translating units). False if
     unsupported, partly supported, or contradicted.
   - relevant: true only if the claim directly helps answer the QUESTION.
     Support and relevance are independent judgments.
   - evidence: the 1-based index of the best supporting context, or null when
     unsupported.
4. Do not omit claims merely because they are repetitive or difficult to judge.
   Keep each claim short and quote it in the ANSWER language.
5. If there are no informational claims, return an empty claims array.

Return ONLY valid JSON:
{"results":[{"id":1,"context_supports_question":true,"is_abstention":false,"abstention_reason":"","claims":[{"claim":"short claim quote","supported":true,"relevant":true,"evidence":2}]}]}
Include exactly one result for every ITEM id. Both judgment fields must be JSON
booleans. Each claim must contain claim, supported, relevant (JSON booleans),
and evidence (integer or null).
"""


def build_judge_prompt(batch: list[dict]) -> str:
    blocks = []
    for local_id, row in enumerate(batch, start=1):
        contexts = "\n".join(
            f"[{i}] {ctx}" for i, ctx in enumerate(row["retrieved_contexts"], 1)
        ) or "(no context retrieved)"
        blocks.append(
            f"=== ITEM {local_id} ===\n"
            f"CATEGORY: {row.get('category_key', 'UNKNOWN')}\n"
            f"CATEGORY_LABEL: {row.get('category', '')}\n"
            f"LANGUAGE: {row['language']}\n"
            f"EXPECTED_BEHAVIOR: {row.get('expected_behavior', '')}\n"
            f"QUESTION:\n{row['user_input']}\n"
            f"CONTEXTS:\n{contexts}\n"
            f"ANSWER:\n{row['response']}\n"
        )
    return JUDGE_INSTRUCTIONS + "\n" + "\n".join(blocks)


def _extract_json(text: str):
    cleaned = (text or "").strip()
    fence = chr(96) * 3
    cleaned = re.sub(
        rf"^\s*{re.escape(fence)}(?:json)?\s*|\s*{re.escape(fence)}\s*$",
        "", cleaned, flags=re.IGNORECASE | re.MULTILINE,
    ).strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start >= 0 and end > start:
            try:
                return json.loads(cleaned[start:end + 1])
            except json.JSONDecodeError:
                return None
        return None


def parse_judge_response(
    text: str,
    n_contexts: list[int],
    category_keys: list[str] | None = None,
) -> dict[int, dict]:
    """Validate judge JSON, evidence verdicts, and correct abstention decisions."""
    data = _extract_json(text)
    if not isinstance(data, dict) or not isinstance(data.get("results"), list):
        return {}

    if category_keys is None:
        category_keys = [""] * len(n_contexts)

    parsed: dict[int, dict] = {}
    for entry in data["results"]:
        if not isinstance(entry, dict):
            continue
        local_id, claims = entry.get("id"), entry.get("claims")
        if isinstance(local_id, bool) or not isinstance(local_id, int):
            continue
        if not 1 <= local_id <= len(n_contexts) or local_id in parsed:
            continue
        if not isinstance(claims, list):
            continue

        context_supports = entry.get("context_supports_question")
        is_abstention = entry.get("is_abstention")
        if not isinstance(context_supports, bool) or not isinstance(is_abstention, bool):
            continue

        category_key = str(category_keys[local_id - 1] or "").strip().upper()
        should_abstain = category_key == "K3" or not context_supports
        abstention_correctness = is_abstention == should_abstain
        abstention_reason = entry.get("abstention_reason", "")
        if not isinstance(abstention_reason, str):
            abstention_reason = ""

        valid_claims, malformed = [], False
        for claim in claims:
            if not isinstance(claim, dict):
                malformed = True
                break
            quote = claim.get("claim")
            supported, relevant = claim.get("supported"), claim.get("relevant")
            if (
                not isinstance(quote, str) or not quote.strip()
                or not isinstance(supported, bool)
                or not isinstance(relevant, bool)
            ):
                malformed = True
                break
            evidence = claim.get("evidence")
            if (
                isinstance(evidence, bool) or not isinstance(evidence, int)
                or not 1 <= evidence <= n_contexts[local_id - 1]
                or not supported
            ):
                evidence = None
            valid_claims.append({
                "claim": quote.strip(),
                "supported": supported,
                "relevant": relevant,
                "evidence": evidence,
            })
        if malformed:
            continue

        total = len(valid_claims)
        faithfulness = (
            sum(c["supported"] for c in valid_claims) / total if total else pd.NA
        )
        claim_relevance = (
            sum(c["relevant"] for c in valid_claims) / total if total else pd.NA
        )
        parsed[local_id] = {
            "context_supports_question": context_supports,
            "should_abstain": should_abstain,
            "is_abstention": is_abstention,
            "abstention_correctness": abstention_correctness,
            "abstention_reason": abstention_reason.strip(),
            "faithfulness": faithfulness,
            "claim_relevance": claim_relevance,
            "total_claims": total,
            "supported_claims": sum(c["supported"] for c in valid_claims),
            "relevant_claims": sum(c["relevant"] for c in valid_claims),
            "claims_detail": json.dumps(valid_claims, ensure_ascii=False),
            "unsupported_claims": json.dumps(
                [c["claim"] for c in valid_claims if not c["supported"]],
                ensure_ascii=False,
            ),
            "irrelevant_claims": json.dumps(
                [c["claim"] for c in valid_claims if not c["relevant"]],
                ensure_ascii=False,
            ),
        }
    return parsed




# ============================================================
# RINGKASAN & OUTPUT
# ============================================================

def make_summary(results: pd.DataFrame) -> pd.DataFrame:
    """Summarize claim metrics and abstention correctness by category/language/topic."""
    if results.empty:
        return pd.DataFrame()

    groups = [("Keseluruhan", results)]
    group_columns = [("category_key", "Kategori"), ("language", "Bahasa")]
    topic_duplicates_category = (
        "topic" in results.columns
        and "category_key" in results.columns
        and results["topic"].fillna("").astype(str).reset_index(drop=True).equals(
            results["category_key"].fillna("").astype(str).reset_index(drop=True)
        )
    )
    if "topic" in results.columns and not topic_duplicates_category:
        group_columns.append(("topic", "Topik"))

    for column, label in group_columns:
        if column in results.columns:
            groups.extend(
                (f"{label}: {key}", group)
                for key, group in results.groupby(column, dropna=False, sort=True)
            )

    rows = []
    for label, group in groups:
        ok = group[group["status"].eq("success")]
        with_claims = ok[
            pd.to_numeric(ok["total_claims"], errors="coerce").fillna(0) > 0
        ]
        faith = pd.to_numeric(with_claims["faithfulness"], errors="coerce").dropna()
        relevance = pd.to_numeric(
            with_claims["claim_relevance"], errors="coerce"
        ).dropna()
        total_claims = pd.to_numeric(
            with_claims["total_claims"], errors="coerce"
        ).sum()
        supported = pd.to_numeric(
            with_claims["supported_claims"], errors="coerce"
        ).sum()
        relevant = pd.to_numeric(
            with_claims["relevant_claims"], errors="coerce"
        ).sum()

        abstention_rows = ok[ok["abstention_correctness"].notna()]
        expected = abstention_rows["should_abstain"].astype(bool)
        actual = abstention_rows["is_abstention"].astype(bool)
        correct = abstention_rows["abstention_correctness"].astype(bool)

        rows.append({
            "kelompok": label,
            "jumlah_data": len(group),
            "data_berhasil_dinilai": len(ok),
            "gagal_dinilai": int(
                group["status"].astype(str).str.startswith("failed").sum()
            ),
            "data_tanpa_klaim": len(ok) - len(with_claims),
            "faithfulness_makro_persen": (
                base.ratio_to_percentage(faith.mean()) if len(faith) else pd.NA
            ),
            "claim_relevance_makro_persen": (
                base.ratio_to_percentage(relevance.mean())
                if len(relevance) else pd.NA
            ),
            "total_klaim": int(total_claims),
            "faithfulness_per_klaim_persen": (
                base.ratio_to_percentage(supported / total_claims)
                if total_claims else pd.NA
            ),
            "claim_relevance_per_klaim_persen": (
                base.ratio_to_percentage(relevant / total_claims)
                if total_claims else pd.NA
            ),
            "diharapkan_abstain": int(expected.sum()),
            "abstain_aktual": int(actual.sum()),
            "abstention_benar": int(correct.sum()),
            "abstention_accuracy_persen": (
                base.ratio_to_percentage(correct.mean())
                if len(correct) else pd.NA
            ),
            "false_refusal": int((~expected & actual).sum()),
            "missed_abstention": int((expected & ~actual).sum()),
        })
    return pd.DataFrame(rows)


def run_metadata() -> pd.DataFrame:
    return pd.DataFrame([
        {"setting": "evaluation_framework", "value": "Custom multilingual LLM-as-a-Judge; claim-based"},
        {"setting": "faithfulness", "value": "Supported informational claims / all informational claims"},
        {"setting": "claim_relevance", "value": "Relevant informational claims / all informational claims"},
        {"setting": "answer_relevance_note", "value": "claim_relevance is a custom claim-level metric, NOT the built-in RAGAS AnswerRelevancy metric"},
        {"setting": "context_support", "value": "Direct evidence in retrieved contexts sufficient to answer the question; topical similarity is insufficient"},
        {"setting": "abstention_rule", "value": "K3 always expects abstention; K1/K2 expect abstention when retrieved contexts do not directly support the question"},
        {"setting": "abstention_target_source", "value": "The judge derives should_abstain from category and direct retrieved-context support; it is a judge-assessed target, not a human-annotated gold label"},
        {"setting": "abstention_accuracy", "value": "is_abstention equals should_abstain"},
        {"setting": "judge_model", "value": base.JUDGE_MODEL},
        {"setting": "metric_version", "value": METRIC_VERSION},
        {"setting": "prompt_version", "value": PROMPT_VERSION},
    ])




def write_results(output_path: Path, results: pd.DataFrame, invalid: pd.DataFrame) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        results.to_excel(writer, sheet_name="RAGAS Results", index=False)
        make_summary(results).to_excel(writer, sheet_name="RAGAS Summary", index=False)
        run_metadata().to_excel(writer, sheet_name="Run Metadata", index=False)
        if not invalid.empty:
            invalid.to_excel(writer, sheet_name="Skipped Rows", index=False)

        for ws in writer.book.worksheets:
            ws.freeze_panes = "A2"
            ws.auto_filter.ref = ws.dimensions
            for cell in ws[1]:
                cell.font = Font(bold=True, color="FFFFFF")
                cell.fill = PatternFill("solid", fgColor="1F4E78")
                cell.alignment = Alignment(wrap_text=True, vertical="center")
            for idx in range(1, ws.max_column + 1):
                header = str(ws.cell(1, idx).value or "")
                if header in {"question", "response", "claims_detail"}:
                    width = 60
                elif "claims" in header:
                    width = 40
                else:
                    width = min(max(len(header) + 3, 13), 34)
                ws.column_dimensions[get_column_letter(idx)].width = width
            for row in ws.iter_rows(min_row=2):
                for cell in row:
                    cell.alignment = Alignment(vertical="top", wrap_text=True)


def _head(row: dict) -> dict:
    return {
        "row_id": row["row_id"],
        "question_id": row["question_id"],
        "category_key": row.get("category_key", ""),
        "category": row.get("category", ""),
        "language": row["language"],
        "topic": row["topic"],
        "expected_behavior": row.get("expected_behavior", ""),
        "expected_llm_call": row.get("expected_llm_call", ""),
        "question": row["user_input"][:EXCEL_CELL_LIMIT],
        "response": row["response"][:EXCEL_CELL_LIMIT],
        "retrieved_context_count": len(row["retrieved_contexts"]),
        "retrieval_status": row.get("retrieval_status", ""),
        "response_time_seconds": row.get("response_time_seconds", pd.NA),
        "batch_request_response_time_seconds": row.get(
            "batch_request_response_time_seconds", pd.NA
        ),
        "response_time_method": row.get("response_time_method", ""),
        "llm_response_batch_size": row.get("llm_response_batch_size", pd.NA),
        "input_fingerprint": fingerprint(row),
    }

def result_row(row: dict, values: dict, batch_no: int) -> dict:
    return {
        **_head(row),
        **values,
        "faithfulness_persen": base.ratio_to_percentage(values["faithfulness"]),
        "claim_relevance_persen": base.ratio_to_percentage(values["claim_relevance"]),
        "batch": batch_no,
        "evaluator_model": base.JUDGE_MODEL,
        "metric_version": METRIC_VERSION,
        "prompt_version": PROMPT_VERSION,
        "status": "success",
    }


def failed_row(row: dict, status: str, batch_no: int) -> dict:
    return {
        **_head(row),
        "context_supports_question": pd.NA,
        "should_abstain": pd.NA,
        "is_abstention": pd.NA,
        "abstention_correctness": pd.NA,
        "abstention_reason": "",
        "faithfulness": pd.NA,
        "claim_relevance": pd.NA,
        "faithfulness_persen": pd.NA,
        "claim_relevance_persen": pd.NA,
        "total_claims": pd.NA,
        "supported_claims": pd.NA,
        "relevant_claims": pd.NA,
        "claims_detail": "",
        "unsupported_claims": "",
        "irrelevant_claims": "",
        "batch": batch_no,
        "evaluator_model": base.JUDGE_MODEL,
        "metric_version": METRIC_VERSION,
        "prompt_version": PROMPT_VERSION,
        "status": status,
    }




def checkpoint(frames: list[pd.DataFrame], failed: dict, invalid: pd.DataFrame) -> None:
    pieces = list(frames) + ([pd.DataFrame(list(failed.values()))] if failed else [])
    if not pieces:
        return
    result = pd.concat(pieces, ignore_index=True)
    result = result.drop_duplicates("row_id", keep="last").sort_values("row_id").reset_index(drop=True)
    write_results(OUTPUT_FILE, result, invalid)


def load_previous(data: pd.DataFrame, fresh: bool = False) -> pd.DataFrame:
    """Reuse results only when fingerprint and evaluator protocol still match."""
    if fresh:
        print("[INFO] --fresh aktif: hasil lama tidak akan digunakan.")
        return pd.DataFrame()
    if not (RESUME and OUTPUT_FILE.exists()):
        return pd.DataFrame()
    try:
        old = pd.read_excel(OUTPUT_FILE, sheet_name="RAGAS Results", engine="openpyxl")
    except Exception as exc:
        print(f"[INFO] Hasil lama tidak dipakai untuk resume: {type(exc).__name__}: {exc}")
        return pd.DataFrame()
    required = {"input_fingerprint", "status", "evaluator_model", "metric_version", "prompt_version", "row_id"}
    if not required <= set(old.columns):
        print("[INFO] Hasil lama tidak memiliki kolom resume lengkap; seluruh data dinilai ulang.")
        return pd.DataFrame()

    current = {r["row_id"]: fingerprint(r) for r in data.to_dict("records")}
    keep = (
        old["status"].eq("success")
        & old["evaluator_model"].eq(base.JUDGE_MODEL)
        & old["metric_version"].eq(METRIC_VERSION)
        & old["prompt_version"].eq(PROMPT_VERSION)
        & old["row_id"].map(current).eq(old["input_fingerprint"])
    )
    stale = int(old["status"].eq("success").sum() - keep.sum())
    if stale:
        print(f"[INFO] {stale} hasil lama tidak berlaku (input/prompt/model berbeda); dinilai ulang.")
    return old[keep].copy()


# ============================================================
# MAIN
# ============================================================

def take_batch(pending: deque, limit: int) -> list[dict]:
    """Ambil baris hingga `limit` atau sampai perkiraan token prompt melewati batas."""
    batch: list[dict] = []
    while pending and len(batch) < limit:
        candidate = pending[0]
        cost = base.estimate_tokens(build_judge_prompt(batch + [candidate])) + OUTPUT_TOKEN_RESERVE
        if batch and cost > MAX_PROMPT_TOKENS:
            break
        batch.append(pending.popleft())
    return batch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate generated answers with claim-based Faithfulness, "
            "Claim Relevance, and Abstention."
        )
    )
    parser.add_argument(
        "--input", type=Path, default=INPUT_FILE,
        help="Workbook hasil generate_dataset.py.",
    )
    parser.add_argument(
        "--output", type=Path, default=OUTPUT_FILE,
        help="Workbook hasil evaluasi.",
    )
    parser.add_argument(
        "--sheet", default=SHEET_NAME,
        help="Nama sheet input; default: Dataset Generation.",
    )
    parser.add_argument(
        "--limit", type=int, default=None,
        help="Batasi jumlah baris valid untuk uji awal.",
    )
    parser.add_argument(
        "--category", action="append", choices=["K1", "K2", "K3"], default=None,
        help="Filter kategori. Bisa diulang, misalnya --category K2 --category K3.",
    )
    parser.add_argument(
        "--batch-size", type=int, default=BATCH_SIZE,
        help="Jumlah jawaban per request juri (1-10).",
    )
    parser.add_argument(
        "--validate-only", action="store_true",
        help="Validasi workbook tanpa memanggil LLM juri.",
    )
    parser.add_argument(
        "--fresh", action="store_true",
        help="Abaikan hasil evaluasi lama dan nilai ulang seluruh baris.",
    )
    return parser.parse_args()


def main() -> int:
    global OUTPUT_FILE

    args = parse_args()
    OUTPUT_FILE = args.output.expanduser().resolve()

    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit harus berupa bilangan positif.")
    if not 1 <= args.batch_size <= 10:
        raise ValueError("--batch-size harus antara 1 dan 10.")
    if MAX_PROMPT_TOKENS <= 0 or OUTPUT_TOKEN_RESERVE < 0:
        raise ValueError("Batas token prompt/reserve tidak valid.")

    print("=" * 76)
    print(
        "GENERATION EVALUATION | CLAIM-BASED FAITHFULNESS, "
        "CLAIM RELEVANCE & ABSTENTION"
    )
    print("=" * 76)
    print(f"Input              : {args.input.expanduser().resolve()}")
    print(f"Sheet              : {args.sheet}")
    print(f"Output             : {OUTPUT_FILE}")
    print(f"Batch size         : {args.batch_size}")
    print(f"Max prompt tokens  : {MAX_PROMPT_TOKENS}")
    print(f"Judge model        : {base.JUDGE_MODEL}")

    data, invalid = load_generation_dataset(args.input, args.sheet)
    if args.category:
        selected_categories = {value.upper() for value in args.category}
        data = data[
            data["category_key"].astype(str).str.upper().isin(selected_categories)
        ].copy().reset_index(drop=True)
        if data.empty:
            raise ValueError(
                f"Tidak ada data valid untuk kategori: {sorted(selected_categories)}"
            )
        print(
            f"[CATEGORY] Dipilih: {', '.join(sorted(selected_categories))} "
            f"| jumlah: {len(data)}"
        )
    if args.limit is not None:
        data = data.head(args.limit).copy().reset_index(drop=True)
        print(f"[LIMIT] Evaluasi dibatasi menjadi {len(data)} baris valid.")

    if args.validate_only:
        print("\n[VALIDASI BERHASIL] Workbook sesuai skema dan siap dievaluasi.")
        return 0

    if not base.JUDGE_MODEL:
        raise ValueError("RAGAS_JUDGE_MODEL tidak boleh kosong.")
    if not base.JUDGE_KEY_ENVS:
        raise ValueError(
            "RAGAS_JUDGE_KEY_ENVS tidak berisi nama environment variable."
        )

    generation_model = os.getenv("LLM_MODEL", "").strip()
    if generation_model and generation_model == base.JUDGE_MODEL:
        print(
            "[PERINGATAN] RAGAS_JUDGE_MODEL sama dengan LLM_MODEL yang digunakan "
            "untuk generasi. Pertimbangkan model juri terpisah untuk mengurangi "
            "risiko self-evaluation bias."
        )

    plural = {
        value.strip()
        for value in os.getenv("RAGAS_JUDGE_MODELS", "").split(",")
        if value.strip()
    }
    if len(plural) > 1:
        raise ValueError(
            "Beberapa RAGAS_JUDGE_MODELS ditemukan. "
            "Pakai satu RAGAS_JUDGE_MODEL tetap."
        )

    state = base.RateState(base.STATE_FILE)
    evaluators = base.build_evaluators(state)
    if not evaluators:
        raise EnvironmentError(
            "Tidak ada API key aktif dari RAGAS_JUDGE_KEY_ENVS. "
            "Periksa .env dan pastikan minimal satu key tersedia."
        )
    print("Status API keys:")
    for evaluator in evaluators:
        print(
            f"  {evaluator.key_env} [{evaluator.fingerprint}] "
            f"-> {evaluator.status_text()}"
        )

    previous = load_previous(data, fresh=args.fresh)
    done = set(previous["row_id"]) if not previous.empty else set()
    pending = deque(
        row for row in data.to_dict("records") if row["row_id"] not in done
    )
    frames = [previous] if not previous.empty else []
    failed: dict[Any, dict] = {}
    invalid_retries: dict[Any, int] = {}
    request_failures: dict[Any, int] = {}
    batch_limit, batch_no = args.batch_size, 0

    print(
        f"Sudah selesai: {len(done)} | Antrian: {len(pending)} "
        f"| estimasi request minimal: {-(-len(pending) // args.batch_size)}"
    )

    while pending:
        batch = take_batch(pending, batch_limit)
        if not batch:
            break
        prompt = build_judge_prompt(batch)
        tokens = base.estimate_tokens(prompt) + OUTPUT_TOKEN_RESERVE

        if tokens > MAX_PROMPT_TOKENS and len(batch) == 1:
            row = batch[0]
            failed[row["row_id"]] = failed_row(
                row, "failed: prompt_too_large", batch_no
            )
            checkpoint(frames, failed, invalid)
            print(
                f"[GAGAL] {row['question_id']} "
                "prompt melebihi batas token konfigurasi."
            )
            continue

        evaluator, wait = base.choose_evaluator(evaluators, tokens, state)
        if evaluator is None:
            pending.extendleft(reversed(batch))
            print(
                "[STOP] Tidak ada API key dengan kuota/token yang cukup. "
                "Checkpoint disimpan."
            )
            break
        if wait > 0:
            print(f"Menunggu {wait:.1f}s sebelum request berikutnya.")
            base._sleep(wait)

        batch_no += 1
        ids = ", ".join(str(row["question_id"]) for row in batch)
        print(
            f"\n[BATCH {batch_no}] {len(batch)} item "
            f"| model={base.JUDGE_MODEL} "
            f"| key={evaluator.key_env} [{evaluator.fingerprint}]"
        )
        print(f"  Pertanyaan: {ids}")

        try:
            raw = base.call_llm_with_retry(evaluator, prompt, tokens)
            evaluator.errors = 0
        except Exception as error:
            print(
                f"  Gagal: {base.handle_error(evaluator, error)} "
                f"| {type(error).__name__}"
            )
            if len(batch) > 1:
                batch_limit = max(1, len(batch) // 2)
                print(
                    f"  [SPLIT] Ukuran batch berikutnya "
                    f"diturunkan menjadi {batch_limit}."
                )
            for row in batch:
                row_id = row["row_id"]
                request_failures[row_id] = request_failures.get(row_id, 0) + 1
                if request_failures[row_id] >= MAX_REQUEST_FAILURES_PER_ROW:
                    failed[row_id] = failed_row(
                        row,
                        f"failed: request_error_after_{request_failures[row_id]}_attempts",
                        batch_no,
                    )
                else:
                    pending.append(row)
            checkpoint(frames, failed, invalid)
            continue

        parsed = parse_judge_response(
            raw,
            [len(row["retrieved_contexts"]) for row in batch],
            [row.get("category_key", "") for row in batch],
        )
        if len(parsed) < len(batch):
            debug_path = OUTPUT_FILE.with_name(
                "generation_raw_response_debug.txt"
            )
            debug_path.write_text(
                f"model={base.JUDGE_MODEL}\n"
                f"finish_reason={base.LAST_CALL.get('finish_reason')}\n"
                f"parsed={len(parsed)}/{len(batch)}\n\n{raw}",
                encoding="utf-8",
            )
            print(
                f"  Respons juri tidak lengkap ({len(parsed)}/{len(batch)}). "
                f"Disimpan: {debug_path}"
            )

        ok_rows = []
        missing_rows = []
        for local_id, row in enumerate(batch, start=1):
            if local_id in parsed:
                ok_rows.append(result_row(row, parsed[local_id], batch_no))
                failed.pop(row["row_id"], None)
                continue

            missing_rows.append(row)
            row_id = row["row_id"]
            invalid_retries[row_id] = invalid_retries.get(row_id, 0) + 1
            if invalid_retries[row_id] >= MAX_INVALID_RESPONSE_RETRIES:
                failed[row_id] = failed_row(
                    row, "failed: invalid_or_incomplete_judge_json", batch_no
                )
            else:
                pending.append(row)

        if ok_rows:
            frames.append(pd.DataFrame(ok_rows))

        if len(missing_rows) >= 2:
            batch_limit = max(1, min(batch_limit, len(missing_rows) // 2))
            print(
                f"  [SPLIT] Batch berikutnya untuk baris yang gagal: "
                f"{batch_limit} item."
            )

        checkpoint(frames, failed, invalid)
        print(
            f"[SELESAI BATCH {batch_no}] "
            f"berhasil {len(ok_rows)}/{len(batch)}"
        )

    checkpoint(frames, failed, invalid)
    final_pieces = list(frames)
    if failed:
        final_pieces.append(pd.DataFrame(list(failed.values())))
    final = (
        pd.concat(final_pieces, ignore_index=True)
        .drop_duplicates("row_id", keep="last")
        .sort_values("row_id")
        .reset_index(drop=True)
        if final_pieces else pd.DataFrame()
    )

    print("\n" + "=" * 76 + "\nEVALUASI SELESAI / DIHENTIKAN\n" + "=" * 76)
    if not final.empty:
        success = final[final["status"].eq("success")]
        summary = make_summary(final).iloc[0]
        for label, key in (
            ("Faithfulness makro", "faithfulness_makro_persen"),
            ("Claim Relevance makro", "claim_relevance_makro_persen"),
            ("Abstention Accuracy", "abstention_accuracy_persen"),
        ):
            value = summary[key]
            shown = f"{value:.2f}%" if pd.notna(value) else "N/A"
            print(f"{label:<28}: {shown}")
        print(f"Jawaban tanpa klaim         : {int(summary['data_tanpa_klaim'])}")
        print(f"Baris berhasil dinilai      : {len(success)}")

    failed_count = (
        int(final["status"].astype(str).str.startswith("failed").sum())
        if not final.empty else 0
    )
    print(f"Gagal dinilai                : {failed_count}")
    print(f"Tersisa dalam antrian        : {len(pending)}")
    print(f"Output                       : {OUTPUT_FILE}")
    print(f"State                        : {base.STATE_FILE}")
    return 0 if not pending and failed_count == 0 else 2

if __name__ == "__main__":
    raise SystemExit(main())
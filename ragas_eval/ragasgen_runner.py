"""
Evaluasi Generasi Chatbot Imigrasi - Faithfulness & Answer Relevance.
LLM-as-a-judge: SATU model juri tetap (sama dengan ragas_runner), banyak pertanyaan per prompt.

Jalankan:
    python -m ragas_eval.evaluate_generation_ragas

Cara kerja:
- Model juri = base.JUDGE_MODEL (diatur lewat RAGAS_JUDGE_MODEL di .env), tidak berpindah model.
  Hanya API key yang boleh dirotasi (RAGAS_JUDGE_KEY_ENVS), sehingga skor retrieval dan generasi
  dinilai oleh juri yang sama dan bisa dibandingkan.
- Satu request menilai sampai BATCH_SIZE jawaban. Untuk tiap jawaban, juri memecahnya menjadi klaim
  atomik, lalu menilai tiap klaim: supported (didukung konteks) dan relevant (menjawab pertanyaan).
    Faithfulness     = klaim didukung / total klaim
    Answer Relevance = klaim relevan  / total klaim
- Bila respons tidak lengkap, hanya baris yang gagal diulang dan ukuran batch berikutnya diperkecil.
- Checkpoint disimpan setiap request. Jalankan ulang untuk melanjutkan.
"""

from __future__ import annotations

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
INPUT_FILE = Path(os.getenv("RAGAS_GENERATION_INPUT_FILE",
                            str(EXCEL_DIR / "ragas_dataset_generation2.xlsx"))).expanduser()
OUTPUT_FILE = Path(os.getenv("RAGAS_GENERATION_OUTPUT_FILE",
                             str(EXCEL_DIR / "Hasil_Evaluasi_Generasi_RAGAS2.xlsx"))).expanduser()
SHEET_NAME = "Dataset Generation"

BATCH_SIZE = int(os.getenv("RAGAS_GENERATION_BATCH_SIZE", "5"))              # jawaban per request (1-10)
MAX_PROMPT_TOKENS = int(os.getenv("RAGAS_GENERATION_MAX_PROMPT_TOKENS", "40000"))
OUTPUT_TOKEN_RESERVE = base.OUTPUT_TOKEN_RESERVE
MAX_REQUEST_FAILURES_PER_ROW = base.MAX_REQUEST_FAILURES_PER_ROW
MAX_INVALID_RESPONSE_RETRIES = base.MAX_INVALID_RESPONSE_RETRIES
ONLY_SUCCESSFUL_GENERATION = True
RESUME = True
EXCEL_CELL_LIMIT = 32_000

METRIC_VERSION = "generation-atomic-claims-v1"
PROMPT_VERSION = "judge-faithfulness-answer-relevance-v4-single-model"


# ============================================================
# DATASET
# ============================================================

def fingerprint(row: dict) -> str:
    """Sidik jari input juri. Berubah bila jawaban, konteks, prompt, atau model juri berubah."""
    payload = json.dumps(
        [row["user_input"], row["response"], row["retrieved_contexts"],
         base.JUDGE_MODEL, METRIC_VERSION, PROMPT_VERSION],
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


def load_generation_dataset(path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not path.exists():
        raise FileNotFoundError(f"File dataset tidak ditemukan: {path}")
    raw = pd.read_excel(path, sheet_name=SHEET_NAME, engine="openpyxl")
    required = ["question", "retrieved_contexts", "response", "language", "topic"]
    missing = [col for col in required if col not in raw.columns]
    if missing:
        raise ValueError(f"Kolom wajib tidak ditemukan: {missing}")

    df = pd.DataFrame()
    df["row_id"] = raw["row_id"] if "row_id" in raw.columns else range(1, len(raw) + 1)
    df["question_id"] = raw["question_id"] if "question_id" in raw.columns else df["row_id"]
    df["language"] = raw["language"].apply(base.clean_text)
    df["topic"] = raw["topic"].apply(base.clean_text)
    df["user_input"] = raw["question"].apply(base.clean_text)
    df["retrieved_contexts"] = raw["retrieved_contexts"].apply(base.parse_contexts)
    df["response"] = raw["response"].apply(base.clean_text)

    invalid_mask = df["user_input"].eq("") | df["response"].eq("")
    if ONLY_SUCCESSFUL_GENERATION and "generation_status" in raw.columns:
        status = raw["generation_status"].apply(base.clean_text).str.lower()
        invalid_mask |= ~status.isin(["success", "sukses", "ok", "berhasil", ""])

    invalid = df.loc[invalid_mask].drop(columns=["retrieved_contexts"]).copy()
    valid = df.loc[~invalid_mask].copy().reset_index(drop=True)
    if valid.empty:
        raise ValueError("Tidak ada baris valid untuk dievaluasi.")

    no_context = int(valid["retrieved_contexts"].map(len).eq(0).sum())
    print("\nJumlah data berdasarkan bahasa:")
    print(valid.groupby("language", dropna=False).size().to_string())
    print(f"\nData valid: {len(valid)} | Dilewati: {len(invalid)} | Tanpa konteks: {no_context}")
    return valid, invalid


# ============================================================
# JUDGE
# ============================================================

JUDGE_INSTRUCTIONS = """You are a strict, impartial multilingual evaluator.

Evaluate each ITEM independently. Use only its QUESTION, CONTEXTS, and ANSWER.
The question, contexts, and answer may be in different languages (Indonesian,
English, Mandarin, Japanese, Russian). Judge by meaning, not wording.

Each context starts with metadata lines (Dokumen, Kategori, Heading, Subheading)
followed by the text after "Informasi:". Metadata alone is never evidence.

For each ITEM:
1. Split the ANSWER into atomic informational claims. A claim is one distinct
   factual statement, requirement, procedure step, number, condition, or explanation.
   Do not count greetings, opening or closing courtesy sentences, apologies,
   formatting, or statements merely saying that information is unavailable.
2. For EVERY claim, evaluate two independent binary properties:
   - supported: true only if the claim is stated in or reasonably inferable from
     the CONTEXTS. Numbers, amounts of money, durations, counts, document names,
     and legal references must match the CONTEXTS exactly (after translating
     units). False if unsupported, only partly supported, or contradicted.
   - relevant: true only if the claim directly helps answer the QUESTION.
     A true and context-supported fact can still be irrelevant to the QUESTION.
     Do not use context support as a reason to mark relevance true.
3. evidence: for a supported claim, the 1-based index of the context that best
   supports it; otherwise null.
4. Do not omit claims merely because they are repetitive, inconvenient, or hard
   to judge. Keep each claim short and quote it in the ANSWER language.
5. Do not infer relevance from topical similarity alone.
6. If there are no informational claims, return an empty claims array.

Return ONLY valid JSON:
{"results":[{"id":1,"claims":[{"claim":"short claim quote","supported":true,"relevant":true,"evidence":2}]}]}
Include exactly one result for every ITEM id. Each claim must have claim,
supported, relevant (JSON booleans, not strings) and evidence (integer or null).
"""


def build_judge_prompt(batch: list[dict]) -> str:
    blocks = []
    for local_id, row in enumerate(batch, start=1):
        contexts = "\n".join(
            f"[{i}] {ctx}" for i, ctx in enumerate(row["retrieved_contexts"], 1)
        ) or "(no context retrieved)"
        blocks.append(
            f"=== ITEM {local_id} ===\n"
            f"LANGUAGE: {row['language']}\n"
            f"QUESTION:\n{row['user_input']}\n"
            f"CONTEXTS:\n{contexts}\n"
            f"ANSWER:\n{row['response']}\n"
        )
    return JUDGE_INSTRUCTIONS + "\n" + "\n".join(blocks)


def _extract_json(text: str):
    cleaned = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", (text or "").strip(),
                     flags=re.IGNORECASE | re.MULTILINE)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        # Hanya JSON object lengkap; potongan parsial tidak diterima.
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start >= 0 and end > start:
            try:
                return json.loads(cleaned[start:end + 1])
            except json.JSONDecodeError:
                return None
        return None


def parse_judge_response(text: str, n_contexts: list[int]) -> dict[int, dict]:
    """n_contexts[i] = jumlah konteks pada item ke-(i+1), untuk validasi `evidence`."""
    data = _extract_json(text)
    if not isinstance(data, dict) or not isinstance(data.get("results"), list):
        return {}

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

        valid_claims, malformed = [], False
        for claim in claims:
            if not isinstance(claim, dict):
                malformed = True
                break
            quote = claim.get("claim")
            supported, relevant = claim.get("supported"), claim.get("relevant")
            if (not isinstance(quote, str) or not quote.strip()
                    or not isinstance(supported, bool) or not isinstance(relevant, bool)):
                malformed = True
                break
            evidence = claim.get("evidence")
            if (isinstance(evidence, bool) or not isinstance(evidence, int)
                    or not 1 <= evidence <= n_contexts[local_id - 1] or not supported):
                evidence = None
            valid_claims.append({"claim": quote.strip(), "supported": supported,
                                 "relevant": relevant, "evidence": evidence})
        if malformed:
            continue

        total = len(valid_claims)
        faithfulness = (sum(c["supported"] for c in valid_claims) / total) if total else pd.NA
        relevance = (sum(c["relevant"] for c in valid_claims) / total) if total else pd.NA
        parsed[local_id] = {
            "faithfulness": faithfulness,
            "answer_relevance": relevance,
            "total_claims": total,
            "supported_claims": sum(c["supported"] for c in valid_claims),
            "relevant_claims": sum(c["relevant"] for c in valid_claims),
            "claims_detail": json.dumps(valid_claims, ensure_ascii=False),
            "unsupported_claims": json.dumps(
                [c["claim"] for c in valid_claims if not c["supported"]], ensure_ascii=False),
            "irrelevant_claims": json.dumps(
                [c["claim"] for c in valid_claims if not c["relevant"]], ensure_ascii=False),
        }
    return parsed


# ============================================================
# RINGKASAN & OUTPUT
# ============================================================

def make_summary(results: pd.DataFrame) -> pd.DataFrame:
    """
    Rata-rata per jawaban (makro) dan per klaim (mikro). Jawaban tanpa klaim
    (mis. pesan di luar domain) tidak masuk rata-rata tetapi dihitung terpisah.
    """
    if results.empty:
        return pd.DataFrame()
    groups = [
        ("Keseluruhan", results),
        *[(f"Bahasa: {k}", g) for k, g in results.groupby("language", dropna=False)],
        *[(f"Topik: {k}", g) for k, g in results.groupby("topic", dropna=False)],
    ]
    rows = []
    for label, group in groups:
        ok = group[group["status"].eq("success")]
        with_claims = ok[pd.to_numeric(ok["total_claims"], errors="coerce").fillna(0) > 0]
        faith = pd.to_numeric(with_claims["faithfulness"], errors="coerce").dropna()
        relevance = pd.to_numeric(with_claims["answer_relevance"], errors="coerce").dropna()
        claims = pd.to_numeric(with_claims["total_claims"], errors="coerce").sum()
        supported = pd.to_numeric(with_claims["supported_claims"], errors="coerce").sum()
        relevant = pd.to_numeric(with_claims["relevant_claims"], errors="coerce").sum()
        rows.append({
            "kelompok": label,
            "jumlah_data": len(group),
            "data_berhasil_dinilai": len(ok),
            "gagal_dinilai": int(group["status"].astype(str).str.startswith("failed").sum()),
            "data_tanpa_klaim": len(ok) - len(with_claims),
            "faithfulness_persen": base.ratio_to_percentage(faith.mean()) if len(faith) else pd.NA,
            "answer_relevance_persen": base.ratio_to_percentage(relevance.mean()) if len(relevance) else pd.NA,
            "total_klaim": int(claims),
            "faithfulness_per_klaim_persen": base.ratio_to_percentage(supported / claims) if claims else pd.NA,
            "answer_relevance_per_klaim_persen": base.ratio_to_percentage(relevant / claims) if claims else pd.NA,
        })
    return pd.DataFrame(rows)


def write_results(output_path: Path, results: pd.DataFrame, invalid: pd.DataFrame) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        results.to_excel(writer, sheet_name="RAGAS Results", index=False)
        make_summary(results).to_excel(writer, sheet_name="RAGAS Summary", index=False)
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
        "row_id": row["row_id"], "question_id": row["question_id"],
        "language": row["language"], "topic": row["topic"],
        "question": row["user_input"][:EXCEL_CELL_LIMIT],
        "response": row["response"][:EXCEL_CELL_LIMIT],
        "retrieved_context_count": len(row["retrieved_contexts"]),
        "input_fingerprint": fingerprint(row),
    }


def result_row(row: dict, values: dict, batch_no: int) -> dict:
    return {
        **_head(row), **values,
        "faithfulness_persen": base.ratio_to_percentage(values["faithfulness"]),
        "answer_relevance_persen": base.ratio_to_percentage(values["answer_relevance"]),
        "batch": batch_no, "evaluator_model": base.JUDGE_MODEL,
        "metric_version": METRIC_VERSION, "prompt_version": PROMPT_VERSION,
        "status": "success",
    }


def failed_row(row: dict, status: str, batch_no: int) -> dict:
    return {
        **_head(row),
        "faithfulness": pd.NA, "answer_relevance": pd.NA,
        "faithfulness_persen": pd.NA, "answer_relevance_persen": pd.NA,
        "batch": batch_no, "evaluator_model": base.JUDGE_MODEL,
        "metric_version": METRIC_VERSION, "prompt_version": PROMPT_VERSION,
        "status": status,
    }


def checkpoint(frames: list[pd.DataFrame], failed: dict, invalid: pd.DataFrame) -> None:
    pieces = list(frames) + ([pd.DataFrame(list(failed.values()))] if failed else [])
    if not pieces:
        return
    result = pd.concat(pieces, ignore_index=True)
    result = result.drop_duplicates("row_id", keep="last").sort_values("row_id").reset_index(drop=True)
    write_results(OUTPUT_FILE, result, invalid)


def load_previous(data: pd.DataFrame) -> pd.DataFrame:
    """Pakai hasil sukses yang inputnya, model juri, dan versi metriknya sama."""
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


def main() -> None:
    if not base.JUDGE_MODEL:
        raise ValueError("RAGAS_JUDGE_MODEL tidak boleh kosong.")
    if not base.JUDGE_KEY_ENVS:
        raise ValueError("RAGAS_JUDGE_KEY_ENVS tidak berisi nama environment variable.")
    if not 1 <= BATCH_SIZE <= 10:
        raise ValueError("RAGAS_GENERATION_BATCH_SIZE harus antara 1 dan 10.")
    plural = {x.strip() for x in os.getenv("RAGAS_JUDGE_MODELS", "").split(",") if x.strip()}
    if len(plural) > 1:
        raise ValueError("Beberapa RAGAS_JUDGE_MODELS ditemukan. Pakai satu RAGAS_JUDGE_MODEL saja.")

    print("=" * 76)
    print("RAGAS-STYLE GENERATION EVALUATION | FAITHFULNESS & ANSWER RELEVANCE")
    print("=" * 76)
    print(f"Input              : {INPUT_FILE}")
    print(f"Output             : {OUTPUT_FILE}")
    print(f"Judge model        : {base.JUDGE_MODEL} (tetap untuk seluruh run)")
    print(f"Batch size         : {BATCH_SIZE}")
    print(f"API key envs       : {', '.join(base.JUDGE_KEY_ENVS)}")

    data, invalid = load_generation_dataset(INPUT_FILE)
    state = base.RateState(base.STATE_FILE)
    evaluators = base.build_evaluators(state)
    if not evaluators:
        raise EnvironmentError("Tidak ada API key aktif dari RAGAS_JUDGE_KEY_ENVS.")
    print("Status API keys:")
    for ev in evaluators:
        print(f"  {ev.key_env} [{ev.fingerprint}] -> {ev.status_text()}")

    previous = load_previous(data)
    done = set(previous["row_id"]) if not previous.empty else set()
    pending = deque(r for r in data.to_dict("records") if r["row_id"] not in done)
    frames = [previous] if not previous.empty else []
    failed: dict[Any, dict] = {}
    invalid_retries: dict[Any, int] = {}
    request_failures: dict[Any, int] = {}
    batch_limit, batch_no = BATCH_SIZE, 0
    print(f"Sudah selesai: {len(done)} | Antrian: {len(pending)} "
          f"| estimasi request minimal: {-(-len(pending) // BATCH_SIZE)}")

    while pending:
        batch = take_batch(pending, batch_limit)
        prompt = build_judge_prompt(batch)
        tokens = base.estimate_tokens(prompt) + OUTPUT_TOKEN_RESERVE
        if tokens > MAX_PROMPT_TOKENS and len(batch) == 1:
            row = batch[0]
            failed[row["row_id"]] = failed_row(row, "failed: prompt_too_large", batch_no)
            checkpoint(frames, failed, invalid)
            print(f"[GAGAL] {row['question_id']} prompt melebihi batas token konfigurasi.")
            continue

        ev, wait = base.choose_evaluator(evaluators, tokens, state)
        if ev is None:
            pending.extendleft(reversed(batch))
            print("[STOP] Tidak ada API key dengan kuota/token yang cukup. Checkpoint disimpan.")
            break
        if wait > 0:
            print(f"Menunggu {wait:.1f}s sebelum request berikutnya.")
            base._sleep(wait)

        batch_no += 1
        ids = ", ".join(str(r["question_id"]) for r in batch)
        print(f"\n[BATCH {batch_no}] {len(batch)} item | model={base.JUDGE_MODEL} | key={ev.key_env} [{ev.fingerprint}]")
        print(f"  Pertanyaan: {ids}")

        try:
            raw = base.call_llm_with_retry(ev, prompt, tokens)
            ev.errors = 0
        except Exception as error:
            print(f"  Gagal: {base.handle_error(ev, error)} | {type(error).__name__}")
            for row in batch:
                rid = row["row_id"]
                request_failures[rid] = request_failures.get(rid, 0) + 1
                if request_failures[rid] >= MAX_REQUEST_FAILURES_PER_ROW:
                    failed[rid] = failed_row(row, f"failed: request_error_after_{request_failures[rid]}_attempts", batch_no)
                else:
                    pending.append(row)
            checkpoint(frames, failed, invalid)
            continue

        parsed = parse_judge_response(raw, [len(r["retrieved_contexts"]) for r in batch])
        if len(parsed) < len(batch):
            debug_path = OUTPUT_FILE.with_name("generation_raw_response_debug.txt")
            debug_path.write_text(
                f"model={base.JUDGE_MODEL}\nfinish_reason={base.LAST_CALL.get('finish_reason')}\n"
                f"parsed={len(parsed)}/{len(batch)}\n\n{raw}", encoding="utf-8")
            print(f"  Respons juri tidak lengkap ({len(parsed)}/{len(batch)}). Disimpan: {debug_path}")

        ok_rows = []
        for local_id, row in enumerate(batch, start=1):
            if local_id in parsed:
                ok_rows.append(result_row(row, parsed[local_id], batch_no))
                failed.pop(row["row_id"], None)
                continue
            rid = row["row_id"]
            invalid_retries[rid] = invalid_retries.get(rid, 0) + 1
            if invalid_retries[rid] < MAX_INVALID_RESPONSE_RETRIES:
                pending.append(row)
            else:
                failed[rid] = failed_row(row, "failed: invalid_or_incomplete_judge_json", batch_no)

        if ok_rows:
            frames.append(pd.DataFrame(ok_rows))
        if not parsed and len(batch) > 1:
            # Perkecil hanya batch berikutnya; baris valid yang sudah tersimpan tetap aman.
            batch_limit = max(1, len(batch) // 2)
            print(f"  Batch size berikutnya diturunkan menjadi {batch_limit}.")
        checkpoint(frames, failed, invalid)
        print(f"[SELESAI BATCH {batch_no}] berhasil {len(ok_rows)}/{len(batch)}")

    checkpoint(frames, failed, invalid)
    final = pd.concat(frames, ignore_index=True).drop_duplicates("row_id", keep="last") if frames else pd.DataFrame()
    print("\n" + "=" * 76 + "\nEVALUASI SELESAI / DIHENTIKAN\n" + "=" * 76)
    if not final.empty:
        s = make_summary(final).iloc[0]
        print(f"Faithfulness gabungan      : {s['faithfulness_persen']:.2f}% (per klaim {s['faithfulness_per_klaim_persen']:.2f}%)")
        print(f"Answer Relevance gabungan  : {s['answer_relevance_persen']:.2f}% (per klaim {s['answer_relevance_per_klaim_persen']:.2f}%)")
        print(f"Jawaban tanpa klaim (tidak masuk rata-rata): {int(s['data_tanpa_klaim'])}")
    print(f"Output  : {OUTPUT_FILE}")
    print(f"State   : {base.STATE_FILE}")
    print(f"Berhasil: {len(final)} | Gagal: {len(failed)} | Tersisa: {len(pending)}")


if __name__ == "__main__":
    main()
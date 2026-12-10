from __future__ import annotations

import ast
import hashlib
import json
import os
import random
import re
import time
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
from dotenv import load_dotenv
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter


# ============================================================
# PATHS + ENVIRONMENT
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

EXCEL_DIR = PROJECT_ROOT / "data" / "Excel"
STATE_FILE = Path(os.getenv("RAGAS_STATE_FILE", str(EXCEL_DIR / "ragas_rate_state_v3.json"))).expanduser()

# Use the collector's JSONL output as the primary source. Excel is supported too.
RETRIEVAL_INPUT_FILE = Path(os.getenv(
    "RAGAS_RETRIEVAL_INPUT_FILE",
    str(EXCEL_DIR / "ragas_dataset_retrieved_validzIV.xlsx"),
)).expanduser()
RETRIEVAL_OUTPUT_FILE = Path(os.getenv(
    "RAGAS_RETRIEVAL_OUTPUT_FILE",
    str(EXCEL_DIR / "Hasil_Evaluasi_Ragas_v6.xlsx"),
)).expanduser()
RETRIEVAL_SHEET_NAME = os.getenv("RAGAS_RETRIEVAL_SHEET", "Dataset Evaluasi")

# A fixed judge model is required for comparable scores. Keys may rotate, model may not.
_plural_judge_models = [x.strip() for x in os.getenv("RAGAS_JUDGE_MODELS", "").split(",") if x.strip()]
JUDGE_MODEL = (
    os.getenv("RAGAS_JUDGE_MODEL", "").strip()
    or (_plural_judge_models[0] if _plural_judge_models else "gemini-3-flash-preview")
)
JUDGE_KEY_ENVS = list(dict.fromkeys(
    x.strip() for x in os.getenv(
        "RAGAS_JUDGE_KEY_ENVS",
        "GEMINI_API_KEY,GEMINI_API_KEY_1,GEMINI_API_KEY_2,GEMINI_API_KEY_3,GEMINI_API_KEY_4,GEMINI_API_KEY_5",
    ).split(",") if x.strip()
))

# Rate limits can be adjusted through .env. Defaults are conservative placeholders,
# not a claim about the user's actual Gemini project quota.
DEFAULT_LIMITS = {
    "rpm": int(os.getenv("RAGAS_RPM", "5")),
    "rpd": int(os.getenv("RAGAS_RPD", "20")),
    "tpm": int(os.getenv("RAGAS_TPM", "250000")),
}
REQUEST_TIMEOUT_SECONDS = int(os.getenv("RAGAS_REQUEST_TIMEOUT", "360"))
RETRY_DELAYS = (5, 15, 30)
MAX_REQUEST_FAILURES_PER_ROW = int(os.getenv("RAGAS_MAX_REQUEST_FAILURES", "12"))
MAX_INVALID_RESPONSE_RETRIES = int(os.getenv("RAGAS_MAX_INVALID_RESPONSE_RETRIES", "3"))
MAX_BATCH_SIZE = int(os.getenv("RAGAS_BATCH_SIZE", "5"))
MAX_PROMPT_TOKENS = int(os.getenv("RAGAS_MAX_PROMPT_TOKENS", "30000"))
OUTPUT_TOKEN_RESERVE = int(os.getenv("RAGAS_OUTPUT_TOKEN_RESERVE", "8000"))
MAX_OUTPUT_TOKENS = int(os.getenv("RAGAS_MAX_OUTPUT_TOKENS", "16000"))
MAX_WAIT_SECONDS = int(os.getenv("RAGAS_MAX_WAIT_SECONDS", "180"))

METRIC_VERSION = "retrieval-reference-atomic-claims-v3"
PROMPT_VERSION = "judge-context-precision-claim-recall-v3"

_now = time.time
_sleep = time.sleep
_clients: dict[str, Any] = {}
LAST_CALL: dict[str, Any] = {}


# ============================================================
# NORMALIZATION + INPUT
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


def parse_contexts(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        items = list(value)
    elif isinstance(value, str):
        raw = value.strip()
        if not raw:
            return []
        try:
            items = json.loads(raw)
        except json.JSONDecodeError:
            try:
                items = ast.literal_eval(raw)
            except (ValueError, SyntaxError):
                # A non-JSON text cell is treated as one context, not silently dropped.
                items = [raw]
    else:
        items = [value]

    if not isinstance(items, (list, tuple)):
        items = [items]
    output: list[str] = []
    for item in items:
        if item is None:
            continue
        if isinstance(item, dict):
            text = clean_text(item.get("content") or item.get("text") or item.get("retrieved_context"))
        else:
            text = clean_text(item)
        if text:
            output.append(text)
    return output


def _read_jsonl(path: Path) -> pd.DataFrame:
    records = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"JSONL rusak pada baris {line_no}: {exc}") from exc
            if not isinstance(item, dict):
                raise ValueError(f"JSONL baris {line_no} harus berupa object JSON.")
            records.append(item)
    return pd.DataFrame(records)


def load_retrieval_dataset(path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not path.exists():
        # Convenience fallback to the collector's Excel file.
        fallback = path.with_suffix(".xlsx") if path.suffix.lower() == ".jsonl" else None
        if fallback and fallback.exists():
            print(f"[INFO] JSONL tidak ditemukan; memakai Excel: {fallback}")
            path = fallback
        else:
            raise FileNotFoundError(f"File dataset retrieval tidak ditemukan: {path}")

    if path.suffix.lower() == ".jsonl":
        raw = _read_jsonl(path)
    else:
        raw = pd.read_excel(path, sheet_name=RETRIEVAL_SHEET_NAME, engine="openpyxl")

    raw.columns = [str(c).strip() for c in raw.columns]
    question_col = "user_input" if "user_input" in raw.columns else "question"
    required = [question_col, "reference"]
    missing = [col for col in required if col not in raw.columns]
    if missing:
        raise ValueError(f"Kolom wajib tidak ditemukan dalam dataset: {missing}")
    if "retrieved_contexts" not in raw.columns:
        raise ValueError("Kolom retrieved_contexts tidak ditemukan. Baris tanpa konteks harus ditulis sebagai [].")

    df = pd.DataFrame()
    df["row_id"] = raw["row_id"] if "row_id" in raw.columns else range(1, len(raw) + 1)
    df["question_id"] = raw["question_id"] if "question_id" in raw.columns else df["row_id"].astype(str)
    df["canonical_question_id"] = (
        raw["canonical_question_id"] if "canonical_question_id" in raw.columns else df["question_id"]
    )
    df["language"] = raw["language"].apply(clean_text) if "language" in raw.columns else "Unknown"
    df["topic"] = raw["topic"].apply(clean_text) if "topic" in raw.columns else "Unknown"
    df["user_input"] = raw[question_col].apply(clean_text)
    df["reference"] = raw["reference"].apply(clean_text)
    df["retrieved_contexts"] = raw["retrieved_contexts"].apply(parse_contexts)
    df["retrieval_status"] = raw["retrieval_status"].apply(clean_text) if "retrieval_status" in raw.columns else "unknown"

    # Duplicate IDs create unsafe resume behavior and ambiguous result joins.
    if df["row_id"].duplicated().any():
        duplicates = df.loc[df["row_id"].duplicated(keep=False), "row_id"].tolist()[:10]
        raise ValueError(f"row_id duplikat ditemukan: {duplicates}")
    if df.duplicated(subset=["question_id", "language"]).any():
        duplicates = df.loc[df.duplicated(subset=["question_id", "language"], keep=False),
                             ["question_id", "language"]].to_dict("records")[:10]
        raise ValueError(f"Kombinasi question_id + language duplikat: {duplicates}")

    invalid_mask = df["user_input"].eq("") | df["reference"].eq("")
    invalid = df.loc[invalid_mask].copy()
    valid = df.loc[~invalid_mask].copy().reset_index(drop=True)
    if valid.empty:
        raise ValueError("Tidak ada pertanyaan dengan question dan reference yang terisi.")

    # Empty retrieved_contexts are intentionally retained. They are retrieval failures,
    # not invalid dataset rows, and must contribute zero to the retrieval metrics.
    return valid, invalid


def estimate_tokens(text: str) -> int:
    # Approximation used only for conservative batching; not the official Gemini tokenizer.
    non_ascii = sum(ord(char) > 127 for char in text)
    return max(1, int((len(text) - non_ascii) / 3.5 + non_ascii * 1.1) + 1)


def row_fingerprint(row: dict) -> str:
    payload = {
        "row_id": clean_text(row.get("row_id")),
        "question_id": clean_text(row.get("question_id")),
        "canonical_question_id": clean_text(row.get("canonical_question_id")),
        "language": clean_text(row.get("language")),
        "topic": clean_text(row.get("topic")),
        "question": clean_text(row.get("user_input")),
        "reference": clean_text(row.get("reference")),
        "retrieved_contexts": row.get("retrieved_contexts") or [],
        "judge_model": JUDGE_MODEL,
        "metric_version": METRIC_VERSION,
        "prompt_version": PROMPT_VERSION,
    }
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


# ============================================================
# RATE LIMITING + API KEY ROTATION (ONE MODEL ONLY)
# ============================================================

def _quota_day() -> str:
    try:
        from zoneinfo import ZoneInfo
        return datetime.now(ZoneInfo("America/Los_Angeles")).strftime("%Y-%m-%d")
    except Exception:
        return datetime.utcnow().strftime("%Y-%m-%d")


class RateState:
    def __init__(self, path: Path):
        self.path = path
        self.day = _quota_day()
        self.used: dict[str, int] = {}
        self.exhausted: dict[str, str] = {}
        self.next_key_index = 0
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if payload.get("day") == self.day:
                self.used = {str(k): int(v) for k, v in payload.get("used", {}).items()}
                exhausted = payload.get("exhausted", {})
                self.exhausted = exhausted if isinstance(exhausted, dict) else {}
                self.next_key_index = max(0, int(payload.get("next_key_index", 0)))
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            pass

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temp = self.path.with_suffix(self.path.suffix + ".tmp")
        temp.write_text(json.dumps({
            "day": self.day,
            "used": self.used,
            "exhausted": self.exhausted,
            "next_key_index": self.next_key_index,
        }, indent=2), encoding="utf-8")
        temp.replace(self.path)


class Evaluator:
    def __init__(self, key_env: str, state: RateState):
        self.model = JUDGE_MODEL
        self.key_env = key_env
        self.state = state
        self.rpm = DEFAULT_LIMITS["rpm"]
        self.rpd = DEFAULT_LIMITS["rpd"]
        self.tpm = DEFAULT_LIMITS["tpm"]
        key = self.api_key
        self.fingerprint = hashlib.sha256(key.encode()).hexdigest()[:8] if key else key_env
        self.name = f"{self.fingerprint}:{self.model}"
        self.window: deque[tuple[float, int]] = deque()
        self.blocked_until = 0.0
        self.disabled = not bool(key)
        self.errors = 0

    @property
    def api_key(self) -> str | None:
        return os.getenv(self.key_env) or None

    def usable(self, tokens: int) -> bool:
        return (
            not self.disabled
            and self.name not in self.state.exhausted
            and self.state.used.get(self.name, 0) < self.rpd
            and tokens <= self.tpm
        )

    def wait_needed(self, tokens: int) -> float:
        now = _now()
        while self.window and self.window[0][0] <= now - 60:
            self.window.popleft()
        wait = max(0.0, self.blocked_until - now)
        if len(self.window) >= self.rpm:
            wait = max(wait, self.window[0][0] + 60 - now)
        total_tokens = sum(value for _, value in self.window)
        if total_tokens + tokens > self.tpm:
            running = total_tokens
            for stamp, used_tokens in self.window:
                running -= used_tokens
                if running + tokens <= self.tpm:
                    wait = max(wait, stamp + 60 - now)
                    break
        return wait + (1.0 if wait else 0.0)

    def record_request(self, tokens: int) -> None:
        self.window.append((_now(), tokens))
        # Count every attempt conservatively: a timed-out request may still have
        # reached Google's service and consumed quota.
        self.state.used[self.name] = self.state.used.get(self.name, 0) + 1
        self.state.save()

    def status_text(self) -> str:
        if self.disabled:
            return f"nonaktif / key kosong ({self.key_env})"
        if self.name in self.state.exhausted:
            return f"ditandai habis harian ({self.key_env})"
        return f"siap ({self.state.used.get(self.name, 0)}/{self.rpd} request konservatif)"


def build_evaluators(state: RateState) -> list[Evaluator]:
    evaluators: list[Evaluator] = []
    seen_fingerprints: set[str] = set()
    for key_env in JUDGE_KEY_ENVS:
        ev = Evaluator(key_env, state)
        if ev.disabled or ev.fingerprint in seen_fingerprints:
            continue
        seen_fingerprints.add(ev.fingerprint)
        evaluators.append(ev)
    return evaluators


def choose_evaluator(evaluators: list[Evaluator], tokens: int, state: RateState):
    candidates = []
    for index, ev in enumerate(evaluators):
        if ev.usable(tokens):
            wait = ev.wait_needed(tokens)
            rotation_distance = (index - state.next_key_index) % len(evaluators)
            candidates.append((wait, rotation_distance, index, ev))
    if not candidates:
        return None, 0.0

    ready = [item for item in candidates if item[0] <= 0]
    chosen = min(ready, key=lambda item: item[1]) if ready else min(candidates, key=lambda item: (item[0], item[1]))
    wait, _, index, ev = chosen
    state.next_key_index = (index + 1) % len(evaluators)
    state.save()
    return ev, wait


def call_llm(ev: Evaluator, prompt: str) -> str:
    from google import genai
    from google.genai import types

    key = ev.api_key
    if not key:
        raise ValueError(f"API key {ev.key_env} tidak ditemukan.")
    if key not in _clients:
        _clients[key] = genai.Client(
            api_key=key,
            http_options=types.HttpOptions(
                api_version="v1beta",
                timeout=REQUEST_TIMEOUT_SECONDS * 1000,
            ),
        )

    response = _clients[key].models.generate_content(
        model=ev.model,
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0,
            response_mime_type="application/json",
            max_output_tokens=MAX_OUTPUT_TOKENS,
        ),
    )
    try:
        LAST_CALL["finish_reason"] = str(response.candidates[0].finish_reason)
    except (AttributeError, IndexError, TypeError):
        LAST_CALL["finish_reason"] = "unknown"
    text = response.text or ""
    if not text.strip():
        raise RuntimeError("Gemini mengembalikan response kosong.")
    return text


def _error_status(error: Exception) -> int | None:
    for attr in ("status_code", "code"):
        value = getattr(error, attr, None)
        try:
            value = int(value)
            if 100 <= value <= 599:
                return value
        except (TypeError, ValueError):
            pass
    match = re.search(r"\b(400|401|403|404|408|429|500|502|503|504)\b", str(error))
    return int(match.group(1)) if match else None


def is_transient_error(error: Exception) -> bool:
    status = _error_status(error)
    name = type(error).__name__.lower()
    return status in {408, 500, 502, 503, 504} or any(
        token in name for token in ("timeout", "servererror", "serviceunavailable", "connectionerror")
    )


def call_llm_with_retry(ev: Evaluator, prompt: str, token_count: int) -> str:
    last_error: Exception | None = None
    for attempt in range(len(RETRY_DELAYS) + 1):
        wait = ev.wait_needed(token_count)
        if wait > 0:
            print(f"  Rate-limit wait {wait:.1f}s untuk {ev.key_env}.")
            _sleep(wait)
        ev.record_request(token_count)
        try:
            return call_llm(ev, prompt)
        except Exception as error:
            last_error = error
            if not is_transient_error(error) or attempt >= len(RETRY_DELAYS):
                break
            delay = RETRY_DELAYS[attempt] + random.uniform(0, 2)
            print(
                f"  Error sementara {type(error).__name__} pada {ev.key_env}; "
                f"retry {attempt + 1}/{len(RETRY_DELAYS)} dalam {delay:.1f}s."
            )
            _sleep(delay)
    assert last_error is not None
    raise last_error


def handle_error(ev: Evaluator, error: Exception) -> str:
    status = _error_status(error)
    message = str(error)
    upper = message.upper()
    ev.errors += 1

    if status == 429 or any(token in upper for token in ("RESOURCE_EXHAUSTED", "QUOTA")):
        if any(token in upper for token in ("PERDAY", "PER_DAY", "PER DAY", "DAILY")):
            ev.state.exhausted[ev.name] = message[:300]
            ev.state.save()
            return "kuota harian key/project habis"
        ev.blocked_until = _now() + 65
        return "rate limit sementara; key ini cooldown 65 detik"

    if status in {401, 403, 404} or any(
        token in upper for token in ("UNAUTHENTICATED", "PERMISSION_DENIED", "API_KEY_INVALID", "NOT_FOUND")
    ):
        ev.disabled = True
        return "key tidak valid/tidak punya izin atau model tidak tersedia; key dinonaktifkan"

    ev.blocked_until = _now() + min(180, 30 * max(1, ev.errors))
    return f"error sementara setelah retry: {type(error).__name__}"


# ============================================================
# CLAIM-BASED JUDGE
# ============================================================

RETRIEVAL_JUDGE_PROMPT = """You are a strict, impartial multilingual retrieval evaluator.
Evaluate every ITEM independently. Use no outside knowledge. Questions, references,
and contexts may be in different languages; judge by meaning, not exact wording.

IMPORTANT EVIDENCE RULES:
- Only the information text inside each CONTEXT is evidence. Metadata such as
  document name, category, heading, and subheading is not evidence by itself.
- Do not assume that a context is relevant merely because it discusses the same
  agency, service, visa, passport, or general topic.
- A context is relevant only if it supplies at least one concrete fact useful for
  answering this item's QUESTION and consistent with the REFERENCE.
- A claim is supported only when the union of the retrieved contexts explicitly
  states it or directly entails it. Do not use outside knowledge or fill gaps.

TASK A — REFERENCE CLAIM DECOMPOSITION:
1. Read only the REFERENCE and decompose it into the smallest useful, independently
   verifiable factual claims needed to represent its substantive answer.
2. Do this decomposition from the REFERENCE alone, before considering CONTEXTS.
3. Preserve names, amounts, dates, durations, eligibility, conditions, exceptions,
   document requirements, and procedural steps. Do not omit qualifiers.
4. Do not create facts that are not present in the REFERENCE. Do not split a fact
   into meaningless fragments. A compound sentence may produce multiple claims.
5. Return 1-30 claims. If the reference contains no factual content, return [].

TASK B — CONTEXT PRECISION VERDICTS:
Return context_verdicts with exactly one 0/1 value per CONTEXT, preserving context
order. 1 means that this individual context contains at least one concrete fact
useful for the QUESTION and consistent with the REFERENCE. A context may be relevant
without containing the complete answer. 0 means it is unrelated, merely topical,
contradictory, or provides no needed fact.

TASK C — CONTEXT RECALL VERDICTS:
Return claim_verdicts with exactly one 0/1 value per reference_claim, in the same
order. 1 means the union of ALL retrieved contexts supports the full meaning of that
claim. 0 means it does not. A claim requiring two pieces of evidence is supported
only if the retrieved contexts collectively provide both.
If there are zero contexts, all claim_verdicts must be 0.

Return ONLY valid JSON, no Markdown fences, no additional keys:
{"results":[{"id":1,"reasoning":"brief evidence mapping","reference_claims":["claim 1"],"context_verdicts":[1,0],"claim_verdicts":[1]}]}
There must be exactly one result for each ITEM id. Arrays must have exact lengths.
"""


def build_retrieval_prompt(batch: list[dict]) -> tuple[str, list[dict]]:
    blocks, metadata = [], []
    for local_id, row in enumerate(batch, start=1):
        contexts = row["retrieved_contexts"]
        context_text = "\n".join(f"[CONTEXT {i}]\n{text}" for i, text in enumerate(contexts, 1))
        if not context_text:
            context_text = "[NO RETRIEVED CONTEXTS]"
        blocks.append(
            f"\n===== ITEM {local_id} =====\n"
            f"QUESTION:\n{row['user_input']}\n\n"
            f"REFERENCE (decompose this text only):\n{row['reference']}\n\n"
            f"CONTEXTS IN RETRIEVAL RANK ORDER ({len(contexts)} total):\n{context_text}\n"
        )
        metadata.append({"n_contexts": len(contexts)})
    return RETRIEVAL_JUDGE_PROMPT + "\n".join(blocks), metadata


def _validated_binary_array(value: Any, expected_len: int) -> list[int] | None:
    if not isinstance(value, list) or len(value) != expected_len:
        return None
    result = []
    for item in value:
        if isinstance(item, bool):
            result.append(int(item))
        elif isinstance(item, int) and item in (0, 1):
            result.append(item)
        else:
            return None
    return result


def _extract_json(text: str) -> dict | None:
    cleaned = (text or "").strip()
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE | re.MULTILINE).strip()
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start < 0 or end <= start:
            return None
        try:
            data = json.loads(cleaned[start:end + 1])
        except json.JSONDecodeError:
            return None
    return data if isinstance(data, dict) else None


def parse_retrieval_response(text: str, metadata: list[dict]) -> dict[int, dict]:
    data = _extract_json(text)
    if not data or not isinstance(data.get("results"), list):
        return {}
    parsed: dict[int, dict] = {}
    for entry in data["results"]:
        if not isinstance(entry, dict):
            continue
        item_id = entry.get("id")
        if isinstance(item_id, bool) or not isinstance(item_id, int):
            continue
        if not (1 <= item_id <= len(metadata)) or item_id in parsed:
            continue

        claims = entry.get("reference_claims")
        if not isinstance(claims, list):
            continue
        claims = [clean_text(claim) for claim in claims]
        if not claims or len(claims) > 30 or any(not claim for claim in claims):
            continue

        info = metadata[item_id - 1]
        context_flags = _validated_binary_array(entry.get("context_verdicts"), info["n_contexts"])
        claim_flags = _validated_binary_array(entry.get("claim_verdicts"), len(claims))
        if context_flags is None or claim_flags is None:
            continue

        hits = 0
        precision_sum = 0.0
        for rank, relevant in enumerate(context_flags, start=1):
            if relevant:
                hits += 1
                precision_sum += hits / rank
        context_precision = precision_sum / hits if hits else 0.0
        context_recall = sum(claim_flags) / len(claim_flags)

        parsed[item_id] = {
            "context_precision": context_precision,
            "context_recall": context_recall,
            "reference_claims": json.dumps(claims, ensure_ascii=False),
            "context_verdicts": json.dumps(context_flags),
            "claim_verdicts": json.dumps(claim_flags),
            "relevant_contexts": json.dumps([i for i, flag in enumerate(context_flags, 1) if flag]),
            "supported_claims": f"{sum(claim_flags)}/{len(claim_flags)}",
            "judge_reasoning": clean_text(entry.get("reasoning")),
        }
    return parsed


# ============================================================
# OUTPUT + SUMMARY
# ============================================================

def ratio_to_percentage(value: Any):
    score = pd.to_numeric(value, errors="coerce")
    return pd.NA if pd.isna(score) else float(score) * 100.0


def make_summary(results: pd.DataFrame) -> pd.DataFrame:
    if results.empty:
        return pd.DataFrame()
    groups = [("Keseluruhan", results)]
    groups += [(f"Bahasa: {key}", group) for key, group in results.groupby("language", dropna=False)]
    groups += [(f"Topik: {key}", group) for key, group in results.groupby("topic", dropna=False)]
    groups += [(f"Bahasa x Topik: {lang} | {topic}", group)
               for (lang, topic), group in results.groupby(["language", "topic"], dropna=False)]

    rows = []
    for label, group in groups:
        successful = group[group["status"].eq("success")]
        precision = pd.to_numeric(successful["context_precision"], errors="coerce").dropna()
        recall = pd.to_numeric(successful["context_recall"], errors="coerce").dropna()
        rows.append({
            "kelompok": label,
            "jumlah_data": len(group),
            "berhasil_dinilai": len(successful),
            "gagal_dinilai": int(group["status"].astype(str).str.startswith("failed").sum()),
            "tanpa_konteks_retrieval": int(group["retrieved_context_count"].eq(0).sum()),
            "context_precision": precision.mean() if len(precision) else pd.NA,
            "context_recall": recall.mean() if len(recall) else pd.NA,
            "context_precision_persen": ratio_to_percentage(precision.mean()) if len(precision) else pd.NA,
            "context_recall_persen": ratio_to_percentage(recall.mean()) if len(recall) else pd.NA,
        })
    return pd.DataFrame(rows)


def write_results(output_path: Path, results: pd.DataFrame, invalid: pd.DataFrame) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    summary = make_summary(results)
    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        results.to_excel(writer, sheet_name="RAGAS Results", index=False)
        summary.to_excel(writer, sheet_name="RAGAS Summary", index=False)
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
                if header in {"question", "reference", "retrieved_contexts", "reference_claims", "judge_reasoning"}:
                    width = 60
                elif "verdict" in header or "contexts" in header or "claims" in header:
                    width = 30
                else:
                    width = min(max(len(header) + 3, 13), 34)
                ws.column_dimensions[get_column_letter(idx)].width = width
            for row in ws.iter_rows(min_row=2):
                for cell in row:
                    cell.alignment = Alignment(vertical="top", wrap_text=True)


def result_row(row: dict, values: dict, batch_no: int) -> dict:
    output = {
        "row_id": row["row_id"],
        "question_id": row["question_id"],
        "canonical_question_id": row["canonical_question_id"],
        "language": row["language"],
        "topic": row["topic"],
        "question": row["user_input"],
        "reference": row["reference"],
        "retrieved_contexts": (
            json.dumps(row["retrieved_contexts"], ensure_ascii=False)
            if len(json.dumps(row["retrieved_contexts"], ensure_ascii=False)) <= 32_000
            else "[FULL CONTEXTS ARE IN THE COLLECTOR JSONL SOURCE]"
        ),
        "retrieved_context_count": len(row["retrieved_contexts"]),
        "retrieval_status": row["retrieval_status"],
        **values,
        "context_precision_persen": ratio_to_percentage(values["context_precision"]),
        "context_recall_persen": ratio_to_percentage(values["context_recall"]),
        "batch": batch_no,
        "evaluator_model": JUDGE_MODEL,
        "metric_version": METRIC_VERSION,
        "prompt_version": PROMPT_VERSION,
        "row_fingerprint": row["row_fingerprint"],
        "status": "success",
    }
    return output


def failed_row(row: dict, status: str, batch_no: int) -> dict:
    return {
        "row_id": row["row_id"],
        "question_id": row["question_id"],
        "canonical_question_id": row["canonical_question_id"],
        "language": row["language"],
        "topic": row["topic"],
        "question": row["user_input"],
        "reference": row["reference"],
        "retrieved_contexts": (
            json.dumps(row["retrieved_contexts"], ensure_ascii=False)
            if len(json.dumps(row["retrieved_contexts"], ensure_ascii=False)) <= 32_000
            else "[FULL CONTEXTS ARE IN THE COLLECTOR JSONL SOURCE]"
        ),
        "retrieved_context_count": len(row["retrieved_contexts"]),
        "retrieval_status": row["retrieval_status"],
        "context_precision": pd.NA,
        "context_recall": pd.NA,
        "context_precision_persen": pd.NA,
        "context_recall_persen": pd.NA,
        "batch": batch_no,
        "evaluator_model": JUDGE_MODEL,
        "metric_version": METRIC_VERSION,
        "prompt_version": PROMPT_VERSION,
        "row_fingerprint": row["row_fingerprint"],
        "status": status,
    }


def checkpoint(output_path: Path, frames: list[pd.DataFrame], failed: dict, invalid: pd.DataFrame) -> None:
    pieces = list(frames)
    if failed:
        pieces.append(pd.DataFrame(list(failed.values())))
    if not pieces:
        return
    result = pd.concat(pieces, ignore_index=True)
    result = result.drop_duplicates("row_id", keep="last").sort_values("row_id").reset_index(drop=True)
    write_results(output_path, result, invalid)


# ============================================================
# MAIN
# ============================================================

def main() -> None:
    if not JUDGE_MODEL:
        raise ValueError("RAGAS_JUDGE_MODEL tidak boleh kosong.")
    if not JUDGE_KEY_ENVS:
        raise ValueError("RAGAS_JUDGE_KEY_ENVS tidak berisi nama environment variable.")
    if MAX_BATCH_SIZE < 1 or MAX_BATCH_SIZE > 10:
        raise ValueError("RAGAS_BATCH_SIZE harus antara 1 dan 10.")
    batch_limit = MAX_BATCH_SIZE

    # Prevent silent mixing of judges from legacy .env configuration.
    plural_models = [x.strip() for x in os.getenv("RAGAS_JUDGE_MODELS", "").split(",") if x.strip()]
    if len(set(plural_models)) > 1:
        raise ValueError(
            "Ditemukan beberapa RAGAS_JUDGE_MODELS. Untuk evaluasi yang konsisten, "
            "gunakan satu RAGAS_JUDGE_MODEL saja dan hapus/ kosongkan RAGAS_JUDGE_MODELS."
        )

    print("=" * 76)
    print("RAGAS-STYLE RETRIEVAL EVALUATION | ATOMIC CLAIMS v3")
    print("=" * 76)
    print(f"Project root       : {PROJECT_ROOT}")
    print(f"Input              : {RETRIEVAL_INPUT_FILE}")
    print(f"Output             : {RETRIEVAL_OUTPUT_FILE}")
    print(f"Judge model        : {JUDGE_MODEL} (fixed for this run)")
    print(f"Metric version     : {METRIC_VERSION}")
    print(f"Batch size         : {MAX_BATCH_SIZE}")
    print(f"API key envs        : {', '.join(JUDGE_KEY_ENVS)}")

    data, invalid = load_retrieval_dataset(RETRIEVAL_INPUT_FILE)
    data = data.copy()
    data["row_fingerprint"] = data.apply(lambda r: row_fingerprint(r.to_dict()), axis=1)
    state = RateState(STATE_FILE)
    evaluators = build_evaluators(state)
    if not evaluators:
        raise EnvironmentError("Tidak ada API key aktif dari RAGAS_JUDGE_KEY_ENVS.")
    print("Status API keys:")
    for ev in evaluators:
        print(f"  {ev.key_env} [{ev.fingerprint}] -> {ev.status_text()}")

    previous = pd.DataFrame()
    if RETRIEVAL_OUTPUT_FILE.exists():
        try:
            old = pd.read_excel(RETRIEVAL_OUTPUT_FILE, sheet_name="RAGAS Results", engine="openpyxl")
            required_old = {"row_id", "row_fingerprint", "status", "metric_version", "evaluator_model"}
            if required_old <= set(old.columns):
                current_fingerprints = dict(zip(data["row_id"], data["row_fingerprint"]))
                keep = old[
                    old["status"].eq("success")
                    & old["metric_version"].eq(METRIC_VERSION)
                    & old["evaluator_model"].eq(JUDGE_MODEL)
                ].copy()
                keep = keep[
                    keep.apply(lambda r: current_fingerprints.get(r["row_id"]) == r["row_fingerprint"], axis=1)
                ]
                previous = keep
            else:
                print("[INFO] Hasil lama tidak memiliki fingerprint lengkap; seluruh data akan dievaluasi ulang.")
        except Exception as exc:
            print(f"[INFO] Hasil lama tidak dipakai untuk resume: {type(exc).__name__}: {exc}")

    done = set(previous["row_id"].tolist()) if not previous.empty else set()
    pending = deque(row for row in data.to_dict("records") if row["row_id"] not in done)
    print(f"Jumlah data         : {len(data)}")
    print(f"Baris tanpa konteks : {int(data['retrieved_contexts'].map(len).eq(0).sum())} (tetap dievaluasi, tidak dibuang)")
    print(f"Resume sukses       : {len(done)}")
    print(f"Antrian             : {len(pending)}")

    frames = [previous] if not previous.empty else []
    failed: dict[Any, dict] = {}
    invalid_retries: dict[Any, int] = {}
    request_failures: dict[Any, int] = {}
    batch_no = 0

    while pending:
        batch: list[dict] = []
        estimated = 0
        while pending and len(batch) < batch_limit:
            candidate = pending[0]
            provisional_prompt, _ = build_retrieval_prompt(batch + [candidate])
            cost = estimate_tokens(provisional_prompt) + OUTPUT_TOKEN_RESERVE
            if batch and cost > MAX_PROMPT_TOKENS:
                break
            batch.append(pending.popleft())
            estimated = cost
        prompt, metadata = build_retrieval_prompt(batch)
        token_count = estimate_tokens(prompt) + OUTPUT_TOKEN_RESERVE
        if token_count > MAX_PROMPT_TOKENS and len(batch) == 1:
            row = batch[0]
            failed[row["row_id"]] = failed_row(row, "failed: prompt_too_large", batch_no)
            checkpoint(RETRIEVAL_OUTPUT_FILE, frames, failed, invalid)
            print(f"[GAGAL] {row['question_id']} prompt melebihi batas token konfigurasi.")
            continue

        ev, wait = choose_evaluator(evaluators, token_count, state)
        if ev is None:
            pending.extendleft(reversed(batch))
            print("[STOP] Tidak ada API key dengan kuota/token yang cukup. Checkpoint disimpan.")
            break
        if wait > 0:
            print(f"Menunggu {wait:.1f}s sebelum request berikutnya.")
            _sleep(wait)

        batch_no += 1
        ids = ", ".join(str(row["question_id"]) for row in batch)
        print(f"\n[BATCH {batch_no}] {len(batch)} item | model={JUDGE_MODEL} | key={ev.key_env} [{ev.fingerprint}]")
        print(f"  Pertanyaan: {ids}")

        try:
            raw = call_llm_with_retry(ev, prompt, token_count)
            ev.errors = 0
        except Exception as error:
            message = handle_error(ev, error)
            print(f"  Gagal: {message} | {type(error).__name__}")
            for row in batch:
                row_id = row["row_id"]
                request_failures[row_id] = request_failures.get(row_id, 0) + 1
                if request_failures[row_id] >= MAX_REQUEST_FAILURES_PER_ROW:
                    failed[row_id] = failed_row(
                        row, f"failed: request_error_after_{request_failures[row_id]}_attempts", batch_no
                    )
                else:
                    pending.append(row)
            checkpoint(RETRIEVAL_OUTPUT_FILE, frames, failed, invalid)
            continue

        parsed = parse_retrieval_response(raw, metadata)
        if not parsed and len(batch) > 1:
            print("  Respons JSON tidak valid/lengkap; batch berikutnya diperkecil.")

        successful_rows = []
        for local_id, row in enumerate(batch, start=1):
            values = parsed.get(local_id)
            if values is not None:
                successful_rows.append(result_row(row, values, batch_no))
                failed.pop(row["row_id"], None)
                continue

            row_id = row["row_id"]
            invalid_retries[row_id] = invalid_retries.get(row_id, 0) + 1
            if invalid_retries[row_id] < MAX_INVALID_RESPONSE_RETRIES:
                pending.append(row)
            else:
                failed[row_id] = failed_row(row, "failed: invalid_or_incomplete_judge_json", batch_no)

        if successful_rows:
            frames.append(pd.DataFrame(successful_rows))
        if not parsed and len(batch) > 1:
            # Reduce only the future batch size; already returned valid rows remain saved.
            batch_limit = max(1, len(batch) // 2)
            print(f"  Batch size berikutnya diturunkan menjadi {batch_limit}.")
        checkpoint(RETRIEVAL_OUTPUT_FILE, frames, failed, invalid)
        print(f"[SELESAI BATCH {batch_no}] berhasil {len(successful_rows)}/{len(batch)}")

    checkpoint(RETRIEVAL_OUTPUT_FILE, frames, failed, invalid)
    print("\n" + "=" * 76)
    print("EVALUASI SELESAI / DIHENTIKAN")
    print("=" * 76)
    print(f"Output       : {RETRIEVAL_OUTPUT_FILE}")
    print(f"State        : {STATE_FILE}")
    print(f"Sukses       : {sum(len(f) for f in frames)} baris (sebelum deduplikasi checkpoint)")
    print(f"Gagal        : {len(failed)} baris")
    print(f"Tersisa      : {len(pending)} baris")
    print("Baris tanpa retrieved context tetap dimasukkan sebagai evaluasi bernilai nol apabila reference memiliki klaim faktual.")


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import pandas as pd

# Script disimpan di: Chatbot/ragas_eval/generate_dataset.py
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

EXCEL_DIR = PROJECT_ROOT / "data" / "Excel"
INPUT_FILE = EXCEL_DIR / "Dataset_Ragas_Validz.xlsx"
OUTPUT_FILE = EXCEL_DIR / "ragas_dataset_generation.xlsx"       # dibaca evaluate_generation_ragas.py
CHECKPOINT_FILE = EXCEL_DIR / "ragas_dataset_generation_checkpoint.xlsx"
SHEET_NAME = "Dataset Generation"

INPUT_SHEETS = ["Indonesia", "English", "Chinese", "Japanese", "Russian"]
BATCH_SIZE = 10                # jumlah pertanyaan yang dijawab LLM dalam SATU request
MAX_BATCH_CHARS = 250_000      # batas ukuran satu prompt batch; bila lebih, batch dipecah otomatis
DELAY_SECONDS = 0.5            # jeda antar pertanyaan saat retrieval (embedding)
MAX_FAILED_BATCHES = 2         # berhenti bila LLM gagal berturut-turut (mis. kuota habis)
LIMIT = None                   # mis. 10 untuk uji coba cepat
EXCEL_CELL_LIMIT = 32_000      # batas Excel 32.767 karakter per sel
CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
GENERATION_MODE = f"batch{BATCH_SIZE}"

PENDING = "__PENDING_BATCH_ANSWER__"
SLOT_Q, SLOT_C = "@@QUESTION_SLOT@@", "@@CONTEXT_SLOT@@"
ANSWER_RE = re.compile(r"<<<ANSWER\s+(\d+)>>>\s*(.*?)\s*<<<END\s+\1>>>", re.DOTALL)


# ============================================================
# INPUT
# ============================================================

def load_questions() -> pd.DataFrame:
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"File dataset tidak ditemukan: {INPUT_FILE}")

    excel = pd.ExcelFile(INPUT_FILE)
    frames = []
    for sheet in INPUT_SHEETS:
        if sheet not in excel.sheet_names:
            print(f"[PERINGATAN] Sheet '{sheet}' tidak ditemukan, dilewati.")
            continue
        df = pd.read_excel(excel, sheet_name=sheet)
        missing = {"question_id", "topic", "question"} - set(df.columns)
        if missing:
            raise ValueError(f"Sheet '{sheet}' kehilangan kolom: {sorted(missing)}")
        if "reference" not in df.columns:
            df["reference"] = ""
        df = df[["question_id", "topic", "question", "reference"]].copy()
        for col in df.columns:
            df[col] = df[col].fillna("").astype(str).str.strip()
        df["language"] = sheet
        frames.append(df[df["question"].ne("")])

    if not frames:
        raise ValueError("Tidak ada sheet pertanyaan yang berhasil dibaca.")

    result = pd.concat(frames, ignore_index=True)
    result.insert(0, "row_id", range(1, len(result) + 1))
    return result


def read_checkpoint() -> pd.DataFrame:
    if not CHECKPOINT_FILE.exists():
        return pd.DataFrame()
    try:
        return pd.read_excel(CHECKPOINT_FILE, sheet_name=SHEET_NAME)
    except Exception as exc:
        print(f"[PERINGATAN] Checkpoint tidak dapat dibaca: {exc}")
        return pd.DataFrame()


# ============================================================
# SIGNATURE: versi kode + database yang menghasilkan jawaban
# ============================================================

def pipeline_signature() -> str:
    """
    Hash kode retrieval, kode LLM (prompt, formatter, generator), dan generation
    database aktif. Baris checkpoint dari versi lain dibuat ulang, sehingga
    jawaban lama dan baru tidak tercampur dalam satu dataset.
    """
    digest = hashlib.sha256()
    for folder in ("retrival", "LLM"):
        for path in sorted((PROJECT_ROOT / folder).glob("*.py")):
            digest.update(path.read_bytes())
    try:
        from database.chroma_db import get_active_generation
        digest.update(str(get_active_generation()).encode())
    except Exception:
        pass
    return digest.hexdigest()[:12]


# ============================================================
# HOOK: retrieval berjalan per pertanyaan, panggilan LLM ditunda untuk batch
# ============================================================

class _NoWait:
    def wait(self) -> None:
        pass


def install_batch_hooks(chatbot):
    """
    chatbot.ask() dipakai apa adanya (retrieval, format konteks, build_prompt), tetapi
    generate_answer diganti penanda. Konteks + pertanyaan yang seharusnya dikirim ke LLM
    dikumpulkan, lalu dijawab BATCH_SIZE sekaligus dalam satu request.
    Mengembalikan (fungsi_generate_asli, rate_limiter_asli).
    """
    import LLM.chatbot as chatbot_module
    from LLM.generator import generate_answer as real_generate

    if not hasattr(chatbot_module, "generate_answer"):
        raise RuntimeError("LLM/chatbot.py tidak memakai generate_answer(); hook batch tidak dapat dipasang.")

    chatbot_module.generate_answer = lambda prompt: PENDING
    limiter = getattr(chatbot, "rate_limiter", None) or _NoWait()
    chatbot.rate_limiter = _NoWait()          # tahap retrieval tidak perlu menunggu kuota LLM
    return real_generate, limiter


# ============================================================
# PROMPT BATCH
# ============================================================

def _strip_language_block(tail: str) -> str:
    """Buang label bahasa tetap (mis. 'BAHASA JAWABAN: Indonesia') dan 'JAWABAN:' dari penutup;
    di batch, bahasa mengikuti pertanyaan tiap item."""
    lines, kept, skip_next = tail.strip().splitlines(), [], False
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
    """
    Pecah template build_prompt menjadi aturan (dikirim sekali), label konteks,
    pembatas konteks->pertanyaan, dan penutup. Diambil dari build_prompt itu sendiri
    sehingga selalu sinkron dengan prompt_builder. None bila template tidak bisa dipecah.
    """
    try:
        from LLM.prompt_builder import build_prompt
        text = build_prompt(question=SLOT_Q, context=SLOT_C)
    except Exception:
        return None
    if text.count(SLOT_Q) != 1 or text.count(SLOT_C) != 1 or text.index(SLOT_C) > text.index(SLOT_Q):
        return None
    ic, iq = text.index(SLOT_C), text.index(SLOT_Q)
    head = text[:ic].rstrip()
    middle, tail = text[ic + len(SLOT_C):iq], text[iq + len(SLOT_Q):]
    lines = head.splitlines()
    label = lines[-1].strip() if lines else ""
    rules = "\n".join(lines[:-1]).rstrip()
    return {"rules": rules, "label": label, "middle": middle, "tail": _strip_language_block(tail)}


def build_batch_prompt(items: list[dict], parts) -> str:
    n = len(items)
    answer_format = (
        f"FORMAT KELUARAN BATCH\n"
        f"Di atas terdapat {n} item yang saling independen. Jawab setiap item sendiri-sendiri, hanya dari "
        f"CONTEXT milik item itu; jangan mencampur informasi antar item. Setiap jawaban harus mengikuti seluruh "
        f"aturan, gaya penulisan, dan format tampilan di atas, dan ditulis dalam bahasa pertanyaan item tersebut "
        f"(abaikan penyebutan satu bahasa tertentu pada instruksi di atas bila ada).\n"
        f"Tulis tepat {n} jawaban, berurutan, memakai pembatas persis seperti ini dan tanpa teks apa pun di luar pembatas:\n"
        f"<<<ANSWER 1>>>\n(jawaban item 1)\n<<<END 1>>>\n<<<ANSWER 2>>>\n(jawaban item 2)\n<<<END 2>>>\n"
        f"... dan seterusnya sampai item {n}."
    )
    if parts is None:  # cadangan: prompt lengkap tiap item dikirim utuh dalam satu request
        blocks = [f"=== ITEM {i} ===\n{item['prompt']}" for i, item in enumerate(items, 1)]
        intro = (f"Di bawah ini ada {n} prompt yang saling independen. Setiap prompt memuat aturan, CONTEXT, "
                 f"dan pertanyaannya sendiri. Kerjakan masing-masing sebagai prompt terpisah.")
        return "\n\n".join([intro, *blocks, answer_format])

    blocks = [
        f"=== ITEM {i} ===\n{parts['label']}\n{item['context']}{parts['middle']}{item['question']}"
        for i, item in enumerate(items, 1)
    ]
    sections = [parts["rules"], *blocks]
    if parts["tail"]:
        sections.append("INSTRUKSI PENUTUP (berlaku untuk setiap item)\n" + parts["tail"])
    sections.append(answer_format)
    return "\n\n".join(sections)


def parse_answers(text: str, n: int) -> dict[int, str]:
    """Hanya jawaban yang punya pembatas penutup lengkap yang diterima (respons terpotong ditolak)."""
    found = {}
    for match in ANSWER_RE.finditer(text or ""):
        idx, body = int(match.group(1)), clean(match.group(2))
        if 1 <= idx <= n and body and idx not in found:
            found[idx] = body
    return found


def group_by_size(items: list[dict]) -> list[list[dict]]:
    groups, current, size = [], [], 0
    for item in items:
        length = len(item["context"]) + len(item["question"])
        if current and size + length > MAX_BATCH_CHARS:
            groups.append(current)
            current, size = [], 0
        current.append(item)
        size += length
    if current:
        groups.append(current)
    return groups


def solve_items(items, parts, call, wait, stats) -> dict[int, tuple[str | None, str]]:
    """
    Jawab items dalam satu request. Item yang tidak terbaca dicoba lagi dalam batch lebih
    kecil; sisa terakhir memakai prompt aslinya. Hasil: key -> (jawaban | None, catatan).
    """
    prompt = build_batch_prompt(items, parts)
    wait()
    started = time.perf_counter()
    text = call(prompt)
    stats["requests"] += 1
    stats["seconds"] += time.perf_counter() - started
    stats["prompt_chars"] += len(prompt)
    parsed = parse_answers(text, len(items))

    result = {items[i - 1]["key"]: (answer, "") for i, answer in parsed.items()}
    missing = [item for i, item in enumerate(items, 1) if i not in parsed]
    if not missing:
        return result

    print(f"    [batch] {len(missing)}/{len(items)} jawaban tidak terbaca, diulang.")
    if len(items) == 1:  # terakhir: prompt asli tunggal, seperti chatbot biasa
        wait()
        answer = clean(call(items[0]["prompt"]))
        stats["requests"] += 1
        result[items[0]["key"]] = (answer, "single_fallback") if answer else (None, "jawaban kosong")
        return result

    half = len(missing) // 2
    chunks = [missing] if len(missing) < len(items) else [missing[:half], missing[half:]]
    for chunk in chunks:
        result.update(solve_items(chunk, parts, call, wait, stats))
    return result


# ============================================================
# PERSIAPAN SATU BARIS (retrieval) DAN PENGISIAN JAWABAN
# ============================================================

def clean(text) -> str:
    return CONTROL_CHARS.sub("", str(text or "")).strip()


def fit_contexts(contexts: list[str]) -> tuple[list[str], int]:
    """Buang konteks berperingkat terendah bila JSON melebihi batas sel Excel."""
    kept = list(contexts)
    while len(kept) > 1 and len(json.dumps(kept, ensure_ascii=False)) > EXCEL_CELL_LIMIT:
        kept.pop()
    return kept, len(contexts) - len(kept)


def prepare_row(chatbot, row, signature: str) -> tuple[dict, dict | None]:
    """Jalankan retrieval satu pertanyaan. Mengembalikan (baris, item_untuk_LLM | None)."""
    base = {
        "row_id": int(row["row_id"]), "question_id": str(row["question_id"]),
        "language": str(row["language"]), "topic": str(row["topic"]),
        "question": str(row["question"]), "reference": str(row["reference"]),
        "pipeline_signature": signature, "generation_mode": GENERATION_MODE,
    }
    started = time.perf_counter()
    try:
        # Setiap pertanyaan berdiri sendiri: tanpa riwayat percakapan.
        reply = chatbot.ask(base["question"], evaluation=True)
    except Exception as exc:
        return {**base, "retrieved_contexts": "[]", "response": "",
                "generation_status": f"error: {type(exc).__name__}: {exc}"[:300],
                "llm_called": False, "found": False, "retrieval_status": "exception",
                "context_count": 0}, None

    contexts, dropped = fit_contexts(
        [clean(c) for c in reply.get("evaluation_contexts") or [] if clean(c)])
    analysis = reply.get("analysis") or {}
    score = reply.get("semantic_score") or {}
    prompt = reply.get("prompt") or ""
    needs_llm = bool(prompt) and reply.get("answer") == PENDING

    answer = "" if needs_llm else clean(reply.get("answer"))[:EXCEL_CELL_LIMIT]
    out = {
        **base,
        "retrieved_contexts": json.dumps(contexts, ensure_ascii=False),
        "response": answer,
        "generation_status": "pending" if needs_llm else ("success" if answer else "error: jawaban kosong"),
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
        "seconds_total": round(time.perf_counter() - started, 2),
        "seconds_llm": 0.0,
    }
    if not needs_llm:
        return out, None
    return out, {"question": reply.get("question") or base["question"],
                 "context": reply.get("context") or "", "prompt": prompt}


def answer_batch(entries, parts, call, wait) -> None:
    """entries: list[(out_dict, item)]. Mengisi response/status langsung pada out_dict."""
    items = [{**item, "key": key} for key, (_out, item) in enumerate(entries)]

    stats = {"requests": 0, "seconds": 0.0, "prompt_chars": 0}
    answers: dict[int, tuple[str | None, str]] = {}
    error_text = ""
    try:
        for group in group_by_size(items):
            answers.update(solve_items(group, parts, call, wait, stats))
    except Exception as exc:
        error_text = f"error: {type(exc).__name__}: {exc}"[:300]
        print(f"    [batch] GAGAL: {error_text}")

    per_item = round(stats["seconds"] / max(len(entries), 1), 2)
    for key, (out, _item) in enumerate(entries):
        answer, note = answers.get(key, (None, ""))
        out["seconds_llm"] = per_item
        out["llm_requests_in_batch"] = stats["requests"]
        out["batch_prompt_chars"] = stats["prompt_chars"]
        if answer:
            out["response"], out["generation_status"] = answer[:EXCEL_CELL_LIMIT], "success"
        else:
            out["response"] = ""
            out["generation_status"] = error_text or f"error: {note or 'jawaban tidak ditemukan dalam respons batch'}"


# ============================================================
# OUTPUT
# ============================================================

def save_excel(df: pd.DataFrame, path: Path) -> None:
    from openpyxl.styles import Alignment, Font, PatternFill

    path.parent.mkdir(parents=True, exist_ok=True)

    summary = (
        df.groupby("language", dropna=False)
        .agg(jumlah_pertanyaan=("question_id", "count"),
             jawaban_sukses=("generation_status", lambda s: int((s == "success").sum())),
             llm_dipanggil=("llm_called", lambda s: int(s.fillna(False).astype(bool).sum())),
             retrieval_found=("found", lambda s: int(s.fillna(False).astype(bool).sum())),
             rata_rata_context=("context_count", "mean"))
        .reset_index()
    )

    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name=SHEET_NAME)
        summary.to_excel(writer, index=False, sheet_name="Ringkasan")
        for ws in writer.book.worksheets:
            ws.freeze_panes = "A2"
            ws.auto_filter.ref = ws.dimensions
            for cell in ws[1]:
                cell.font = Font(bold=True, color="FFFFFF")
                cell.fill = PatternFill("solid", fgColor="1F4E78")
            for column in ws.columns:
                width = max((len(str(c.value)) for c in column[:100] if c.value is not None),
                            default=12)
                ws.column_dimensions[column[0].column_letter].width = min(max(width + 2, 12), 60)
            for row in ws.iter_rows():
                for cell in row:
                    cell.alignment = Alignment(vertical="top", wrap_text=True)


def combine(frames: list[pd.DataFrame]) -> pd.DataFrame:
    df = pd.concat(frames, ignore_index=True)
    df = df.drop_duplicates(subset=["question_id", "language"], keep="last")
    return df.sort_values("row_id").reset_index(drop=True)


# ============================================================
# MAIN
# ============================================================

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fresh", action="store_true",
                        help="abaikan checkpoint dan buat semua jawaban dari awal")
    args = parser.parse_args()

    questions = load_questions()
    if LIMIT:
        questions = questions.head(LIMIT)
    signature = pipeline_signature()

    print("=" * 72)
    print("GENERATE DATASET JAWABAN CHATBOT - KANTOR IMIGRASI DENPASAR")
    print("=" * 72)
    print(f"Pertanyaan     : {len(questions)}")
    print(f"Versi pipeline : {signature}")
    print(f"Mode LLM       : {BATCH_SIZE} pertanyaan per request")

    from LLM.chatbot import ImmigrationChatbot
    chatbot = ImmigrationChatbot()
    call, limiter = install_batch_hooks(chatbot)
    parts = template_parts()
    if parts is None:
        print("[PERINGATAN] Template prompt_builder tidak bisa dipecah; tiap item dikirim dengan prompt "
              "lengkap (tetap 1 request per batch, tetapi kurang hemat token).")

    saved = pd.DataFrame() if args.fresh else read_checkpoint()
    done = set()
    if not saved.empty and {"question_id", "language", "generation_status"} <= set(saved.columns):
        current = saved.get("pipeline_signature", pd.Series([""] * len(saved))) == signature
        ok = current & saved["generation_status"].eq("success")
        done = set(zip(saved.loc[ok, "question_id"].astype(str), saved.loc[ok, "language"].astype(str)))
        print(f"Checkpoint     : {int(ok.sum())} baris dipakai, {len(saved) - int(ok.sum())} dibuat ulang "
              "(versi pipeline berbeda atau error sebelumnya)")
        saved = saved[ok].copy()
    else:
        saved = pd.DataFrame()

    pending = questions[[(str(q), str(l)) not in done
                         for q, l in zip(questions["question_id"], questions["language"])]]
    print(f"Belum diproses : {len(pending)}")
    print("-" * 72)

    results = [saved] if not saved.empty else []
    rows = [row for _, row in pending.iterrows()]
    total_batches = -(-len(rows) // BATCH_SIZE)
    llm_requests = failed_in_row = 0
    stopped = False

    for start in range(0, len(rows), BATCH_SIZE):
        chunk = rows[start:start + BATCH_SIZE]
        print(f"\n>> Batch {start // BATCH_SIZE + 1}/{total_batches} ({len(chunk)} pertanyaan)")

        outs, entries = [], []
        for row in chunk:                          # 1) retrieval per pertanyaan
            out, item = prepare_row(chatbot, row, signature)
            outs.append(out)
            if item is not None:
                entries.append((out, item))
            time.sleep(DELAY_SECONDS)

        if entries:                                # 2) satu request LLM untuk seluruh batch
            counter = {"n": 0}

            def counted_call(prompt, _call=call, _c=counter):
                _c["n"] += 1
                return _call(prompt)

            answer_batch(entries, parts, counted_call, limiter.wait)
            llm_requests += counter["n"]
            failed = all(o["generation_status"] != "success" for o, _ in entries)
            failed_in_row = failed_in_row + 1 if failed else 0
            print(f"   LLM: {len(entries)} pertanyaan dijawab dengan {counter['n']} request")

        for out in outs:
            print(f"[{'OK' if out['generation_status'] == 'success' else '!!'}] {out['question_id']:<6} | "
                  f"{out['language']:<10} | {out['context_count']:>2} context | "
                  f"{out['retrieval_status']} | {out['generation_status'][:60]}")

        results.extend(pd.DataFrame([o]) for o in outs)
        save_excel(combine(results), CHECKPOINT_FILE)   # checkpoint tiap batch

        if failed_in_row >= MAX_FAILED_BATCHES:
            print(f"\n[BERHENTI] LLM gagal pada {failed_in_row} batch berturut-turut "
                  "(kemungkinan kuota/API). Progres tersimpan; jalankan ulang nanti.")
            stopped = True
            break

    if not results:
        raise RuntimeError("Tidak ada hasil yang dapat disimpan.")

    final = combine(results)
    save_excel(final, CHECKPOINT_FILE)
    save_excel(final, OUTPUT_FILE)

    ok_count = int((final["generation_status"] == "success").sum())
    print("\n" + "=" * 72 + "\nSELESAI\n" + "=" * 72)
    print(f"Total pertanyaan   : {len(final)}")
    print(f"Jawaban sukses     : {ok_count} | gagal: {len(final) - ok_count}")
    print(f"LLM dipanggil      : {int(final['llm_called'].fillna(False).astype(bool).sum())} pertanyaan "
          f"| {llm_requests} request pada sesi ini")
    print(f"Retrieval found    : {int(final['found'].fillna(False).astype(bool).sum())}")
    print(final["retrieval_status"].value_counts(dropna=False).to_string())
    print(f"File hasil         : {OUTPUT_FILE}")
    if len(final) - ok_count or stopped:
        print("Ada baris gagal/belum diproses: jalankan ulang skrip ini untuk melanjutkan.")
    print("Langkah berikut    : jalankan evaluate_generation_ragas.py")


if __name__ == "__main__":
    main()
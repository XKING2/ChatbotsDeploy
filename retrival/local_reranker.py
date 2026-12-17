"""Local cross-encoder reranker; model is cached once per Python process."""
from __future__ import annotations

import math
import os
import re
import threading
import time

from util.terminal_report import terminal_detail, terminal_note, terminal_stage

MODEL_NAME = os.getenv("RERANK_MODEL", "BAAI/bge-reranker-v2-m3")
PASSAGE_CHARS = int(os.getenv("RERANK_PASSAGE_CHARS", "1200"))
MAX_LENGTH = int(os.getenv("RERANK_MAX_LENGTH", "512"))
BATCH_SIZE = int(os.getenv("RERANK_BATCH_SIZE", "16"))

_model = None
_lock = threading.Lock()
_load_count = 0


def _load():
    """Load once per process and report the initial model download/load separately."""
    global _model, _load_count
    if _model is not None:
        terminal_detail("Status model reranking", "Sudah dimuat; menggunakan model dari memori")
        return _model

    with _lock:
        if _model is None:
            with terminal_stage(
                "Memuat model cross-encoder",
                "Memuat model reranking lokal. Pada penggunaan pertama, library dapat mengunduh file model; pemanggilan berikutnya memakai model yang sudah tersimpan di cache proses.",
                component="sentence_transformers.CrossEncoder()",
            ):
                from sentence_transformers import CrossEncoder
                terminal_detail("Nama model", MODEL_NAME)
                terminal_detail("Panjang maksimum input", MAX_LENGTH)
                has_hf_token = bool(
                    (os.getenv("HF_TOKEN") or "").strip()
                    or (os.getenv("HUGGINGFACE_HUB_TOKEN") or "").strip()
                )
                if not has_hf_token:
                    terminal_note(
                        "HF_TOKEN belum dikonfigurasi. Model tetap dapat diunduh secara publik tanpa login; "
                        "kecepatan dan batas permintaan mengikuti akses anonim.",
                        level="info",
                    )
                started = time.perf_counter()
                _model = CrossEncoder(MODEL_NAME, max_length=MAX_LENGTH)
                _load_count += 1
                terminal_detail("Status model", "Berhasil dimuat")
                terminal_detail("Durasi pemuatan", f"{time.perf_counter() - started:.2f} detik")
    return _model


def load_model():
    """Public warmup hook for application startup."""
    return _load()


def model_status():
    return {
        "name": MODEL_NAME,
        "loaded": _model is not None,
        "load_count_this_process": _load_count,
        "max_length": MAX_LENGTH,
        "batch_size": BATCH_SIZE,
    }


def _passage(item):
    text = str(item.get("content") or "")
    marker = text.find("Informasi:")
    text = text[marker + len("Informasi:"):] if marker >= 0 else text
    head = f"{item.get('heading') or ''} > {item.get('subheading') or ''}. "
    return head + re.sub(r"\s+", " ", text).strip()[:PASSAGE_CHARS]


def local_rerank(question, items, top_n=8):
    if not isinstance(top_n, int) or top_n < 1:
        raise ValueError("top_n harus berupa integer minimal 1.")
    items = list(items or [])
    head, tail = items[:top_n], items[top_n:]
    if len(head) < 2:
        return items

    model = _load()
    pairs = [(question, _passage(item)) for item in head]
    with terminal_stage(
        "Menghitung skor relevansi pertanyaan dan chunk",
        "Cross-encoder menilai setiap pasangan pertanyaan dan potongan informasi. Skor ini digunakan untuk menyusun ulang kandidat sebelum bukti dipilih.",
        component="CrossEncoder.predict()",
    ):
        terminal_detail("Pasangan pertanyaan-chunk", len(pairs))
        terminal_detail("Ukuran batch", BATCH_SIZE)
        terminal_detail("Batas panjang input", MAX_LENGTH)
        started = time.perf_counter()
        scores = model.predict(
            pairs,
            batch_size=BATCH_SIZE,
            show_progress_bar=False,
        )
        terminal_detail("Jumlah skor yang dihasilkan", len(scores))
        terminal_detail("Durasi penilaian", f"{time.perf_counter() - started:.2f} detik")
    numeric_scores = [float(score.item() if hasattr(score, "item") else score) for score in scores]
    if len(numeric_scores) != len(head):
        raise RuntimeError(
            f"Cross-Encoder mengembalikan {len(numeric_scores)} skor untuk {len(head)} pasangan."
        )
    if any(not math.isfinite(score) for score in numeric_scores):
        raise RuntimeError("Cross-Encoder menghasilkan skor NaN atau infinite.")

    order = sorted(range(len(head)), key=lambda index: (-numeric_scores[index], index))
    ranked = []
    for position, index in enumerate(order, start=1):
        item = dict(head[index])
        item["local_rerank_score"] = round(numeric_scores[index], 6)
        item["local_rerank_position"] = position
        ranked.append(item)
    return ranked + tail

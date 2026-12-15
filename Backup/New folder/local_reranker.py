"""
Rerank konteks TANPA token LLM: cross-encoder lokal (berjalan di komputer Anda).

Cross-encoder membaca pasangan (pertanyaan, chunk) bersama-sama sehingga jauh lebih tepat
daripada cosine antar-embedding untuk menentukan chunk mana yang benar-benar menjawab.
Tidak ada panggilan API/kuota: model diunduh sekali dari HuggingFace lalu dipakai offline.

Pasang sekali:   pip install sentence-transformers
Model (env RERANK_MODEL), pilih salah satu:
  BAAI/bge-reranker-v2-m3                        akurat, lintas bahasa (~2 GB, lebih lambat di CPU)
  cross-encoder/mmarco-mMiniLMv2-L12-H384-v1     ringan (~470 MB), cepat di CPU
"""

import math
import os
import re
import threading

MODEL_NAME = os.getenv("RERANK_MODEL", "BAAI/bge-reranker-v2-m3")
PASSAGE_CHARS = int(os.getenv("RERANK_PASSAGE_CHARS", "1200"))
MAX_LENGTH = int(os.getenv("RERANK_MAX_LENGTH", "512"))

_model = None
_lock = threading.Lock()


def _load():
    """Load model lazily; failures are not cached so a corrected environment can retry."""
    global _model
    with _lock:
        if _model is None:
            from sentence_transformers import CrossEncoder
            _model = CrossEncoder(MODEL_NAME, max_length=MAX_LENGTH)
        return _model


def load_model():
    """Public preflight hook: fail before batch retrieval if model cannot load."""
    return _load()


def _passage(item):
    text = str(item.get("content") or "")
    marker = text.find("Informasi:")
    text = text[marker + len("Informasi:"):] if marker >= 0 else text
    head = f"{item.get('heading') or ''} > {item.get('subheading') or ''}. "
    return head + re.sub(r"\s+", " ", text).strip()[:PASSAGE_CHARS]


def local_rerank(question, items, top_n=12):
    """Urutkan `top_n` kandidat teratas dengan skor cross-encoder; sisanya tetap di belakang.

    Melempar exception bila model tidak tersedia (pemanggil menangkap dan memakai urutan semula).
    """
    if not isinstance(top_n, int) or top_n < 1:
        raise ValueError("top_n harus berupa integer minimal 1.")
    items = list(items)
    head, tail = items[:top_n], items[top_n:]
    if len(head) < 2:
        return items
    model = _load()
    scores = model.predict([(question, _passage(i)) for i in head], show_progress_bar=False)
    scores = list(scores)
    if len(scores) != len(head):
        raise RuntimeError(
            f"Cross-Encoder mengembalikan {len(scores)} skor untuk {len(head)} pasangan."
        )
    numeric_scores = [float(score.item() if hasattr(score, "item") else score)
                      for score in scores]
    if any(not math.isfinite(score) for score in numeric_scores):
        raise RuntimeError("Cross-Encoder menghasilkan skor NaN atau infinite.")
    order = sorted(range(len(head)), key=lambda i: (-numeric_scores[i], i))  # seri -> urutan cosine
    out = []
    for rank, index in enumerate(order, 1):
        item = dict(head[index])
        item["local_rerank_score"] = round(numeric_scores[index], 6)
        item["local_rerank_position"] = rank
        out.append(item)
    return out + tail
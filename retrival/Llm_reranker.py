"""
Rerank opsional memakai LLM: urutkan ulang kandidat konteks menurut kegunaannya menjawab pertanyaan.

Dipakai oleh RetrievalPipeline hanya bila diaktifkan (RETRIEVAL_LLM_RERANK=1). Aman: bila LLM gagal,
terlambat, atau jawabannya tidak valid, urutan semula dikembalikan tanpa perubahan.
"""

import json
import re

SNIPPET_CHARS = 700

PROMPT = """You rank retrieved passages for a question-answering system.
Question (any language): {question}

Passages:
{passages}

Order the passage numbers from MOST to LEAST useful for answering the question with a specific fact.
Passages that only share the topic but do not contain the answer must come last.
Return ONLY JSON on one line: {{"order":[3,1,2]}}  (include every passage number exactly once)."""


def _snippet(item):
    text = str(item.get("content") or "")
    marker = text.find("Informasi:")           # buang metadata dokumen/heading di awal chunk
    text = text[marker + len("Informasi:"):] if marker >= 0 else text
    head = f"[{item.get('heading') or '-'} > {item.get('subheading') or '-'}] "
    return head + re.sub(r"\s+", " ", text).strip()[:SNIPPET_CHARS]


def parse_order(text, n):
    """Kembalikan urutan indeks (0-based) yang lengkap, atau None bila respons tidak valid."""
    cleaned = re.sub(r"^```(?:json)?|```$", "", (text or "").strip(), flags=re.M).strip()
    try:
        data = json.loads(cleaned[cleaned.find("{"):cleaned.rfind("}") + 1])
        order = [int(x) for x in data["order"]]
    except (ValueError, TypeError, KeyError):
        return None
    seen, result = set(), []
    for number in order:
        if 1 <= number <= n and number not in seen:
            seen.add(number)
            result.append(number - 1)
    # Nomor yang terlewat tetap dimasukkan di belakang, urutan aslinya dipertahankan.
    listed = len(result)
    result += [i for i in range(n) if i not in set(result)]
    return result if listed >= max(1, n // 2) else None


def llm_rerank(question, items, generate, top_n=8):
    """Urutkan ulang `top_n` kandidat teratas; sisanya tetap di belakang. `generate(prompt) -> str`."""
    items = list(items)
    head, tail = items[:top_n], items[top_n:]
    if len(head) < 2:
        return items
    passages = "\n".join(f"{i}. {_snippet(item)}" for i, item in enumerate(head, 1))
    try:
        order = parse_order(generate(PROMPT.format(question=question, passages=passages)), len(head))
    except Exception:
        return items
    if order is None:
        return items
    reranked = []
    for rank, index in enumerate(order, 1):
        item = dict(head[index])
        item["llm_rerank_position"] = rank
        reranked.append(item)
    return reranked + tail
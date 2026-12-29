"""Laporan terminal ringkas: hasil dikelompokkan per bagian (Retrieval, LLM, Hasil).

ASCII saja (aman di CMD/PowerShell), lebar 80 kolom.
API publik: TerminalReport, terminal_section, terminal_stage, terminal_detail, terminal_note,
terminal_debug, with_terminal_report, current_terminal_report, terminal_retrieval.
Matikan dengan CHATBOT_TERMINAL_REPORT=0; CHATBOT_TERMINAL_VERBOSE=1 menambah baris diagnostik.
"""
from __future__ import annotations

import os
import textwrap
import time
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from datetime import datetime
from functools import wraps
from typing import Any, Callable
from zoneinfo import ZoneInfo

WIDTH = 80
LABEL = 18
_ACTIVE_REPORT: ContextVar["TerminalReport | None"] = ContextVar("kanim_terminal_report", default=None)

_SCOPE = {
    "specific": "specific (satu layanan)", "global": "global (lintas layanan)",
    "hybrid": "hybrid (beberapa aspek)", "multi_entity": "multi_entity (banding layanan)",
    "broad": "broad (heading belum pasti)", "unknown": "unknown",
}
_STATUS = {
    "found": "BERHASIL - jawaban dibuat",
    "not_found": "SELESAI - informasi tidak ditemukan",
    "out_of_domain": "SELESAI - di luar cakupan knowledge base",
    "embedding_failed": "GAGAL - query embedding",
    "normalization_error": "GAGAL - normalisasi pertanyaan",
    "understanding_error": "GAGAL - analisis query",
    "search_error": "GAGAL - proses pencarian",
    "context_empty": "SELESAI - context kosong",
    "llm_unavailable": "SEBAGIAN - retrieval OK, Gemini gagal",
    "empty_query": "BUTUH INPUT - pertanyaan kosong",
    "empty_question": "BUTUH INPUT - pertanyaan kosong",
}
_TIMING = (
    ("embedding", "Query embedding"), ("probe", "Pencarian awal"),
    ("query_understanding", "Analisis query"), ("semantic_retrieval", "Pencarian chunk"),
    ("reranking", "Reranking"), ("format_context", "Susun context"),
    ("rate_limiter_wait", "Antrean API"), ("llm_generate", "Gemini"),
)


def _env_enabled(name: str, default: bool) -> bool:
    value = os.getenv(name)
    return default if value is None else value.strip().casefold() not in {"0", "false", "no", "off", ""}


def _num(value, digits=3):
    return f"{value:.{digits}f}" if isinstance(value, (int, float)) and not isinstance(value, bool) else "-"


def _short(value: Any, limit: int = 220) -> str:
    text = " ".join(str(value if value is not None else "-").split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


class TerminalReport:
    def __init__(self, question: Any):
        self.question = str(question or "").strip()
        self.started = time.perf_counter()
        self.enabled = _env_enabled("CHATBOT_TERMINAL_REPORT", True)
        self.verbose = _env_enabled("CHATBOT_TERMINAL_VERBOSE", False)
        self._token = None
        self._no = 0
        self._sec: dict[str, Any] | None = None
        self._depth = 0
        self._finished = False

    # ------------------------------------------------------------ cetak dasar
    @staticmethod
    def _p(text: str = "") -> None:
        print(text, flush=True)

    def _rule(self, char="-") -> None:
        self._p(char * WIDTH)

    def _row(self, label: str, value: Any, extra_indent: int = 0) -> None:
        if value in (None, "", []):
            return
        prefix = " " * (4 + extra_indent) + f"{label:<{LABEL}}: "
        lines = textwrap.wrap(_short(value, 500), width=max(20, WIDTH - len(prefix))) or [""]
        self._p(prefix + lines[0])
        for extra in lines[1:]:
            self._p(" " * len(prefix) + extra)

    # --------------------------------------------------------------- siklus
    def __enter__(self) -> "TerminalReport":
        self._token = _ACTIVE_REPORT.set(self)
        if self.enabled:
            try:
                stamp = datetime.now(ZoneInfo("Asia/Makassar")).strftime("%H:%M:%S WITA")
            except Exception:
                stamp = datetime.now().strftime("%H:%M:%S")
            self._p()
            self._rule("=")
            self._p(f" PERTANYAAN  ({stamp})")
            for line in textwrap.wrap(_short(self.question, 400), width=WIDTH - 2) or ["-"]:
                self._p(f" {line}")
            self._rule("=")
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> bool:
        if not self._finished:
            self.finish(error=exc_value if exc_type else None)
        if self._token is not None:
            _ACTIVE_REPORT.reset(self._token)
        return False

    # -------------------------------------------------------------- bagian
    def _close_section(self) -> None:
        sec, self._sec = self._sec, None
        if not sec or not self.enabled:
            return
        state = "GAGAL" if sec["failed"] else ("ada peringatan" if sec["warnings"] else "OK")
        self._p()
        self._p(f"    {'Status':<{LABEL}}: {state} | {time.perf_counter() - sec['t0']:.2f} dtk")

    def section(self, title: str, purpose: str = "") -> None:
        if not self.enabled:
            return
        self._close_section()
        self._no += 1
        self._sec = {"t0": time.perf_counter(), "failed": False, "warnings": 0}
        self._p()
        self._p(f"[{self._no}] {title.upper()}")
        self._p("-" * WIDTH)
        self._p()

    def detail(self, label: str, value: Any) -> None:
        if self.enabled:
            self._row(label, value, 2 * self._depth)

    def note(self, message: str, level: str = "info") -> None:
        if not self.enabled:
            return
        mark = {"info": "i", "warning": "!", "error": "X"}.get(level, "i")
        prefix = " " * (4 + 2 * self._depth) + f"[{mark}] "
        lines = textwrap.wrap(_short(message, 500), width=max(20, WIDTH - len(prefix))) or [""]
        self._p(prefix + lines[0])
        for extra in lines[1:]:
            self._p(" " * len(prefix) + extra)
        if self._sec is not None:
            if level == "error":
                self._sec["failed"] = True
            elif level == "warning":
                self._sec["warnings"] += 1

    def debug(self, label: str, value: Any) -> None:
        if self.enabled and self.verbose and value is not None:
            self.detail(f"(dbg) {label}", value)

    def stage(self, title: str, purpose: str = "", component: str = "", *, group: bool = False):
        report = self

        @contextmanager
        def _stage():
            if not report.enabled:
                yield
                return
            t0 = time.perf_counter()
            pad = " " * (2 * report._depth)
            report._p()                                   # baris kosong antar langkah
            report._p(f"{pad}  > {title}")
            if "gemini" in title.lower() or "request" in title.lower():
                report._p(f"{pad}      (menunggu respons ...)")
            report._depth += 1
            try:
                yield
            except Exception as exc:
                report._depth -= 1
                report._p(f"{pad}      => GAGAL: {_short(f'{type(exc).__name__}: {exc}', 150)} ({time.perf_counter() - t0:.2f} dtk)")
                if report._sec is not None:
                    report._sec["failed"] = True
                raise
            report._depth -= 1
            report._p(f"{pad}      => selesai ({time.perf_counter() - t0:.2f} dtk)")

        return _stage()

    # ------------------------------------------------------- bagian Retrieval
    def retrieval(self, result: dict[str, Any]) -> None:
        if not self.enabled or not isinstance(result, dict):
            return
        diag = result.get("candidate_diagnostics") or {}
        rr = result.get("local_rerank_diagnostics") or {}
        ctx = result.get("context") or {}
        scope = str(result.get("query_scope") or ctx.get("query_scope") or "unknown")
        chunks = [c for c in (result.get("relevant_chunks") or []) if isinstance(c, dict) and c.get("type") == "chunk"]
        retrieval_time = (result.get("timings") or {}).get("retrieval_total")

        self.section("Retrieval - pencarian bukti")
        if isinstance(retrieval_time, (int, float)):
            self._sec["t0"] = time.perf_counter() - retrieval_time
        reason = diag.get("resolution_reason") or ctx.get("resolution_reason")
        self._row("Scope", f"{_SCOPE.get(scope, scope)}" + (f" - {reason}" if reason else ""))
        self._row("Layanan", ctx.get("heading") or ", ".join(ctx.get("selected_headings") or []) or "-")
        if ctx.get("is_followup"):
            self._row("Lanjutan", "ya, memakai layanan dari percakapan sebelumnya")
        if diag.get("predicted_intent"):
            self._row("Intent", f"{diag['predicted_intent']} (similarity {_num(diag.get('intent_similarity'), 2)}"
                                f"{', TIDAK PASTI' if diag.get('uncertain_intent') else ''})")
        self._row("Kandidat", f"{diag.get('probe_count', '-')} awal -> {diag.get('candidate_count', '-')} sesuai scope"
                              f" -> {len(chunks)} akhir (diselamatkan: {diag.get('rescued_count', 0)})")
        if rr:
            status = str(rr.get("local_rerank_status") or "-")
            applied = rr.get("local_rerank_applied")
            text = f"{'diterapkan' if applied else 'TIDAK diterapkan'} | {status}"
            if applied:
                text += f" | {rr.get('local_rerank_changed_position_count', 0)} posisi berubah"
            self._row("Reranking", text)
            self._row("Model", rr.get("local_rerank_model"))
        if scope == "broad" or diag.get("scope_warning"):
            self.note(f"Peringatan: {diag.get('scope_warning')}", "warning")
        for error in result.get("search_errors") or []:
            self.note(f"Kendala: {error}", "warning")

        if chunks:
            self._p()
            self._p(f"    {'No':>2}  {'Bukti (heading > subheading)':<42} {'Cosine':>6} {'Rerank':>6}")
            for i, chunk in enumerate(chunks[:10], 1):
                name = " > ".join(str(chunk[k]) for k in ("heading", "subheading") if chunk.get(k)) or "-"
                if chunk.get("selection_role") == "global_rescue":
                    name = "(+) " + name
                rerank = chunk.get("local_rerank_score", chunk.get("rerank_score"))
                self._p(f"    {i:>2}  {_short(name, 42):<42} {_num(chunk.get('score')):>6} {_num(rerank):>6}")
            self._p("    (+) = diselamatkan dari heading lain")
        self._close_section()

    # ----------------------------------------------------------------- akhir
    def finish(self, result: dict[str, Any] | None = None, error: Exception | None = None) -> None:
        if self._finished:
            return
        self._finished = True
        if not self.enabled:
            return
        self._close_section()
        result = result if isinstance(result, dict) else {}
        timings = result.get("timings") if isinstance(result.get("timings"), dict) else {}

        self._no += 1
        self._p()
        self._p(f"[{self._no}] HASIL AKHIR")
        self._p("-" * WIDTH)
        if error is not None:
            status = f"GAGAL - {type(error).__name__}: {_short(error, 160)}"
        else:
            raw = str(result.get("status") or "unknown")
            status = _STATUS.get(raw, raw)
            if raw == "found" and not result.get("found"):
                status = "SEBAGIAN - jawaban tidak berhasil dibuat"
        self._row("Status", status)
        retrieval = result.get("retrieval") if isinstance(result.get("retrieval"), dict) else {}
        total_chunks = len([c for c in retrieval.get("relevant_chunks") or [] if isinstance(c, dict) and c.get("type") == "chunk"])
        if result.get("llm_context_chunk_count") is not None:
            self._row("Chunk ke LLM", f"{result['llm_context_chunk_count']} dari {total_chunks}")
        if isinstance(result.get("prompt"), str):
            self._row("Ukuran prompt", f"{len(result['prompt']):,} karakter")
        if isinstance(result.get("answer"), str):
            self._row("Jawaban", _short(result["answer"], 300))

        total = timings.get("total")
        total = total if isinstance(total, (int, float)) and total > 0 else time.perf_counter() - self.started
        rows = [(label, timings[key]) for key, label in _TIMING if isinstance(timings.get(key), (int, float))]
        if rows:
            self._p()
            self._p("    Waktu per proses")
            for label, value in rows:
                pct = value / total * 100 if total else 0
                self._p(f"      {label:<18}{value:>7.2f} dtk {pct:>5.1f}%  {'#' * round(pct / 5)}")
        self._p(f"      {'TOTAL':<18}{total:>7.2f} dtk")
        self._rule("=")
        self._p()


# ------------------------------------------------------------- fungsi modul
def current_terminal_report() -> TerminalReport | None:
    return _ACTIVE_REPORT.get()


def terminal_section(title: str, purpose: str = "") -> None:
    report = current_terminal_report()
    if report is not None:
        report.section(title, purpose)


def terminal_stage(title: str, purpose: str = "", component: str = "", *, group: bool = False):
    report = current_terminal_report()
    return report.stage(title, purpose, component, group=group) if report is not None else nullcontext()


def terminal_detail(label: str, value: Any) -> None:
    report = current_terminal_report()
    if report is not None:
        report.detail(label, value)


def terminal_note(message: str, level: str = "info", fallback_prefix: str = "[Chatbot]") -> None:
    report = current_terminal_report()
    if report is not None:
        report.note(message, level=level)
    elif _env_enabled("CHATBOT_TERMINAL_REPORT", True):
        print(f"{fallback_prefix} {message}", flush=True)


def terminal_debug(label: str, value: Any) -> None:
    report = current_terminal_report()
    if report is not None:
        report.debug(label, value)


def terminal_retrieval(result: dict[str, Any]) -> None:
    report = current_terminal_report()
    if report is not None:
        report.retrieval(result)


def with_terminal_report(function: Callable) -> Callable:
    """Satu laporan per pertanyaan; dilewati saat evaluasi batch."""
    @wraps(function)
    def wrapped(self, question, *args, **kwargs):
        evaluation = bool(kwargs.get("evaluation", args[3] if len(args) > 3 else False))
        if evaluation or not _env_enabled("CHATBOT_TERMINAL_REPORT", True):
            return function(self, question, *args, **kwargs)
        with TerminalReport(question) as report:
            try:
                result = function(self, question, *args, **kwargs)
            except Exception as exc:
                report.finish(error=exc)
                raise
            report.finish(result=result)
            return result

    return wrapped
"""Human-readable terminal trace for one chatbot question.

The reporter is deliberately separate from the retrieval and generation logic:
it observes the existing pipeline without changing its decisions or return values.
"""
from __future__ import annotations

import os
import textwrap
import time
from contextvars import ContextVar
from datetime import datetime
from functools import wraps
from typing import Any, Callable
from zoneinfo import ZoneInfo

_ACTIVE_REPORT: ContextVar["TerminalReport | None"] = ContextVar(
    "kanim_terminal_report", default=None
)

_TIMING_LABELS = {
    "normalization": "Memeriksa dan merapikan pertanyaan",
    "embedding": "Membuat representasi makna pertanyaan",
    "probe": "Pencarian kandidat awal",
    "query_understanding": "Memahami maksud pertanyaan",
    "semantic_retrieval": "Mencari potongan informasi",
    "reranking": "Mengurutkan relevansi informasi",
    "retrieval_total": "Seluruh proses pencarian",
    "format_context": "Menyusun konteks untuk AI",
    "rate_limiter_wait": "Waktu tunggu antrean API",
    "llm_generate": "Membuat jawaban dengan Gemini",
    "total": "Total waktu chatbot",
}

_SCOPE_LABELS = {
    "specific": "Layanan atau topik tertentu",
    "global": "Pencarian lintas seluruh layanan",
    "hybrid": "Beberapa aspek informasi sekaligus",
    "multi_entity": "Membandingkan beberapa layanan",
    "broad": "Pencarian umum",
    "unknown": "Belum dapat ditentukan",
}


def _env_enabled(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().casefold() not in {"0", "false", "no", "off", ""}


class TerminalReport:
    """Collect and print a readable, timed trace for one question."""

    def __init__(self, question: Any):
        self.question = str(question or "").strip()
        self.started = time.perf_counter()
        self.enabled = _env_enabled("CHATBOT_TERMINAL_REPORT", True)
        self.verbose = _env_enabled("CHATBOT_TERMINAL_VERBOSE", False)
        self._token = None
        self._step_number = 0
        self._finished = False

    def __enter__(self) -> "TerminalReport":
        self._token = _ACTIVE_REPORT.set(self)
        if self.enabled:
            try:
                now = datetime.now(ZoneInfo("Asia/Makassar"))
                timestamp = now.strftime("%d-%m-%Y %H:%M:%S WITA")
            except Exception:
                timestamp = datetime.now().astimezone().strftime("%d-%m-%Y %H:%M:%S")

            self._line("=")
            self._print("KANIM CHATBOT | LAPORAN PROSES")
            self._print(f"Waktu      : {timestamp}")
            self._print(f"Pertanyaan : {self._short(self.question, 220)}")
            self._line("=")
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> bool:
        if not self._finished:
            self.finish(error=exc_value if exc_type else None)
        if self._token is not None:
            _ACTIVE_REPORT.reset(self._token)
        return False

    @staticmethod
    def _short(value: Any, limit: int = 180) -> str:
        text = " ".join(str(value if value is not None else "-").split())
        if len(text) > limit:
            return text[: limit - 3] + "..."
        return text

    @staticmethod
    def _line(char: str = "-") -> None:
        print(char * 72, flush=True)

    @staticmethod
    def _print(message: str = "") -> None:
        print(message, flush=True)

    def detail(self, label: str, value: Any) -> None:
        if not self.enabled or value is None or value == "":
            return
        rendered = self._short(value, 220)
        prefix = f"     {label:<23}: "
        available = max(20, 72 - len(prefix))
        wrapped = textwrap.wrap(rendered, width=available) or [""]
        self._print(prefix + wrapped[0])
        for line in wrapped[1:]:
            self._print(" " * len(prefix) + line)

    def note(self, message: str, level: str = "info") -> None:
        if not self.enabled:
            return
        labels = {"info": "INFO", "warning": "PERHATIAN", "error": "GAGAL"}
        label = labels.get(level, "INFO")
        self._print(f"     [{label}] {self._short(message, 240)}")

    def debug(self, label: str, value: Any) -> None:
        """Show implementation details only when verbose mode is enabled."""
        if not self.enabled or not self.verbose or value is None:
            return
        self.detail(f"[TEKNIS] {label}", value)

    def stage(self, title: str, purpose: str = ""):
        """Return a context manager that prints a stage and its elapsed time."""
        from contextlib import contextmanager

        @contextmanager
        def _stage():
            if not self.enabled:
                yield
                return

            self._step_number += 1
            number = self._step_number
            started = time.perf_counter()
            self._print()
            self._print(f"[{number:02d}] {title.upper()}")
            if purpose:
                self._print(f"     Tujuan : {self._short(purpose, 240)}")
            self._print("     Status : Sedang diproses...")
            try:
                yield
            except Exception as exc:
                elapsed = time.perf_counter() - started
                self._print(
                    f"     Hasil  : GAGAL ({elapsed:.2f} detik) - "
                    f"{type(exc).__name__}"
                )
                raise
            else:
                elapsed = time.perf_counter() - started
                self._print(f"     Hasil  : Selesai ({elapsed:.2f} detik)")

        return _stage()

    def finish(self, result: dict[str, Any] | None = None, error: Exception | None = None) -> None:
        if self._finished:
            return
        self._finished = True
        if not self.enabled:
            return

        result = result if isinstance(result, dict) else {}
        retrieval = result.get("retrieval") or {}
        if not isinstance(retrieval, dict):
            retrieval = {}
        timings = result.get("timings") or {}
        if not isinstance(timings, dict):
            timings = {}

        self._print()
        self._line()
        self._print("RINGKASAN HASIL")
        if error is not None:
            self.detail("Status", f"Proses gagal: {type(error).__name__}")
        else:
            status = str(result.get("status") or "unknown")
            found = bool(result.get("found"))
            if found and status == "found":
                status_label = "Berhasil - informasi ditemukan dan jawaban dibuat"
            elif status == "out_of_domain":
                status_label = "Pertanyaan berada di luar cakupan chatbot"
            elif status in {"search_error", "embedding_failed", "understanding_error"}:
                status_label = "Pencarian mengalami kendala"
            elif status == "llm_unavailable":
                status_label = "Informasi ditemukan, tetapi layanan AI tidak tersedia"
            elif status == "context_empty":
                status_label = "Konteks informasi kosong setelah pemeriksaan"
            else:
                status_label = "Informasi yang sesuai belum ditemukan"
            self.detail("Status", status_label)

            scope = result.get("query_scope") or retrieval.get("query_scope")
            self.detail("Jenis pencarian", _SCOPE_LABELS.get(str(scope), str(scope or "-")))

            headings = result.get("selected_headings") or []
            if headings:
                self.detail("Layanan/topik terpilih", ", ".join(str(x) for x in headings[:6]))

            chunks = [
                item for item in (retrieval.get("relevant_chunks") or [])
                if isinstance(item, dict) and item.get("type") == "chunk"
            ]
            self.detail("Potongan informasi terpilih", len(chunks))
            if result.get("llm_context_chunk_count") is not None:
                self.detail("Potongan dikirim ke AI", result["llm_context_chunk_count"])

            best = retrieval.get("best_candidate") or {}
            if isinstance(best, dict) and best.get("type") == "chunk":
                source = " > ".join(
                    str(best.get(key)).strip()
                    for key in ("heading", "subheading")
                    if best.get(key)
                )
                if source:
                    self.detail("Sumber paling relevan", source)

            rerank = retrieval.get("local_rerank_diagnostics") or {}
            if rerank:
                applied = bool(rerank.get("local_rerank_applied"))
                model = rerank.get("local_rerank_model") or "-"
                self.detail(
                    "Pengurutan relevansi",
                    f"{'Diterapkan' if applied else 'Tidak diterapkan'} ({model})",
                )

        self._print()
        self._print("RINCIAN WAKTU")
        for key, label in _TIMING_LABELS.items():
            value = timings.get(key)
            if isinstance(value, (int, float)):
                self._print(f"  - {label:<38} {value:>7.2f} detik")

        total = time.perf_counter() - self.started
        if not isinstance(timings.get("total"), (int, float)):
            self._print(f"  - {'Total waktu chatbot':<38} {total:>7.2f} detik")

        self._line("=")


def current_terminal_report() -> TerminalReport | None:
    return _ACTIVE_REPORT.get()


def terminal_stage(title: str, purpose: str = ""):
    """A no-op stage when the chatbot report is disabled or not active."""
    from contextlib import nullcontext

    report = current_terminal_report()
    return report.stage(title, purpose) if report is not None else nullcontext()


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


def with_terminal_report(function: Callable) -> Callable:
    """Wrap one chatbot question in a single report; skip batch evaluation logs."""
    @wraps(function)
    def wrapped(self, question, *args, **kwargs):
        # evaluation berada pada argumen posisi ke-4 setelah self dan question.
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

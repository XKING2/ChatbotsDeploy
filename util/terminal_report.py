"""Readable, grouped terminal trace for one chatbot question."""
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
    "normalization": "Validasi dan normalisasi pertanyaan",
    "embedding": "Pembuatan query embedding",
    "probe": "Pencarian kandidat awal",
    "query_understanding": "Analisis semantic query",
    "semantic_retrieval": "Pencarian chunk sesuai scope",
    "reranking": "Local cross-encoder reranking",
    "retrieval_total": "Total proses retrieval",
    "format_context": "Penyusunan context JSON",
    "rate_limiter_wait": "Waktu tunggu antrean Gemini",
    "llm_generate": "Generasi jawaban Gemini",
    "total": "Total waktu pemrosesan chatbot",
}

_SCOPE_LABELS = {
    "specific": "Layanan atau topik tertentu",
    "global": "Pencarian lintas seluruh layanan",
    "hybrid": "Beberapa aspek informasi sekaligus",
    "multi_entity": "Membandingkan atau mencari beberapa layanan",
    "broad": "Pencarian umum tanpa Heading yang dipastikan",
    "unknown": "Belum dapat ditentukan",
}

_STATUS_LABELS = {
    "found": "BERHASIL - informasi ditemukan dan jawaban dibuat",
    "not_found": "SELESAI - tidak ada informasi yang cukup relevan",
    "out_of_domain": "SELESAI - pertanyaan di luar cakupan knowledge base",
    "embedding_failed": "GAGAL - query embedding tidak berhasil dibuat",
    "normalization_error": "GAGAL - pertanyaan tidak dapat dinormalisasi",
    "understanding_error": "GAGAL - pemahaman semantic query mengalami kendala",
    "search_error": "GAGAL - proses pencarian mengalami kendala",
    "context_empty": "SELESAI - context tidak berisi bukti yang dapat digunakan",
    "llm_unavailable": "SEBAGIAN - retrieval berhasil, tetapi layanan LLM gagal",
    "empty_query": "BUTUH INPUT - pertanyaan kosong",
    "empty_question": "BUTUH INPUT - pertanyaan kosong atau tidak valid",
    "unknown": "STATUS TIDAK DIKENAL",
}


def _env_enabled(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().casefold() not in {"0", "false", "no", "off", ""}


class TerminalReport:
    """Collect grouped stages, their outputs, statuses, and elapsed time."""

    def __init__(self, question: Any):
        self.question = str(question or "").strip()
        self.started = time.perf_counter()
        self.enabled = _env_enabled("CHATBOT_TERMINAL_REPORT", True)
        self.verbose = _env_enabled("CHATBOT_TERMINAL_VERBOSE", False)
        self._token = None
        self._step_number = 0
        self._section_number = 0
        self._current_section: dict[str, Any] | None = None
        self._stage_stack: list[dict[str, Any]] = []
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
            self._print("KANIM CHATBOT | LAPORAN ALUR PEMROSESAN")
            self._print(f"Waktu             : {timestamp}")
            self._print(f"Pertanyaan user   : {self._short(self.question, 400)}")
            self._line("=")
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> bool:
        if not self._finished:
            self.finish(error=exc_value if exc_type else None)
        if self._token is not None:
            _ACTIVE_REPORT.reset(self._token)
        return False

    @staticmethod
    def _short(value: Any, limit: int = 220) -> str:
        rendered = " ".join(str(value if value is not None else "-").split())
        if len(rendered) > limit:
            return rendered[: limit - 3] + "..."
        return rendered

    @staticmethod
    def _line(char: str = "-") -> None:
        print(char * 88, flush=True)

    @staticmethod
    def _print(message: str = "") -> None:
        print(message, flush=True)

    def _indent(self, extra: int = 0) -> str:
        depth = max(0, len(self._stage_stack) - 1) + max(0, extra)
        return "  " + ("  " * depth)

    def detail(self, label: str, value: Any) -> None:
        if not self.enabled or value is None or value == "":
            return
        rendered = self._short(value, 360)
        prefix = f"{self._indent(1)}{label:<28}: "
        available = max(20, 88 - len(prefix))
        wrapped = textwrap.wrap(rendered, width=available) or [""]
        self._print(prefix + wrapped[0])
        for line in wrapped[1:]:
            self._print(" " * len(prefix) + line)

    def note(self, message: str, level: str = "info") -> None:
        if not self.enabled:
            return
        labels = {"info": "INFO", "warning": "PERHATIAN", "error": "GAGAL"}
        label = labels.get(level, "INFO")
        self._print(f"{self._indent(1)}[{label}] {self._short(message, 360)}")
        target = self._stage_stack[-1] if self._stage_stack else self._current_section
        if target is not None:
            if level == "error":
                target["failed"] = True
            elif level == "warning":
                target["warnings"] = target.get("warnings", 0) + 1

    def debug(self, label: str, value: Any) -> None:
        if not self.enabled or not self.verbose or value is None:
            return
        self.detail(f"[DIAGNOSTIK] {label}", value)

    @staticmethod
    def _status_for(target: dict[str, Any]) -> str:
        if target.get("failed"):
            return "GAGAL"
        if target.get("warnings", 0):
            return "PERLU PERHATIAN"
        return "BERHASIL"

    def _close_section(self) -> None:
        section = self._current_section
        if not section or not self.enabled:
            self._current_section = None
            return
        elapsed = time.perf_counter() - section["started"]
        status = self._status_for(section)
        self._print()
        self._line("-")
        self._print(
            f"RINGKASAN BAGIAN {section['number']:02d} | "
            f"STATUS: {status} | JUMLAH PROSES: {section['steps']} | "
            f"DURASI: {elapsed:.2f} detik"
        )
        self._current_section = None

    def section(self, title: str, purpose: str = "") -> None:
        """Start a new top-level group and close the previous group."""
        if not self.enabled:
            return
        self._close_section()
        self._section_number += 1
        self._current_section = {
            "number": self._section_number,
            "title": title,
            "started": time.perf_counter(),
            "steps": 0,
            "failed": False,
            "warnings": 0,
        }
        self._print()
        self._line("=")
        self._print(f"BAGIAN {self._section_number:02d} | {title.upper()}")
        if purpose:
            wrapped = textwrap.wrap(self._short(purpose, 500), width=78) or [""]
            self._print(f"  Fokus: {wrapped[0]}")
            for line in wrapped[1:]:
                self._print(f"         {line}")
        self._line("=")

    def stage(
        self,
        title: str,
        purpose: str = "",
        component: str = "",
        *,
        group: bool = False,
    ):
        """Return a context manager that prints one named, timed sub-process.

        A group is a parent process whose child steps provide its detailed trace.
        Parent groups are not included in the numbered step count.
        """
        from contextlib import contextmanager

        @contextmanager
        def _stage():
            if not self.enabled:
                yield
                return

            number = None
            if not group:
                self._step_number += 1
                number = self._step_number
                if self._current_section is not None:
                    self._current_section["steps"] += 1

            started = time.perf_counter()
            state: dict[str, Any] = {
                "failed": False,
                "warnings": 0,
                "group": group,
            }
            indent = self._indent(1 if self._stage_stack else 0)
            self._print()
            if group:
                self._print(f"{indent}ALUR UTAMA | {title.upper()}")
            else:
                self._print(f"{indent}[LANGKAH {number:02d}] {title.upper()}")

            if component:
                label = "Fungsi utama      " if group else "Komponen / fungsi "
                self._print(f"{indent}{label}: {self._short(component, 240)}")
            if purpose:
                wrapped = textwrap.wrap(self._short(purpose, 360), width=78) or [""]
                self._print(f"{indent}Tujuan            : {wrapped[0]}")
                for line in wrapped[1:]:
                    self._print(f"{indent}                    {line}")

            self._stage_stack.append(state)
            try:
                yield
            except Exception as exc:
                state["failed"] = True
                elapsed = time.perf_counter() - started
                message = self._short(f"{type(exc).__name__}: {exc}", 240)
                result_label = "HASIL ALUR UTAMA" if group else "HASIL"
                self._print(f"{self._indent(1)}{result_label}: GAGAL - {message}")
                self._print(f"{self._indent(1)}DURASI: {elapsed:.2f} detik")
                raise
            else:
                elapsed = time.perf_counter() - started
                status = self._status_for(state)
                result_label = "HASIL ALUR UTAMA" if group else "HASIL"
                self._print(f"{self._indent(1)}{result_label}: {status}")
                self._print(f"{self._indent(1)}DURASI: {elapsed:.2f} detik")
            finally:
                self._stage_stack.pop()
                if self._stage_stack:
                    parent = self._stage_stack[-1]
                    if state.get("failed") or state.get("warnings"):
                        parent["warnings"] = parent.get("warnings", 0) + max(
                            1 if state.get("failed") else 0,
                            state.get("warnings", 0),
                        )
                elif self._current_section is not None:
                    if state.get("failed"):
                        self._current_section["failed"] = True
                    elif state.get("warnings"):
                        self._current_section["warnings"] += state["warnings"]

        return _stage()

    def finish(
        self,
        result: dict[str, Any] | None = None,
        error: Exception | None = None,
    ) -> None:
        if self._finished:
            return
        self._finished = True
        if not self.enabled:
            return

        self._close_section()
        result = result if isinstance(result, dict) else {}
        retrieval = result.get("retrieval") or {}
        if not isinstance(retrieval, dict):
            retrieval = {}
        timings = result.get("timings") or {}
        if not isinstance(timings, dict):
            timings = {}

        self._print()
        self._line("=")
        self._print("RINGKASAN AKHIR CHATBOT")
        if error is not None:
            final_status = f"GAGAL - {type(error).__name__}: {self._short(error, 220)}"
        else:
            raw_status = str(result.get("status") or "unknown")
            final_status = _STATUS_LABELS.get(raw_status, _STATUS_LABELS["unknown"])
            if raw_status == "found" and not result.get("found"):
                final_status = "SEBAGIAN - retrieval selesai tetapi jawaban tidak berhasil dibuat"
        self.detail("Status akhir", final_status)

        scope = result.get("query_scope") or retrieval.get("query_scope")
        if scope:
            self.detail("Cakupan pencarian", _SCOPE_LABELS.get(str(scope), str(scope)))

        headings = result.get("selected_headings") or []
        if headings:
            self.detail("Heading terpilih", ", ".join(str(x) for x in headings[:5]))

        chunks = [
            item for item in (retrieval.get("relevant_chunks") or [])
            if isinstance(item, dict) and item.get("type") == "chunk"
        ]
        self.detail("Chunk yang ditemukan", len(chunks))
        if result.get("llm_context_chunk_count") is not None:
            self.detail("Chunk yang dikirim ke LLM", result["llm_context_chunk_count"])

        best = retrieval.get("best_candidate") or {}
        if isinstance(best, dict) and best.get("type") == "chunk":
            source = " > ".join(
                str(best.get(key)).strip()
                for key in ("heading", "subheading")
                if best.get(key)
            )
            if source:
                self.detail("Bukti dengan peringkat tertinggi", source)

        rerank = retrieval.get("local_rerank_diagnostics") or {}
        if rerank:
            applied = bool(rerank.get("local_rerank_applied"))
            model = rerank.get("local_rerank_model") or "-"
            status = rerank.get("local_rerank_status") or "-"
            self.detail(
                "Hasil reranking",
                f"{'Diterapkan' if applied else 'Tidak diterapkan'} | {status} | {model}",
            )

        answer = result.get("answer")
        if isinstance(answer, str) and answer.strip():
            self.detail("Jawaban chatbot", self._short(answer, 280))

        self._print()
        self._print("RINCIAN DURASI PROSES")
        shown_total = False
        for key, label in _TIMING_LABELS.items():
            value = timings.get(key)
            if isinstance(value, (int, float)):
                self._print(f"  {label:<44} {value:>8.2f} detik")
                if key == "total":
                    shown_total = True

        if not shown_total:
            total = time.perf_counter() - self.started
            self._print(f"  {'Total waktu pemrosesan chatbot':<44} {total:>8.2f} detik")

        self._line("=")


def current_terminal_report() -> TerminalReport | None:
    return _ACTIVE_REPORT.get()


def terminal_section(title: str, purpose: str = "") -> None:
    report = current_terminal_report()
    if report is not None:
        report.section(title, purpose)


def terminal_stage(
    title: str,
    purpose: str = "",
    component: str = "",
    *,
    group: bool = False,
):
    """A no-op stage when no chatbot request is being reported."""
    from contextlib import nullcontext

    report = current_terminal_report()
    return (
        report.stage(title, purpose, component, group=group)
        if report is not None
        else nullcontext()
    )


def terminal_detail(label: str, value: Any) -> None:
    report = current_terminal_report()
    if report is not None:
        report.detail(label, value)


def terminal_note(
    message: str,
    level: str = "info",
    fallback_prefix: str = "[Chatbot]",
) -> None:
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

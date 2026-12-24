"""Small, dependency-free console reports for KanimChat Knowledge Base operations."""
from __future__ import annotations

import sys
import time
from datetime import datetime
from typing import Any, Mapping


class ConsoleReporter:
    """Print aligned, readable operation reports without third-party packages."""

    WIDTH = 88

    def __init__(self, title: str):
        self.title = str(title).strip().upper()
        self.started = time.perf_counter()

    @staticmethod
    def mark() -> float:
        return time.perf_counter()

    @staticmethod
    def _value(value: Any, limit: int = 220) -> str:
        if value is None:
            text = "-"
        elif isinstance(value, bool):
            text = "YA" if value else "TIDAK"
        elif isinstance(value, (dict, list, tuple, set)):
            text = str(value)
        else:
            text = str(value)
        text = " ".join(text.split())
        if len(text) > limit:
            return text[: limit - 3] + "..."
        return text

    def header(self, details: Mapping[str, Any] | None = None) -> None:
        line = "=" * self.WIDTH
        print("\n" + line, flush=True)
        print(f" KANIMCHAT | {self.title}", flush=True)
        print("-" * self.WIDTH, flush=True)
        for label, value in (details or {}).items():
            print(f" {str(label):<19}: {self._value(value)}", flush=True)
        print(line, flush=True)

    def note(self, message: str, *, indent: int = 6) -> None:
        prefix = " " * max(2, indent) + "- "
        print(prefix + self._value(message, self.WIDTH - len(prefix)), flush=True)

    def step(
        self,
        number: int,
        total: int,
        title: str,
        status: str = "OK",
        *,
        details: Mapping[str, Any] | None = None,
        started_at: float | None = None,
    ) -> None:
        duration = ""
        if started_at is not None:
            duration = f" | {time.perf_counter() - started_at:.2f}s"
        prefix = f" [{datetime.now().strftime('%H:%M:%S')}] [{number}/{total}]"
        label = str(title).upper()[:34]
        state = str(status).upper()[:12]
        print(f"{prefix} {label:<34} {state:<12}{duration}", flush=True)
        for key, value in (details or {}).items():
            print(f"      {str(key):<19}: {self._value(value)}", flush=True)

    def finish(self, message: str, *, details: Mapping[str, Any] | None = None) -> None:
        print("-" * self.WIDTH, flush=True)
        print(
            f" HASIL: {str(message).upper()} | TOTAL {time.perf_counter() - self.started:.2f}s",
            flush=True,
        )
        for key, value in (details or {}).items():
            print(f" {str(key):<19}: {self._value(value)}", flush=True)
        print("=" * self.WIDTH + "\n", flush=True)

    def fail(self, stage: str, error: BaseException, *, rolled_back: bool = False) -> None:
        print("-" * self.WIDTH, flush=True)
        print(f" HASIL: GAGAL PADA {str(stage).upper()}", flush=True)
        print(f" KESALAHAN           : {type(error).__name__}: {self._value(error, 500)}", flush=True)
        if rolled_back:
            print(" DATABASE            : TRANSAKSI DIBATALKAN / ROLLBACK", flush=True)
        print(f" TOTAL WAKTU         : {time.perf_counter() - self.started:.2f}s", flush=True)
        print("=" * self.WIDTH + "\n", flush=True)

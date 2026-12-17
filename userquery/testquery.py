"""Run a standalone query-embedding test with the chatbot's terminal report style.

Run from the project root in a real terminal:
    python -m userquery.testquery_terminal

Pass the question directly (no interactive prompt):
    python -m userquery.testquery_terminal --question "Apa itu VOA?"

Show the complete embedding vector (usually 3072 numbers):
    python -m userquery.testquery_terminal --full
"""
from __future__ import annotations

import argparse
import math
import os
import time
from typing import Any

# This standalone test should display a report even if the application was
# configured to suppress chatbot terminal reports in the local environment.
os.environ["CHATBOT_TERMINAL_REPORT"] = "1"

from userquery.query_embedding import create_query_embedding
from util.terminal_report import TerminalReport


class QueryEmbeddingReport(TerminalReport):
    """Use the shared report layout but print an embedding-specific summary."""

    def __init__(self, question: str):
        super().__init__(question)
        self.vector: list[float] | None = None
        self.failure_message: str | None = None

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
        self._print()
        self._line("=")
        self._print("RINGKASAN AKHIR QUERY EMBEDDING")

        if error is not None:
            status = f"GAGAL - {type(error).__name__}: {self._short(error, 220)}"
        elif self.vector is not None:
            status = "BERHASIL - query berhasil diubah menjadi vektor numerik"
        else:
            status = "GAGAL - query embedding tidak menghasilkan vektor"

        self.detail("Status akhir", status)
        if self.vector is not None:
            self.detail("Dimensi vektor", f"{len(self.vector)} angka")
            self.detail("Tipe data", "float")
            self.detail(
                "10 nilai pertama",
                ", ".join(f"{value:.8f}" for value in self.vector[:10]),
            )
            self.detail(
                "10 nilai terakhir",
                ", ".join(f"{value:.8f}" for value in self.vector[-10:]),
            )
            self.detail("Norma L2 vektor", f"{math.sqrt(sum(v * v for v in self.vector)):.8f}")
            self.detail("Nilai minimum", f"{min(self.vector):.8f}")
            self.detail("Nilai maksimum", f"{max(self.vector):.8f}")

        if self.failure_message:
            self.detail("Keterangan", self.failure_message)

        elapsed = time.perf_counter() - self.started
        self._print(f"Durasi total pengujian: {elapsed:.2f} detik")
        self._line("=")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Uji query embedding dan tampilkan prosesnya di terminal."
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="Tampilkan seluruh nilai vektor, bukan hanya cuplikan awal dan akhir.",
    )
    parser.add_argument(
        "--question",
        type=str,
        default=None,
        help="Pertanyaan yang akan diuji. Jika tidak diisi, program akan meminta input dari keyboard.",
    )
    return parser.parse_args()


def _show_full_vector(vector: list[float], columns: int = 8) -> None:
    print("\nNILAI VEKTOR LENGKAP", flush=True)
    print("-" * 88, flush=True)
    for start in range(0, len(vector), columns):
        values = vector[start : start + columns]
        formatted = "  ".join(f"{value: .8f}" for value in values)
        end = start + len(values) - 1
        print(f"[{start:04d}-{end:04d}] {formatted}", flush=True)
    print("-" * 88, flush=True)


def _read_question(args: argparse.Namespace) -> str:
    """Read a question from --question or interactively from the terminal."""
    if args.question is not None:
        question = args.question.strip()
        print(f"Pertanyaan yang diuji: {question}", flush=True)
        return question

    print("\nMasukkan pertanyaan yang ingin dibuat embedding.", flush=True)
    print("Ketik pertanyaan, kemudian tekan ENTER untuk memulai proses.", flush=True)
    try:
        return input("Pertanyaan > ").strip()
    except EOFError:
        print(
            "\nInput keyboard tidak tersedia pada jendela ini. "
            "Jalankan perintah dari Terminal (bukan Output/Code Runner), "
            "atau gunakan parameter --question.",
            flush=True,
        )
        return ""


def main() -> int:
    args = _parse_args()
    question = _read_question(args)

    if not question:
        print("Pertanyaan kosong atau input tidak diterima. Pengujian dihentikan.", flush=True)
        return 1

    report = QueryEmbeddingReport(question)
    try:
        with report:
            report.section(
                "UJI QUERY EMBEDDING",
                "Menelusuri proses normalisasi query, persiapan prefix, pengambilan vector dari cache atau Gemini Embedding API, dan pemeriksaan hasil vector.",
            )
            report.detail("Pertanyaan yang diuji", question)

            with report.stage(
                "Menjalankan proses query embedding",
                "Menjalankan fungsi query embedding yang sama dengan fungsi yang dipakai RetrievalPipeline. Tahap internalnya akan tercatat sebagai langkah tersendiri.",
                component="userquery.query_embedding.create_query_embedding()",
                group=True,
            ):
                raw_vector = create_query_embedding(question)

                if raw_vector is None:
                    report.failure_message = (
                        "create_query_embedding() mengembalikan None. "
                        "Periksa status API key, kuota, route embedding, atau pesan error di atas."
                    )
                    report.note(report.failure_message, level="error")
                else:
                    try:
                        vector = [float(value) for value in raw_vector]
                    except (TypeError, ValueError) as exc:
                        report.failure_message = (
                            f"Format hasil embedding tidak dapat dibaca: {type(exc).__name__}: {exc}"
                        )
                        report.note(report.failure_message, level="error")
                    else:
                        if not vector or not all(math.isfinite(value) for value in vector):
                            report.failure_message = "Vektor kosong atau mengandung nilai non-finite."
                            report.note(report.failure_message, level="error")
                        else:
                            report.vector = vector
                            report.detail("Status hasil embedding", "Vektor valid diterima")
                            report.detail("Jumlah dimensi", len(vector))
                            report.detail(
                                "10 nilai pertama",
                                ", ".join(f"{value:.8f}" for value in vector[:10]),
                            )
                            report.detail(
                                "Norma L2",
                                f"{math.sqrt(sum(value * value for value in vector)):.8f}",
                            )
                            if args.full:
                                _show_full_vector(vector)
    except KeyboardInterrupt:
        print("\nPengujian dibatalkan oleh pengguna.")
        return 130

    return 0 if report.vector is not None else 1


if __name__ == "__main__":
    raise SystemExit(main())

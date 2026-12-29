"""Semantic domain relevance gate using cached multilingual embedding prototypes.

The gate is deliberately separate from Heading ranking. A nearest Heading is
not proof that a question belongs to the immigration domain.
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
import threading
from typing import Callable, Iterable, Optional

import numpy as np


DOMAIN_REFERENCES = {
    "in_domain": {
        "id_immigration_services": (
            "Informasi layanan keimigrasian Indonesia, termasuk layanan paspor, visa, "
            "izin tinggal, KITAS, KITAP, Visa on Arrival, perpanjangan izin tinggal, "
            "persyaratan, prosedur, biaya, dan pelayanan pada kantor imigrasi."
        ),
        "id_passport_services": (
            "Pengurusan dokumen perjalanan Republik Indonesia: permohonan paspor baru, "
            "penggantian paspor hilang atau rusak, perubahan data paspor, paspor elektronik, "
            "serta penggunaan aplikasi M-Paspor."
        ),
        "id_visa_stay_permits": (
            "Ketentuan visa dan izin tinggal warga negara asing di Indonesia, meliputi "
            "visa kunjungan, Visa on Arrival, e-VOA, VITAS, ITAS atau KITAS, ITAP atau KITAP, "
            "izin masuk kembali, dan perpanjangan izin tinggal."
        ),
        "id_service_information": (
            "Pertanyaan tentang persyaratan dokumen, tata cara permohonan, alur pelayanan, "
            "jangka waktu, biaya resmi, dasar hukum, dan produk pelayanan keimigrasian."
        ),
        "en_immigration_services": (
            "Indonesian immigration services and procedures, including passport applications "
            "and replacement, visas, visitor permits, limited stay permits, permanent stay "
            "permits, immigration documents, application requirements, fees and processing."
        ),
        "ja_immigration_services": (
            "インドネシアの入国管理サービス、パスポートの申請や再発行、ビザ、滞在許可、"
            "KITAS、KITAP、申請条件、必要書類、手続き、料金に関する情報。"
        ),
        "zh_immigration_services": (
            "印度尼西亚移民服务，包括护照申请和补发、签证、居留许可、KITAS、KITAP、"
            "申请条件、所需文件、办理流程和官方费用。"
        ),
        "ru_immigration_services": (
            "Иммиграционные услуги Индонезии: оформление и замена паспорта, визы, "
            "разрешения на пребывание KITAS и KITAP, требования к документам, процедуры и сборы."
        ),
    },
    "out_of_domain": {
        "id_computer_hardware": (
            "Perbaikan komputer dan laptop, motherboard rusak, komponen perangkat keras, "
            "prosesor, RAM, kartu grafis, sumber daya komputer, diagnosis kerusakan elektronik."
        ),
        "en_computer_hardware": (
            "Computer hardware troubleshooting and repair, fixing a damaged laptop motherboard, "
            "diagnosing electronic components, processors, memory and circuit boards."
        ),
        "id_software_network": (
            "Pemrograman aplikasi, pengembangan perangkat lunak, instalasi sistem operasi, "
            "konfigurasi jaringan komputer, server, basis data, dan debugging source code."
        ),
        "id_medical": (
            "Penyakit, gejala kesehatan, diagnosis medis, obat, tindakan dokter, perawatan pasien, "
            "konsultasi rumah sakit dan kesehatan tubuh."
        ),
        "id_automotive": (
            "Perbaikan kendaraan bermotor, mesin mobil, sepeda motor, rem, transmisi, aki, "
            "servis bengkel dan masalah kendaraan."
        ),
        "id_cooking": (
            "Resep masakan, bahan makanan, cara memasak, membuat kue, bumbu dapur, "
            "nutrisi makanan dan teknik mengolah hidangan."
        ),
        "id_finance_education": (
            "Perbankan, investasi, pajak, akuntansi, pinjaman, pendidikan sekolah, "
            "tugas akademik, beasiswa dan administrasi kampus."
        ),
        "en_general_technology": (
            "Technology support unrelated to immigration, computer programming, software "
            "development, consumer electronics, networking and hardware maintenance."
        ),
        "ja_computer_hardware": (
            "コンピューターやノートパソコンの修理、マザーボードの故障、メモリやプロセッサー、"
            "電子部品の診断、パソコンのハードウェアに関する技術サポート。"
        ),
        "zh_computer_hardware": (
            "电脑和笔记本维修、主板故障、内存、处理器、电子元件诊断以及计算机硬件技术支持。"
        ),
        "ru_computer_hardware": (
            "Ремонт компьютеров и ноутбуков, неисправности материнской платы, диагностика памяти, "
            "процессора и электронных компонентов."
        ),
        "ja_software_network": (
            "アプリケーション開発、プログラミング、ソフトウェアの不具合、オペレーティングシステム、"
            "コンピューターネットワークやサーバーの設定。"
        ),
        "zh_software_network": (
            "应用程序开发、编程、软件故障、操作系统安装、计算机网络配置、服务器和数据库调试。"
        ),
        "ru_software_network": (
            "Разработка приложений, программирование, устранение ошибок программного обеспечения, "
            "установка операционных систем, настройка компьютерных сетей и серверов."
        ),
        "ja_medical": (
            "病気、症状、健康状態、医学的診断、薬、医師による治療、患者のケアや病院での診療。"
        ),
        "zh_medical": (
            "疾病、症状、健康状况、医学诊断、药物、医生治疗、患者护理和医院医疗服务。"
        ),
        "ru_medical": (
            "Заболевания, симптомы, состояние здоровья, медицинская диагностика, лекарства, "
            "лечение у врача и уход за пациентами."
        ),
        "ja_automotive": (
            "自動車やオートバイの修理、エンジン、ブレーキ、トランスミッション、バッテリー、整備工場。"
        ),
        "zh_automotive": (
            "汽车和摩托车维修、发动机、刹车、变速箱、电池以及车辆保养服务。"
        ),
        "ru_automotive": (
            "Ремонт автомобилей и мотоциклов, двигателей, тормозов, трансмиссий, аккумуляторов и обслуживание в мастерской."
        ),
    },
}

_CACHE_FORMAT_VERSION = 2
_PROCESS_CACHE: dict[str, dict[str, list[float]]] = {}
_PROCESS_CACHE_LOCK = threading.RLock()


def _default_cache_path() -> Optional[str]:
    try:
        from config import DATA_DIR
        return os.path.join(DATA_DIR, ".cache", "retrieval_domain_vectors.json")
    except Exception:
        return None


def _embedding_signature(embedding_fn) -> str:
    parts = [
        getattr(embedding_fn, "__module__", "unknown"),
        getattr(embedding_fn, "__qualname__", getattr(embedding_fn, "__name__", "unknown")),
    ]
    try:
        import config
        parts.extend([
            str(getattr(config, "EMBEDDING_MODEL_1", "")),
            str(getattr(config, "EMBEDDING_MODEL_2", "")),
            str(getattr(config, "RETRIEVAL_EMBEDDING_MODEL", "")),
            str(getattr(config, "RETRIEVAL_EMBEDDING_TASK_TYPE", "")),
        ])
    except Exception:
        pass
    return "|".join(parts)


def _fingerprint(references: dict[str, str]) -> str:
    payload = json.dumps(references, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _as_vector(value) -> list[float]:
    vector = np.asarray(value, dtype=np.float32).reshape(-1)
    if vector.size == 0 or not np.isfinite(vector).all():
        raise ValueError("Domain reference embedding kosong atau tidak valid.")
    return [float(item) for item in vector]


def _read_threshold(name: str, default: float, *, minimum: float = -1.0, maximum: float = 1.0) -> float:
    raw = os.getenv(name, str(default)).strip()
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"{name} harus berupa angka antara {minimum} dan {maximum}.") from exc
    if not np.isfinite(value) or not minimum <= value <= maximum:
        raise ValueError(f"{name} harus berupa angka finite antara {minimum} dan {maximum}.")
    return value


class SemanticDomainGate:
    """Compare a query with positive immigration and negative non-immigration prototypes."""

    def __init__(
        self,
        embedding_fn: Callable[[str], Optional[Iterable[float]]],
        *,
        min_domain_similarity: float | None = None,
        min_out_domain_similarity: float | None = None,
        min_margin: float | None = None,
        cache_path: str | None = None,
    ):
        if not callable(embedding_fn):
            raise TypeError("embedding_fn harus callable.")
        self.embedding_fn = embedding_fn
        self.min_domain_similarity = (
            _read_threshold("RETRIEVAL_MIN_DOMAIN_SCORE", 0.55)
            if min_domain_similarity is None else float(min_domain_similarity)
        )
        self.min_out_domain_similarity = (
            _read_threshold("RETRIEVAL_MIN_OOD_SCORE", 0.55)
            if min_out_domain_similarity is None else float(min_out_domain_similarity)
        )
        self.min_margin = (
            _read_threshold("RETRIEVAL_DOMAIN_MIN_MARGIN", 0.03, minimum=0.0, maximum=2.0)
            if min_margin is None else float(min_margin)
        )
        for name, value in (
            ("min_domain_similarity", self.min_domain_similarity),
            ("min_out_domain_similarity", self.min_out_domain_similarity),
        ):
            if not np.isfinite(value) or not -1.0 <= value <= 1.0:
                raise ValueError(f"{name} harus berupa angka finite antara -1 dan 1.")
        if not np.isfinite(self.min_margin) or not 0.0 <= self.min_margin <= 2.0:
            raise ValueError("min_margin harus berupa angka finite antara 0 dan 2.")

        self.references = {
            **{f"IN::{key}": value for key, value in DOMAIN_REFERENCES["in_domain"].items()},
            **{f"OOD::{key}": value for key, value in DOMAIN_REFERENCES["out_of_domain"].items()},
        }
        self.cache_path = cache_path if cache_path is not None else _default_cache_path()
        self.embedding_signature = _embedding_signature(embedding_fn)
        self.cache_key = hashlib.sha256(
            (
                f"{self.embedding_signature}|{_fingerprint(self.references)}|"
                f"v{_CACHE_FORMAT_VERSION}"
            ).encode("utf-8")
        ).hexdigest()
        self._vectors: dict[str, list[float]] | None = None
        self.cache_diagnostics = {"status": "not_loaded", "path": self.cache_path}

    @staticmethod
    def cosine_similarity(left, right) -> float | None:
        if left is None or right is None:
            return None
        try:
            a = np.asarray(left, dtype=np.float32).reshape(-1)
            b = np.asarray(right, dtype=np.float32).reshape(-1)
        except (TypeError, ValueError):
            return None
        if a.size == 0 or a.size != b.size:
            return None
        denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
        if denominator == 0.0:
            return None
        return float(np.dot(a, b) / denominator)

    def _read_cache(self):
        if not self.cache_path or not os.path.isfile(self.cache_path):
            return None
        try:
            with open(self.cache_path, "r", encoding="utf-8") as handle:
                payload = json.load(handle)
            if payload.get("format_version") != _CACHE_FORMAT_VERSION:
                return None
            if payload.get("cache_key") != self.cache_key:
                return None
            vectors = payload.get("vectors") or {}
            if set(vectors) != set(self.references):
                return None
            checked = {key: _as_vector(value) for key, value in vectors.items()}
            if len({len(value) for value in checked.values()}) != 1:
                return None
            return checked
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            return None

    def _write_cache(self, vectors):
        if not self.cache_path:
            return
        directory = os.path.dirname(self.cache_path) or "."
        os.makedirs(directory, exist_ok=True)
        fd, temp_path = tempfile.mkstemp(prefix="domain_vectors_", suffix=".tmp", dir=directory)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump({
                    "format_version": _CACHE_FORMAT_VERSION,
                    "cache_key": self.cache_key,
                    "vectors": vectors,
                }, handle, ensure_ascii=False)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temp_path, self.cache_path)
        finally:
            if os.path.exists(temp_path):
                os.remove(temp_path)

    def _get_vectors(self):
        if self._vectors is not None:
            return self._vectors
        with _PROCESS_CACHE_LOCK:
            cached = _PROCESS_CACHE.get(self.cache_key)
            if cached is not None:
                self._vectors = cached
                self.cache_diagnostics["status"] = "process_memory_hit"
                return cached

            disk = self._read_cache()
            if disk is not None:
                self._vectors = disk
                _PROCESS_CACHE[self.cache_key] = disk
                self.cache_diagnostics["status"] = "disk_cache_hit"
                return disk

            vectors = {}
            for key, text in self.references.items():
                vector = self.embedding_fn(text)
                if vector is None:
                    raise RuntimeError(f"Gagal membuat domain reference embedding: {key}")
                vectors[key] = _as_vector(vector)
            if len({len(value) for value in vectors.values()}) != 1:
                raise RuntimeError("Dimensi domain reference embedding tidak konsisten.")

            self._vectors = vectors
            _PROCESS_CACHE[self.cache_key] = vectors
            self._write_cache(vectors)
            self.cache_diagnostics["status"] = "created_and_saved" if self.cache_path else "created_memory_only"
            self.cache_diagnostics["reference_count"] = len(vectors)
            self.cache_diagnostics["dimension"] = len(next(iter(vectors.values())))
            return vectors

    def classify(self, query_embedding) -> dict:
        if query_embedding is None:
            raise ValueError("query_embedding tidak boleh None.")
        vectors = self._get_vectors()
        scores = {
            key: self.cosine_similarity(query_embedding, vector)
            for key, vector in vectors.items()
        }
        in_scores = {
            key.removeprefix("IN::"): score
            for key, score in scores.items()
            if key.startswith("IN::") and score is not None
        }
        ood_scores = {
            key.removeprefix("OOD::"): score
            for key, score in scores.items()
            if key.startswith("OOD::") and score is not None
        }
        if not in_scores or not ood_scores:
            raise RuntimeError("Domain reference tidak lengkap.")

        best_in_name, best_in_score = max(in_scores.items(), key=lambda row: row[1])
        best_ood_name, best_ood_score = max(ood_scores.items(), key=lambda row: row[1])
        margin = float(best_in_score - best_ood_score)

        if (
            best_in_score >= self.min_domain_similarity
            and margin >= self.min_margin
        ):
            status = "IN_DOMAIN"
        elif (
            best_ood_score >= self.min_out_domain_similarity
            and margin <= -self.min_margin
        ):
            status = "OUT_OF_DOMAIN"
        else:
            status = "UNCERTAIN"

        return {
            "status": status,
            "domain_score": float(best_in_score),
            "out_domain_score": float(best_ood_score),
            "domain_margin": margin,
            "matched_domain_reference": best_in_name,
            "matched_out_domain_reference": best_ood_name,
            "min_domain_similarity": self.min_domain_similarity,
            "min_out_domain_similarity": self.min_out_domain_similarity,
            "min_margin": self.min_margin,
            "cache": dict(self.cache_diagnostics),
        }


__all__ = ["DOMAIN_REFERENCES", "SemanticDomainGate"]

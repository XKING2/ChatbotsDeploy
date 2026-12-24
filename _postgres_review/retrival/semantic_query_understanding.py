"""Semantic intent, entity, and facet matching with reusable intent vectors.

No keyword-marker routing is used here. The intent is selected by cosine
similarity against multilingual reference embeddings. Entity/facet vectors are
read from the heading collection at initialization.
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
import threading
from typing import Callable, Dict, Iterable, Optional

import numpy as np

from util.terminal_report import terminal_debug, terminal_detail, terminal_stage


_INTENT_LABELS = {
    "specific": "Meminta informasi tentang satu layanan/topik",
    "global": "Meminta informasi umum lintas layanan",
    "multi_entity": "Meminta perbandingan atau beberapa layanan",
    "hybrid": "Meminta beberapa aspek dari satu layanan",
    "uncertain": "Maksud pertanyaan belum dapat dipastikan",
}

_SCOPE_LABELS = {
    "specific": "Fokus pada satu Heading/layanan",
    "global": "Menelusuri seluruh layanan",
    "multi_entity": "Menelusuri beberapa Heading/layanan",
    "hybrid": "Menelusuri beberapa aspek informasi",
    "broad": "Pencarian luas karena Heading spesifik belum terkonfirmasi",
}

_REASON_LABELS = {
    "no_heading_candidates": "Tidak ada kandidat Heading yang ditemukan dari indeks semantic.",
    "multi_entity_intent_confirmed": "Intent perbandingan jelas dan lebih dari satu Heading berhasil dikonfirmasi.",
    "global_intent_no_dominant_service": "Pertanyaan bersifat umum; tidak ada satu layanan yang lebih dominan.",
    "service_confirmed_by_thresholds": "Heading melewati threshold absolut dan didukung kanal semantic lain.",
    "no_confirmed_service": "Belum ada layanan yang cukup kuat untuk dipilih secara spesifik.",
}


DEFAULT_INTENT_REFERENCES = {
    "specific": (
        "A user asks for one particular piece of information about one named or "
        "clearly identifiable immigration service. This includes asking what a "
        "service is, its meaning, purpose, eligibility, requirements, documents, "
        "procedure, duration, or fee. Indonesian examples: Apa itu Golden Visa? "
        "Apa pengertian layanan ini? Apa persyaratan perpanjangan VoA? Berapa "
        "biaya perpanjangan ITAS? English: What is this immigration service? "
        "What documents are required for this service? Japanese: このサービスとは何ですか。 "
        "Chinese: 这项服务是什么？ Russian: Что представляет собой эта услуга?"
    ),
    "global": (
        "A user asks for a broad overview, a catalogue, a list, or information "
        "covering immigration services in general, without focusing on just one "
        "named service. Indonesian: Apa saja layanan yang tersedia di kantor "
        "imigrasi? Sebutkan berbagai layanan keimigrasian. English: What "
        "immigration services are available? Give an overview of the services. "
        "Japanese: 利用できる入国管理サービスには何がありますか。 "
        "Chinese: 移民局提供哪些服务？ Russian: Какие иммиграционные услуги доступны?"
    ),
    "multi_entity": (
        "A user asks about two or more different immigration services together, "
        "compares them, contrasts them, or asks for their differences. Indonesian: "
        "Bandingkan layanan VOA dan ITAS. Apa perbedaan KITAP dan ITAS? English: "
        "Compare two immigration services. What are the differences between "
        "VOA and ITAS? Japanese: 二つの入国管理サービスを比較してください。 "
        "Chinese: 比较两种移民服务有什么区别？ Russian: Сравните две иммиграционные услуги."
    ),
    "hybrid": (
        "A user asks for two or more different information aspects about one "
        "immigration service in the same question. Examples are cost and "
        "procedure, requirements and duration, or documents and fees for the "
        "same service. Indonesian: Berapa biaya dan bagaimana prosedurnya untuk "
        "perpanjangan ITAS? Apa syarat dan berapa lama proses layanan ini? "
        "English: Explain the fee and procedure for one service. Japanese: "
        "一つのサービスの費用と手順を教えてください。 "
        "Chinese: 这项服务的费用和办理流程是什么？ "
        "Russian: Каковы стоимость и порядок оформления одной услуги?"
    ),
}

_CACHE_FORMAT_VERSION = 2
_PROCESS_CACHE: dict[str, dict[str, list[float]]] = {}
_PROCESS_CACHE_LOCK = threading.RLock()


def _default_cache_path() -> Optional[str]:
    """Persistent cache path for the project's real embedding provider."""
    try:
        from config import DATA_DIR
        return os.path.join(DATA_DIR, ".cache", "retrieval_v2_intent_vectors.json")
    except Exception:
        return None


def _embedding_model_signature(embedding_fn) -> str:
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


def _references_fingerprint(references: Dict[str, str]) -> str:
    payload = json.dumps(references, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _as_vector(value) -> list[float]:
    vector = np.asarray(value, dtype=np.float32).reshape(-1)
    if vector.size == 0 or not np.all(np.isfinite(vector)):
        raise ValueError("Embedding referensi kosong atau mengandung nilai tidak valid.")
    return [float(x) for x in vector]


class SemanticQueryUnderstanding:
    def __init__(
        self,
        heading_collection,
        embedding_fn: Optional[Callable[[str], Optional[Iterable[float]]]] = None,
        intent_references: Optional[Dict[str, str]] = None,
        intent_min_similarity: float = 0.55,
        intent_min_margin: float = 0.01,
        entity_min_similarity: Optional[float] = None,
        facet_min_similarity: Optional[float] = None,
        chunk_min_similarity: Optional[float] = None,
        max_entities: int = 3,
        max_facets: int = 4,
        intent_cache_path: Optional[str] = None,
        rrf_k: int = 10,
        agree_rank: int = 3,
        agree_channels: int = 2,
        dominance_gap: Optional[float] = None,
        domain_heading_margin: Optional[float] = None,
    ):
        if embedding_fn is None:
            from userquery.query_embedding import create_query_embedding
            embedding_fn = create_query_embedding

        # RetrievalPipeline passes its resolved provider explicitly. Detect that
        # provider by its import identity so the default project path still gets
        # the persistent disk cache.
        use_default_embedding = (
            getattr(embedding_fn, "__module__", "") == "userquery.query_embedding"
            and getattr(embedding_fn, "__name__", "") == "create_query_embedding"
        )

        self.heading_collection = heading_collection
        self.embedding_fn = embedding_fn
        self.intent_references = intent_references or DEFAULT_INTENT_REFERENCES
        self.intent_min_similarity = float(intent_min_similarity)
        self.intent_min_margin = float(intent_min_margin)

        # Absolute score thresholds are applied before rank fusion. A rank of #1
        # must not make a weak semantic match look like positive evidence.
        if entity_min_similarity is None:
            entity_min_similarity = os.getenv("RETRIEVAL_MIN_HEADING_SCORE", "0.70")
        if facet_min_similarity is None:
            facet_min_similarity = os.getenv("RETRIEVAL_MIN_SUBHEADING_SCORE", "0.70")
        self.entity_min_similarity = float(entity_min_similarity)
        self.alias_min_similarity = float(
            os.getenv("RETRIEVAL_MIN_ALIAS_SCORE", str(self.entity_min_similarity))
        )
        self.facet_min_similarity = float(facet_min_similarity)
        if chunk_min_similarity is None:
            chunk_min_similarity = os.getenv("RETRIEVAL_MIN_CHUNK_SCORE", "0.70")
        self.chunk_min_similarity = float(chunk_min_similarity)
        for name, value in (
            ("RETRIEVAL_MIN_HEADING_SCORE", self.entity_min_similarity),
            ("RETRIEVAL_MIN_ALIAS_SCORE", self.alias_min_similarity),
            ("RETRIEVAL_MIN_SUBHEADING_SCORE", self.facet_min_similarity),
            ("RETRIEVAL_MIN_CHUNK_SCORE", self.chunk_min_similarity),
        ):
            if not np.isfinite(value) or not -1.0 <= value <= 1.0:
                raise ValueError(f"{name} harus berupa angka finite antara -1 dan 1.")

        self.max_entities = max(1, int(max_entities))
        self.max_facets = max(1, int(max_facets))
        self.rrf_k = max(1, int(rrf_k))
        self.agree_rank = max(1, int(agree_rank))
        self.agree_channels = max(1, int(agree_channels))

        # One margin is used consistently for the final Heading decision.
        if domain_heading_margin is None and dominance_gap is not None:
            domain_heading_margin = float(dominance_gap)
        if domain_heading_margin is None:
            raw_margin = os.getenv("RETRIEVAL_MIN_HEADING_MARGIN", "0.02").strip()
            try:
                domain_heading_margin = float(raw_margin)
            except ValueError as exc:
                raise ValueError(
                    "RETRIEVAL_MIN_HEADING_MARGIN harus berupa angka antara 0 dan 2."
                ) from exc
        domain_heading_margin = float(domain_heading_margin)
        if not np.isfinite(domain_heading_margin) or not 0.0 <= domain_heading_margin <= 2.0:
            raise ValueError(
                "domain_heading_margin harus berupa angka finite antara 0 dan 2."
            )
        self.domain_heading_margin = domain_heading_margin
        # Backward-compatible attribute; both names now refer to the same gate.
        self.dominance_gap = domain_heading_margin

        # Use disk cache only for the project's configured provider by default.
        # Tests/custom embedders can explicitly pass intent_cache_path.
        self.intent_cache_path = intent_cache_path
        if self.intent_cache_path is None and use_default_embedding:
            self.intent_cache_path = _default_cache_path()

        model_signature = _embedding_model_signature(embedding_fn)
        refs_hash = _references_fingerprint(self.intent_references)
        self._cache_key = hashlib.sha256(
            f"{model_signature}|{refs_hash}|v{_CACHE_FORMAT_VERSION}".encode("utf-8")
        ).hexdigest()
        self._intent_vectors = None
        self.cache_diagnostics = {
            "status": "not_loaded",
            "path": self.intent_cache_path,
            "embedding_model_signature": model_signature,
        }
        self._records = self._load_heading_records()

    @staticmethod
    def cosine_similarity(left, right) -> Optional[float]:
        if left is None or right is None:
            return None
        try:
            a = np.asarray(left, dtype=np.float32).reshape(-1)
            b = np.asarray(right, dtype=np.float32).reshape(-1)
        except (TypeError, ValueError):
            return None
        if a.size == 0 or a.size != b.size:
            return None
        an = float(np.linalg.norm(a))
        bn = float(np.linalg.norm(b))
        if an == 0.0 or bn == 0.0:
            return None
        return float(np.dot(a, b) / (an * bn))

    def _load_heading_records(self) -> dict:
        data = self.heading_collection.get(
            include=["documents", "metadatas", "embeddings"]
        )
        records = {"entity": [], "facet": []}
        heading_catalog = []
        ids = data.get("ids") or []
        docs = data.get("documents") or []
        metadatas = data.get("metadatas") or []
        embeddings = data.get("embeddings")
        embeddings = [] if embeddings is None else embeddings

        heading_names = {}
        for record_id, document, metadata in zip(ids, docs, metadatas):
            metadata = metadata or {}
            if metadata.get("type") == "heading":
                heading_id = str(metadata.get("heading_id") or record_id)
                heading_name = str(metadata.get("heading") or document or heading_id)
                heading_names[heading_id] = heading_name
                heading_catalog.append({
                    "heading_id": heading_id,
                    "heading": heading_name,
                })

        # Stable de-duplication in case a malformed index repeats a heading id.
        unique_catalog = {}
        for item in heading_catalog:
            unique_catalog.setdefault(item["heading_id"], item)

        for index, (record_id, document, metadata) in enumerate(zip(ids, docs, metadatas)):
            metadata = metadata or {}
            vector = embeddings[index] if index < len(embeddings) else None
            if vector is None:
                continue

            record_type = metadata.get("type")
            heading_id = str(metadata.get("heading_id") or "")
            if record_type in {"heading", "alias"} and heading_id:
                records["entity"].append({
                    "record_id": str(record_id),
                    "heading_id": heading_id,
                    "name": heading_names.get(
                        heading_id,
                        str(metadata.get("heading") or document or heading_id),
                    ),
                    "matched_text": str(document or ""),
                    "record_type": record_type,
                    "embedding": vector,
                })
            elif record_type == "subheading" and heading_id:
                records["facet"].append({
                    "record_id": str(record_id),
                    "heading_id": heading_id,
                    "subheading_id": str(metadata.get("subheading_id") or record_id),
                    "name": str(metadata.get("subheading") or document or ""),
                    "embedding": vector,
                })

        records["heading_catalog"] = list(unique_catalog.values())
        return records

    def refresh_records(self) -> dict:
        """Reload Heading/Subheading/Alias vectors after the SQLite KB changes."""
        self._records = self._load_heading_records()
        return self._records

    def get_heading_catalog(self) -> list[dict]:
        """Return unique top-level headings indexed in SQLite Knowledge Base."""
        return [dict(item) for item in self._records.get("heading_catalog", [])]

    def _read_disk_cache(self):
        path = self.intent_cache_path
        if not path or not os.path.isfile(path):
            return None
        try:
            with open(path, "r", encoding="utf-8") as handle:
                payload = json.load(handle)
            if payload.get("format_version") != _CACHE_FORMAT_VERSION:
                return None
            if payload.get("cache_key") != self._cache_key:
                return None
            vectors = payload.get("vectors") or {}
            if set(vectors) != set(self.intent_references):
                return None
            checked = {name: _as_vector(vector) for name, vector in vectors.items()}
            dimensions = {len(vector) for vector in checked.values()}
            if len(dimensions) != 1:
                return None
            return checked
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            return None

    def _write_disk_cache(self, vectors):
        path = self.intent_cache_path
        if not path:
            return
        directory = os.path.dirname(path) or "."
        os.makedirs(directory, exist_ok=True)
        payload = {
            "format_version": _CACHE_FORMAT_VERSION,
            "cache_key": self._cache_key,
            "vectors": vectors,
        }
        fd, temp_path = tempfile.mkstemp(prefix="intent_vectors_", suffix=".tmp", dir=directory)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, ensure_ascii=False)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temp_path, path)
        finally:
            if os.path.exists(temp_path):
                os.remove(temp_path)

    def _get_intent_vectors(self):
        if self._intent_vectors is not None:
            return self._intent_vectors

        with _PROCESS_CACHE_LOCK:
            cached = _PROCESS_CACHE.get(self._cache_key)
            if cached is not None:
                self._intent_vectors = cached
                self.cache_diagnostics["status"] = "process_memory_hit"
                return self._intent_vectors

            disk_vectors = self._read_disk_cache()
            if disk_vectors is not None:
                self._intent_vectors = disk_vectors
                _PROCESS_CACHE[self._cache_key] = disk_vectors
                self.cache_diagnostics["status"] = "disk_cache_hit"
                return self._intent_vectors

            vectors = {}
            for intent, reference_text in self.intent_references.items():
                raw_vector = self.embedding_fn(reference_text)
                if raw_vector is None:
                    raise RuntimeError(
                        f"Gagal membuat embedding referensi intent '{intent}'."
                    )
                vectors[intent] = _as_vector(raw_vector)

            dimensions = {len(vector) for vector in vectors.values()}
            if len(dimensions) != 1:
                raise RuntimeError(
                    f"Dimensi embedding referensi tidak konsisten: {sorted(dimensions)}"
                )

            self._intent_vectors = vectors
            _PROCESS_CACHE[self._cache_key] = vectors
            self._write_disk_cache(vectors)
            self.cache_diagnostics["status"] = "created_and_saved" if self.intent_cache_path else "created_memory_only"
            self.cache_diagnostics["vector_count"] = len(vectors)
            self.cache_diagnostics["dimension"] = next(iter(dimensions))
            return self._intent_vectors

    def _classify_intent(self, query_embedding):
        vectors = self._get_intent_vectors()
        scores = {
            intent: self.cosine_similarity(query_embedding, vector)
            for intent, vector in vectors.items()
        }
        valid = {key: value for key, value in scores.items() if value is not None}
        if not valid:
            raise RuntimeError("Tidak ada skor semantic intent yang valid.")

        ordered = sorted(valid.items(), key=lambda item: item[1], reverse=True)
        best_intent, best_score = ordered[0]
        second_score = ordered[1][1] if len(ordered) > 1 else None
        margin = best_score - second_score if second_score is not None else None

        reasons = []
        if best_score < self.intent_min_similarity:
            reasons.append("low_similarity")
        if margin is not None and margin < self.intent_min_margin:
            reasons.append("low_margin")

        uncertain = bool(reasons)
        return {
            "intent": "uncertain" if uncertain else best_intent,
            "predicted_intent": best_intent,
            "uncertain": uncertain,
            "uncertainty_reasons": reasons,
            "scores": scores,
            "similarity": best_score,
            "margin": margin,
        }

    def _match_entities(self, query_embedding, limit):
        by_heading = {}
        for record in self._records["entity"]:
            score = self.cosine_similarity(query_embedding, record["embedding"])
            if score is None:
                continue
            heading_id = record["heading_id"]
            current = by_heading.get(heading_id)
            if current is None or score > current["similarity"]:
                by_heading[heading_id] = {
                    "heading_id": heading_id,
                    "heading": record["name"],
                    "similarity": score,
                    "matched_by": record["record_type"],
                    "matched_text": record["matched_text"],
                }
        ranked = sorted(by_heading.values(), key=lambda row: row["similarity"], reverse=True)
        return [row for row in ranked if row["similarity"] >= self.entity_min_similarity][:limit]

    def _match_facets(self, query_embedding, heading_ids, limit):
        allowed = set(heading_ids or [])
        # An unresolved entity must not accidentally search facets from every service.
        if not allowed:
            return []
        by_subheading = {}
        for record in self._records["facet"]:
            if record["heading_id"] not in allowed:
                continue
            score = self.cosine_similarity(query_embedding, record["embedding"])
            if score is None or score < self.facet_min_similarity:
                continue
            key = (record["heading_id"], record["subheading_id"])
            current = by_subheading.get(key)
            if current is None or score > current["similarity"]:
                by_subheading[key] = {
                    "heading_id": record["heading_id"],
                    "subheading_id": record["subheading_id"],
                    "facet": record["name"],
                    "similarity": score,
                }
        ranked = sorted(by_subheading.values(), key=lambda row: row["similarity"], reverse=True)
        return ranked[:limit]

    # ------------------------------------------------------------------
    # Peringkat heading multi-kanal (RRF)
    # ------------------------------------------------------------------
    @staticmethod
    def _channel(rows):
        """Build a rank channel only from rows that already passed an absolute threshold.

        rows contains (heading_id, cosine_score). RRF is used for ordering only;
        absolute cosine thresholds decide whether a channel is admissible evidence.
        """
        best = {}
        for heading_id, score in rows:
            if heading_id and score is not None and (
                heading_id not in best or score > best[heading_id]
            ):
                best[heading_id] = float(score)
        if not best:
            return {}
        values = list(best.values())
        low, high = min(values), max(values)
        ordered = sorted(best.items(), key=lambda pair: pair[1], reverse=True)
        output = {}
        for position, (heading_id, score) in enumerate(ordered, start=1):
            closeness = 1.0 if high - low < 1e-6 else (score - low) / (high - low)
            output[heading_id] = (position, closeness, score)
        return output

    def rank_headings(self, query_embedding, chunk_probe=None):
        """Rank candidate Headings while keeping absolute evidence separate from RRF."""
        heading_rows, sub_rows, chunk_rows = [], [], []
        names = {}
        entity_best = {}
        entity_raw_best = {}
        subheading_best = {}
        chunk_best = {}

        for record in self._records["entity"]:
            heading_id = record["heading_id"]
            names[heading_id] = record["name"]
            score = self.cosine_similarity(query_embedding, record["embedding"])
            if score is None:
                continue
            record_type = record.get("record_type")
            threshold = (
                self.alias_min_similarity if record_type == "alias"
                else self.entity_min_similarity
            )
            raw_current = entity_raw_best.get(heading_id)
            if raw_current is None or score > raw_current["score"]:
                entity_raw_best[heading_id] = {
                    "score": float(score),
                    "record_type": record_type,
                    "matched_text": record.get("matched_text"),
                }
            if score >= threshold:
                heading_rows.append((heading_id, score))
                current = entity_best.get(heading_id)
                if current is None or score > current["score"]:
                    entity_best[heading_id] = {
                        "score": float(score),
                        "record_type": record_type,
                        "threshold": float(threshold),
                        "matched_text": record.get("matched_text"),
                    }

        for record in self._records["facet"]:
            heading_id = record["heading_id"]
            score = self.cosine_similarity(query_embedding, record["embedding"])
            if score is None:
                continue
            if heading_id not in subheading_best or score > subheading_best[heading_id]["score"]:
                subheading_best[heading_id] = {
                    "score": float(score),
                    "subheading": record.get("name"),
                    "subheading_id": record.get("subheading_id"),
                }
            if score >= self.facet_min_similarity:
                sub_rows.append((heading_id, score))

        for item in chunk_probe or []:
            heading_id = str(item.get("heading_id") or "")
            score = item.get("score")
            if not heading_id or score is None:
                continue
            score = float(score)
            names.setdefault(heading_id, item.get("heading") or heading_id)
            current = chunk_best.get(heading_id)
            if current is None or score > current:
                chunk_best[heading_id] = score
            if score >= self.chunk_min_similarity:
                chunk_rows.append((heading_id, score))

        channels = {
            "heading": self._channel(heading_rows),
            "subheading": self._channel(sub_rows),
            "chunk": self._channel(chunk_rows),
        }
        heading_catalog = self._records.get("heading_catalog") or []
        total = len(heading_catalog) or len(names)
        agree_rank = min(self.agree_rank, max(1, total // 3))

        all_ids = (
            set(entity_raw_best)
            | set(entity_best)
            | set(subheading_best)
            | set(chunk_best)
        )
        ranked = []
        for heading_id in all_ids:
            votes = {
                channel: data[heading_id]
                for channel, data in channels.items()
                if heading_id in data
            }
            channel_ranks = {name: data[0] for name, data in votes.items()}
            channel_scores = {
                "heading": entity_best.get(heading_id, {}).get("score"),
                "subheading": subheading_best.get(heading_id, {}).get("score"),
                "chunk": chunk_best.get(heading_id),
            }
            rrf_score = sum(
                (0.5 + 0.5 * closeness) / (self.rrf_k + rank)
                for rank, closeness, _ in votes.values()
            )
            agreeing_channels = sum(
                1 for rank in channel_ranks.values() if rank <= agree_rank
            )
            entity_record = entity_best.get(heading_id) or {}
            raw_entity_record = entity_raw_best.get(heading_id) or {}
            matched_channels = sorted(votes)
            heading_score = channel_scores["heading"]
            subheading_score = channel_scores["subheading"]
            chunk_score = channel_scores["chunk"]
            similarity_values = [
                value for value in (
                    raw_entity_record.get("score"),
                    subheading_score,
                    chunk_score,
                ) if value is not None
            ]

            # A service is only eligible when its Heading/Alias score is strong
            # AND at least one independent detail channel also passes its own
            # absolute threshold. RRF ranking alone cannot confirm an entity.
            has_heading_evidence = (
                heading_score is not None
                and heading_score >= float(entity_record.get("threshold", self.entity_min_similarity))
            )
            has_supporting_detail = (
                (subheading_score is not None and subheading_score >= self.facet_min_similarity)
                or (chunk_score is not None and chunk_score >= self.chunk_min_similarity)
            )
            heading_confirmed = (
                has_heading_evidence
                and has_supporting_detail
                and agreeing_channels >= self.agree_channels
            )

            ranked.append({
                "heading_id": heading_id,
                "heading": names.get(heading_id, heading_id),
                "similarity": max(similarity_values) if similarity_values else 0.0,
                "name_similarity": float(heading_score or 0.0),
                "raw_name_similarity": float(raw_entity_record.get("score") or 0.0),
                "subheading_similarity": subheading_score,
                "chunk_similarity": chunk_score,
                "channel_scores": channel_scores,
                "rrf_score": float(rrf_score),
                "channel_ranks": channel_ranks,
                "agreeing_channels": agreeing_channels,
                "matched_by": ",".join(matched_channels),
                "matched_text": (
                    entity_record.get("matched_text")
                    or raw_entity_record.get("matched_text")
                ),
                "matched_record_type": (
                    entity_record.get("record_type")
                    or raw_entity_record.get("record_type")
                ),
                "heading_confirmed": bool(heading_confirmed),
                "qualified_channels": matched_channels,
            })

        ranked.sort(
            key=lambda row: (
                -row["rrf_score"],
                -row["agreeing_channels"],
                -row["similarity"],
                row["heading_id"],
            )
        )
        return ranked

    def _domain_evidence(self, ranked):
        """Evaluate absolute evidence and one consistent Heading margin."""
        if not ranked:
            return {
                "domain_confident": False,
                "top_heading": None,
                "top_heading_similarity": None,
                "second_heading_similarity": None,
                "heading_similarity_margin": None,
                "top_heading_confirmed": False,
                "top_heading_dominant": False,
                "domain_heading_margin": self.domain_heading_margin,
            }

        top = ranked[0]
        raw_heading_scores = sorted(
            ranked,
            key=lambda row: float(row.get("name_similarity") or 0.0),
            reverse=True,
        )
        highest_raw = raw_heading_scores[0]
        second_raw = raw_heading_scores[1] if len(raw_heading_scores) > 1 else None
        top_name_score = float(top.get("name_similarity") or 0.0)
        second_name_score = (
            float(second_raw.get("name_similarity") or 0.0)
            if second_raw else None
        )
        margin = (
            top_name_score - second_name_score
            if second_name_score is not None else None
        )
        dominant = (
            top["heading_id"] == highest_raw["heading_id"]
            and (second_raw is None or margin >= self.domain_heading_margin)
        )
        confirmed = bool(top.get("heading_confirmed"))

        return {
            "domain_confident": bool(confirmed and dominant),
            "top_heading": top.get("heading"),
            "top_heading_similarity": top_name_score,
            "second_heading_similarity": second_name_score,
            "heading_similarity_margin": margin,
            "top_heading_confirmed": confirmed,
            "top_heading_dominant": bool(dominant),
            "top_heading_subheading_similarity": top.get("subheading_similarity"),
            "top_heading_chunk_similarity": top.get("chunk_similarity"),
            "domain_heading_margin": self.domain_heading_margin,
        }

    def _decide_scope(self, intent, ranked):
        """Resolve query scope; a rank winner is not confirmed without absolute evidence."""
        if not ranked:
            return (
                "global" if intent["intent"] == "global" else "broad",
                [],
                "no_heading_candidates",
            )

        confirmed = [row for row in ranked if row.get("heading_confirmed")]
        top_confirmed = bool(confirmed) and confirmed[0]["heading_id"] == ranked[0]["heading_id"]
        domain_evidence = self._domain_evidence(ranked)
        clear_intent = not intent["uncertain"]

        if clear_intent and intent["intent"] == "multi_entity":
            multi = confirmed[: self.max_entities]
            if len(multi) >= 2:
                return "multi_entity", multi, "multi_entity_intent_confirmed"

        if clear_intent and intent["intent"] == "global" and not (
            top_confirmed and domain_evidence["top_heading_dominant"]
        ):
            return "global", [], "global_intent_no_dominant_service"

        if top_confirmed and domain_evidence["top_heading_dominant"]:
            return "specific", [ranked[0]], "service_confirmed_by_thresholds"

        return "broad", [], "no_confirmed_service"

    def analyze(self, question: str, query_embedding, chunk_probe=None) -> dict:
        """Classify intent, match services/facets, then resolve the retrieval scope."""
        if query_embedding is None:
            raise ValueError("query_embedding tidak boleh None.")

        # 1. Intent: compare the question vector with reusable semantic references.
        with terminal_stage(
            "Klasifikasi intent pertanyaan",
            "Membandingkan vektor pertanyaan dengan contoh semantic untuk mengetahui apakah pengguna meminta satu layanan, beberapa aspek, perbandingan layanan, atau informasi umum.",
            component="SemanticQueryUnderstanding._classify_intent()",
        ):
            intent = self._classify_intent(query_embedding)
            cache = self.cache_diagnostics or {}
            terminal_detail("Jumlah referensi intent", len(self.intent_references))
            terminal_detail("Status cache intent", {
                "process_memory_hit": "Ditemukan di cache RAM proses",
                "disk_cache_hit": "Ditemukan di cache lokal",
                "created_and_saved": "Dibuat baru dan disimpan ke cache lokal",
                "created_memory_only": "Dibuat baru dan disimpan di memori proses",
                "not_loaded": "Belum dimuat",
            }.get(cache.get("status"), cache.get("status", "tidak diketahui")))
            terminal_detail("Vektor intent tersedia", len(self._intent_vectors or {}))
            if cache.get("dimension"):
                terminal_detail("Dimensi vektor referensi", cache.get("dimension"))
            terminal_detail("Intent terdekat", _INTENT_LABELS.get(intent.get("predicted_intent"), intent.get("predicted_intent")))
            terminal_detail(
                "Kekuatan kecocokan intent",
                f"{intent['similarity']:.4f}" if intent.get("similarity") is not None else "-",
            )
            terminal_detail(
                "Kepastian intent",
                "Cukup meyakinkan" if not intent.get("uncertain") else "Belum meyakinkan; scope akan diperiksa dengan bukti Heading",
            )
            terminal_debug("Skor semua intent", intent.get("scores"))
            terminal_debug("Alasan intent belum pasti", intent.get("uncertainty_reasons"))

        # 2. Entity/Heading: combine three semantic evidence channels using RRF.
        with terminal_stage(
            "Pencocokan Heading dan Alias",
            "Membandingkan Heading/Alias, Subheading, dan Chunk. Setiap kanal harus melewati threshold cosine absolut sebelum RRF hanya digunakan untuk mengurutkan kandidat.",
            component="SemanticQueryUnderstanding.rank_headings()",
        ):
            ranked = self.rank_headings(query_embedding, chunk_probe)
            entity_records = self._records.get("entity") or []
            facet_records = self._records.get("facet") or []
            heading_ids = {row.get("heading_id") for row in entity_records}
            alias_count = sum(1 for row in entity_records if row.get("record_type") == "alias")
            terminal_detail("Sumber indeks semantic", "Vektor telah dimuat ke memori dari tabel Heading SQLite saat pipeline diinisialisasi")
            terminal_detail("Heading unik dalam indeks", len(heading_ids))
            terminal_detail("Embedding nama Heading/Alias", len(entity_records))
            terminal_detail("Embedding Subheading", len(facet_records))
            terminal_detail("Kanal pencocokan", "Heading/Alias + Subheading + chunk probe")
            terminal_detail("Heading yang mendapat kandidat", len(ranked))
            if ranked:
                for index, row in enumerate(ranked[:3], start=1):
                    terminal_detail(
                        f"Kandidat Heading #{index}",
                        f"{row.get('heading')} | kanal cocok: {row.get('matched_by')} | "
                        f"kanal yang setuju: {row.get('agreeing_channels')}",
                    )
            else:
                terminal_detail("Hasil pencocokan Heading", "Belum ada kandidat yang valid")
            terminal_debug("Jumlah record alias", alias_count)
            terminal_debug("Peringkat Heading lengkap", ranked[:10])

        # 3. Resolve scope once, then use its confirmed services to restrict facets.
        with terminal_stage(
            "Menentukan scope pencarian",
            "Menggabungkan intent dan bukti Heading. Sistem hanya memakai scope spesifik bila bukti beberapa kanal mendukung layanan tersebut; bila belum kuat, pencarian dibuat lebih luas.",
            component="SemanticQueryUnderstanding._decide_scope()",
        ):
            scope, entities, reason = self._decide_scope(intent, ranked)
            domain_evidence = self._domain_evidence(ranked)
            entity_ids = [row["heading_id"] for row in entities]
            terminal_detail("Scope akhir", _SCOPE_LABELS.get(scope, scope))
            terminal_detail("Alasan keputusan", _REASON_LABELS.get(reason, reason))
            terminal_detail(
                "Kepastian bukti domain",
                "Cukup kuat" if domain_evidence["domain_confident"] else "Belum cukup kuat",
            )
            terminal_detail(
                "Gap cosine Heading teratas",
                f"{domain_evidence['heading_similarity_margin']:.5f}"
                if domain_evidence["heading_similarity_margin"] is not None else "-",
            )
            terminal_detail(
                "Heading terkonfirmasi",
                ", ".join(row.get("heading", "-") for row in entities) if entities else "Tidak ada Heading yang dipastikan",
            )

        # 4. Match Subheading only inside confirmed Heading candidates.
        with terminal_stage(
            "Pencocokan Subheading atau aspek layanan",
            "Setelah scope dan Heading dipastikan, sistem mencari Subheading yang paling dekat secara semantic hanya di dalam Heading terpilih.",
            component="SemanticQueryUnderstanding._match_facets()",
        ):
            facets = (
                self._match_facets(query_embedding, entity_ids, self.max_facets)
                if scope in {"specific", "multi_entity"} else []
            )
            if facets:
                terminal_detail(
                    "Subheading/aspek terpilih",
                    ", ".join(dict.fromkeys(str(row.get("facet")) for row in facets)),
                )
                terminal_detail("Jumlah aspek cocok", len(facets))
            elif scope in {"specific", "multi_entity"}:
                terminal_detail("Hasil Subheading", "Tidak ada aspek yang melewati batas kecocokan")
            else:
                terminal_detail("Hasil Subheading", "Tidak dibatasi ke layanan tertentu pada scope ini")

        scope_warning = None
        if scope == "broad":
            scope_warning = "no_confirmed_service_broad_retrieval"
        elif intent["intent"] == "multi_entity" and scope != "multi_entity":
            scope_warning = "multi_entity_intent_but_fewer_than_two_services_confirmed"
        elif intent["intent"] == "global" and scope == "specific":
            scope_warning = "global_intent_overridden_by_named_service"

        return {
            "query_scope": scope,
            "resolution_reason": reason,
            "resolution_reason_label": _REASON_LABELS.get(reason, reason),
            "predicted_intent": intent["predicted_intent"],
            "intent_similarity": intent["similarity"],
            "intent_margin": intent["margin"],
            "intent_scores": intent["scores"],
            "uncertain_intent": intent["uncertain"],
            "uncertainty_reasons": intent["uncertainty_reasons"],
            **domain_evidence,
            "entities": entities,
            "entity_ids": entity_ids,
            "heading_ranking": ranked[:5],
            "facets": facets,
            "facet_names": list(dict.fromkeys(row["facet"] for row in facets)),
            "subheading_ids": list(dict.fromkeys(row["subheading_id"] for row in facets)),
            "heading_catalog": self.get_heading_catalog() if scope == "global" else [],
            "scope_warning": scope_warning,
            "intent_cache": dict(self.cache_diagnostics),
            "thresholds": {
                "intent_min_similarity": self.intent_min_similarity,
                "intent_min_margin": self.intent_min_margin,
                "entity_min_similarity": self.entity_min_similarity,
                "alias_min_similarity": self.alias_min_similarity,
                "facet_min_similarity": self.facet_min_similarity,
                "chunk_min_similarity": self.chunk_min_similarity,
                "heading_margin": self.domain_heading_margin,
                "rrf_k": self.rrf_k,
                "agree_rank": self.agree_rank,
                "agree_channels": self.agree_channels,
                "dominance_gap": self.dominance_gap,
                "domain_heading_margin": self.domain_heading_margin,
            },
        }

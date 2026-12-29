"""Read-only Chroma-compatible adapters backed by the SQLite Knowledge Base V2.

The retrieval algorithm still consumes the small collection interface used by
Chroma (`get`, `count`, and `query`). This module implements that interface over
`knowledge_base.sqlite3`; it does not create or mutate database records.
"""
from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Any

import numpy as np

from config import EMBEDDING_MODEL_1, KNOWLEDGE_DB_PATH
from database.knowladgebase.knowledge_base_db import connect
from database.knowladgebase.postgres_compat import is_postgres_target
from util.terminal_report import terminal_note

LEGACY_MODEL_LABEL = "LEGACY_CHROMA_UNVERIFIED"


def _as_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    return str(value).strip().casefold() in {"1", "true", "yes", "on"}


def _decode_vector(blob: bytes | memoryview | None, dimension: int | None) -> np.ndarray | None:
    if blob is None or dimension is None:
        return None
    try:
        vector = np.frombuffer(blob, dtype="<f4")
        if int(dimension) != vector.size or vector.size == 0:
            return None
        if not np.isfinite(vector).all():
            return None
        # Copy away from the SQLite buffer; these arrays live in the cache.
        return vector.astype(np.float32, copy=True)
    except (TypeError, ValueError, BufferError):
        return None


class _SQLiteCollectionBase:
    """Shared configuration, model matching, and file-change cache handling."""

    def __init__(
        self,
        db_path: str | Path | None = None,
        *,
        embedding_model: str | None = None,
        task_type: str | None = None,
        include_legacy: bool | None = None,
    ):
        self.db_path = Path(db_path or KNOWLEDGE_DB_PATH).expanduser().resolve()
        self._uses_postgres = is_postgres_target(self.db_path, KNOWLEDGE_DB_PATH)
        self.embedding_model = str(
            embedding_model
            or os.getenv("RETRIEVAL_EMBEDDING_MODEL")
            or EMBEDDING_MODEL_1
            or ""
        ).strip()
        self.task_type = (
            os.getenv("RETRIEVAL_EMBEDDING_TASK_TYPE", "")
            if task_type is None else str(task_type)
        )
        if include_legacy is None:
            include_legacy = _as_bool(
                os.getenv("RETRIEVAL_INCLUDE_LEGACY_EMBEDDINGS"), True
            )
        self.include_legacy = bool(include_legacy)
        self._lock = threading.RLock()
        self._signature: tuple | None = None
        self._snapshot: Any = None
        self._legacy_warning_printed = False

        if not self._uses_postgres and not self.db_path.is_file():
            raise FileNotFoundError(
                "Database Knowledge Base SQLite tidak ditemukan: "
                f"{self.db_path}. Jalankan aplikasi setelah database tersedia."
            )
        if not self.embedding_model and not self.include_legacy:
            raise RuntimeError(
                "Model embedding retrieval belum ditentukan. Isi EMBEDDING_MODEL_1 "
                "atau RETRIEVAL_EMBEDDING_MODEL."
            )

    def _db_signature(self) -> tuple:
        """Return a change signature for the selected KB backend."""
        if self._uses_postgres:
            conn = connect(self.db_path)
            try:
                row = conn.execute(
                    """SELECT
                         (SELECT COUNT(*) FROM documents) AS documents_count,
                         (SELECT COALESCE(MAX(updated_at), '') FROM documents) AS documents_updated,
                         (SELECT COALESCE(MAX(updated_at), '') FROM headings) AS headings_updated,
                         (SELECT COALESCE(MAX(updated_at), '') FROM subheadings) AS subheadings_updated,
                         (SELECT COALESCE(MAX(updated_at), '') FROM aliases) AS aliases_updated,
                         (SELECT COALESCE(MAX(updated_at), '') FROM chunks) AS chunks_updated,
                         (SELECT COUNT(*) FROM chunk_embeddings) AS chunk_vectors_count,
                         (SELECT COALESCE(MAX(created_at), '') FROM chunk_embeddings) AS chunk_vectors_updated,
                         (SELECT COUNT(*) FROM heading_embeddings) AS heading_vectors_count,
                         (SELECT COALESCE(MAX(created_at), '') FROM heading_embeddings) AS heading_vectors_updated,
                         (SELECT COUNT(*) FROM subheading_embeddings) AS subheading_vectors_count,
                         (SELECT COALESCE(MAX(created_at), '') FROM subheading_embeddings) AS subheading_vectors_updated,
                         (SELECT COUNT(*) FROM alias_embeddings) AS alias_vectors_count,
                         (SELECT COALESCE(MAX(created_at), '') FROM alias_embeddings) AS alias_vectors_updated
                    """
                ).fetchone()
                return ("postgres", *tuple(row.values()))
            finally:
                conn.close()

        signature = []
        for path in (
            self.db_path,
            Path(str(self.db_path) + "-wal"),
            Path(str(self.db_path) + "-shm"),
        ):
            try:
                stat = path.stat()
                signature.append((str(path), stat.st_mtime_ns, stat.st_size))
            except FileNotFoundError:
                signature.append((str(path), None, None))
        return tuple(signature)

    def _model_candidates(self) -> list[str]:
        candidates: list[str] = []
        if self.embedding_model:
            candidates.append(self.embedding_model)
        if self.include_legacy and LEGACY_MODEL_LABEL not in candidates:
            candidates.append(LEGACY_MODEL_LABEL)
        return candidates

    def _model_order(self, model: str) -> int:
        if model == self.embedding_model:
            return 0
        if model == LEGACY_MODEL_LABEL:
            return 1
        return 99

    def refresh_if_changed(self) -> bool:
        """Refresh an in-process snapshot after a write from the admin panel."""
        with self._lock:
            current = self._db_signature()
            if self._snapshot is not None and current == self._signature:
                return False
            self._snapshot = self._load_snapshot()
            # Take the signature after loading; opening SQLite can create/update WAL files.
            self._signature = self._db_signature()
            self._warn_legacy_if_used()
            return True

    def _ensure_snapshot(self) -> Any:
        self.refresh_if_changed()
        return self._snapshot

    def _warn_legacy_if_used(self) -> None:
        if self._legacy_warning_printed or not self.include_legacy:
            return
        models = set(self._snapshot.get("embedding_models", [])) if isinstance(self._snapshot, dict) else set()
        if LEGACY_MODEL_LABEL in models:
            configured = self.embedding_model or "(tidak ditentukan)"
            terminal_note(
                "Vector LEGACY_CHROMA_UNVERIFIED masih digunakan oleh retrieval SQLite. "
                f"Vector tersebut belum memiliki identitas model yang dapat diverifikasi; "
                f"sistem menganggapnya menggunakan {configured}. Pastikan model ini sama "
                "dengan model yang digunakan saat vector lama dibuat.",
                level="warning",
                fallback_prefix="[SQLITE RETRIEVAL]",
            )
            self._legacy_warning_printed = True

    @staticmethod
    def _assert_single_active_document(conn) -> None:
        rows = conn.execute(
            "SELECT document_id, original_filename FROM documents WHERE status = 'ACTIVE'"
        ).fetchall()
        if len(rows) > 1:
            names = [str(row["original_filename"]) for row in rows]
            raise RuntimeError(
                "SQLite Retrieval hanya mendukung satu dokumen induk aktif. "
                f"Ditemukan {len(rows)} dokumen aktif: {names}"
            )

    def _choose_embedding_model(self, conn, specs) -> str | None:
        # Choose one consistent model without downloading vector BLOBs twice.
        # This stage checks entity IDs and input hashes only. The snapshot reader
        # fetches the actual BLOB once and _decode_vector validates its contents.
        try:
            batch_size = int(os.getenv('RETRIEVAL_VECTOR_READ_BATCH_SIZE', '800'))
        except (TypeError, ValueError):
            batch_size = 800
        batch_size = max(100, min(batch_size, 1000))

        for model in self._model_candidates():
            for table, id_column, expected_hashes in specs:
                entity_ids = [
                    str(entity_id)
                    for entity_id, expected_hash in expected_hashes.items()
                    if expected_hash
                ]
                for start in range(0, len(entity_ids), batch_size):
                    batch_ids = entity_ids[start:start + batch_size]
                    if not batch_ids:
                        continue
                    placeholders = ','.join('?' for _ in batch_ids)
                    rows = conn.execute(
                        f'''SELECT {id_column} AS entity_id, input_hash
                            FROM {table}
                            WHERE task_type = ? AND embedding_model = ?
                              AND {id_column} IN ({placeholders})''',
                        [self.task_type, model, *batch_ids],
                    ).fetchall()
                    for row in rows:
                        entity_id = str(row['entity_id'])
                        expected_hash = expected_hashes.get(entity_id)
                        if expected_hash and row['input_hash'] == expected_hash:
                            return model
        return None


    def _load_snapshot(self):  # pragma: no cover - implemented by subclasses
        raise NotImplementedError


class SQLiteHeadingCollection(_SQLiteCollectionBase):
    """Metadata-vector view compatible with SemanticQueryUnderstanding.get()."""

    def _load_snapshot(self) -> dict[str, list]:
        conn = connect(self.db_path)
        try:
            self._assert_single_active_document(conn)
            active_heading_rows = conn.execute(
                """SELECT h.heading_id, h.heading_text, h.embedding_input_hash
                   FROM headings h
                   JOIN document_headings dh ON dh.heading_id = h.heading_id
                   JOIN documents d ON d.document_id = dh.document_id
                   WHERE d.status = 'ACTIVE'
                   GROUP BY h.heading_id, h.heading_text, h.embedding_input_hash
                   ORDER BY MIN(dh.display_order), h.heading_text"""
            ).fetchall()

            active_subheading_rows = conn.execute(
                """SELECT s.subheading_id, s.heading_id,
                                  s.subheading_text, s.embedding_input_hash
                   FROM subheadings s
                   JOIN document_subheadings ds ON ds.subheading_id = s.subheading_id
                   JOIN document_headings dh ON dh.document_heading_id = ds.document_heading_id
                   JOIN documents d ON d.document_id = dh.document_id
                   WHERE d.status = 'ACTIVE'
                   GROUP BY s.subheading_id, s.heading_id,
                            s.subheading_text, s.embedding_input_hash
                   ORDER BY MIN(dh.display_order), MIN(ds.display_order), s.subheading_text"""
            ).fetchall()

            active_alias_rows = conn.execute(
                """SELECT a.alias_id, a.alias_scope, a.heading_id,
                                  a.subheading_id, a.alias_text, a.embedding_input_hash,
                                  h.heading_text
                   FROM aliases a
                   JOIN headings h ON h.heading_id = a.heading_id
                   WHERE (
                       (a.alias_scope = 'HEADING' AND EXISTS (
                           SELECT 1 FROM document_headings dh
                           JOIN documents d ON d.document_id = dh.document_id
                           WHERE dh.heading_id = a.heading_id AND d.status = 'ACTIVE'
                       ))
                       OR
                       (a.alias_scope = 'SUBHEADING' AND EXISTS (
                           SELECT 1 FROM document_subheadings ds
                           JOIN document_headings dh ON dh.document_heading_id = ds.document_heading_id
                           JOIN documents d ON d.document_id = dh.document_id
                           WHERE ds.subheading_id = a.subheading_id AND d.status = 'ACTIVE'
                       ))
                   )
                   ORDER BY a.alias_scope, a.heading_id, a.subheading_id, a.display_order, a.alias_id"""
            ).fetchall()

            heading_hashes = {
                row["heading_id"]: row["embedding_input_hash"]
                for row in active_heading_rows
            }
            subheading_hashes = {
                row["subheading_id"]: row["embedding_input_hash"]
                for row in active_subheading_rows
            }
            alias_hashes = {
                row["alias_id"]: row["embedding_input_hash"]
                for row in active_alias_rows
            }
            selected_model = self._choose_embedding_model(
                conn,
                [
                    ("heading_embeddings", "heading_id", heading_hashes),
                    ("subheading_embeddings", "subheading_id", subheading_hashes),
                    ("alias_embeddings", "alias_id", alias_hashes),
                ],
            )
            heading_vectors = self._read_vectors(
                conn, "heading_embeddings", "heading_id", heading_hashes,
                selected_model=selected_model,
            )
            subheading_vectors = self._read_vectors(
                conn, "subheading_embeddings", "subheading_id", subheading_hashes,
                selected_model=selected_model,
            )
            alias_vectors = self._read_vectors(
                conn, "alias_embeddings", "alias_id", alias_hashes,
                selected_model=selected_model,
            )
        finally:
            conn.close()

        ids: list[str] = []
        documents: list[str] = []
        metadatas: list[dict[str, Any]] = []
        embeddings: list[np.ndarray | None] = []
        models_used: set[str] = set()

        for row in active_heading_rows:
            record_id = str(row["heading_id"])
            ids.append(record_id)
            documents.append(str(row["heading_text"] or ""))
            metadatas.append({
                "type": "heading",
                "heading_id": record_id,
                "heading": str(row["heading_text"] or ""),
            })
            vector_item = heading_vectors.get(record_id)
            embeddings.append(vector_item["vector"] if vector_item else None)
            if vector_item:
                models_used.add(vector_item["embedding_model"])

        for row in active_alias_rows:
            record_id = str(row["alias_id"])
            heading_id = str(row["heading_id"])
            metadata = {
                "type": "alias",
                "heading_id": heading_id,
                "heading": str(row["heading_text"] or ""),
                "alias": str(row["alias_text"] or ""),
                "alias_scope": str(row["alias_scope"] or "").casefold(),
            }
            if row["subheading_id"]:
                metadata["subheading_id"] = str(row["subheading_id"])
            ids.append(record_id)
            documents.append(str(row["alias_text"] or ""))
            metadatas.append(metadata)
            vector_item = alias_vectors.get(record_id)
            embeddings.append(vector_item["vector"] if vector_item else None)
            if vector_item:
                models_used.add(vector_item["embedding_model"])

        for row in active_subheading_rows:
            record_id = str(row["subheading_id"])
            heading_id = str(row["heading_id"])
            # Heading name is looked up from the active master list.
            heading_name = next(
                (str(item["heading_text"]) for item in active_heading_rows
                 if str(item["heading_id"]) == heading_id),
                heading_id,
            )
            ids.append(record_id)
            documents.append(str(row["subheading_text"] or ""))
            metadatas.append({
                "type": "subheading",
                "heading_id": heading_id,
                "heading": heading_name,
                "subheading_id": record_id,
                "subheading": str(row["subheading_text"] or ""),
            })
            vector_item = subheading_vectors.get(record_id)
            embeddings.append(vector_item["vector"] if vector_item else None)
            if vector_item:
                models_used.add(vector_item["embedding_model"])

        return {
            "ids": ids,
            "documents": documents,
            "metadatas": metadatas,
            "embeddings": embeddings,
            "embedding_models": sorted(models_used),
            "selected_embedding_model": selected_model,
        }


    def _read_vectors(
        self,
        conn,
        table: str,
        id_column: str,
        expected_hashes: dict[str, str | None],
        selected_model: str | None = None,
    ) -> dict[str, dict[str, Any]]:
        """Load only active entity vectors in small batches.

        Restricting reads to active IDs avoids transferring unrelated model
        vectors and splits large remote Supabase reads into smaller statements.
        Hash checking and vector validation remain unchanged.
        """
        if not expected_hashes or not selected_model:
            return {}

        entity_ids = [
            str(entity_id)
            for entity_id, expected_hash in expected_hashes.items()
            if expected_hash
        ]
        if not entity_ids:
            return {}

        try:
            batch_size = int(os.getenv('RETRIEVAL_VECTOR_READ_BATCH_SIZE', '800'))
        except (TypeError, ValueError):
            batch_size = 800
        # Keep bind counts below the traditional SQLite 999-parameter limit.
        batch_size = max(100, min(batch_size, 1000))
        selected: dict[str, dict[str, Any]] = {}

        for start in range(0, len(entity_ids), batch_size):
            batch_ids = entity_ids[start:start + batch_size]
            placeholders = ",".join("?" for _ in batch_ids)
            rows = conn.execute(
                f"""SELECT {id_column} AS entity_id, embedding_model, task_type,
                           vector, vector_dimension, input_hash
                    FROM {table}
                    WHERE {id_column} IN ({placeholders})
                      AND task_type = ? AND embedding_model = ?""",
                [*batch_ids, self.task_type, selected_model],
            ).fetchall()

            for row in rows:
                entity_id = str(row["entity_id"])
                expected_hash = expected_hashes.get(entity_id)
                if not expected_hash or row["input_hash"] != expected_hash:
                    continue
                vector = _decode_vector(row["vector"], row["vector_dimension"])
                if vector is None:
                    continue
                selected[entity_id] = {
                    "vector": vector,
                    "embedding_model": str(row["embedding_model"]),
                    "input_hash": str(row["input_hash"]),
                }

        return selected

    def get(self, *, include=None, limit: int | None = None, offset: int = 0, **_kwargs) -> dict:
        snapshot = self._ensure_snapshot()
        start = max(0, int(offset or 0))
        end = None if limit is None else start + max(0, int(limit))
        indexes = slice(start, end)
        include = set(include or ["documents", "metadatas"])
        result = {"ids": list(snapshot["ids"][indexes])}
        result["documents"] = (
            list(snapshot["documents"][indexes]) if "documents" in include else None
        )
        result["metadatas"] = (
            list(snapshot["metadatas"][indexes]) if "metadatas" in include else None
        )
        # Chroma returns NumPy arrays too. Keep float32 arrays here instead of
        # materializing millions of Python float objects (important on 8 GB RAM).
        result["embeddings"] = (
            [None if item is None else item for item in snapshot["embeddings"][indexes]]
            if "embeddings" in include else None
        )
        return result

    def count(self) -> int:
        snapshot = self._ensure_snapshot()
        return len(snapshot["ids"])

    def diagnostics(self) -> dict[str, Any]:
        snapshot = self._ensure_snapshot()
        total = len(snapshot["ids"])
        with_vector = sum(vector is not None for vector in snapshot["embeddings"])
        return {
            "metadata_records": total,
            "metadata_with_valid_embeddings": with_vector,
            "metadata_missing_or_stale_embeddings": total - with_vector,
            "embedding_models": list(snapshot["embedding_models"]),
            "selected_embedding_model": snapshot.get("selected_embedding_model"),
        }


class SQLiteChunkCollection(_SQLiteCollectionBase):
    """Chunk-vector view compatible with SemanticRetriever.query()."""

    def _load_snapshot(self) -> dict[str, Any]:
        conn = connect(self.db_path)
        try:
            self._assert_single_active_document(conn)
            rows = conn.execute(
                """SELECT c.chunk_id, c.retrieval_text, c.chunk_index,
                          c.page_start, c.page_end, c.embedding_input_hash,
                          ds.heading_id, ds.subheading_id,
                          h.heading_text, s.subheading_text,
                          d.original_filename, d.file_path
                   FROM chunks c
                   JOIN document_subheadings ds
                     ON ds.document_subheading_id = c.document_subheading_id
                   JOIN document_headings dh
                     ON dh.document_heading_id = ds.document_heading_id
                   JOIN headings h ON h.heading_id = ds.heading_id
                   JOIN subheadings s ON s.subheading_id = ds.subheading_id
                   JOIN documents d ON d.document_id = dh.document_id
                   WHERE d.status = 'ACTIVE'
                   ORDER BY dh.display_order, ds.display_order, c.chunk_index"""
            ).fetchall()
            ids = [str(row["chunk_id"]) for row in rows]
            expected_hashes = {
                str(row["chunk_id"]): row["embedding_input_hash"] for row in rows
            }
            selected_model = self._choose_embedding_model(
                conn,
                [("chunk_embeddings", "chunk_id", expected_hashes)],
            )
            vector_map = self._read_chunk_vectors(
                conn, expected_hashes, selected_model=selected_model
            )
        finally:
            conn.close()

        searchable_rows = []
        dimensions: set[int] = set()
        models_used: set[str] = set()
        for row in rows:
            chunk_id = str(row["chunk_id"])
            vector_item = vector_map.get(chunk_id)
            if vector_item is None:
                continue
            vector = vector_item["vector"]
            dimensions.add(int(vector.size))
            models_used.add(vector_item["embedding_model"])
            metadata = {
                "type": "chunk",
                "heading_id": str(row["heading_id"]),
                "heading": str(row["heading_text"] or ""),
                "subheading_id": str(row["subheading_id"]),
                "subheading": str(row["subheading_text"] or ""),
                "chunk_index": int(row["chunk_index"]),
                "page_start": row["page_start"],
                "page_end": row["page_end"],
                "document": str(row["original_filename"] or ""),
                "source_file": str(row["file_path"] or ""),
            }
            searchable_rows.append({
                "id": chunk_id,
                "document": str(row["retrieval_text"] or ""),
                "metadata": metadata,
                "embedding": vector,
            })

        if len(dimensions) > 1:
            raise RuntimeError(
                "Dimensi embedding Chunk pada SQLite tidak konsisten: "
                f"{sorted(dimensions)}. Periksa model embedding yang digunakan."
            )
        matrix = (
            np.stack([row["embedding"] for row in searchable_rows]).astype(np.float32, copy=False)
            if searchable_rows else np.empty((0, 0), dtype=np.float32)
        )
        norms = np.linalg.norm(matrix, axis=1) if matrix.size else np.empty((0,), dtype=np.float32)
        return {
            "rows": searchable_rows,
            "matrix": matrix,
            "norms": norms,
            "total_chunks": len(rows),
            "searchable_chunks": len(searchable_rows),
            "missing_embeddings": len(rows) - len(searchable_rows),
            "dimensions": sorted(dimensions),
            "embedding_models": sorted(models_used),
            "selected_embedding_model": selected_model,
        }

    def _read_chunk_vectors(
        self,
        conn,
        expected_hashes: dict[str, str | None],
        selected_model: str | None = None,
    ) -> dict[str, dict[str, Any]]:
        if not expected_hashes or not selected_model:
            return {}
        rows = conn.execute(
            """SELECT chunk_id, embedding_model, task_type, vector,
                      vector_dimension, input_hash
               FROM chunk_embeddings
               WHERE task_type = ? AND embedding_model = ?""",
            [self.task_type, selected_model],
        ).fetchall()
        selected: dict[str, dict[str, Any]] = {}
        for row in rows:
            chunk_id = str(row["chunk_id"])
            if chunk_id not in expected_hashes:
                continue
            expected_hash = expected_hashes[chunk_id]
            if not expected_hash or row["input_hash"] != expected_hash:
                continue
            vector = _decode_vector(row["vector"], row["vector_dimension"])
            if vector is None:
                continue
            selected[chunk_id] = {
                "vector": vector,
                "embedding_model": str(row["embedding_model"]),
                "input_hash": str(row["input_hash"]),
            }
        return selected

    def count(self) -> int:
        return int(self._ensure_snapshot()["searchable_chunks"])

    def diagnostics(self) -> dict[str, Any]:
        snapshot = self._ensure_snapshot()
        return {
            "total_chunks": snapshot["total_chunks"],
            "searchable_chunks": snapshot["searchable_chunks"],
            "missing_or_stale_embeddings": snapshot["missing_embeddings"],
            "vector_dimensions": list(snapshot["dimensions"]),
            "embedding_models": list(snapshot["embedding_models"]),
            "selected_embedding_model": snapshot.get("selected_embedding_model"),
        }

    def query(
        self,
        *,
        query_embeddings,
        n_results: int = 10,
        where: dict | None = None,
        include=None,
        **_kwargs,
    ) -> dict:
        snapshot = self._ensure_snapshot()
        if query_embeddings is None or len(query_embeddings) != 1:
            raise ValueError("SQLiteChunkCollection hanya menerima satu query embedding per pemanggilan.")
        query = np.asarray(query_embeddings[0], dtype=np.float32).reshape(-1)
        if query.size == 0 or not np.isfinite(query).all():
            raise ValueError("Query embedding kosong atau mengandung nilai tidak valid.")
        query_norm = float(np.linalg.norm(query))
        if query_norm == 0.0:
            raise ValueError("Norm query embedding adalah nol.")

        rows = snapshot["rows"]
        matrix = snapshot["matrix"]
        norms = snapshot["norms"]
        if not rows:
            return {"ids": [[]], "documents": [[]], "metadatas": [[]], "distances": [[]]}
        if matrix.shape[1] != query.size:
            raise ValueError(
                "Dimensi query embedding tidak cocok dengan SQLite Knowledge Base: "
                f"query={query.size}, index={matrix.shape[1]}. Pastikan model query "
                "sama dengan model yang digunakan saat ingestion."
            )

        indexes = np.arange(len(rows))
        if where:
            unsupported = set(where) - {"heading_id"}
            if unsupported:
                raise ValueError(f"Filter SQLite retrieval tidak didukung: {sorted(unsupported)}")
            heading_id = where.get("heading_id")
            if heading_id is not None:
                indexes = np.asarray([
                    index for index, row in enumerate(rows)
                    if str(row["metadata"].get("heading_id")) == str(heading_id)
                ], dtype=np.int64)
        if indexes.size == 0:
            return {"ids": [[]], "documents": [[]], "metadatas": [[]], "distances": [[]]}

        selected_matrix = matrix[indexes]
        selected_norms = norms[indexes]
        denominator = selected_norms * query_norm
        valid = denominator > 0
        scores = np.full(indexes.size, -np.inf, dtype=np.float32)
        scores[valid] = (selected_matrix[valid] @ query) / denominator[valid]
        # Numerical drift can produce cosine values just outside [-1, 1].
        scores = np.clip(scores, -1.0, 1.0)
        order = np.argsort(-scores, kind="stable")
        order = [int(index) for index in order if np.isfinite(scores[index])]
        limit = max(0, int(n_results))
        chosen = order[:limit]
        selected = [rows[int(indexes[position])] for position in chosen]
        return {
            "ids": [[row["id"] for row in selected]],
            "documents": [[row["document"] for row in selected]],
            "metadatas": [[dict(row["metadata"]) for row in selected]],
            "distances": [[float(1.0 - scores[position]) for position in chosen]],
        }


__all__ = [
    "LEGACY_MODEL_LABEL",
    "SQLiteHeadingCollection",
    "SQLiteChunkCollection",
]

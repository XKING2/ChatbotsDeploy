"""Export active ChromaDB collections and import them into SQLite Knowledge Base V2.

Run from the project root:
  python -m database.knowladgebase.migrate_chroma_to_sqlite_v2 export
  python -m database.knowladgebase.migrate_chroma_to_sqlite_v2 import \
      --embedding-model LEGACY_CHROMA_UNVERIFIED

The exporter is read-only. The importer refuses to write into a non-empty SQLite
Knowledge Base. It preserves Chroma record IDs and vector values (float32).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import sys
from contextlib import closing
import unicodedata
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from config import CHROMA_DB_PATH, CHUNK_COLLECTION_NAME, HEADING_COLLECTION_NAME
from config import PDF_FOLDER, KNOWLEDGE_DB_PATH
from database.knowladgebase.knowledge_base_db import (
    SCHEMA_VERSION,
    connect,
    initialize_database,
    transaction,
    utc_now,
    write_audit_log,
)

EXPORT_VERSION = 1
BATCH_SIZE = 500
DEFAULT_EXPORT_DIR = Path("data/chroma_export_v2")
ACTOR_NAME = "ChromaDB Migration V2"
ACTOR_TYPE = "SYSTEM"
MODEL_UNVERIFIED = "LEGACY_CHROMA_UNVERIFIED"
FILES = {
    "chunks_jsonl": "chunks.jsonl",
    "chunks_vectors": "chunks_embeddings.npy",
    "metadata_jsonl": "metadata.jsonl",
    "metadata_vectors": "metadata_embeddings.npy",
}
EXPECTED_TABLES = (
    "documents", "headings", "document_headings", "subheadings",
    "document_subheadings", "chunks", "chunk_embeddings", "aliases",
    "heading_embeddings", "subheading_embeddings", "alias_embeddings",
    "ingestion_batches", "audit_logs",
)


def _sha256_bytes(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _normalize(value: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Label wajib berupa teks nonkosong.")
    value = unicodedata.normalize("NFKC", value)
    return " ".join(value.split()).casefold()


def _safe_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"JSONL rusak: {path.name}, baris {line_no}: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"Record JSONL harus object: {path.name}, baris {line_no}.")
            rows.append(row)
    return rows


def _write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    count = 0
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(_safe_json(row) + "\n")
            count += 1
    return count


def _load_active_collection_names(chroma_path: Path) -> tuple[str, str, str]:
    manifest_path = chroma_path / "active_generation.json"
    if not manifest_path.exists():
        return "legacy", CHUNK_COLLECTION_NAME, HEADING_COLLECTION_NAME
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise RuntimeError(f"active_generation.json tidak dapat dibaca: {exc}") from exc
    required = ("generation", "chunk_collection", "heading_collection")
    if not all(manifest.get(key) for key in required):
        raise RuntimeError("active_generation.json tidak memiliki field generation/collection lengkap.")
    return (
        str(manifest["generation"]),
        str(manifest["chunk_collection"]),
        str(manifest["heading_collection"]),
    )


def _export_collection(collection: Any, label: str, jsonl_path: Path, npy_path: Path) -> tuple[int, int]:
    total = int(collection.count())
    vectors: list[np.ndarray] = []
    written = 0
    dimensions: set[int] = set()
    seen_ids: set[str] = set()

    with jsonl_path.open("w", encoding="utf-8", newline="\n") as handle:
        for offset in range(0, total, BATCH_SIZE):
            result = collection.get(
                limit=BATCH_SIZE,
                offset=offset,
                include=["documents", "metadatas", "embeddings"],
            )
            ids = result.get("ids") or []
            docs = result.get("documents") or []
            metas = result.get("metadatas") or []
            raw_vectors = result.get("embeddings")
            if raw_vectors is None:
                raise RuntimeError(f"Chroma collection {label}: embeddings tidak dikembalikan.")
            if not (len(ids) == len(docs) == len(metas) == len(raw_vectors)):
                raise RuntimeError(f"Chroma collection {label}: panjang IDs/documents/metadatas/embeddings berbeda.")

            for record_id, document, metadata, raw_vector in zip(ids, docs, metas, raw_vectors):
                if not record_id or record_id in seen_ids:
                    raise RuntimeError(f"ID kosong/duplikat pada collection {label}: {record_id!r}")
                seen_ids.add(record_id)
                if not isinstance(document, str) or not document.strip():
                    raise RuntimeError(f"Dokumen kosong pada {label}, ID={record_id}")
                if not isinstance(metadata, dict):
                    raise RuntimeError(f"Metadata tidak valid pada {label}, ID={record_id}")
                vector = np.asarray(raw_vector, dtype="<f4").reshape(-1)
                if vector.size == 0 or not np.isfinite(vector).all():
                    raise RuntimeError(f"Embedding kosong/tidak finite pada {label}, ID={record_id}")
                dimensions.add(int(vector.size))
                vectors.append(vector)
                handle.write(_safe_json({
                    "id": str(record_id),
                    "document": document,
                    "metadata": metadata,
                }) + "\n")
                written += 1

    if written != total:
        raise RuntimeError(f"Ekspor {label} tidak lengkap: {written}/{total}.")
    if len(dimensions) > 1:
        raise RuntimeError(f"Dimensi embedding collection {label} tidak konsisten: {sorted(dimensions)}")

    if vectors:
        matrix = np.stack(vectors).astype("<f4", copy=False)
    else:
        matrix = np.empty((0, 0), dtype="<f4")
    np.save(npy_path, matrix, allow_pickle=False)
    return written, int(matrix.shape[1]) if matrix.ndim == 2 and matrix.size else 0


def export_chroma(chroma_path: str | Path, export_dir: str | Path) -> Path:
    """Read-only export of the active Chroma generation into JSONL + NPY."""
    try:
        import chromadb
    except ImportError as exc:
        raise RuntimeError("chromadb belum terpasang pada environment proyek.") from exc

    chroma_path = Path(chroma_path).expanduser().resolve()
    export_dir = Path(export_dir).expanduser().resolve()
    if not chroma_path.exists():
        raise FileNotFoundError(f"Folder ChromaDB tidak ditemukan: {chroma_path}")

    generation, chunk_name, heading_name = _load_active_collection_names(chroma_path)
    client = chromadb.PersistentClient(path=str(chroma_path))
    available = {
        item if isinstance(item, str) else item.name
        for item in client.list_collections()
    }
    missing = [name for name in (chunk_name, heading_name) if name not in available]
    if missing:
        raise RuntimeError(f"Collection aktif tidak ditemukan: {missing}. Generation={generation}")

    export_dir.mkdir(parents=True, exist_ok=True)
    chunk_collection = client.get_collection(name=chunk_name)
    heading_collection = client.get_collection(name=heading_name)

    chunk_count, chunk_dim = _export_collection(
        chunk_collection, "chunks", export_dir / FILES["chunks_jsonl"],
        export_dir / FILES["chunks_vectors"],
    )
    metadata_count, metadata_dim = _export_collection(
        heading_collection, "metadata", export_dir / FILES["metadata_jsonl"],
        export_dir / FILES["metadata_vectors"],
    )

    manifest = {
        "export_version": EXPORT_VERSION,
        "exported_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "chroma_path": str(chroma_path),
        "generation": generation,
        "chunk_collection": chunk_name,
        "metadata_collection": heading_name,
        "counts": {"chunks": chunk_count, "metadata": metadata_count},
        "dimensions": {"chunks": chunk_dim, "metadata": metadata_dim},
        "files": {},
    }
    for key, filename in FILES.items():
        path = export_dir / filename
        manifest["files"][filename] = {
            "size_bytes": path.stat().st_size,
            "sha256": _sha256_file(path),
        }
    manifest_path = export_dir / "export_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\nEKSPOR CHROMADB SELESAI (READ-ONLY)")
    print(f"Generation aktif : {generation}")
    print(f"Collection chunk : {chunk_name} ({chunk_count} record, dimensi {chunk_dim})")
    print(f"Collection metadata: {heading_name} ({metadata_count} record, dimensi {metadata_dim})")
    print(f"Folder export    : {export_dir}")
    print("ChromaDB asli tidak diubah.")
    return export_dir


def load_export(export_dir: str | Path) -> tuple[dict[str, Any], list[dict[str, Any]], np.ndarray, list[dict[str, Any]], np.ndarray]:
    export_dir = Path(export_dir).expanduser().resolve()
    manifest_path = export_dir / "export_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest export tidak ditemukan: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("export_version") != EXPORT_VERSION:
        raise ValueError(f"Versi export tidak didukung: {manifest.get('export_version')}")

    for filename, info in manifest.get("files", {}).items():
        path = export_dir / filename
        if not path.is_file():
            raise FileNotFoundError(f"File export hilang: {path}")
        if path.stat().st_size != int(info["size_bytes"]):
            raise ValueError(f"Ukuran file export berubah: {filename}")
        if _sha256_file(path) != info["sha256"]:
            raise ValueError(f"Checksum SHA-256 tidak cocok: {filename}")

    chunk_rows = _read_jsonl(export_dir / FILES["chunks_jsonl"])
    metadata_rows = _read_jsonl(export_dir / FILES["metadata_jsonl"])
    chunk_vectors = np.load(export_dir / FILES["chunks_vectors"], allow_pickle=False)
    metadata_vectors = np.load(export_dir / FILES["metadata_vectors"], allow_pickle=False)

    if chunk_vectors.ndim != 2 or len(chunk_rows) != chunk_vectors.shape[0]:
        raise ValueError("Jumlah record chunk JSONL tidak cocok dengan matriks embedding chunk.")
    if metadata_vectors.ndim != 2 or len(metadata_rows) != metadata_vectors.shape[0]:
        raise ValueError("Jumlah record metadata JSONL tidak cocok dengan matriks embedding metadata.")
    for name, matrix in (("chunk", chunk_vectors), ("metadata", metadata_vectors)):
        if matrix.size and not np.isfinite(matrix).all():
            raise ValueError(f"Embedding {name} memiliki NaN/Infinity.")
    if len({row.get("id") for row in chunk_rows}) != len(chunk_rows):
        raise ValueError("ID chunk duplikat di berkas export.")
    if len({row.get("id") for row in metadata_rows}) != len(metadata_rows):
        raise ValueError("ID metadata duplikat di berkas export.")
    return manifest, chunk_rows, chunk_vectors, metadata_rows, metadata_vectors


def _metadata_records(rows: list[dict[str, Any]], vectors: np.ndarray) -> dict[str, dict[str, Any]]:
    masters: dict[str, dict[str, Any]] = {}
    submasters: dict[str, dict[str, Any]] = {}
    aliases: dict[str, dict[str, Any]] = {}

    for row, vector in zip(rows, vectors):
        record_id = str(row["id"])
        document = row["document"]
        meta = row.get("metadata") or {}
        kind = str(meta.get("type") or "").casefold()
        if not isinstance(document, str) or not document.strip():
            raise ValueError(f"Teks embedding metadata kosong: {record_id}")
        vector = np.asarray(vector, dtype="<f4").reshape(-1)
        if vector.size == 0 or not np.isfinite(vector).all():
            raise ValueError(f"Vector metadata tidak valid: {record_id}")

        if kind == "heading":
            heading_id = str(meta.get("heading_id") or record_id)
            heading_text = meta.get("heading")
            if record_id != heading_id or not isinstance(heading_text, str) or not heading_text.strip():
                raise ValueError(f"Record Heading tidak konsisten: ID={record_id}")
            masters[heading_id] = {
                "id": heading_id, "text": " ".join(heading_text.split()),
                "embedding_input": document, "vector": vector,
                "content_hash": meta.get("content_hash"),
            }
        elif kind == "subheading":
            subheading_id = str(meta.get("subheading_id") or record_id)
            heading_id = meta.get("heading_id")
            heading_text = meta.get("heading")
            subheading_text = meta.get("subheading")
            if record_id != subheading_id or not heading_id or not all(
                isinstance(v, str) and v.strip() for v in (heading_text, subheading_text)
            ):
                raise ValueError(f"Record Subheading tidak konsisten: ID={record_id}")
            submasters[subheading_id] = {
                "id": subheading_id, "heading_id": str(heading_id),
                "heading_text": " ".join(heading_text.split()),
                "text": " ".join(subheading_text.split()),
                "embedding_input": document, "vector": vector,
                "content_hash": meta.get("content_hash"),
                "description": meta.get("description"),
                "examples": meta.get("examples"),
            }
        elif kind == "alias":
            alias_id = str(meta.get("alias_id") or record_id)
            heading_id = meta.get("heading_id")
            alias_text = meta.get("alias")
            scope = str(meta.get("alias_scope") or "").upper()
            subheading_id = meta.get("subheading_id")
            if alias_id != record_id or not heading_id or not isinstance(alias_text, str) or not alias_text.strip():
                raise ValueError(f"Record Alias tidak konsisten: ID={record_id}")
            if scope not in {"HEADING", "SUBHEADING"}:
                raise ValueError(f"alias_scope tidak dikenal untuk {record_id}: {scope}")
            if scope == "HEADING" and subheading_id is not None:
                raise ValueError(f"Alias Heading memiliki subheading_id: {record_id}")
            if scope == "SUBHEADING" and not subheading_id:
                raise ValueError(f"Alias Subheading kehilangan subheading_id: {record_id}")
            aliases[alias_id] = {
                "id": alias_id, "scope": scope, "heading_id": str(heading_id),
                "subheading_id": str(subheading_id) if subheading_id else None,
                "text": " ".join(alias_text.split()),
                "embedding_input": document, "vector": vector,
            }
        else:
            raise ValueError(f"Jenis record metadata tidak dikenal: {kind!r}, ID={record_id}")

    for alias in aliases.values():
        if alias["heading_id"] not in masters:
            raise ValueError(f"Alias menunjuk Heading yang tidak ada: {alias['id']}")
        if alias["scope"] == "SUBHEADING" and alias["subheading_id"] not in submasters:
            raise ValueError(f"Alias menunjuk Subheading yang tidak ada: {alias['id']}")
    for sub in submasters.values():
        if sub["heading_id"] not in masters:
            raise ValueError(f"Subheading menunjuk Heading yang tidak ada: {sub['id']}")
    return {"headings": masters, "subheadings": submasters, "aliases": aliases}


def _build_source_sections(chunk_rows: list[dict[str, Any]], vectors: np.ndarray) -> dict[str, dict[str, Any]]:
    sources: dict[str, dict[str, Any]] = {}
    section_fields = (
        "source_id", "source_file", "document", "category", "section_id",
        "heading_id", "heading", "subheading_id", "subheading",
        "subheading_occurrence", "page_start", "page_end",
    )

    for row, vector in zip(chunk_rows, vectors):
        record_id = str(row["id"])
        retrieval_text = row.get("document")
        meta = row.get("metadata") or {}
        if not isinstance(retrieval_text, str) or not retrieval_text.strip():
            raise ValueError(f"retrieval_text kosong: {record_id}")
        if str(meta.get("content_chunk_id") or "") != record_id:
            raise ValueError(f"content_chunk_id tidak sama dengan ID Chroma: {record_id}")
        missing = [key for key in section_fields if meta.get(key) is None]
        if missing:
            raise ValueError(f"Metadata chunk {record_id} tidak lengkap: {', '.join(missing)}")

        source_id = str(meta["source_id"]).strip()
        source_file = str(meta["source_file"]).strip()
        if not source_id or not source_file:
            raise ValueError(f"source_id/source_file kosong pada chunk {record_id}; migrasi dihentikan agar PDF tidak tertukar.")
        heading_id, subheading_id = str(meta["heading_id"]), str(meta["subheading_id"])
        heading, subheading = str(meta["heading"]), str(meta["subheading"])
        document, category = str(meta["document"]), str(meta["category"])
        if not all(v.strip() for v in (heading_id, subheading_id, heading, subheading, document, category)):
            raise ValueError(f"Metadata label kosong pada chunk {record_id}")

        expected_prefix = (
            f"Dokumen: {document}\nKategori: {category}\nHeading: {heading}\n"
            f"Subheading: {subheading}\n\nInformasi:\n"
        )
        if not retrieval_text.startswith(expected_prefix):
            raise ValueError(
                f"Prefix retrieval_text tidak cocok dengan metadata chunk {record_id}. "
                "display_text tidak bisa dipisahkan dengan aman; tidak ada data yang diimpor."
            )
        display_text = retrieval_text[len(expected_prefix):].strip()
        if not display_text:
            raise ValueError(f"display_text hasil ekstraksi kosong: {record_id}")

        try:
            section_id = int(meta["section_id"])
            chunk_index = int(meta["chunk_index"])
            total_chunks = int(meta["total_chunks"])
            occurrence = int(meta["subheading_occurrence"])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"section/chunk occurrence bukan integer pada {record_id}") from exc
        if min(section_id, chunk_index, total_chunks, occurrence) < 1:
            raise ValueError(f"Nomor section/chunk tidak valid pada {record_id}")

        vector = np.asarray(vector, dtype="<f4").reshape(-1)
        if vector.size == 0 or not np.isfinite(vector).all():
            raise ValueError(f"Embedding chunk tidak valid: {record_id}")
        content_hash = meta.get("content_hash")
        if not isinstance(content_hash, str) or not content_hash.strip():
            raise ValueError(f"content_hash kosong pada chunk {record_id}")

        source = sources.setdefault(source_id, {
            "source_id": source_id,
            "source_file": source_file,
            "document": document,
            "sections": {},
        })
        if source["source_file"] != source_file or source["document"] != document:
            raise ValueError(f"Satu source_id memiliki source_file/document berbeda: {source_id}")

        fields = {
            "source_id": source_id, "source_file": source_file,
            "document": document, "category": category,
            "section_id": section_id, "heading_id": heading_id,
            "heading": heading, "subheading_id": subheading_id,
            "subheading": subheading, "subheading_occurrence": occurrence,
            "page_start": meta.get("page_start"), "page_end": meta.get("page_end"),
        }
        section = source["sections"].setdefault(section_id, {
            **fields, "chunks": [],
        })
        for key, value in fields.items():
            if section.get(key) != value:
                raise ValueError(f"Metadata section {section_id} tidak konsisten pada {source_id}: {key}")

        section["chunks"].append({
            "chunk_id": record_id,
            "chunk_index": chunk_index,
            "total_chunks": total_chunks,
            "display_text": display_text,
            "retrieval_text": retrieval_text,
            "content_hash": content_hash,
            "embedding_input_hash": _sha256_bytes(retrieval_text),
            "page_start": meta.get("page_start"),
            "page_end": meta.get("page_end"),
            "vector": vector,
        })

    for source in sources.values():
        ordered_sections = [source["sections"][key] for key in sorted(source["sections"])]
        if not ordered_sections:
            raise ValueError(f"Sumber tidak memiliki section: {source['source_id']}")
        for section in ordered_sections:
            chunks = sorted(section["chunks"], key=lambda item: item["chunk_index"])
            indexes = [item["chunk_index"] for item in chunks]
            totals = {item["total_chunks"] for item in chunks}
            if indexes != list(range(1, len(chunks) + 1)) or totals != {len(chunks)}:
                raise ValueError(
                    f"Chunk index/total tidak lengkap pada source={source['source_id']} "
                    f"section={section['section_id']}: indexes={indexes}, totals={totals}"
                )
            section["chunks"] = chunks
        source["sections"] = ordered_sections
    return sources


def _heading_occurrence_groups(source: dict[str, Any]) -> list[dict[str, Any]]:
    groups: list[dict[str, Any]] = []
    previous_section_id: int | None = None
    current: dict[str, Any] | None = None
    for section in source["sections"]:
        new_occurrence = (
            current is None
            or section["heading_id"] != current["heading_id"]
            or previous_section_id is None
            or section["section_id"] != previous_section_id + 1
        )
        if new_occurrence:
            current = {"heading_id": section["heading_id"], "sections": []}
            groups.append(current)
        current["sections"].append(section)
        previous_section_id = section["section_id"]
    return groups


def _document_file_info(source_file: str) -> tuple[str, str, str | None, int | None]:
    raw = Path(source_file.replace("\\", "/"))
    path = raw if raw.is_absolute() else Path(PDF_FOLDER).expanduser() / raw
    path = path.resolve()
    original = raw.name or path.name
    if not original:
        raise ValueError(f"Nama file PDF tidak dapat ditentukan dari source_file={source_file!r}")
    if path.is_file():
        return str(path), original, _sha256_file(path), path.stat().st_size
    # Konten tetap dapat dimigrasikan meski PDF fisik tidak ada pada mesin ini.
    return str(path), original, None, None


def _backup_database(db_path: Path) -> Path | None:
    if not db_path.exists() or db_path.stat().st_size == 0:
        return None
    backup_dir = db_path.parent / "backups"
    backup_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_path = backup_dir / f"{db_path.stem}_before_chroma_migration_{stamp}{db_path.suffix}"
    source = sqlite3.connect(str(db_path))
    target = sqlite3.connect(str(backup_path))
    try:
        source.backup(target)
    finally:
        target.close()
        source.close()
    return backup_path


def _assert_empty_v2_database(db_path: Path) -> None:
    with closing(sqlite3.connect(str(db_path))) as conn:
        conn.row_factory = sqlite3.Row
        version = int(conn.execute("PRAGMA user_version").fetchone()[0])
        if version != SCHEMA_VERSION:
            raise RuntimeError(f"Database target bukan schema V2 (user_version={version}).")
        tables = {
            row[0] for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            )
        }
        missing = sorted(set(EXPECTED_TABLES) - tables)
        if missing:
            raise RuntimeError(f"Tabel schema V2 belum lengkap: {missing}")
        counts = {
            table: int(conn.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0])
            for table in EXPECTED_TABLES
        }
        nonempty = {table: count for table, count in counts.items() if count}
        if nonempty:
            raise RuntimeError(
                "Database tujuan sudah berisi data dan tidak akan ditimpa. "
                f"Jumlah record saat ini: {nonempty}. Gunakan DB target baru yang kosong."
            )


def import_into_sqlite(
    export_dir: str | Path,
    db_path: str | Path,
    embedding_model: str = MODEL_UNVERIFIED,
    task_type: str = "",
    confirm_model: bool = False,
) -> dict[str, Any]:
    manifest, chunk_rows, chunk_vectors, metadata_rows, metadata_vectors = load_export(export_dir)
    if not isinstance(embedding_model, str) or not embedding_model.strip():
        raise ValueError("embedding_model wajib berupa teks nonkosong.")
    if not isinstance(task_type, str):
        raise ValueError("task_type harus berupa string.")

    masters = _metadata_records(metadata_rows, metadata_vectors)
    sources = _build_source_sections(chunk_rows, chunk_vectors)

    # Pastikan semua label pada chunk cocok dengan master Heading/Subheading Chroma.
    for source in sources.values():
        for section in source["sections"]:
            heading = masters["headings"].get(section["heading_id"])
            subheading = masters["subheadings"].get(section["subheading_id"])
            if heading is None or subheading is None:
                raise ValueError(
                    f"Master Heading/Subheading tidak ditemukan untuk source={source['source_id']} "
                    f"section={section['section_id']}"
                )
            if heading["text"] != section["heading"]:
                raise ValueError(f"Nama Heading tidak cocok dengan metadata master: {section['heading_id']}")
            if subheading["heading_id"] != section["heading_id"] or subheading["text"] != section["subheading"]:
                raise ValueError(f"Relasi/nama Subheading tidak cocok: {section['subheading_id']}")

    # Siapkan semua occurrence sebelum membuka transaksi.
    occurrence_map: dict[str, list[dict[str, Any]]] = {}
    relation_counts = {"document_headings": 0, "document_subheadings": 0}
    for source_id, source in sources.items():
        heading_groups = _heading_occurrence_groups(source)
        heading_occurrence_counts: dict[str, int] = defaultdict(int)
        prepared_groups = []
        for heading_order, group in enumerate(heading_groups, start=1):
            heading_id = group["heading_id"]
            heading_occurrence_counts[heading_id] += 1
            document_heading_id = "DH-" + _sha256_bytes(
                f"{source_id}|{heading_id}|{heading_occurrence_counts[heading_id]}"
            )[:24]
            section_items = []
            for sub_order, section in enumerate(group["sections"], start=1):
                document_subheading_id = "DSH-" + _sha256_bytes(
                    f"{source_id}|{section['section_id']}|{section['subheading_id']}|{section['subheading_occurrence']}"
                )[:24]
                section_items.append({
                    "section": section,
                    "document_subheading_id": document_subheading_id,
                    "display_order": sub_order,
                })
            page_starts = [s["page_start"] for s in group["sections"] if s["page_start"] is not None]
            page_ends = [s["page_end"] for s in group["sections"] if s["page_end"] is not None]
            prepared_groups.append({
                "document_heading_id": document_heading_id,
                "heading_id": heading_id,
                "occurrence_no": heading_occurrence_counts[heading_id],
                "display_order": heading_order,
                "page_start": min(page_starts) if page_starts else None,
                "page_end": max(page_ends) if page_ends else None,
                "sections": section_items,
            })
        occurrence_map[source_id] = prepared_groups
        relation_counts["document_headings"] += len(prepared_groups)
        relation_counts["document_subheadings"] += sum(len(g["sections"]) for g in prepared_groups)

    # Vectors in one Chroma collection must be shape-compatible.
    for label, matrix in (("chunks", chunk_vectors), ("metadata", metadata_vectors)):
        if matrix.size and not np.isfinite(matrix).all():
            raise ValueError(f"Matriks {label} mengandung nilai tidak finite.")

    db_path = Path(db_path).expanduser().resolve()
    db_path.parent.mkdir(parents=True, exist_ok=True)
    backup_path = _backup_database(db_path)
    initialize_database(db_path)
    _assert_empty_v2_database(db_path)

    expected = {
        "documents": len(sources),
        "headings": len(masters["headings"]),
        "document_headings": relation_counts["document_headings"],
        "subheadings": len(masters["subheadings"]),
        "document_subheadings": relation_counts["document_subheadings"],
        "chunks": len(chunk_rows),
        "chunk_embeddings": len(chunk_rows),
        "aliases": len(masters["aliases"]),
        "heading_embeddings": len(masters["headings"]),
        "subheading_embeddings": len(masters["subheadings"]),
        "alias_embeddings": len(masters["aliases"]),
        "ingestion_batches": len(sources),
    }

    now = utc_now()
    counts: dict[str, int] = defaultdict(int)
    missing_pdf_files = 0
    actor = {"actor_name": ACTOR_NAME, "actor_type": ACTOR_TYPE}

    conn = connect(db_path)
    try:
        with transaction(conn):
            # 1. Master Heading.
            for heading_id, heading in masters["headings"].items():
                normalized = _normalize(heading["text"])
                conn.execute(
                    "INSERT INTO headings (heading_id, heading_text, normalized_text, embedding_input_hash, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?)",
                    (heading_id, heading["text"], normalized, _sha256_bytes(heading["embedding_input"]), now, now),
                )
                write_audit_log(
                    conn, **actor, action="RESTORE", entity_type="headings", entity_id=heading_id,
                    changed_fields=["heading_text", "normalized_text", "embedding_input_hash"],
                    old_values={}, new_values={"heading_text": heading["text"], "normalized_text": normalized},
                    description="Memulihkan master Heading dari collection ChromaDB saat migrasi SQLite V2.",
                )
                counts["headings"] += 1

            # 2. Master Subheading.
            for sub_id, sub in masters["subheadings"].items():
                normalized = _normalize(sub["text"])
                conn.execute(
                    "INSERT INTO subheadings (subheading_id, heading_id, subheading_text, normalized_text, embedding_input_hash, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (sub_id, sub["heading_id"], sub["text"], normalized, _sha256_bytes(sub["embedding_input"]), now, now),
                )
                write_audit_log(
                    conn, **actor, action="RESTORE", entity_type="subheadings", entity_id=sub_id,
                    changed_fields=["heading_id", "subheading_text", "normalized_text", "embedding_input_hash"],
                    old_values={}, new_values={"heading_id": sub["heading_id"], "subheading_text": sub["text"], "normalized_text": normalized},
                    description="Memulihkan master Subheading dari collection ChromaDB saat migrasi SQLite V2.",
                )
                counts["subheadings"] += 1

            # 3. Alias Heading/Subheading.
            for alias_id, alias in masters["aliases"].items():
                normalized = _normalize(alias["text"])
                conn.execute(
                    "INSERT INTO aliases (alias_id, alias_scope, heading_id, subheading_id, alias_text, normalized_text, embedding_input_hash, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (alias_id, alias["scope"], alias["heading_id"], alias["subheading_id"], alias["text"], normalized, _sha256_bytes(alias["embedding_input"]), now, now),
                )
                write_audit_log(
                    conn, **actor, action="RESTORE", entity_type="aliases", entity_id=alias_id,
                    changed_fields=["alias_scope", "heading_id", "subheading_id", "alias_text", "normalized_text", "embedding_input_hash"],
                    old_values={}, new_values={"alias_scope": alias["scope"], "heading_id": alias["heading_id"], "subheading_id": alias["subheading_id"], "alias_text": alias["text"]},
                    description="Memulihkan alias dari collection ChromaDB saat migrasi SQLite V2.",
                )
                counts["aliases"] += 1

            # 4. Dokumen, batch, dan seluruh relasi per sumber PDF.
            for source_id, source in sources.items():
                file_path, original_filename, file_hash, file_size = _document_file_info(source["source_file"])
                if file_hash is None:
                    missing_pdf_files += 1
                batch_id = "BATCH-MIG-" + _sha256_bytes(source_id)[:20]
                conn.execute(
                    "INSERT INTO documents (document_id, original_filename, stored_filename, file_path, file_sha256, file_size_bytes, mime_type, status, uploaded_by_id, uploaded_by_name, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, 'application/pdf', 'ACTIVE', NULL, ?, ?, ?)",
                    (source_id, original_filename, original_filename, file_path, file_hash, file_size, ACTOR_NAME, now, now),
                )
                summary = {
                    "migration_source": "ChromaDB",
                    "generation": manifest.get("generation"),
                    "source_file": source["source_file"],
                    "chunk_count": sum(len(s["chunks"]) for s in source["sections"]),
                    "section_count": len(source["sections"]),
                    "heading_occurrences": len(occurrence_map[source_id]),
                }
                conn.execute(
                    "INSERT INTO ingestion_batches (batch_id, document_id, operation, status, started_by_id, started_by_name, actor_type, started_at, finished_at, file_hash_before, file_hash_after, result_summary, error_message) VALUES (?, ?, 'RESTORE', 'SUCCEEDED', NULL, ?, 'SYSTEM', ?, ?, NULL, ?, ?, NULL)",
                    (batch_id, source_id, ACTOR_NAME, now, now, file_hash, json.dumps(summary, ensure_ascii=False)),
                )
                write_audit_log(
                    conn, **actor, action="RESTORE", entity_type="documents", entity_id=source_id,
                    document_id=source_id, batch_id=batch_id,
                    changed_fields=["original_filename", "file_path", "file_sha256", "status"],
                    old_values={}, new_values={"original_filename": original_filename, "file_path": file_path, "file_sha256": file_hash, "status": "ACTIVE"},
                    description=(f"Memulihkan data PDF '{original_filename}' dari ChromaDB: "
                                 f"{summary['chunk_count']} chunk, {summary['section_count']} subheading occurrence."),
                )
                write_audit_log(
                    conn, **actor, action="RESTORE", entity_type="ingestion_batches", entity_id=batch_id,
                    document_id=source_id, batch_id=batch_id,
                    changed_fields=["operation", "status", "result_summary"], old_values={},
                    new_values={"operation": "RESTORE", "status": "SUCCEEDED", "result_summary": summary},
                    description="Batch migrasi ChromaDB ke SQLite V2 selesai.",
                )
                counts["documents"] += 1
                counts["ingestion_batches"] += 1

                for group in occurrence_map[source_id]:
                    dh_id = group["document_heading_id"]
                    conn.execute(
                        "INSERT INTO document_headings (document_heading_id, document_id, heading_id, occurrence_no, display_order, page_start, page_end, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                        (dh_id, source_id, group["heading_id"], group["occurrence_no"], group["display_order"], group["page_start"], group["page_end"], now),
                    )
                    write_audit_log(
                        conn, **actor, action="RESTORE", entity_type="document_headings", entity_id=dh_id,
                        document_id=source_id, batch_id=batch_id,
                        changed_fields=["document_id", "heading_id", "occurrence_no", "display_order", "page_start", "page_end"],
                        old_values={}, new_values={"document_id": source_id, "heading_id": group["heading_id"], "occurrence_no": group["occurrence_no"], "display_order": group["display_order"]},
                        description="Memulihkan kemunculan Heading pada dokumen dari metadata ChromaDB.",
                    )
                    counts["document_headings"] += 1

                    for sub_item in group["sections"]:
                        section = sub_item["section"]
                        ds_id = sub_item["document_subheading_id"]
                        conn.execute(
                            "INSERT INTO document_subheadings (document_subheading_id, document_heading_id, subheading_id, heading_id, occurrence_no, display_order, page_start, page_end, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                            (ds_id, dh_id, section["subheading_id"], group["heading_id"], section["subheading_occurrence"], sub_item["display_order"], section["page_start"], section["page_end"], now),
                        )
                        write_audit_log(
                            conn, **actor, action="RESTORE", entity_type="document_subheadings", entity_id=ds_id,
                            document_id=source_id, batch_id=batch_id,
                            changed_fields=["document_heading_id", "subheading_id", "heading_id", "occurrence_no", "display_order", "page_start", "page_end"],
                            old_values={}, new_values={"document_heading_id": dh_id, "subheading_id": section["subheading_id"], "heading_id": group["heading_id"], "occurrence_no": section["subheading_occurrence"], "display_order": sub_item["display_order"]},
                            description="Memulihkan kemunculan Subheading pada dokumen dari metadata ChromaDB.",
                        )
                        counts["document_subheadings"] += 1

                        for item in section["chunks"]:
                            conn.execute(
                                "INSERT INTO chunks (chunk_id, document_subheading_id, chunk_index, total_chunks, display_text, retrieval_text, content_hash, embedding_input_hash, page_start, page_end, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                                (item["chunk_id"], ds_id, item["chunk_index"], item["total_chunks"], item["display_text"], item["retrieval_text"], item["content_hash"], item["embedding_input_hash"], item["page_start"], item["page_end"], now, now),
                            )
                            write_audit_log(
                                conn, **actor, action="RESTORE", entity_type="chunks", entity_id=item["chunk_id"],
                                document_id=source_id, batch_id=batch_id,
                                changed_fields=["document_subheading_id", "chunk_index", "total_chunks", "display_text", "retrieval_text", "content_hash", "embedding_input_hash"],
                                old_values={}, new_values={"document_subheading_id": ds_id, "chunk_index": item["chunk_index"], "total_chunks": item["total_chunks"], "content_hash": item["content_hash"]},
                                description="Memulihkan chunk dan retrieval_text dari ChromaDB.",
                            )
                            counts["chunks"] += 1

                            vector = item["vector"]
                            blob = np.asarray(vector, dtype="<f4").tobytes(order="C")
                            dimension = int(vector.size)
                            input_hash = item["embedding_input_hash"]
                            conn.execute(
                                "INSERT INTO chunk_embeddings (chunk_id, embedding_model, task_type, vector, vector_dimension, input_hash, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                                (item["chunk_id"], embedding_model.strip(), task_type.strip(), blob, dimension, input_hash, now),
                            )
                            write_audit_log(
                                conn, **actor, action="RESTORE", entity_type="chunk_embeddings",
                                entity_id=f"{item['chunk_id']}::{embedding_model.strip()}::{task_type.strip()}",
                                document_id=source_id, batch_id=batch_id,
                                changed_fields=["embedding_model", "task_type", "vector_dimension", "input_hash"],
                                old_values={}, new_values={"embedding_model": embedding_model.strip(), "task_type": task_type.strip(), "vector_dimension": dimension, "input_hash": input_hash, "vector_sha256": hashlib.sha256(blob).hexdigest()},
                                description="Memulihkan vector embedding chunk dari ChromaDB tanpa membuat ulang embedding.",
                            )
                            counts["chunk_embeddings"] += 1

            # 5. Embedding metadata Heading/Subheading/Alias.
            metadata_specs = (
                ("headings", "heading_embeddings", "heading_id"),
                ("subheadings", "subheading_embeddings", "subheading_id"),
                ("aliases", "alias_embeddings", "alias_id"),
            )
            for kind, table, id_column in metadata_specs:
                for entity_id, entity in masters[kind].items():
                    input_text = entity["embedding_input"]
                    input_hash = _sha256_bytes(input_text)
                    vector = entity["vector"]
                    blob = np.asarray(vector, dtype="<f4").tobytes(order="C")
                    dimension = int(vector.size)
                    conn.execute(
                        f"INSERT INTO {table} ({id_column}, embedding_model, task_type, vector, vector_dimension, input_hash, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                        (entity_id, embedding_model.strip(), task_type.strip(), blob, dimension, input_hash, now),
                    )
                    write_audit_log(
                        conn, **actor, action="RESTORE", entity_type=table,
                        entity_id=f"{entity_id}::{embedding_model.strip()}::{task_type.strip()}",
                        changed_fields=["embedding_model", "task_type", "vector_dimension", "input_hash"],
                        old_values={}, new_values={"embedding_model": embedding_model.strip(), "task_type": task_type.strip(), "vector_dimension": dimension, "input_hash": input_hash, "vector_sha256": hashlib.sha256(blob).hexdigest()},
                        description=f"Memulihkan vector embedding metadata {kind.rstrip('s')} dari ChromaDB.",
                    )
                    counts[table] += 1

            write_audit_log(
                conn, **actor, action="RESTORE", entity_type="chroma_migration",
                entity_id=f"sqlite-v2-{_sha256_bytes(str(now))[:16]}",
                changed_fields=["generation", "embedding_model_label", "counts"],
                old_values={},
                new_values={"generation": manifest.get("generation"), "embedding_model_label": embedding_model.strip(), "counts": dict(counts)},
                description="Migrasi aktif ChromaDB ke Knowledge Base SQLite schema V2.",
            )

            # Periksa hasil saat transaksi masih terbuka; kegagalan di sini
            # membuat seluruh import otomatis di-rollback.
            integrity_tx = conn.execute("PRAGMA integrity_check").fetchone()[0]
            fk_errors_tx = conn.execute("PRAGMA foreign_key_check").fetchall()
            actual_tx = {
                table: int(conn.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0])
                for table in EXPECTED_TABLES
            }
            mismatches_tx = {
                table: {"expected": value, "actual": actual_tx[table]}
                for table, value in expected.items() if actual_tx[table] != value
            }
            if integrity_tx != "ok" or fk_errors_tx or mismatches_tx:
                raise RuntimeError(
                    "Validasi sebelum commit gagal; transaksi dibatalkan. "
                    f"integrity={integrity_tx}; foreign_key_errors={len(fk_errors_tx)}; "
                    f"counts={mismatches_tx}"
                )
    finally:
        conn.close()

    # Validasi pasca-commit untuk memastikan file database siap dipakai.
    with closing(sqlite3.connect(str(db_path))) as check:
        check.execute("PRAGMA foreign_keys = ON")
        integrity = check.execute("PRAGMA integrity_check").fetchone()[0]
        fk_errors = check.execute("PRAGMA foreign_key_check").fetchall()
        actual = {
            table: int(check.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0])
            for table in EXPECTED_TABLES
        }
    mismatches = {
        table: {"expected": value, "actual": actual[table]}
        for table, value in expected.items() if actual[table] != value
    }
    if integrity != "ok" or fk_errors or mismatches:
        raise RuntimeError(
            f"Validasi SQLite gagal. integrity={integrity}; foreign_key_errors={len(fk_errors)}; counts={mismatches}"
        )

    report = {
        "database": str(db_path),
        "backup": str(backup_path) if backup_path else None,
        "generation": manifest.get("generation"),
        "embedding_model_label": embedding_model.strip(),
        "embedding_model_verified_by_operator": bool(confirm_model),
        "embedding_model_provenance": "operator-confirmed" if confirm_model else "not-verifiable-from-legacy-chroma-metadata",
        "missing_pdf_files": missing_pdf_files,
        "integrity_check": integrity,
        "foreign_key_errors": len(fk_errors),
        "expected_counts": expected,
        "actual_counts": actual,
        "audit_log_count": actual["audit_logs"],
    }
    report_path = Path(export_dir).expanduser().resolve() / "sqlite_v2_migration_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\nMIGRASI SQLITE V2 SELESAI")
    print(f"Database target : {db_path}")
    print(f"Backup          : {backup_path or '(database baru)'}")
    print(f"Model label     : {embedding_model.strip()}")
    print(f"PDF fisik tidak ditemukan: {missing_pdf_files}")
    print("\nJumlah record:")
    for table in EXPECTED_TABLES:
        print(f"  {table:<25} {actual[table]}")
    print(f"  integrity_check          {integrity}")
    print(f"  foreign_key_check errors {len(fk_errors)}")
    print(f"\nLaporan: {report_path}")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Migrasi ChromaDB aktif ke SQLite Knowledge Base V2.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    export_parser = subparsers.add_parser("export", help="Ekspor collection ChromaDB aktif ke JSONL + NPY.")
    export_parser.add_argument("--chroma-path", default=CHROMA_DB_PATH)
    export_parser.add_argument("--export-dir", default=str(DEFAULT_EXPORT_DIR))

    import_parser = subparsers.add_parser("import", help="Impor berkas export ke SQLite schema V2.")
    import_parser.add_argument("--export-dir", default=str(DEFAULT_EXPORT_DIR))
    import_parser.add_argument("--db", default=KNOWLEDGE_DB_PATH)
    import_parser.add_argument(
        "--embedding-model", default=MODEL_UNVERIFIED,
        help=("Label model untuk vector yang dipertahankan. Chroma saat ini tidak menyimpan "
              "model per-vector; gunakan nama model hanya bila sudah diverifikasi. Default: "
              f"{MODEL_UNVERIFIED}."),
    )
    import_parser.add_argument("--task-type", default="", help="Task type embedding; default kosong (None saat ingestion lama).")
    import_parser.add_argument("--confirm-embedding-model", action="store_true", help="Tandai model sudah diverifikasi operator untuk seluruh vektor di kedua collection. Jangan gunakan hanya berdasarkan dugaan atau .env saat ini.")

    args = parser.parse_args(argv)
    try:
        if args.command == "export":
            export_chroma(args.chroma_path, args.export_dir)
        elif args.command == "import":
            import_into_sqlite(args.export_dir, args.db, args.embedding_model, args.task_type, args.confirm_embedding_model)
        return 0
    except Exception as exc:
        print(f"\n[MIGRATION FAILED] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

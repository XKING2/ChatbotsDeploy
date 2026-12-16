from __future__ import annotations

import hashlib
import json
import sqlite3
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

try:
    import numpy as np
except ImportError as exc:
    raise SystemExit("numpy belum terpasang. Jalankan: pip install numpy") from exc

ROOT = Path.cwd()
EXPORT_DIR = ROOT / "data" / "chroma_export_v2"
DB_PATH = ROOT / "data" / "Knowladge_base" / "knowledge_base.sqlite3"


def norm(value: object) -> str:
    value = unicodedata.normalize("NFKC", str(value or ""))
    return " ".join(value.split()).casefold()


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise RuntimeError(f"JSONL rusak di {path.name}:{line_no}: {exc}")
    return rows


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def vector_sha(vector: object) -> str:
    arr = np.asarray(vector, dtype="<f4").reshape(-1)
    return sha(arr.tobytes(order="C"))


def read_only_connection(path: Path) -> sqlite3.Connection:
    uri = path.resolve().as_uri() + "?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def compare_counter(label: str, left: Counter, right: Counter) -> None:
    common = sum((left & right).values())
    left_only = sum((left - right).values())
    right_only = sum((right - left).values())
    print(f"{label}:")
    print(f"  Cocok              : {common}")
    print(f"  Hanya Chroma export: {left_only}")
    print(f"  Hanya SQLite       : {right_only}")


def main() -> int:
    if not EXPORT_DIR.is_dir():
        print(f"[GAGAL] Folder ekspor tidak ditemukan: {EXPORT_DIR}")
        return 2
    if not DB_PATH.is_file():
        print(f"[GAGAL] Database tidak ditemukan: {DB_PATH}")
        return 2

    manifest = json.loads((EXPORT_DIR / "export_manifest.json").read_text(encoding="utf-8"))
    chunk_rows = read_jsonl(EXPORT_DIR / "chunks.jsonl")
    metadata_rows = read_jsonl(EXPORT_DIR / "metadata.jsonl")
    chunk_vectors = np.load(EXPORT_DIR / "chunks_embeddings.npy", allow_pickle=False)
    metadata_vectors = np.load(EXPORT_DIR / "metadata_embeddings.npy", allow_pickle=False)

    if len(chunk_rows) != len(chunk_vectors):
        raise RuntimeError("Jumlah chunks.jsonl berbeda dari chunks_embeddings.npy")
    if len(metadata_rows) != len(metadata_vectors):
        raise RuntimeError("Jumlah metadata.jsonl berbeda dari metadata_embeddings.npy")

    print("=" * 72)
    print("AUDIT BACA-SAJA: CHROMADB EXPORT vs SQLITE KNOWLEDGE BASE V2")
    print("=" * 72)
    print(f"Database : {DB_PATH}")
    print(f"Export   : {EXPORT_DIR}")
    print(f"Generation Chroma: {manifest.get('generation')}")
    print(f"Export counts    : {manifest.get('counts')}")
    print()

    # Prepared Chroma chunk counters and vector fingerprints keyed by exact text.
    chroma_chunk_texts = Counter()
    chroma_chunk_ids = set()
    chroma_chunk_vectors_by_text: dict[str, Counter] = defaultdict(Counter)
    chroma_sources: dict[str, dict[str, object]] = {}
    for row, vec in zip(chunk_rows, chunk_vectors):
        rid = str(row["id"])
        meta = row.get("metadata") or {}
        text = str(row.get("document") or "")
        chroma_chunk_ids.add(rid)
        chroma_chunk_texts[text] += 1
        chroma_chunk_vectors_by_text[text][vector_sha(vec)] += 1
        sid = str(meta.get("source_id") or "")
        source_file = str(meta.get("source_file") or "")
        if sid:
            source = chroma_sources.setdefault(sid, {"source_file": source_file, "chunks": 0})
            if source["source_file"] != source_file:
                raise RuntimeError(f"Source ID memiliki source_file berbeda: {sid}")
            source["chunks"] = int(source["chunks"]) + 1

    # Prepared Chroma metadata keys and vector fingerprints.
    chroma_meta_keys: dict[str, Counter] = {
        "heading": Counter(), "subheading": Counter(), "alias": Counter()
    }
    chroma_meta_vectors: dict[str, dict[tuple, Counter]] = {
        "heading": defaultdict(Counter),
        "subheading": defaultdict(Counter),
        "alias": defaultdict(Counter),
    }
    chroma_meta_ids: dict[str, set[str]] = {"heading": set(), "subheading": set(), "alias": set()}
    for row, vec in zip(metadata_rows, metadata_vectors):
        meta = row.get("metadata") or {}
        kind = norm(meta.get("type"))
        rid = str(row["id"])
        if kind == "heading":
            key = (norm(meta.get("heading")),)
        elif kind == "subheading":
            key = (norm(meta.get("heading")), norm(meta.get("subheading")))
        elif kind == "alias":
            scope = str(meta.get("alias_scope") or "").upper()
            key = (scope, norm(meta.get("heading")), norm(meta.get("subheading")) if scope == "SUBHEADING" else "", norm(meta.get("alias")))
        else:
            continue
        chroma_meta_keys[kind][key] += 1
        chroma_meta_vectors[kind][key][vector_sha(vec)] += 1
        chroma_meta_ids[kind].add(rid)

    conn = read_only_connection(DB_PATH)
    try:
        version = conn.execute("PRAGMA user_version").fetchone()[0]
        print(f"SQLite schema version: {version}")
        tables = [
            "documents", "headings", "document_headings", "subheadings",
            "document_subheadings", "chunks", "chunk_embeddings", "aliases",
            "heading_embeddings", "subheading_embeddings", "alias_embeddings",
            "ingestion_batches", "audit_logs",
        ]
        print("\n[1] JUMLAH RECORD SQLITE")
        for table in tables:
            count = conn.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0]
            print(f"  {table:<25} {count}")

        db_chunk_rows = conn.execute(
            """SELECT c.chunk_id, c.retrieval_text, c.content_hash, c.chunk_index,
                      d.document_id, d.original_filename,
                      h.heading_text, s.subheading_text,
                      dh.occurrence_no AS heading_occurrence,
                      ds.occurrence_no AS subheading_occurrence
               FROM chunks c
               JOIN document_subheadings ds ON ds.document_subheading_id=c.document_subheading_id
               JOIN document_headings dh ON dh.document_heading_id=ds.document_heading_id
               JOIN documents d ON d.document_id=dh.document_id
               JOIN headings h ON h.heading_id=dh.heading_id
               JOIN subheadings s ON s.subheading_id=ds.subheading_id"""
        ).fetchall()
        db_chunk_embeddings = conn.execute(
            "SELECT chunk_id, embedding_model, task_type, vector, vector_dimension FROM chunk_embeddings"
        ).fetchall()

        db_chunk_texts = Counter(str(row["retrieval_text"]) for row in db_chunk_rows)
        db_chunk_ids = {str(row["chunk_id"]) for row in db_chunk_rows}
        compare_counter("\n[2] KECOCOKAN CHUNK (BERDASARKAN RETRIEVAL TEXT PERSIS)", chroma_chunk_texts, db_chunk_texts)
        print(f"  ID chunk sama      : {len(chroma_chunk_ids & db_chunk_ids)} / {len(chroma_chunk_ids)}")

        db_vectors_by_text: dict[str, Counter] = defaultdict(Counter)
        embedding_by_chunk = {str(row["chunk_id"]): row for row in db_chunk_embeddings}
        for row in db_chunk_rows:
            emb = embedding_by_chunk.get(str(row["chunk_id"]))
            if emb is None:
                continue
            blob = bytes(emb["vector"])
            if int(emb["vector_dimension"]) * 4 != len(blob):
                continue
            db_vectors_by_text[str(row["retrieval_text"])][sha(blob)] += 1
        identical_chunk_vectors = 0
        for text, fingerprints in (chroma_chunk_vectors_by_text.items()):
            available = db_vectors_by_text.get(text, Counter())
            identical_chunk_vectors += sum((fingerprints & available).values())
        print(f"\n[3] EMBEDDING CHUNK IDENTIK: {identical_chunk_vectors} / {len(chunk_rows)}")

        # Compare source PDFs by normalized basename and report stored physical paths.
        db_docs = conn.execute(
            "SELECT document_id, original_filename, file_path, file_sha256, file_size_bytes FROM documents"
        ).fetchall()
        chroma_files = Counter(Path(str(v["source_file"]).replace("\\", "/")).name.casefold() for v in chroma_sources.values())
        db_files = Counter(str(row["original_filename"]).casefold() for row in db_docs)
        print("\n[4] DOKUMEN SUMBER")
        print(f"  PDF pada Chroma : {len(chroma_sources)}")
        print(f"  Dokumen SQLite : {len(db_docs)}")
        compare_counter("  Kecocokan nama file", chroma_files, db_files)
        for source_id, info in sorted(chroma_sources.items()):
            name = Path(str(info["source_file"]).replace("\\", "/")).name.casefold()
            matches = [row for row in db_docs if str(row["original_filename"]).casefold() == name]
            status = "COCOK" if matches else "TIDAK ADA"
            print(f"  [{status}] {source_id} | {info['source_file']} | {info['chunks']} chunk")
        for row in db_docs:
            physical = Path(str(row["file_path"]))
            print(f"  [FILE {'ADA' if physical.is_file() else 'TIDAK ADA'}] {row['original_filename']} -> {physical}")

        # Load DB metadata and semantic keys.
        db_meta_keys: dict[str, Counter] = {
            "heading": Counter(), "subheading": Counter(), "alias": Counter()
        }
        db_meta_rows: dict[str, list[tuple[tuple, str]]] = {"heading": [], "subheading": [], "alias": []}
        for row in conn.execute("SELECT heading_id, heading_text FROM headings"):
            key = (norm(row["heading_text"]),)
            db_meta_keys["heading"][key] += 1
            db_meta_rows["heading"].append((key, str(row["heading_id"])))
        for row in conn.execute(
            """SELECT s.subheading_id, s.subheading_text, h.heading_text
               FROM subheadings s JOIN headings h ON h.heading_id=s.heading_id"""
        ):
            key = (norm(row["heading_text"]), norm(row["subheading_text"]))
            db_meta_keys["subheading"][key] += 1
            db_meta_rows["subheading"].append((key, str(row["subheading_id"])))
        for row in conn.execute(
            """SELECT a.alias_id, a.alias_scope, a.alias_text, h.heading_text, s.subheading_text
               FROM aliases a JOIN headings h ON h.heading_id=a.heading_id
               LEFT JOIN subheadings s ON s.subheading_id=a.subheading_id"""
        ):
            scope = str(row["alias_scope"]).upper()
            key = (scope, norm(row["heading_text"]), norm(row["subheading_text"]) if scope == "SUBHEADING" else "", norm(row["alias_text"]))
            db_meta_keys["alias"][key] += 1
            db_meta_rows["alias"].append((key, str(row["alias_id"])))

        print("\n[5] KECOCOKAN HEADING / SUBHEADING / ALIAS")
        for kind in ("heading", "subheading", "alias"):
            compare_counter(f"  {kind}", chroma_meta_keys[kind], db_meta_keys[kind])
        
        # Metadata vector SHA matches are checked by semantic key, independent of DB IDs.
        vector_table_specs = {
            "heading": ("heading_embeddings", "heading_id", "headings", "heading_id", "heading_text"),
            "subheading": ("subheading_embeddings", "subheading_id", "subheadings", "subheading_id", "subheading_text"),
            "alias": ("alias_embeddings", "alias_id", "aliases", "alias_id", "alias_text"),
        }
        db_meta_vector_fps: dict[str, dict[tuple, Counter]] = {
            "heading": defaultdict(Counter),
            "subheading": defaultdict(Counter),
            "alias": defaultdict(Counter),
        }
        for row in conn.execute(
            """SELECT e.heading_id AS entity_id, e.vector, e.vector_dimension, h.heading_text
               FROM heading_embeddings e JOIN headings h ON h.heading_id=e.heading_id"""
        ):
            if int(row["vector_dimension"]) * 4 == len(row["vector"]):
                db_meta_vector_fps["heading"][(norm(row["heading_text"]),)][sha(bytes(row["vector"]))] += 1
        for row in conn.execute(
            """SELECT e.subheading_id AS entity_id, e.vector, e.vector_dimension,
                      h.heading_text, s.subheading_text
               FROM subheading_embeddings e JOIN subheadings s ON s.subheading_id=e.subheading_id
               JOIN headings h ON h.heading_id=s.heading_id"""
        ):
            if int(row["vector_dimension"]) * 4 == len(row["vector"]):
                key = (norm(row["heading_text"]), norm(row["subheading_text"]))
                db_meta_vector_fps["subheading"][key][sha(bytes(row["vector"]))] += 1
        for row in conn.execute(
            """SELECT e.alias_id AS entity_id, e.vector, e.vector_dimension,
                      a.alias_scope, a.alias_text, h.heading_text, s.subheading_text
               FROM alias_embeddings e JOIN aliases a ON a.alias_id=e.alias_id
               JOIN headings h ON h.heading_id=a.heading_id
               LEFT JOIN subheadings s ON s.subheading_id=a.subheading_id"""
        ):
            if int(row["vector_dimension"]) * 4 == len(row["vector"]):
                scope = str(row["alias_scope"]).upper()
                key = (scope, norm(row["heading_text"]), norm(row["subheading_text"]) if scope == "SUBHEADING" else "", norm(row["alias_text"]))
                db_meta_vector_fps["alias"][key][sha(bytes(row["vector"]))] += 1

        print("\n[6] EMBEDDING METADATA IDENTIK (PER LABEL / PARENT)")
        for kind in ("heading", "subheading", "alias"):
            matched = 0
            for key, fingerprints in chroma_meta_vectors[kind].items():
                matched += sum((fingerprints & db_meta_vector_fps[kind].get(key, Counter())).values())
            total = sum(chroma_meta_keys[kind].values())
            print(f"  {kind:<12}: {matched} / {total}")

        print("\n[7] IDENTITAS DOKUMEN SQLITE")
        chroma_source_ids = set(chroma_sources)
        db_doc_ids = {str(row["document_id"]) for row in db_docs}
        print(f"  Source ID sama dengan document_id: {len(chroma_source_ids & db_doc_ids)} / {len(chroma_source_ids)}")
        print(f"  Source ID hanya Chroma           : {len(chroma_source_ids - db_doc_ids)}")
        print(f"  Document ID hanya SQLite         : {len(db_doc_ids - chroma_source_ids)}")

        integrity = conn.execute("PRAGMA integrity_check").fetchone()[0]
        fk_errors = conn.execute("PRAGMA foreign_key_check").fetchall()
        print("\n[8] INTEGRITAS DATABASE")
        print(f"  integrity_check: {integrity}")
        print(f"  foreign_key_check errors: {len(fk_errors)}")
    finally:
        conn.close()

    print("\nAudit ini hanya membaca data; tidak mengubah database maupun file ekspor.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"\n[AUDIT FAILED] {type(exc).__name__}: {exc}")
        raise

"""Safely switch Retrieval V2's default storage adapter from Chroma to SQLite.

Run from the project root after copying the package files into retrival/:
    python -m retrival.apply_sqlite_backend --check
    python -m retrival.apply_sqlite_backend --apply

The installer verifies every source block before changing anything, writes source
backups under backup/retrieval_pre_sqlite/, and never opens or modifies the KB DB.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BACKUP_ROOT = PROJECT_ROOT / "backup" / "retrieval_pre_sqlite"

REPLACEMENTS: tuple[tuple[str, str, str], ...] = (
    (
        "retrival/retrieval_pipeline.py",
        '''        retriever_options=None,\n    ):\n        if heading_collection is None or chunk_collection is None:\n            from database.chroma_db import heading_collection as db_headings\n            from database.chroma_db import chunk_collection as db_chunks\n            heading_collection = heading_collection or db_headings\n            chunk_collection = chunk_collection or db_chunks\n''',
        '''        retriever_options=None,\n        storage_backend: str = "sqlite",\n    ):\n        if heading_collection is None and chunk_collection is None:\n            storage_backend = str(storage_backend or "sqlite").strip().lower()\n            if storage_backend == "sqlite":\n                from .sqlite_collections import (\n                    SQLiteChunkCollection,\n                    SQLiteHeadingCollection,\n                )\n                heading_collection = SQLiteHeadingCollection()\n                chunk_collection = SQLiteChunkCollection()\n            elif storage_backend == "chroma":\n                # Legacy diagnostic/fallback only; production defaults to SQLite.\n                from database.chroma_db import heading_collection as db_headings\n                from database.chroma_db import chunk_collection as db_chunks\n                heading_collection = db_headings\n                chunk_collection = db_chunks\n            else:\n                raise ValueError("storage_backend harus 'sqlite' atau 'chroma'.")\n        elif heading_collection is None or chunk_collection is None:\n            raise ValueError(\n                "heading_collection dan chunk_collection harus diberikan berpasangan."\n            )\n        else:\n            # Collection injection tetap dipertahankan untuk unit test/eksperimen.\n            storage_backend = "custom"\n''',
    ),
    (
        "retrival/retrieval_pipeline.py",
        '''        self.heading_collection = heading_collection\n        self.chunk_collection = chunk_collection\n        self.understanding = SemanticQueryUnderstanding(\n''',
        '''        self.heading_collection = heading_collection\n        self.chunk_collection = chunk_collection\n        self.storage_backend = storage_backend\n        self.understanding = SemanticQueryUnderstanding(\n''',
    ),
    (
        "retrival/retrieval_pipeline.py",
        '''        if not self.normalizer_fn(question):\n            return self._empty("empty_query")\n\n        mark = clock()\n''',
        '''        if not self.normalizer_fn(question):\n            return self._empty("empty_query")\n\n        # Perubahan dari panel Admin harus terlihat tanpa restart Flask.\n        refresh_heading = getattr(self.heading_collection, "refresh_if_changed", None)\n        if callable(refresh_heading) and refresh_heading():\n            self.understanding.refresh_records()\n\n        mark = clock()\n''',
    ),
    (
        "retrival/semantic_query_understanding.py",
        '''    def get_heading_catalog(self) -> list[dict]:\n        """Return unique top-level headings indexed in ChromaDB."""\n''',
        '''    def refresh_records(self) -> dict:\n        """Reload Heading/Subheading/Alias vectors after the SQLite KB changes."""\n        self._records = self._load_heading_records()\n        return self._records\n\n    def get_heading_catalog(self) -> list[dict]:\n        """Return unique top-level headings indexed in SQLite Knowledge Base."""\n''',
    ),
    (
        "retrival/semantic_retriever.py",
        '''        content = (\n            "Indeks heading utama yang tercatat dalam knowledge base SOP. "\n            "Daftar ini berasal dari record bertipe heading pada koleksi "\n            "knowledge_headings; heading adalah bagian utama dokumen dan "\n''',
        '''        content = (\n            "Indeks heading utama yang tercatat dalam knowledge base SOP. "\n            "Daftar ini berasal dari tabel headings pada SQLite Knowledge Base; "\n            "heading adalah bagian utama dokumen dan "\n''',
    ),
    (
        "retrival/semantic_retriever.py",
        '''            "subheading": metadata.get("subheading"),\n            "chunk_index": metadata.get("chunk_index"),\n            "score": 1.0 - distance_value if distance_value is not None else None,\n''',
        '''            "subheading": metadata.get("subheading"),\n            "chunk_index": metadata.get("chunk_index"),\n            "category": metadata.get("category"),\n            "source": metadata.get("document") or metadata.get("source_file") or metadata.get("source"),\n            "page_start": metadata.get("page_start", metadata.get("page")),\n            "page_end": metadata.get("page_end"),\n            "score": 1.0 - distance_value if distance_value is not None else None,\n''',
    ),
    (
        "userquery/query_embedding.py",
        "from LLM.embedding_service import create_embedding\n",
        "from database.embedding import create_embedding\n",
    ),
    (
        "database/embedding.py",
        '''EMBEDDING_ROUTES = [\n    {"name": "Primary", "api_key": _conf("GEMINI_API_KEY_1", None), "model": EMBEDDING_MODEL_1},\n''',
        '''EMBEDDING_ROUTES = [\n    {"name": "Primary", "api_key": _conf("GEMINI_API_KEY_1", None) or _conf("GEMINI_API_KEY", None), "model": EMBEDDING_MODEL_1},\n''',
    ),
    (
        "retrival/test_retrieval_v2.py",
        '''        from database.chroma_db import heading_collection, chunk_collection\n        import retrival.retrieval_pipeline as pipeline_module\n''',
        '''        import retrival.retrieval_pipeline as pipeline_module\n''',
    ),
    (
        "retrival/test_retrieval_v2.py",
        '''    print(f"Reranker mode     : {pipeline_module.RERANK_MODE}")\n    print(f"Heading records   : {safe_count(heading_collection, 'heading')}")\n    print(f"Chunk records     : {safe_count(chunk_collection, 'chunk')}")\n''',
        '''    print(f"Reranker mode     : {pipeline_module.RERANK_MODE}")\n''',
    ),
    (
        "retrival/test_retrieval_v2.py",
        '''        pipeline = RetrievalPipeline(\n            heading_collection=heading_collection,\n            chunk_collection=chunk_collection,\n            top_k=args.top_k,\n        )\n''',
        '''        pipeline = RetrievalPipeline(top_k=args.top_k, storage_backend="sqlite")\n''',
    ),
    (
        "retrival/test_retrieval_v2.py",
        '''        return 3\n\n    # Instrument embedding calls without changing the retrieval algorithm.\n''',
        '''        return 3\n\n    print(f"Heading records   : {safe_count(pipeline.heading_collection, 'heading')}")\n    print(f"Chunk records     : {safe_count(pipeline.chunk_collection, 'chunk')}")\n\n    # Instrument embedding calls without changing the retrieval algorithm.\n''',
    ),
)


def prepare_updates(root: Path = PROJECT_ROOT) -> tuple[dict[Path, str], list[str]]:
    """Validate every expected source block and return modified contents."""
    cache: dict[Path, str] = {}
    changed: list[str] = []
    errors: list[str] = []

    for relative, old, new in REPLACEMENTS:
        path = root / relative
        if not path.is_file():
            errors.append(f"File tidak ditemukan: {relative}")
            continue
        current = cache.get(path)
        if current is None:
            current = path.read_text(encoding="utf-8")

        old_count = current.count(old)
        if old_count == 1:
            current = current.replace(old, new, 1)
            cache[path] = current
            if relative not in changed:
                changed.append(relative)
            continue

        # Idempotent support: already-applied replacement is accepted.
        if old_count == 0 and current.count(new) == 1:
            cache[path] = current
            continue

        errors.append(
            f"Blok sumber tidak cocok atau tidak unik di {relative} "
            f"(old={old_count}, new={current.count(new)}). "
            "Tidak ada file yang diubah. Cocokkan branch lokal dengan GitHub main."
        )

    if errors:
        raise RuntimeError("\n".join(errors))
    return cache, changed


def apply(root: Path = PROJECT_ROOT) -> list[str]:
    updates, changed = prepare_updates(root)
    if not changed:
        return []

    # Save exact source backups only after all replacements have passed validation.
    backup_root = root / "backup" / "retrieval_pre_sqlite"
    for relative in changed:
        source = root / relative
        backup = backup_root / relative
        backup.parent.mkdir(parents=True, exist_ok=True)
        if not backup.exists():
            backup.write_text(source.read_text(encoding="utf-8"), encoding="utf-8")

    written: list[Path] = []
    try:
        for path, content in updates.items():
            if content == path.read_text(encoding="utf-8"):
                continue
            temporary = path.with_suffix(path.suffix + ".sqlite-retrieval.tmp")
            temporary.write_text(content, encoding="utf-8", newline="\n")
            os.replace(temporary, path)
            written.append(path)
    except Exception:
        # Restore source files in case a disk error interrupts a multi-file update.
        for relative in changed:
            path = root / relative
            backup = BACKUP_ROOT / relative
            if backup.is_file():
                path.write_text(backup.read_text(encoding="utf-8"), encoding="utf-8")
        raise
    return changed


def main() -> int:
    parser = argparse.ArgumentParser(description="Apply SQLite backend to Retrieval V2.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="Validasi kecocokan source tanpa mengubah file.")
    mode.add_argument("--apply", action="store_true", help="Terapkan perubahan setelah validasi seluruh source.")
    args = parser.parse_args()

    try:
        updates, changed = prepare_updates()
        if args.check:
            print("SQLITE RETRIEVAL PATCH CHECK: READY")
            print("File yang akan disesuaikan:")
            for relative in changed:
                print(f"  - {relative}")
            if not changed:
                print("Semua perubahan sudah pernah diterapkan.")
            return 0

        applied = apply()
        if applied:
            print("SQLITE RETRIEVAL PATCH: APPLIED")
            for relative in applied:
                print(f"  - {relative}")
            print(f"Backup source: {BACKUP_ROOT}")
        else:
            print("SQLite retrieval backend sudah diterapkan; tidak ada perubahan baru.")
        return 0
    except Exception as exc:
        print(f"[PATCH ERROR] {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

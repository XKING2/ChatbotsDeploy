#!/usr/bin/env python3
"""Vercel preflight v2: isolate KB and Flask-SQLAlchemy connections.

Read-only checks only. No schema migrations or data changes.
Run from the repository root:
    python vercel_preflight_v2.py
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("VERCEL", "1")
os.environ.setdefault("KANIMCHAT_SKIP_STARTUP_SCHEMA_SETUP", "1")


def _pool_status(engine, label: str) -> None:
    try:
        print(f"[POOL] {label}: {engine.pool.status()}")
    except Exception as exc:
        print(f"[POOL] {label}: unavailable ({type(exc).__name__})")


def _require(name: str, value) -> bool:
    ok = bool(value.strip()) if isinstance(value, str) else bool(value)
    print(f"[{'OK' if ok else 'FAIL'}] {name}")
    return ok


def main() -> int:
    try:
        import config
    except Exception as exc:
        print(f"[FAIL] Import config: {type(exc).__name__}: {exc}")
        return 2

    checks = [
        ("DATABASE_URL", config.DATABASE_URL),
        ("KB_DATABASE_URL", config.KB_DATABASE_URL),
        ("SUPABASE_URL", config.SUPABASE_URL),
        ("SUPABASE_SECRET_KEY", config.SUPABASE_SECRET_KEY),
        ("SUPABASE_PUBLISHABLE_KEY", config.SUPABASE_PUBLISHABLE_KEY),
        ("EMBEDDING_MODEL_1", config.EMBEDDING_MODEL_1),
        ("FLASK_SECRET_KEY", os.getenv("FLASK_SECRET_KEY", "")),
        ("GEMINI_API_KEY (salah satu dari enam key)", any(
            os.getenv(f"GEMINI_API_KEY{suffix}", "").strip()
            for suffix in ("", "_1", "_2", "_3", "_4", "_5")
        )),
    ]
    missing = [name for name, value in checks if not _require(name, value)]
    if missing:
        print("[FAIL] Environment belum lengkap:", ", ".join(missing))
        return 2

    print("[INFO] DATA_DIR:", config.DATA_DIR)
    print("[INFO] KB_DATABASE_BACKEND:", config.KB_DATABASE_BACKEND)
    if config.KB_DATABASE_BACKEND not in {"postgres", "postgresql", "supabase"}:
        print("[FAIL] Vercel harus menggunakan KB_DATABASE_BACKEND=postgres.")
        return 2
    normalized_data_dir = str(config.DATA_DIR).replace("\\", "/")
    if not normalized_data_dir.startswith("/tmp/") and normalized_data_dir != "/tmp":
        print("[FAIL] DATA_DIR harus berada di /tmp.")
        return 2

    # Check KB and always close its raw psycopg connection before proceeding.
    try:
        from database.knowladgebase.knowledge_base_db import connect as connect_kb

        kb_conn = connect_kb()
        try:
            rows = kb_conn.execute(
                "SELECT table_name FROM information_schema.tables "
                "WHERE table_schema=? AND table_type='BASE TABLE'",
                ("kb",),
            ).fetchall()
            names = {str(row["table_name"]) for row in rows}
            expected = {
                "documents", "headings", "document_headings", "subheadings",
                "document_subheadings", "chunks", "chunk_embeddings",
                "ingestion_batches", "audit_logs", "aliases",
                "heading_embeddings", "subheading_embeddings", "alias_embeddings",
                "knowledge_gap_candidates", "knowledge_gap_evidence",
                "knowledge_gap_reviews", "query_logs", "question_review_queue",
                "answered_questions", "document_upload_staging",
            }
            missing_tables = sorted(expected - names)
            if missing_tables:
                print("[FAIL] Tabel KB hilang:", ", ".join(missing_tables))
                return 3
            print(f"[OK] PostgreSQL KB: {len(names)} tabel ditemukan.")
        finally:
            kb_conn.close()
    except Exception as exc:
        print(f"[FAIL] PostgreSQL KB: {type(exc).__name__}: {exc}")
        return 3

    # Import app only after KB verification. Clean the scoped session explicitly.
    try:
        from sqlalchemy import text
        from app import app, db

        with app.app_context():
            engine = db.engine
            _pool_status(engine, "SQLAlchemy sebelum reset session")
            db.session.remove()
            _pool_status(engine, "SQLAlchemy setelah reset session")

            # First isolate the engine/pool itself.
            try:
                with engine.connect() as connection:
                    value = connection.execute(text("SELECT 1")).scalar_one()
                    if value != 1:
                        raise RuntimeError(f"SELECT 1 menghasilkan {value!r}")
                print("[OK] SQLAlchemy engine.connect(): SELECT 1")
            except Exception as exc:
                _pool_status(engine, "setelah engine.connect gagal")
                print(f"[FAIL] SQLAlchemy engine.connect(): {type(exc).__name__}: {exc}")
                return 4

            _pool_status(engine, "setelah engine.connect dikembalikan")

            # Then test the Flask scoped session separately.
            try:
                db.session.remove()
                value = db.session.execute(text("SELECT 1")).scalar_one()
                if value != 1:
                    raise RuntimeError(f"SELECT 1 menghasilkan {value!r}")
                print("[OK] Flask-SQLAlchemy db.session: SELECT 1")
            except Exception as exc:
                _pool_status(engine, "setelah db.session gagal")
                print(f"[FAIL] Flask-SQLAlchemy db.session: {type(exc).__name__}: {exc}")
                return 5
            finally:
                db.session.remove()

            _pool_status(engine, "akhir; harus 0 checked out")
    except Exception as exc:
        print(f"[FAIL] Import/setup Flask database: {type(exc).__name__}: {exc}")
        return 6

    print("[OK] Preflight v2 selesai. Semua pemeriksaan bersifat read-only.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

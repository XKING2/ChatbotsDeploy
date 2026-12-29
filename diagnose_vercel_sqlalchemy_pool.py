#!/usr/bin/env python3
"""Diagnose the KanimChat Flask-SQLAlchemy pool without showing credentials.

Run from the repository root:
    python diagnose_vercel_sqlalchemy_pool.py

This is a standalone diagnostic process. It does not change database contents.
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("VERCEL", "1")
os.environ.setdefault("KANIMCHAT_SKIP_STARTUP_SCHEMA_SETUP", "1")

try:
    from sqlalchemy import text
    from app import app, db
except Exception as exc:
    print(f"[FAIL] Import app: {type(exc).__name__}: {exc}")
    raise SystemExit(2)


def pool_status(engine, label: str) -> None:
    pool = engine.pool
    status = pool.status() if hasattr(pool, "status") else repr(pool)
    print(f"[POOL] {label}: {status}")


def main() -> int:
    with app.app_context():
        engine = db.engine
        print("[INFO] SQLAlchemy URL:", engine.url.render_as_string(hide_password=True))
        print("[INFO] Engine options:", {
            "pool_class": type(engine.pool).__name__,
            "pool_size": getattr(engine.pool, "size", lambda: None)(),
            "max_overflow": getattr(engine.pool, "_max_overflow", None),
            "pool_timeout": getattr(engine.pool, "_timeout", None),
            "pool_pre_ping": engine.dialect is not None,
        })
        pool_status(engine, "setelah import app")

        # Release any connection retained by Flask-SQLAlchemy's scoped session.
        db.session.remove()
        pool_status(engine, "setelah db.session.remove()")

        try:
            with engine.connect() as connection:
                value = connection.execute(text("SELECT 1")).scalar_one()
                print("[OK] engine.connect() SELECT 1:", value)
        except Exception as exc:
            print(f"[FAIL] engine.connect(): {type(exc).__name__}: {exc}")
            pool_status(engine, "setelah engine.connect() gagal")
            return 3
        pool_status(engine, "setelah engine.connect() selesai")

        try:
            value = db.session.execute(text("SELECT 1")).scalar_one()
            print("[OK] db.session SELECT 1:", value)
        except Exception as exc:
            print(f"[FAIL] db.session: {type(exc).__name__}: {exc}")
            pool_status(engine, "setelah db.session gagal")
            return 4
        finally:
            db.session.remove()
        pool_status(engine, "setelah db.session.remove() akhir")

    print("[OK] Diagnostik pool selesai. Tidak ada data database yang diubah.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

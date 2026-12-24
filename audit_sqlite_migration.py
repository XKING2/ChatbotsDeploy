"""Read-only compatibility check for KanimChat Flask-SQLAlchemy models.

Run from the project root with the project virtualenv active:
    python test_app_models_postgres.py

The script only reads PostgreSQL metadata and row counts. It does not insert,
update, delete, create, or alter any database objects.
"""
from __future__ import annotations

import sys
from typing import Any

from sqlalchemy import create_engine, func, inspect, select, text
from sqlalchemy.engine import make_url
from sqlalchemy.exc import SQLAlchemyError

import config
from models import (
    Admin,
    Conversation,
    Message,
    SearchHistory,
    SearchHistoryHeading,
)

EXPECTED_COUNTS = {
    "admins": 1,
    "conversations": 4,
    "messages": 15,
    "chat_search_history": 9,
    "chat_search_history_headings": 8,
}

MODELS = [
    Admin,
    Conversation,
    Message,
    SearchHistory,
    SearchHistoryHeading,
]


def main() -> int:
    url = make_url(config.DATABASE_URL)
    if not url.drivername.startswith("postgresql"):
        print("ERROR: config.DATABASE_URL bukan PostgreSQL.")
        print(f"Driver terdeteksi: {url.drivername}")
        return 2

    # Hide credentials in output; only report safe connection metadata.
    print("=== KANIMCHAT FLASK-SQLALCHEMY POSTGRES CHECK ===")
    print(f"Driver: {url.drivername}")
    print(f"Host: {url.host}")
    print(f"Database: {url.database}")

    engine = create_engine(
        config.DATABASE_URL,
        pool_pre_ping=True,
        connect_args={"connect_timeout": 10},
    )

    failures: list[str] = []
    try:
        with engine.connect() as connection:
            with connection.begin():
                # Mark this transaction read-only before issuing SELECTs.
                connection.execute(text("SET TRANSACTION READ ONLY"))

                server = connection.execute(
                    text("SELECT version()")
                ).scalar_one()
                current_schema = connection.execute(
                    text("SELECT current_schema()")
                ).scalar_one()
                print(f"Current schema: {current_schema}")
                print(f"Server: {server.splitlines()[0]}")

                if current_schema != "public":
                    failures.append(
                        f"Search path aktif berada di '{current_schema}', bukan 'public'."
                    )

                inspector = inspect(connection)
                actual_tables = set(inspector.get_table_names(schema="public"))

                print("\n=== MODEL / TABLE / COLUMN CHECK ===")
                for model in MODELS:
                    table = model.__table__
                    table_name = table.name
                    model_columns = {column.name for column in table.columns}

                    if table_name not in actual_tables:
                        failures.append(f"Tabel public.{table_name} tidak ditemukan.")
                        print(f"public.{table_name}: TABLE MISSING [FAIL]")
                        continue

                    actual_columns = {
                        column["name"]
                        for column in inspector.get_columns(table_name, schema="public")
                    }
                    missing_columns = sorted(model_columns - actual_columns)
                    if missing_columns:
                        failures.append(
                            f"public.{table_name} kehilangan kolom: {', '.join(missing_columns)}"
                        )

                    count = connection.execute(
                        select(func.count()).select_from(table)
                    ).scalar_one()
                    expected = EXPECTED_COUNTS[table_name]
                    count_ok = count == expected
                    columns_ok = not missing_columns

                    status = "PASS" if count_ok and columns_ok else "FAIL"
                    print(
                        f"public.{table_name}: rows={count} (expected {expected}); "
                        f"columns={'OK' if columns_ok else 'MISSING ' + ', '.join(missing_columns)} "
                        f"[{status}]"
                    )
                    if not count_ok:
                        failures.append(
                            f"public.{table_name}: jumlah baris {count}, seharusnya {expected}."
                        )

        print("\n=== RESULT ===")
        if failures:
            print(f"FAILED: {len(failures)} issue(s)")
            for item in failures:
                print(f"- {item}")
            return 1

        print("PASS: all 5 Flask-SQLAlchemy models match public tables.")
        print("PASS: expected row counts match.")
        print("READ ONLY: no rows or schema objects were modified.")
        return 0

    except SQLAlchemyError as exc:
        print("\nDATABASE CHECK FAILED")
        print(f"{type(exc).__name__}: {exc}")
        return 1
    finally:
        engine.dispose()


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""One-time, guarded SQLite -> Supabase PostgreSQL data migration for KanimChat.

Default mode is DRY RUN. Pass --execute to import rows.
The source SQLite databases are opened read-only and are never modified.
"""
from __future__ import annotations

import argparse
import getpass
import hashlib
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import psycopg
from psycopg import sql

ROOT = Path(__file__).resolve().parent
APP_DB = ROOT / "instance" / "chat.db"
KB_DB = ROOT / "data" / "Knowladge_base" / "knowledge_base.sqlite3"

# Parent tables always precede their dependants.
MIGRATION_ORDER: list[tuple[str, str]] = [
    ("public", "admins"),
    ("public", "conversations"),
    ("public", "messages"),
    ("public", "chat_search_history"),
    ("public", "chat_search_history_headings"),
    ("kb", "headings"),
    ("kb", "documents"),
    ("kb", "subheadings"),
    ("kb", "ingestion_batches"),
    ("kb", "document_headings"),
    ("kb", "document_subheadings"),
    ("kb", "aliases"),
    ("kb", "chunks"),
    ("kb", "alias_embeddings"),
    ("kb", "heading_embeddings"),
    ("kb", "subheading_embeddings"),
    ("kb", "chunk_embeddings"),
    ("kb", "audit_logs"),
    ("kb", "knowledge_gap_candidates"),
    ("kb", "query_logs"),
    ("kb", "knowledge_gap_evidence"),
    ("kb", "knowledge_gap_reviews"),
    ("kb", "question_review_queue"),
    ("kb", "answered_questions"),
    ("kb", "document_upload_staging"),
]

SOURCE_FOR_SCHEMA = {
    "public": APP_DB,
    "kb": KB_DB,
}

EMBEDDING_TABLES = {
    "alias_embeddings",
    "heading_embeddings",
    "subheading_embeddings",
    "chunk_embeddings",
}

# SQLAlchemy Boolean columns are stored as 0/1 in SQLite.
BOOLEAN_COLUMNS = {
    ("public", "chat_search_history", "found"),
    ("public", "chat_search_history_headings", "selected"),
    ("public", "chat_search_history_headings", "retrieved"),
}

# These app columns are SQLAlchemy DateTime, while the KB intentionally stores
# its timestamps as TEXT and therefore must not be parsed or reformatted.
APP_DATETIME_COLUMNS = {
    ("public", "admins", "created_at"),
    ("public", "conversations", "created_at"),
    ("public", "messages", "created_at"),
    ("public", "chat_search_history", "created_at"),
}

IDENTITY_COLUMNS = [
    ("public", "admins", "id"),
    ("public", "conversations", "id"),
    ("public", "messages", "id"),
    ("public", "chat_search_history", "id"),
    ("public", "chat_search_history_headings", "id"),
    ("kb", "audit_logs", "audit_id"),
    ("kb", "knowledge_gap_reviews", "review_id"),
]


def open_sqlite_readonly(path: Path) -> sqlite3.Connection:
    if not path.is_file():
        raise FileNotFoundError(f"Database SQLite tidak ditemukan: {path}")
    uri = path.resolve().as_uri() + "?mode=ro"
    connection = sqlite3.connect(uri, uri=True)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA query_only = ON")
    return connection


def sqlite_table_names(connection: sqlite3.Connection) -> set[str]:
    rows = connection.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
    ).fetchall()
    return {row[0] for row in rows}


def sqlite_columns(connection: sqlite3.Connection, table: str) -> list[str]:
    # table is selected only from the fixed MIGRATION_ORDER allow-list.
    escaped = table.replace('"', '""')
    return [row[1] for row in connection.execute(f'PRAGMA table_info("{escaped}")')]


def row_count_sqlite(connection: sqlite3.Connection, table: str) -> int:
    escaped = table.replace('"', '""')
    return int(connection.execute(f'SELECT COUNT(*) FROM "{escaped}"').fetchone()[0])


def row_count_pg(cursor: psycopg.Cursor, schema: str, table: str) -> int:
    cursor.execute(
        sql.SQL("SELECT COUNT(*) FROM {}.{}").format(
            sql.Identifier(schema), sql.Identifier(table)
        )
    )
    return int(cursor.fetchone()[0])


def get_pg_columns(cursor: psycopg.Cursor, schema: str, table: str) -> set[str]:
    cursor.execute(
        """SELECT column_name
           FROM information_schema.columns
           WHERE table_schema = %s AND table_name = %s""",
        (schema, table),
    )
    return {row[0] for row in cursor.fetchall()}


def normalize_datetime(value: Any) -> Any:
    if value is None or isinstance(value, datetime):
        return value
    if not isinstance(value, str):
        raise TypeError(f"Nilai datetime memiliki tipe tidak terduga: {type(value).__name__}")
    text_value = value.strip()
    if not text_value:
        return None
    parsed = datetime.fromisoformat(text_value.replace("Z", "+00:00"))
    if parsed.tzinfo is not None:
        parsed = parsed.astimezone(timezone.utc).replace(tzinfo=None)
    return parsed


def adapt_value(schema: str, table: str, column: str, value: Any) -> Any:
    if value is None:
        return None
    if (schema, table, column) in BOOLEAN_COLUMNS:
        if value not in (0, 1, False, True):
            raise ValueError(
                f"Boolean tidak valid pada {schema}.{table}.{column}: {value!r}"
            )
        return bool(value)
    if (schema, table, column) in APP_DATETIME_COLUMNS:
        return normalize_datetime(value)
    # sqlite3 returns BLOB data as bytes; psycopg maps bytes to PostgreSQL BYTEA.
    return value


def digest_vectors_sqlite(connection: sqlite3.Connection, table: str) -> str:
    escaped = table.replace('"', '""')
    info = connection.execute(f'PRAGMA table_info("{escaped}")').fetchall()
    pk_columns = [row[1] for row in sorted((r for r in info if r[5]), key=lambda r: r[5])]
    if not pk_columns:
        raise RuntimeError(f"Tabel embedding tidak memiliki primary key: {table}")
    order_clause = ", ".join('"' + c.replace('"', '""') + '"' for c in pk_columns)
    digest = hashlib.sha256()
    for row in connection.execute(
        f'SELECT vector FROM "{escaped}" ORDER BY {order_clause}'
    ):
        vector = row[0]
        if not isinstance(vector, (bytes, bytearray, memoryview)):
            raise TypeError(f"Vector {table} bukan BLOB/bytes")
        vector_bytes = bytes(vector)
        digest.update(len(vector_bytes).to_bytes(8, "big"))
        digest.update(vector_bytes)
    return digest.hexdigest()


def digest_vectors_pg(cursor: psycopg.Cursor, table: str) -> str:
    schema = "kb"
    cursor.execute(
        """SELECT kcu.column_name, kcu.ordinal_position
           FROM information_schema.table_constraints tc
           JOIN information_schema.key_column_usage kcu
             ON tc.constraint_name = kcu.constraint_name
            AND tc.table_schema = kcu.table_schema
            AND tc.table_name = kcu.table_name
           WHERE tc.constraint_type = 'PRIMARY KEY'
             AND tc.table_schema = %s AND tc.table_name = %s
           ORDER BY kcu.ordinal_position""",
        (schema, table),
    )
    pk_columns = [row[0] for row in cursor.fetchall()]
    if not pk_columns:
        raise RuntimeError(f"Tabel PostgreSQL tidak memiliki primary key: {schema}.{table}")
    order_sql = sql.SQL(", ").join(sql.Identifier(c) for c in pk_columns)
    query = sql.SQL("SELECT vector FROM {}.{} ORDER BY {}").format(
        sql.Identifier(schema), sql.Identifier(table), order_sql
    )
    digest = hashlib.sha256()
    cursor.execute(query)
    while True:
        batch = cursor.fetchmany(500)
        if not batch:
            break
        for (vector,) in batch:
            vector_bytes = bytes(vector)
            digest.update(len(vector_bytes).to_bytes(8, "big"))
            digest.update(vector_bytes)
    return digest.hexdigest()


def validate_sources(sqlite_connections: dict[str, sqlite3.Connection]) -> dict[tuple[str, str], int]:
    expected_by_schema = {
        schema: {table for item_schema, table in MIGRATION_ORDER if item_schema == schema}
        for schema in SOURCE_FOR_SCHEMA
    }
    counts: dict[tuple[str, str], int] = {}
    for schema, connection in sqlite_connections.items():
        found = sqlite_table_names(connection)
        expected = expected_by_schema[schema]
        missing = expected - found
        extra = found - expected
        if missing or extra:
            raise RuntimeError(
                f"Daftar tabel SQLite {schema} berbeda. Missing={sorted(missing)}, "
                f"extra={sorted(extra)}. Hentikan migrasi dan audit ulang."
            )
        for item_schema, table in MIGRATION_ORDER:
            if item_schema == schema:
                counts[(schema, table)] = row_count_sqlite(connection, table)
    return counts


def validate_destination(
    cursor: psycopg.Cursor,
    source_connections: dict[str, sqlite3.Connection],
) -> None:
    for schema, table in MIGRATION_ORDER:
        cursor.execute(
            """SELECT EXISTS (
                 SELECT 1 FROM information_schema.tables
                 WHERE table_schema = %s AND table_name = %s AND table_type = 'BASE TABLE'
               )""",
            (schema, table),
        )
        if not cursor.fetchone()[0]:
            raise RuntimeError(f"Tabel tujuan tidak ditemukan: {schema}.{table}")

        source_conn = source_connections[schema]
        source_cols = set(sqlite_columns(source_conn, table))
        target_cols = get_pg_columns(cursor, schema, table)
        if source_cols != target_cols:
            raise RuntimeError(
                f"Kolom tidak cocok pada {schema}.{table}. "
                f"SQLite-only={sorted(source_cols-target_cols)}, "
                f"PostgreSQL-only={sorted(target_cols-source_cols)}"
            )

        target_count = row_count_pg(cursor, schema, table)
        if target_count != 0:
            raise RuntimeError(
                f"Tabel tujuan {schema}.{table} tidak kosong ({target_count} baris). "
                "Migrasi dihentikan untuk mencegah duplikasi/penimpaan."
            )


def insert_table(
    cursor: psycopg.Cursor,
    sqlite_connection: sqlite3.Connection,
    schema: str,
    table: str,
    batch_size: int = 250,
) -> int:
    columns = sqlite_columns(sqlite_connection, table)
    escaped_table = table.replace('"', '""')
    select_sql = f'SELECT * FROM "{escaped_table}"'
    insert_sql = sql.SQL("INSERT INTO {}.{} ({}) VALUES ({})").format(
        sql.Identifier(schema),
        sql.Identifier(table),
        sql.SQL(", ").join(sql.Identifier(column) for column in columns),
        sql.SQL(", ").join(sql.Placeholder() for _ in columns),
    )

    source_cursor = sqlite_connection.execute(select_sql)
    inserted = 0
    while True:
        source_rows = source_cursor.fetchmany(batch_size)
        if not source_rows:
            break
        values = [
            tuple(adapt_value(schema, table, column, row[column]) for column in columns)
            for row in source_rows
        ]
        cursor.executemany(insert_sql, values)
        inserted += len(values)
    return inserted


def reset_identity_sequences(cursor: psycopg.Cursor) -> None:
    for schema, table, column in IDENTITY_COLUMNS:
        cursor.execute(
            "SELECT pg_get_serial_sequence(%s, %s)",
            (f"{schema}.{table}", column),
        )
        sequence_name = cursor.fetchone()[0]
        if not sequence_name:
            raise RuntimeError(f"Identity sequence tidak ditemukan: {schema}.{table}.{column}")
        cursor.execute(
            sql.SQL("SELECT COALESCE(MAX({}), 1), MAX({}) IS NOT NULL FROM {}.{}").format(
                sql.Identifier(column),
                sql.Identifier(column),
                sql.Identifier(schema),
                sql.Identifier(table),
            )
        )
        maximum, has_rows = cursor.fetchone()
        cursor.execute(
            "SELECT setval(%s::regclass, %s, %s)",
            (sequence_name, int(maximum), bool(has_rows)),
        )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Migrasi data SQLite KanimChat ke Supabase PostgreSQL. Default: dry-run."
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Jalankan import data. Tanpa flag ini hanya pemeriksaan/dry-run.",
    )
    args = parser.parse_args()

    print("=== KANIMCHAT SQLITE -> SUPABASE MIGRATION ===")
    print(f"App DB: {APP_DB}")
    print(f"KB DB : {KB_DB}")
    print("Mode : " + ("EXECUTE" if args.execute else "DRY-RUN"))
    print("Sumber SQLite akan dibuka read-only.")

    sqlite_connections: dict[str, sqlite3.Connection] = {}
    pg_connection = None
    try:
        sqlite_connections["public"] = open_sqlite_readonly(APP_DB)
        sqlite_connections["kb"] = open_sqlite_readonly(KB_DB)
        source_counts = validate_sources(sqlite_connections)
        print("\n--- Pemeriksaan integritas sumber ---")
        for schema, connection in sqlite_connections.items():
            integrity = connection.execute("PRAGMA integrity_check").fetchone()[0]
            fk_errors = connection.execute("PRAGMA foreign_key_check").fetchall()
            if integrity != "ok" or fk_errors:
                raise RuntimeError(
                    f"Integritas SQLite {schema} gagal: integrity={integrity}, "
                    f"foreign_key_errors={len(fk_errors)}"
                )
            print(f"{schema}: integrity=ok, foreign_key_errors=0")
        print("\n--- Data sumber ---")
        for schema, table in MIGRATION_ORDER:
            print(f"{schema}.{table:<34} {source_counts[(schema, table)]:>8} rows")
        print(f"TOTAL ROWS: {sum(source_counts.values())}")

        print("\nMasukkan detail koneksi Supabase Session Pooler.")
        host = input("Pooler host: ").strip()
        port_text = input("Port [5432]: ").strip() or "5432"
        dbname = input("Database [postgres]: ").strip() or "postgres"
        user = input("User (mis. postgres.<project-ref>): ").strip()
        password = getpass.getpass("Database password (input tersembunyi): ")
        if not host or not user or not password:
            raise ValueError("Host, user, dan password wajib diisi.")
        port = int(port_text)

        pg_connection = psycopg.connect(
            host=host,
            port=port,
            dbname=dbname,
            user=user,
            password=password,
            sslmode="require",
            connect_timeout=20,
        )
        pg_connection.autocommit = False

        with pg_connection.cursor() as cursor:
            validate_destination(cursor, sqlite_connections)
            print("\nPemeriksaan tujuan: 25 tabel ditemukan, kolom cocok, dan semua tabel kosong.")

            if not args.execute:
                pg_connection.rollback()
                print("\nDRY-RUN BERHASIL. Belum ada data yang ditulis ke Supabase.")
                print("Setelah siap, jalankan ulang perintah yang sama dengan --execute.")
                return 0

            print("\nPERINGATAN: data akan dimasukkan ke Supabase dalam satu transaksi.")
            confirmation = input("Ketik MIGRATE KANIMCHAT untuk melanjutkan: ").strip()
            if confirmation != "MIGRATE KANIMCHAT":
                pg_connection.rollback()
                print("Dibatalkan. Tidak ada data yang ditulis.")
                return 2

            print("\n--- Import data ---")
            inserted_counts: dict[tuple[str, str], int] = {}
            for schema, table in MIGRATION_ORDER:
                count = insert_table(cursor, sqlite_connections[schema], schema, table)
                expected = source_counts[(schema, table)]
                if count != expected:
                    raise RuntimeError(
                        f"Jumlah insert tidak cocok pada {schema}.{table}: "
                        f"source={expected}, inserted={count}"
                    )
                inserted_counts[(schema, table)] = count
                print(f"{schema}.{table:<34} {count:>8} inserted")

            print("\n--- Verifikasi row count sebelum commit ---")
            for schema, table in MIGRATION_ORDER:
                actual = row_count_pg(cursor, schema, table)
                expected = source_counts[(schema, table)]
                if actual != expected:
                    raise RuntimeError(
                        f"Row count tidak cocok pada {schema}.{table}: "
                        f"source={expected}, destination={actual}"
                    )

            print("\n--- Verifikasi hash embedding ---")
            for table in sorted(EMBEDDING_TABLES):
                source_hash = digest_vectors_sqlite(sqlite_connections["kb"], table)
                target_hash = digest_vectors_pg(cursor, table)
                if source_hash != target_hash:
                    raise RuntimeError(f"Hash embedding tidak cocok: kb.{table}")
                print(f"kb.{table}: SHA-256 cocok")

            reset_identity_sequences(cursor)
            pg_connection.commit()

        print("\nMIGRASI DATA BERHASIL. Transaksi sudah di-commit.")
        print(f"Total rows imported: {sum(source_counts.values())}")
        print("Sumber SQLite tetap utuh dan tidak diubah.")
        print("Catatan: aplikasi Flask masih menggunakan konfigurasi SQLite sampai kode backend diadaptasi.")
        return 0

    except Exception as exc:
        if pg_connection is not None:
            try:
                pg_connection.rollback()
            except Exception:
                pass
        print(f"\nMIGRASI GAGAL: {type(exc).__name__}: {exc}", file=sys.stderr)
        print("Transaksi PostgreSQL dibatalkan (rollback). Database SQLite tidak diubah.", file=sys.stderr)
        return 1
    finally:
        if pg_connection is not None:
            pg_connection.close()
        for connection in sqlite_connections.values():
            connection.close()


if __name__ == "__main__":
    raise SystemExit(main())

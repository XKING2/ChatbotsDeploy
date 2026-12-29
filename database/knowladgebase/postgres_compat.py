"""Small compatibility adapter for the existing Knowledge Base SQL API.

The current repositories use a deliberately small subset of sqlite3's API:
connection.execute(), cursor.fetchone()/fetchall(), commit(), rollback(), and
close(). This adapter allows those repositories to use PostgreSQL without
rewriting the retrieval or ingestion algorithms.

It does NOT emulate SQLite schema migrations, PRAGMA commands, or SQLite file
backups. PostgreSQL schema V6 must already exist in Supabase.
"""
from __future__ import annotations

import os
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any


class HybridRow(Mapping):
    """Row supporting both sqlite3.Row-style integer and named access."""

    __slots__ = ("_names", "_values", "_mapping")

    def __init__(self, names, values):
        self._names = tuple(names)
        self._values = tuple(values)
        self._mapping = dict(zip(self._names, self._values))

    def __getitem__(self, key):
        if isinstance(key, (int, slice)):
            return self._values[key]
        return self._mapping[key]

    def __iter__(self):
        return iter(self._names)

    def __len__(self):
        return len(self._names)

    def keys(self):
        return self._names

    def values(self):
        return self._values

    def items(self):
        return zip(self._names, self._values)


class _Cursor:
    def __init__(self, cursor):
        self._cursor = cursor

    def fetchone(self):
        return self._cursor.fetchone()

    def fetchall(self):
        return self._cursor.fetchall()

    def fetchmany(self, size=None):
        return self._cursor.fetchmany(size) if size is not None else self._cursor.fetchmany()

    @property
    def rowcount(self):
        return self._cursor.rowcount

    @property
    def description(self):
        return self._cursor.description

    def __iter__(self):
        return iter(self._cursor)


class PostgreSQLConnection:
    """SQLite-compatible facade using transaction-local KB schema routing."""

    is_postgres = True

    def __init__(self, raw_connection):
        self._raw = raw_connection

    def _ensure_kb_transaction(self) -> None:
        # Transaction poolers do not preserve session-level SET state.
        # Start a transaction and set search_path only for this transaction.
        try:
            idle = self._raw.info.transaction_status.name == "IDLE"
        except Exception:
            idle = False
        if idle:
            self._raw.execute("BEGIN")
            self._raw.execute("SET LOCAL search_path TO kb, public")

    def execute(self, sql: str, params=None):
        statement = adapt_sql(sql)
        is_begin = bool(re.match(r"^\s*BEGIN(?:\s|$)", statement, flags=re.IGNORECASE))
        self._ensure_kb_transaction()
        cursor = self._raw.cursor(row_factory=_hybrid_row_factory)
        # _ensure_kb_transaction already began the transaction for this statement.
        if is_begin:
            return _Cursor(cursor)
        if params is None:
            cursor.execute(statement)
        else:
            cursor.execute(statement, params)
        return _Cursor(cursor)

    def commit(self):
        self._raw.commit()

    def rollback(self):
        self._raw.rollback()

    def close(self):
        self._raw.close()

    @property
    def in_transaction(self):
        try:
            return self._raw.info.transaction_status.name != "IDLE"
        except Exception:
            return False

    def executescript(self, _sql):
        raise RuntimeError(
            "executescript() hanya didukung oleh backend SQLite. "
            "Schema PostgreSQL dikelola melalui SQL migration terpisah."
        )


def _hybrid_row_factory(cursor):
    names = [column.name for column in (cursor.description or ())]
    return lambda values: HybridRow(names, values)


def _qmark_to_pyformat(sql: str) -> str:
    """Convert ? placeholders to %s, without touching quoted strings/comments."""
    out = []
    i = 0
    state = "normal"
    dollar_tag = None
    n = len(sql)

    while i < n:
        ch = sql[i]
        nxt = sql[i + 1] if i + 1 < n else ""

        if state == "single":
            out.append(ch)
            if ch == "'":
                if nxt == "'":
                    out.append(nxt)
                    i += 2
                    continue
                state = "normal"
            elif ch == "\\" and nxt:
                # Preserve escaped characters in SQL string literals.
                out.append(nxt)
                i += 2
                continue
            i += 1
            continue

        if state == "double":
            out.append(ch)
            if ch == '"':
                if nxt == '"':
                    out.append(nxt)
                    i += 2
                    continue
                state = "normal"
            i += 1
            continue

        if state == "line_comment":
            out.append(ch)
            if ch == "\n":
                state = "normal"
            i += 1
            continue

        if state == "block_comment":
            if ch == "*" and nxt == "/":
                out.extend((ch, nxt))
                i += 2
                state = "normal"
            else:
                out.append(ch)
                i += 1
            continue

        if state == "dollar":
            if sql.startswith(dollar_tag, i):
                out.append(dollar_tag)
                i += len(dollar_tag)
                state = "normal"
                dollar_tag = None
            else:
                out.append(ch)
                i += 1
            continue

        # Normal SQL state.
        if ch == "'":
            state = "single"
            out.append(ch)
            i += 1
        elif ch == '"':
            state = "double"
            out.append(ch)
            i += 1
        elif ch == "-" and nxt == "-":
            out.extend((ch, nxt))
            i += 2
            state = "line_comment"
        elif ch == "/" and nxt == "*":
            out.extend((ch, nxt))
            i += 2
            state = "block_comment"
        elif ch == "$":
            match = re.match(r"\$[A-Za-z_0-9]*\$", sql[i:])
            if match:
                dollar_tag = match.group(0)
                out.append(dollar_tag)
                i += len(dollar_tag)
                state = "dollar"
            else:
                out.append(ch)
                i += 1
        elif ch == "?":
            out.append("%s")
            i += 1
        else:
            out.append(ch)
            i += 1

    return "".join(out)


def adapt_sql(sql: str) -> str:
    """Translate the SQLite-specific syntax present in the KB runtime queries."""
    statement = str(sql)
    statement = re.sub(r"\bBEGIN\s+IMMEDIATE\b", "BEGIN", statement, flags=re.IGNORECASE)
    statement = re.sub(
        r"date\(\s*([A-Za-z_][A-Za-z0-9_.]*)\s*\)\s*=\s*date\(\s*'now'\s*\)",
        r"(\1::date = CURRENT_DATE)",
        statement,
        flags=re.IGNORECASE,
    )
    statement = re.sub(
        r"\b([A-Za-z_][A-Za-z0-9_.]*)\s+COLLATE\s+NOCASE\b",
        r"LOWER(\1)",
        statement,
        flags=re.IGNORECASE,
    )
    # SQLite LIKE is ASCII case-insensitive by default. ILIKE preserves that
    # behavior for the admin search endpoints on PostgreSQL.
    statement = re.sub(r"\bLIKE\b", "ILIKE", statement, flags=re.IGNORECASE)
    return _qmark_to_pyformat(statement)


def is_postgres_target(db_path, default_db_path) -> bool:
    """Use PostgreSQL only for the configured default KB path.

    Tests and maintenance scripts that pass a temporary SQLite path continue
    to use SQLite even when the application backend flag is set to PostgreSQL.
    """
    backend = os.getenv("KB_DATABASE_BACKEND", "sqlite").strip().lower()
    if backend not in {"postgres", "postgresql", "supabase"}:
        return False
    if db_path is None:
        return True
    if str(db_path) == ":memory:":
        return False
    try:
        return Path(db_path).expanduser().resolve() == Path(default_db_path).expanduser().resolve()
    except (TypeError, OSError, ValueError):
        return False


def connect_postgres(database_url: str) -> PostgreSQLConnection:
    """Open a psycopg 3 connection and select the KB schema for bare SQL names."""
    if not database_url or not database_url.strip():
        raise RuntimeError(
            "KB_DATABASE_BACKEND=postgres tetapi KB_DATABASE_URL/APP_DATABASE_URL kosong."
        )

    try:
        import psycopg
    except ImportError as exc:
        raise RuntimeError(
            "Driver psycopg belum terpasang. Jalankan: "
            'python -m pip install "psycopg[binary]>=3.2.1"'
        ) from exc

    dsn = database_url.strip()
    if dsn.startswith("postgresql+psycopg://"):
        dsn = "postgresql://" + dsn[len("postgresql+psycopg://"):]
    elif dsn.startswith("postgres://"):
        dsn = "postgresql://" + dsn[len("postgres://"):]

    # Supabase transaction pooler: disable prepared statements and avoid
    # session-level SET. PostgreSQLConnection applies SET LOCAL per transaction.
    raw = psycopg.connect(
        dsn,
        connect_timeout=15,
        autocommit=False,
        prepare_threshold=None,
        sslmode="require",
    )
    return PostgreSQLConnection(raw)

# KanimChat — PostgreSQL Knowledge Base adapter (staged)

This patch adds an opt-in PostgreSQL backend for the existing Knowledge Base repositories and retrieval collections. It does not change the RAG algorithm, prompt construction, Gemini model selection, or the application ORM.

## Changed files

- `config.py`: adds `KB_DATABASE_BACKEND` and `KB_DATABASE_URL`. Default remains `sqlite`.
- `requirements.txt`: includes `psycopg[binary]`.
- `database/knowladgebase/postgres_compat.py`: psycopg 3 compatibility connection, row access and SQL dialect adapter.
- `database/knowladgebase/knowledge_base_db.py`: routes the default KB path to PostgreSQL only when explicitly enabled; verifies existing schema instead of running SQLite migrations; keeps temp-path tests on SQLite.
- `retrival/sqlite_collections.py`: supports PostgreSQL-backed reads and cache signatures while retaining existing collection interface/class names.
- `database/knowladgebase/test_postgres_backend.py`: read-only smoke test for row counts, BYTEA vector lengths, and retrieval snapshots.

## Safe default

No backend changes until this is explicitly set in `.env`:

```env
KB_DATABASE_BACKEND=sqlite
```

The current SQLite DB remains active with that setting.

## Enable PostgreSQL for Knowledge Base (only after applying the patch)

The app database already uses `APP_DATABASE_URL`. The KB URL defaults to the same URL, so do not duplicate the password unless you intentionally use a separate database URL.

```env
KB_DATABASE_BACKEND=postgres
# Optional override only if KB is in a separate Postgres database:
# KB_DATABASE_URL=postgresql+psycopg://...
```

`KB_DATABASE_BACKEND=postgres` routes the default Knowledge Base path to Supabase schema `kb`. The connection sets `search_path` to `kb, public` so existing unqualified KB SQL addresses the correct schema. Flask-SQLAlchemy remains configured separately against `public` through `APP_DATABASE_URL`.

## First test

1. Keep `.env` private; do not paste credentials into chat or commit them.
2. Stop Flask and all ingestion workers.
3. Set `KB_DATABASE_BACKEND=postgres` locally.
4. Run:

```powershell
python -m database.knowladgebase.test_postgres_backend
```

The test is read-only. It verifies all 20 expected KB table counts, checks that each embedding BYTEA length equals `vector_dimension * 4`, probes dialect translations used by admin search/date queries, and loads the existing heading/chunk retrieval snapshots.

## Rollback

Stop Flask, set `KB_DATABASE_BACKEND=sqlite`, and restart. The original SQLite database is not deleted or modified by this adapter. Do not delete SQLite until the full application, ingestion, admin update, and deployment tests pass.

## Important remaining work before production/Vercel

- PDF `file_path` values still point to local filesystem paths. Migrate source PDFs to Supabase Storage and update upload/staging/download flows before relying on ephemeral/serverless storage.
- The ingestion and admin upload flows are still synchronous and use local temporary files. Vercel request duration and filesystem limitations require a separate design/test.
- This adapter has not been validated against the user's live Supabase project from this environment. Run the read-only smoke test first, then functional tests on a non-production copy before enabling writes.
- `SQLiteHeadingCollection` and `SQLiteChunkCollection` retain their legacy class names for compatibility; when PostgreSQL is enabled, their connection is routed through the adapter.

## Embedding rebuild guard

`database.knowladgebase.rebuild_embeddings` may still run its dry-run analysis against the selected backend, but `--apply` is deliberately blocked while PostgreSQL is selected. Its pre-write backup function is SQLite-file-specific; allowing it to continue would back up the stale local SQLite file while writing vectors to PostgreSQL. Do not remove this guard until a PostgreSQL backup strategy has been added.

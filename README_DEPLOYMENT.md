# KanimChat Deployment

This repository contains the Flask application deployed on Vercel with Supabase PostgreSQL.

## Runtime layout
- Flask entry point: `app.py`
- Configuration: `config.py`
- Supabase/PostgreSQL Knowledge Base adapter: `database/knowladgebase/`
- Active retrieval code: `retrival/`
- LLM implementation: `LLM/`
- Frontend: `templates/` and `static/`

## Database policy
- Production application and Knowledge Base databases are hosted in Supabase PostgreSQL.
- Configure `DATABASE_URL` and `KB_DATABASE_URL` in Vercel and set `KB_DATABASE_BACKEND=postgres`.
- SQLite databases, ChromaDB stores, embedding caches, database backups and migration artifacts are local/development artifacts and must not be committed or bundled into Vercel deployments.
- Runtime caches and temporary uploads must be created under `/tmp` on Vercel.
- Removing local SQLite or Chroma files from Git does not delete or modify Supabase PostgreSQL data.

## Tests and diagnostics
- Keep active source tests for local and CI regression checks; do not include them in production function bundles.
- RAGAS datasets, profiler output, backup code and local diagnostics are not runtime dependencies.
- Use `vercel_preflight_v2.py` locally before creating a deployment (keep this script outside the production bundle).

## Sensitive data
Never commit real `.env` files, API keys, database URLs/passwords, exported production databases, or storage credentials. If a credential has ever been committed to a public repository, rotate it. Removing a file from the latest commit does not remove it from Git history.

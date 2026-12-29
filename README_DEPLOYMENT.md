# KanimChat Deployment

KanimChat is a Flask application deployed on Vercel. Production application data and the Knowledge Base are hosted in Supabase PostgreSQL.

## Runtime layout

- Flask entry point: `app.py`
- Environment and database configuration: `config.py`
- Knowledge Base repositories and PostgreSQL compatibility adapter: `database/knowladgebase/`
- Active retrieval pipeline: `retrival/`
- Gemini integration: `LLM/` and `database/embedding.py`
- Browser interface: `templates/` and `static/`

The retrieval collection classes retain their historical `SQLite...` names for interface compatibility. On Vercel, `knowledge_base_db.connect()` routes the default Knowledge Base connection to Supabase PostgreSQL through `postgres_compat.py`. ChromaDB is no longer a supported runtime backend.

## Production database

Set the following Vercel environment variables:

- `DATABASE_URL`: Supabase PostgreSQL connection for Flask-SQLAlchemy application tables.
- `KB_DATABASE_URL`: Supabase PostgreSQL connection for the Knowledge Base (may use the same URL).
- `KB_DATABASE_BACKEND=postgres`
- `SUPABASE_URL`
- `SUPABASE_SECRET_KEY`
- `SUPABASE_PUBLISHABLE_KEY` (or legacy `SUPABASE_ANON_KEY`)
- `EMBEDDING_MODEL_1`
- `GEMINI_API_KEY` or one of `GEMINI_API_KEY_1` through `GEMINI_API_KEY_5`
- `FLASK_SECRET_KEY`

The PostgreSQL `public` and `kb` schemas must be provisioned before deployment. Set `KANIMCHAT_SKIP_STARTUP_SCHEMA_SETUP=1` on Vercel; schema migrations are managed separately and must not run on a serverless cold start.

PDF partial updates use signed, short-lived uploads to Supabase Storage. The function downloads each update into a temporary directory, processes it, and removes the temporary Storage object. Runtime scratch files must be placed under `/tmp`; Vercel deployment files are read-only.

## Local development and tests

Local development may continue to use SQLite by leaving `VERCEL` unset and selecting `KB_DATABASE_BACKEND=sqlite`. The SQLite adapter and migration modules are retained for local development and isolated tests; the tracked SQLite backups and Chroma stores are not production databases.

The focused unittest regression suite remains in the repository for local and GitHub Actions checks. Test files, migration utilities, rebuild scripts, and evaluation-only artifacts are excluded from the Vercel function bundle. RAGAS and LangChain evaluation dependencies are not required by the production chatbot.

Never commit `.env` files, real API keys, database URLs/passwords, service-role credentials, exported production databases, or private backups. Removing an exposed credential from the latest commit does not remove it from Git history; rotate any credential that has ever been published.

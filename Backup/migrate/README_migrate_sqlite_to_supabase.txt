KANIMCHAT - SQLITE DATA MIGRATION TO SUPABASE POSTGRESQL
========================================================

WHAT THIS SCRIPT DOES
---------------------
- Reads instance/chat.db and data/Knowladge_base/knowledge_base.sqlite3.
- Opens both SQLite files in read-only mode.
- Connects to Supabase using the Session Pooler and SSL.
- Checks that all 25 destination tables exist, their column names match,
  and every destination table is empty.
- Copies rows in foreign-key dependency order while preserving IDs.
- Converts SQLite 0/1 values to PostgreSQL BOOLEAN for the app's boolean
  columns and parses SQLAlchemy app timestamps as TIMESTAMP WITHOUT TIME ZONE.
- Copies SQLite embedding BLOB bytes to PostgreSQL BYTEA without decoding.
- Compares row counts and SHA-256 hashes of all four embedding tables.
- Resets PostgreSQL identity sequences after successful insertion.
- Uses one PostgreSQL transaction; an error before commit triggers rollback.

WHAT IT DOES NOT DO
-------------------
- It does not modify or delete either SQLite source database.
- It does not move PDF files to Supabase Storage.
- It does not change Flask's DATABASE_URL or adapt SQLite-specific repository
  code. The running application will continue using SQLite until a separate
  code migration is completed.
- It does not migrate ChromaDB internal tables or embedding caches.

REQUIREMENTS
------------
Run from the KanimChat project root, in the existing virtual environment.
Stop the Flask application and all ingestion/admin jobs before migration so
that the SQLite source files remain stable during the read.
The project must have psycopg v3 installed (psycopg[binary]).

FILES EXPECTED
--------------
instance/chat.db
data/Knowladge_base/knowledge_base.sqlite3
migrate_sqlite_to_supabase.py (place this script in the project root)

STEP 1: DRY RUN (NO DATA IS WRITTEN)
------------------------------------
PowerShell:
  python migrate_sqlite_to_supabase.py

Enter the Supabase Session Pooler host, port 5432, database postgres, the
Pooler user (usually postgres.<project-ref>), and the database password.
The password is entered with hidden input and is not printed or saved.

The dry-run must report that 25 target tables exist, all destination column
names match, and all 25 destination tables are empty. It writes no data.

STEP 2: EXECUTE DATA IMPORT
---------------------------
Only after reviewing a successful dry-run:
  python migrate_sqlite_to_supabase.py --execute

The script repeats all preflight checks. To proceed, type exactly:
  MIGRATE KANIMCHAT

STEP 3: VERIFY
--------------
A successful result must report:
- all source rows inserted;
- source and destination row counts match for each table;
- SHA-256 hashes match for alias_embeddings, heading_embeddings,
  subheading_embeddings, and chunk_embeddings;
- identity sequences reset;
- MIGRASI DATA BERHASIL.

IMPORTANT
---------
If the destination is not empty, or a column mismatch is found, the script
stops without inserting data. Do not manually delete destination rows to
force a rerun. Review the reported mismatch first.

Keep the SQLite source files and backups until application integration,
retrieval tests, admin workflow tests, and deployment checks all pass.
Do not paste the Supabase password into chat, source code, or GitHub.

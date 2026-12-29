#!/usr/bin/env python
"""Make KanimChat Flask bootstrap light for Vercel.

Patches app.py only:
- Defers ImmigrationChatbot/RetrievalPipeline construction until first .ask().
- Preserves the global chatbot interface through a lazy proxy.
- Adds KANIMCHAT_SKIP_STARTUP_SCHEMA_SETUP=1 for Vercel to skip startup DDL and
  schema inventory checks. Production DB schemas must already be provisioned.

No database connection, migration, or data write is performed by this script.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
from datetime import datetime
from pathlib import Path

BRANCH_REQUIRED = "migration/supabase-postgres"
TARGET_RELATIVE = Path("app.py")

OLD_IMPORT = "from LLM.chatbot import ImmigrationChatbot\n"
OLD_DB_BOOT = """with app.app_context():
    # Ini hanya membuat tabel database aplikasi dari models.py.
    # Bukan membuat atau mengganti Knowledge Base SQLite.
    db.create_all()

    # KANIM_SEARCH_HISTORY_PRIMARY_RETRIEVAL_V2 DB_COLUMN_MIGRATION
    # Add the column to existing application databases; Knowledge Base SQLite is untouched.
    if "chat_search_history" in db.inspect(db.engine).get_table_names():
        _search_history_columns = {
            item["name"] for item in db.inspect(db.engine).get_columns("chat_search_history")
        }
        if "retrieved_content" not in _search_history_columns:
            with db.engine.begin() as _connection:
                _connection.exec_driver_sql(
                    "ALTER TABLE chat_search_history ADD COLUMN retrieved_content TEXT NULL"
                )
"""
NEW_DB_BOOT = """# Vercel production DB schemas are provisioned before deployment.
# Set KANIMCHAT_SKIP_STARTUP_SCHEMA_SETUP=1 there to avoid DDL/introspection
# on every cold function start. Local startup keeps the previous behavior.
_SKIP_STARTUP_SCHEMA_SETUP = os.getenv(
    "KANIMCHAT_SKIP_STARTUP_SCHEMA_SETUP", ""
).strip().lower() in {"1", "true", "yes"}

if not _SKIP_STARTUP_SCHEMA_SETUP:
    with app.app_context():
        # Ini hanya membuat tabel database aplikasi dari models.py.
        # Bukan membuat atau mengganti Knowledge Base SQLite.
        db.create_all()

        # KANIM_SEARCH_HISTORY_PRIMARY_RETRIEVAL_V2 DB_COLUMN_MIGRATION
        # Add the column to existing application databases; Knowledge Base SQLite is untouched.
        if "chat_search_history" in db.inspect(db.engine).get_table_names():
            _search_history_columns = {
                item["name"] for item in db.inspect(db.engine).get_columns("chat_search_history")
            }
            if "retrieved_content" not in _search_history_columns:
                with db.engine.begin() as _connection:
                    _connection.exec_driver_sql(
                        "ALTER TABLE chat_search_history ADD COLUMN retrieved_content TEXT NULL"
                    )
"""
OLD_KB_INIT = "initialize_knowledge_database()\n"
NEW_KB_INIT = """if not _SKIP_STARTUP_SCHEMA_SETUP:
    initialize_knowledge_database()
"""
OLD_CHATBOT = """# ---------------------------------------------------------------------------
# Chatbot initialization
# ---------------------------------------------------------------------------

# Retrieval and answer generation remain inside ImmigrationChatbot.
chatbot = ImmigrationChatbot()
"""
NEW_CHATBOT = """# ---------------------------------------------------------------------------
# Lazy chatbot initialization
# ---------------------------------------------------------------------------

# Avoid loading all retrieval vectors while Flask/Vercel imports this module.
# The singleton is created only when /chat first calls chatbot.ask().
# Vercel Fluid Compute can reuse a warm Python instance across invocations.
_chatbot_instance = None
_chatbot_init_lock = threading.Lock()


def _get_chatbot():
    global _chatbot_instance
    if _chatbot_instance is not None:
        return _chatbot_instance

    with _chatbot_init_lock:
        if _chatbot_instance is None:
            started_at = time.perf_counter()
            from LLM.chatbot import ImmigrationChatbot

            instance = ImmigrationChatbot()
            _chatbot_instance = instance
            app.logger.info(
                "Chatbot/retrieval initialized lazily in %.2f seconds.",
                time.perf_counter() - started_at,
            )

    return _chatbot_instance


class _LazyChatbotProxy:
    # Keep the historical global chatbot interface without eager startup.
    def ask(self, *args, **kwargs):
        return _get_chatbot().ask(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(_get_chatbot(), name)


chatbot = _LazyChatbotProxy()
"""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", default=".")
    parser.add_argument("--allow-other-branch", action="store_true")
    args = parser.parse_args()

    project = Path(args.project).expanduser().resolve()
    target = project / TARGET_RELATIVE
    if not (project / ".git").exists() or not target.is_file():
        print("[FAIL] Jalankan dari root repository KanimChat.")
        return 2

    branch = subprocess.run(
        ["git", "branch", "--show-current"],
        cwd=project, capture_output=True, text=True, check=True,
    ).stdout.strip()

    print("KANIMCHAT — VERCEL LAZY BOOTSTRAP PATCH")
    print("Project:", project)
    print("Branch :", branch)
    if branch != BRANCH_REQUIRED and not args.allow_other_branch:
        print("[FAIL] Branch harus", BRANCH_REQUIRED)
        return 2

    source = target.read_text(encoding="utf-8-sig")
    if "class _LazyChatbotProxy:" in source and "KANIMCHAT_SKIP_STARTUP_SCHEMA_SETUP" in source:
        compile(source, str(target), "exec")
        print("[PASS] Lazy bootstrap sudah terpasang; syntax valid.")
        return 0

    required = [
        ("ImmigrationChatbot eager import", OLD_IMPORT),
        ("SQLAlchemy startup schema block", OLD_DB_BOOT),
        ("KB startup schema check", OLD_KB_INIT),
        ("eager chatbot initialization", OLD_CHATBOT),
    ]
    for label, anchor in required:
        count = source.count(anchor)
        if count != 1:
            print(f"[FAIL] Anchor {label} ditemukan {count} kali; tidak ada file yang diubah.")
            print("Pastikan app.py sesuai branch migration/supabase-postgres.")
            return 3

    updated = source.replace(OLD_IMPORT, "", 1)
    updated = updated.replace(OLD_DB_BOOT, NEW_DB_BOOT, 1)
    updated = updated.replace(OLD_KB_INIT, NEW_KB_INIT, 1)
    updated = updated.replace(OLD_CHATBOT, NEW_CHATBOT, 1)

    import_anchor = "import os\n"
    if updated.count(import_anchor) != 1:
        print("[FAIL] Anchor import os tidak ditemukan secara unik.")
        return 3
    updated = updated.replace(
        import_anchor,
        "import os\nimport threading\nimport time\n",
        1,
    )

    try:
        compile(updated, str(target), "exec")
    except SyntaxError as exc:
        print("[FAIL] Patch menghasilkan syntax error:", exc)
        return 4

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_dir = project.parent / f"{project.name}_SafetyBackup_VercelLazyBootstrap_{timestamp}"
    backup_dir.mkdir(parents=True, exist_ok=False)
    shutil.copy2(target, backup_dir / "app.py")

    target.write_text(updated, encoding="utf-8", newline="\n")
    saved = target.read_text(encoding="utf-8")
    compile(saved, str(target), "exec")

    checks = {
        "no eager ImmigrationChatbot import": OLD_IMPORT not in saved,
        "lazy singleton proxy exists": "class _LazyChatbotProxy:" in saved,
        "thread-safe lazy initialization": "_chatbot_init_lock = threading.Lock()" in saved,
        "startup schema flag exists": "KANIMCHAT_SKIP_STARTUP_SCHEMA_SETUP" in saved,
        "KB startup check is gated": "if not _SKIP_STARTUP_SCHEMA_SETUP:\n    initialize_knowledge_database()" in saved,
        "chatbot still exposes ask()": "return _get_chatbot().ask(*args, **kwargs)" in saved,
    }
    failed = [name for name, ok in checks.items() if not ok]
    if failed:
        print("[FAIL] Post-write checks:", ", ".join(failed))
        print("Backup:", backup_dir)
        return 5

    print("Backup:", backup_dir)
    for name in checks:
        print("[PASS]", name)
    print("[PASS] Python syntax valid.")
    print("[INFO] Local behavior remains unchanged unless the env flag is enabled.")
    print("[INFO] On Vercel set KANIMCHAT_SKIP_STARTUP_SCHEMA_SETUP=1.")
    print("[WARN] This makes Flask/page boot light. First /chat still initializes retrieval.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except subprocess.CalledProcessError as exc:
        print("[FAIL] Git command failed:", exc)
        raise SystemExit(10)

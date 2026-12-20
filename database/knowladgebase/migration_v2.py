"""Backward-compatible alias for the current Knowledge Base schema migration.

The implementation lives in migration_v3.py. Keep this module so existing
commands that still invoke migration_v2 continue to work safely.
"""
from __future__ import annotations

from .migration_v3 import main


if __name__ == "__main__":
    raise SystemExit(main())

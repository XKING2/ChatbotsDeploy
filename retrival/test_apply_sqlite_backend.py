from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path

PATCHER_PATH = Path(__file__).with_name("apply_sqlite_backend.py")
_spec = importlib.util.spec_from_file_location("apply_sqlite_backend_tested", PATCHER_PATH)
_patcher = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(_patcher)


class ApplySQLiteBackendTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.files: dict[str, str] = {}
        for relative, old, _new in _patcher.REPLACEMENTS:
            self.files[relative] = self.files.get(relative, "") + old
        for relative, content in self.files.items():
            path = self.root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")

    def tearDown(self):
        self.temp.cleanup()

    def test_source_blocks_are_validated_and_patch_is_idempotent(self):
        updates, changed = _patcher.prepare_updates(self.root)
        self.assertEqual(set(changed), set(self.files))
        for path, content in updates.items():
            (self.root / path.relative_to(self.root)).write_text(content, encoding="utf-8")
        updates_after, changed_after = _patcher.prepare_updates(self.root)
        self.assertEqual(changed_after, [])
        self.assertEqual(updates_after, {path: path.read_text(encoding="utf-8") for path in updates_after})

    def test_ambiguous_source_block_aborts_without_modifying_files(self):
        path = self.root / "retrival" / "retrieval_pipeline.py"
        original = path.read_text(encoding="utf-8")
        path.write_text(original + _patcher.REPLACEMENTS[0][1], encoding="utf-8")
        before = path.read_text(encoding="utf-8")
        with self.assertRaisesRegex(RuntimeError, "tidak cocok atau tidak unik"):
            _patcher.prepare_updates(self.root)
        self.assertEqual(path.read_text(encoding="utf-8"), before)


if __name__ == "__main__":
    unittest.main(verbosity=2)

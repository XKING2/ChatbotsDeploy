"""Unit tests for Gemini API-key route ordering (stdlib only)."""
import ast
from pathlib import Path
import unittest


_SOURCE = Path(__file__).with_name("embedding.py")
_TREE = ast.parse(_SOURCE.read_text(encoding="utf-8"))
_BUILDER = next(
    node for node in _TREE.body
    if isinstance(node, ast.FunctionDef) and node.name == "_build_embedding_routes"
)
_MODULE = ast.Module(body=[_BUILDER], type_ignores=[])
_NAMESPACE = {"EMBEDDING_MODEL_1": "models/gemini-embedding-2"}
exec(compile(_MODULE, str(_SOURCE), "exec"), _NAMESPACE)
_build_embedding_routes = _NAMESPACE["_build_embedding_routes"]


class EmbeddingFailoverRouteTests(unittest.TestCase):
    def test_primary_then_backup_keys_are_in_requested_order(self):
        keys = {
            "GEMINI_API_KEY": "primary-secret",
            "GEMINI_API_KEY_1": "backup-1-secret",
            "GEMINI_API_KEY_2": "backup-2-secret",
            "GEMINI_API_KEY_3": "backup-3-secret",
            "GEMINI_API_KEY_4": "backup-4-secret",
            "GEMINI_API_KEY_5": "backup-5-secret",
        }
        routes = _build_embedding_routes(keys, "models/gemini-embedding-2")
        self.assertEqual(
            [route["key_env"] for route in routes],
            [
                "GEMINI_API_KEY",
                "GEMINI_API_KEY_1",
                "GEMINI_API_KEY_2",
                "GEMINI_API_KEY_3",
                "GEMINI_API_KEY_4",
                "GEMINI_API_KEY_5",
            ],
        )
        self.assertEqual([route["api_key"] for route in routes], list(keys.values()))
        self.assertEqual(
            {route["model"] for route in routes},
            {"models/gemini-embedding-2"},
        )

    def test_missing_primary_does_not_remove_backups(self):
        routes = _build_embedding_routes(
            {"GEMINI_API_KEY": "", "GEMINI_API_KEY_1": "backup-1-secret"},
            "models/gemini-embedding-2",
        )
        self.assertIsNone(routes[0]["api_key"])
        self.assertEqual(routes[1]["api_key"], "backup-1-secret")

    def test_keys_are_trimmed(self):
        routes = _build_embedding_routes(
            {"GEMINI_API_KEY": "  primary-secret  "},
            "models/gemini-embedding-2",
        )
        self.assertEqual(routes[0]["api_key"], "primary-secret")


if __name__ == "__main__":
    unittest.main()

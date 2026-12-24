"""Unit tests for the admin Chunk embedding creation helper."""
from __future__ import annotations

import struct
import unittest
from unittest.mock import patch

from database.knowladgebase.admin_api import _create_embedding_vector


class AdminEmbeddingHelperTests(unittest.TestCase):
    @patch("database.embedding.get_active_route")
    @patch("database.embedding.create_embeddings_batch")
    def test_creates_vector_using_active_model(self, create_batch, get_route):
        get_route.return_value = {"name": "Primary", "model": "gemini-embedding-test"}
        create_batch.return_value = [[0.25, -0.5, 0.75]]

        model, task_type, blob, dimension = _create_embedding_vector(
            "Heading: VOA\nSubheading: Biaya/Tarif\nInformasi:\nRp600.000"
        )

        self.assertEqual(model, "gemini-embedding-test")
        self.assertEqual(task_type, "")
        self.assertEqual(dimension, 3)
        self.assertEqual(struct.unpack("<3f", blob), (0.25, -0.5, 0.75))
        create_batch.assert_called_once()
        args, kwargs = create_batch.call_args
        self.assertEqual(len(args[0]), 1)
        self.assertEqual(kwargs["batch_size"], 1)
        self.assertIsNone(kwargs["task_type"])

    @patch("database.embedding.get_active_route")
    @patch("database.embedding.create_embeddings_batch")
    def test_rejects_missing_vector(self, create_batch, get_route):
        get_route.return_value = {"name": "Primary", "model": "gemini-embedding-test"}
        create_batch.return_value = [None]

        with self.assertRaisesRegex(RuntimeError, "tidak mengembalikan vector"):
            _create_embedding_vector("Informasi: teks uji")

    @patch("database.embedding.get_active_route")
    def test_rejects_missing_active_model(self, get_route):
        get_route.return_value = {"name": "Primary", "model": ""}

        with self.assertRaisesRegex(RuntimeError, "Model embedding aktif"):
            _create_embedding_vector("Informasi: teks uji")


if __name__ == "__main__":
    unittest.main()

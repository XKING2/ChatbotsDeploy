from __future__ import annotations

import os
import unittest
from unittest.mock import patch

from retrival.semantic_retriever import SemanticRetriever


def chunk(chunk_id: str, score: float, heading_id: str, rank: int) -> dict:
    return {
        "id": chunk_id,
        "type": "chunk",
        "content": f"content {chunk_id}",
        "heading_id": heading_id,
        "heading": f"Heading {heading_id}",
        "subheading_id": f"SUB-{heading_id}",
        "subheading": "Test subheading",
        "score": score,
        "distance": 1.0 - score,
        "retrieval_rank": rank,
        "selection_role": "probe",
    }


class SemanticRetrieverScoreThresholdTests(unittest.TestCase):
    def setUp(self):
        self.retriever = SemanticRetriever(
            chunk_collection=None,
            min_score_threshold=0.50,
            top_k=5,
            pool_cap=10,
            broad_max_per_heading=5,
            global_max_per_heading=5,
        )

    def test_broad_search_filters_chunks_below_threshold(self):
        probe = [
            chunk("C1", 0.91, "H1", 1),
            chunk("C2", 0.49, "H2", 2),
            chunk("C3", 0.72, "H3", 3),
        ]

        results = self.retriever.search(
            [1.0, 0.0],
            {"query_scope": "broad"},
            probe=probe,
        )

        self.assertEqual([item["id"] for item in results], ["C1", "C3"])
        self.assertTrue(
            all(item["score"] >= self.retriever.min_score_threshold for item in results)
        )

    def test_global_search_filters_before_top_k_and_preserves_catalog(self):
        probe = [
            chunk("C1", 0.91, "H1", 1),
            chunk("C2", 0.49, "H2", 2),
            chunk("C3", 0.72, "H3", 3),
        ]
        plan = {
            "query_scope": "global",
            "heading_catalog": [
                {"heading_id": "H1", "heading": "Heading H1"},
            ],
        }

        results = self.retriever.search([1.0, 0.0], plan, probe=probe)

        self.assertEqual(results[0]["type"], "heading_catalog")
        self.assertEqual(
            [item["id"] for item in results if item["type"] == "chunk"],
            ["C1", "C3"],
        )

    def test_score_threshold_must_be_finite_and_in_cosine_range(self):
        for value in (-1.01, 1.01, float("inf"), float("nan")):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    SemanticRetriever(None, min_score_threshold=value)

    def test_threshold_can_be_configured_from_environment(self):
        with patch.dict(os.environ, {"RETRIEVAL_MIN_CHUNK_SCORE": "0.67"}):
            retriever = SemanticRetriever(None)
        self.assertAlmostEqual(retriever.min_score_threshold, 0.67)


if __name__ == "__main__":
    unittest.main(verbosity=2)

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
            min_score_threshold=0.70,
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
        self.assertNotIn("C2", [item["id"] for item in results])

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

    def test_default_chunk_threshold_is_conservative_and_global_rescue_is_disabled(self):
        with patch.dict(
            os.environ,
            {
                "RETRIEVAL_MIN_CHUNK_SCORE": "0.70",
                "RETRIEVAL_ENABLE_GLOBAL_RESCUE": "0",
            },
        ):
            retriever = SemanticRetriever(None)
        self.assertAlmostEqual(retriever.min_score_threshold, 0.70)
        self.assertFalse(retriever.enable_global_rescue)

    def test_global_rescue_requires_both_probe_rank_and_score_margin(self):
        class ScopedCollection:
            def count(self):
                return 3

            def query(self, *, query_embeddings, n_results, where=None, include=None, **kwargs):
                if where and where.get("heading_id") == "H1":
                    rows = [
                        ("C1", 0.80, "H1", "Selected service"),
                    ]
                else:
                    rows = [
                        ("C1", 0.80, "H1", "Selected service"),
                        ("C2", 0.78, "H2", "Close global result"),
                        ("C3", 0.70, "H3", "High rank but distant"),
                    ]
                rows = rows[:n_results]
                return {
                    "ids": [[row[0] for row in rows]],
                    "documents": [[row[3] for row in rows]],
                    "metadatas": [[{
                        "heading_id": row[2],
                        "heading": row[2],
                        "subheading_id": "S-" + row[2],
                        "subheading": "Test",
                    } for row in rows]],
                    "distances": [[1.0 - row[1] for row in rows]],
                }

        probe = [
            chunk("C1", 0.80, "H1", 1),
            chunk("C2", 0.78, "H2", 2),
            chunk("C3", 0.70, "H3", 3),
        ]
        retriever = SemanticRetriever(
            ScopedCollection(),
            min_score_threshold=0.70,
            enable_global_rescue=True,
            rescue_rank=6,
            rescue_margin=0.05,
            rescue_max=4,
        )
        results = retriever.search(
            [1.0, 0.0],
            {"query_scope": "specific", "entity_ids": ["H1"]},
            probe=probe,
        )
        ids = [item["id"] for item in results]
        self.assertIn("C1", ids)
        self.assertIn("C2", ids)
        self.assertNotIn("C3", ids)
        rescued = [item for item in results if item.get("selection_role") == "global_rescue"]
        self.assertEqual([item["id"] for item in rescued], ["C2"])

    def test_broad_search_keeps_only_score_070_and_above(self):
        retriever = SemanticRetriever(None, min_score_threshold=0.70, pool_cap=8)
        probe = [
            chunk("HIGH", 0.83, "H1", 1),
            chunk("EDGE", 0.70, "H2", 2),
            chunk("LOW", 0.699, "H3", 3),
        ]
        results = retriever.search([1.0, 0.0], {"query_scope": "broad"}, probe=probe)
        self.assertEqual([item["id"] for item in results], ["HIGH", "EDGE"])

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

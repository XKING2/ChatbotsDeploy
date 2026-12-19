from __future__ import annotations

import unittest

from retrival.retrieval_pipeline import RetrievalPipeline


class EmptyHeadingCollection:
    def get(self, *, include=None, **kwargs):
        return {
            "ids": [],
            "documents": [],
            "metadatas": [],
            "embeddings": [],
        }


class LowScoreChunkCollection:
    def count(self):
        return 1

    def query(self, *, query_embeddings, n_results, where=None, include=None, **kwargs):
        return {
            "ids": [["C-LOW"]],
            "documents": [["An unrelated immigration service chunk."]],
            "metadatas": [[
                {
                    "heading_id": "H1",
                    "heading": "Visa Service",
                    "subheading_id": "S1",
                    "subheading": "General Information",
                }
            ]],
            "distances": [[0.80]],  # cosine similarity = 0.20
        }


class RetrievalDomainGateTests(unittest.TestCase):
    def test_low_global_score_returns_out_of_domain_before_query_understanding(self):
        pipeline = RetrievalPipeline(
            heading_collection=EmptyHeadingCollection(),
            chunk_collection=LowScoreChunkCollection(),
            embedding_fn=lambda _question: [1.0, 0.0],
            normalizer_fn=lambda question: question,
            retriever_options={"min_score_threshold": 0.30},
        )

        def should_not_run(*_args, **_kwargs):
            raise AssertionError("Semantic query understanding must be skipped for OOD.")

        pipeline.understanding.analyze = should_not_run

        result = pipeline.retrieve("How do I repair a laptop motherboard?")

        self.assertEqual(result["status"], "out_of_domain")
        self.assertFalse(result["found"])
        self.assertEqual(result["query_plan"]["domain_status"], "OUT_OF_DOMAIN")
        self.assertAlmostEqual(result["query_plan"]["domain_score"], 0.20)
        self.assertAlmostEqual(result["query_plan"]["domain_threshold"], 0.30)
        self.assertIn("domain_detection", result["timings"])


if __name__ == "__main__":
    unittest.main(verbosity=2)

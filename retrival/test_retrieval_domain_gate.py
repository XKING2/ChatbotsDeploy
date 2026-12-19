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
    def test_low_global_score_still_runs_understanding_and_semantic_search(self):
        pipeline = RetrievalPipeline(
            heading_collection=EmptyHeadingCollection(),
            chunk_collection=LowScoreChunkCollection(),
            embedding_fn=lambda _question: [1.0, 0.0],
            normalizer_fn=lambda question: question,
            retriever_options={"min_score_threshold": 0.30},
        )

        analyze_calls = []
        original_analyze = pipeline.understanding.analyze

        def tracked_analyze(*args, **kwargs):
            analyze_calls.append(True)
            return original_analyze(*args, **kwargs)

        search_calls = []
        original_search = pipeline.retriever.search

        def tracked_search(*args, **kwargs):
            search_calls.append(True)
            return original_search(*args, **kwargs)

        pipeline.understanding.analyze = tracked_analyze
        pipeline.retriever.search = tracked_search

        result = pipeline.retrieve("How do I repair a laptop motherboard?")

        self.assertEqual(result["status"], "out_of_domain")
        self.assertFalse(result["found"])
        self.assertEqual(result["query_plan"]["domain_status"], "OUT_OF_DOMAIN")
        self.assertAlmostEqual(result["query_plan"]["domain_score"], 0.20)
        self.assertAlmostEqual(result["query_plan"]["domain_threshold"], 0.30)
        self.assertEqual(len(analyze_calls), 1)
        self.assertEqual(len(search_calls), 1)
        self.assertTrue(result["candidate_diagnostics"]["semantic_search_executed"])
        self.assertIn("semantic_retrieval", result["timings"])
        self.assertIn("domain_validation_after_search", result["timings"])


if __name__ == "__main__":
    unittest.main(verbosity=2)

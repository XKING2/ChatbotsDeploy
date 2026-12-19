from __future__ import annotations

import unittest

from retrival.retrieval_pipeline import RetrievalPipeline
from retrival.semantic_query_understanding import SemanticQueryUnderstanding


class EmptyHeadingCollection:
    def get(self, *, include=None, **kwargs):
        return {"ids": [], "documents": [], "metadatas": [], "embeddings": []}


class HighScoreChunkCollection:
    """Returns a cosine score near the value seen in the motherboard diagnostic."""

    def count(self):
        return 1

    def query(self, *, query_embeddings, n_results, where=None, include=None, **kwargs):
        return {
            "ids": [["C-IMMIGRATION"]],
            "documents": [["Immigration-service knowledge-base evidence."]],
            "metadatas": [[
                {
                    "heading_id": "H1",
                    "heading": "Visa Service",
                    "subheading_id": "S1",
                    "subheading": "Service procedure",
                    "chunk_index": 1,
                }
            ]],
            "distances": [[0.51614]],  # cosine similarity ~= 0.48386
        }


def heading(heading_id, heading_name, name_score, score, agreement):
    return {
        "heading_id": heading_id,
        "heading": heading_name,
        "name_similarity": name_score,
        "similarity": score,
        "agreeing_channels": agreement,
        "channel_ranks": {"heading": 1, "subheading": 1, "chunk": 1},
    }


class RetrievalDomainConfidenceTests(unittest.TestCase):
    def test_uncertain_intent_and_near_tied_headings_do_not_force_specific_scope(self):
        understanding = SemanticQueryUnderstanding(
            heading_collection=EmptyHeadingCollection(),
            embedding_fn=lambda _text: [1.0, 0.0],
            domain_heading_margin=0.01,
        )
        intent = {
            "intent": "uncertain",
            "predicted_intent": "specific",
            "uncertain": True,
        }
        ranked = [
            heading("H1", "M-PASPOR", 0.48248, 0.48386, 2),
            heading("H2", "PERUBAHAN DATA PASPOR RI", 0.47903, 0.48193, 3),
        ]

        scope, entities, reason = understanding._decide_scope(intent, ranked)

        self.assertEqual(scope, "broad")
        self.assertEqual(entities, [])
        self.assertEqual(reason, "no_confirmed_service")
        self.assertFalse(understanding._domain_evidence(ranked)["domain_confident"])
        self.assertAlmostEqual(
            understanding._domain_evidence(ranked)["heading_similarity_margin"],
            0.00345,
            places=5,
        )

    def test_clear_heading_margin_preserves_a_confirmed_specific_service(self):
        understanding = SemanticQueryUnderstanding(
            heading_collection=EmptyHeadingCollection(),
            embedding_fn=lambda _text: [1.0, 0.0],
            domain_heading_margin=0.01,
        )
        intent = {
            "intent": "uncertain",
            "predicted_intent": "specific",
            "uncertain": True,
        }
        ranked = [
            heading("H1", "PERPANJANGAN ITAS", 0.612, 0.612, 3),
            heading("H2", "PERPANJANGAN KITAP", 0.590, 0.590, 2),
        ]

        scope, entities, reason = understanding._decide_scope(intent, ranked)

        self.assertEqual(scope, "specific")
        self.assertEqual([item["heading_id"] for item in entities], ["H1"])
        self.assertEqual(reason, "service_confirmed_by_channels")
        self.assertTrue(understanding._domain_evidence(ranked)["domain_confident"])

    def _make_pipeline(self):
        return RetrievalPipeline(
            heading_collection=EmptyHeadingCollection(),
            chunk_collection=HighScoreChunkCollection(),
            embedding_fn=lambda _question: [1.0, 0.0],
            normalizer_fn=lambda question: question,
            retriever_options={"min_score_threshold": 0.30},
        )

    def test_uncertain_query_without_dominant_heading_is_rejected_after_semantic_search(self):
        pipeline = self._make_pipeline()
        plan = {
            "query_scope": "broad",
            "resolution_reason": "no_confirmed_service",
            "predicted_intent": "specific",
            "intent_similarity": 0.48863,
            "intent_margin": 0.00039,
            "uncertain_intent": True,
            "domain_confident": False,
            "top_heading": "M-PASPOR",
            "top_heading_similarity": 0.48248,
            "second_heading_similarity": 0.47903,
            "heading_similarity_margin": 0.00345,
            "domain_heading_margin": 0.01,
            "entities": [],
            "entity_ids": [],
            "facets": [],
            "facet_names": [],
            "scope_warning": "no_confirmed_service_broad_retrieval",
            "heading_ranking": [],
        }
        pipeline.understanding.analyze = lambda *_args, **_kwargs: plan

        search_calls = []
        original_search = pipeline.retriever.search

        def tracked_search(*args, **kwargs):
            rows = original_search(*args, **kwargs)
            search_calls.append(rows)
            return rows

        pipeline.retriever.search = tracked_search
        result = pipeline.retrieve("Bagaimana cara memperbaiki motherboard laptop?")

        self.assertEqual(result["status"], "out_of_domain")
        self.assertFalse(result["found"])
        self.assertEqual(result["query_plan"]["domain_status"], "OUT_OF_DOMAIN")
        self.assertEqual(
            result["query_plan"]["domain_rejection_reason"],
            "uncertain_intent_without_dominant_heading",
        )
        self.assertAlmostEqual(result["candidate_diagnostics"]["best_probe_score"], 0.48386, places=4)
        self.assertAlmostEqual(result["candidate_diagnostics"]["min_score_threshold"], 0.30)
        self.assertEqual(result["candidate_diagnostics"]["final_chunk_count"], 0)
        self.assertEqual(len(search_calls), 1)
        self.assertEqual(len(search_calls[0]), 1)
        self.assertTrue(result["candidate_diagnostics"]["semantic_search_executed"])
        self.assertEqual(result["candidate_diagnostics"]["semantic_search_candidate_count"], 1)
        self.assertEqual(len(result["raw_results"]), 1)
        self.assertEqual(result["relevant_chunks"], [])
        self.assertIn("semantic_retrieval", result["timings"])
        self.assertIn("domain_validation_after_search", result["timings"])
        self.assertIn("retrieval_total", result["timings"])

    def test_follow_up_with_previous_immigration_context_is_not_rejected_as_ood(self):
        pipeline = self._make_pipeline()
        plan = {
            "query_scope": "broad",
            "resolution_reason": "no_confirmed_service",
            "predicted_intent": "specific",
            "intent_similarity": 0.49,
            "intent_margin": 0.002,
            "uncertain_intent": True,
            "domain_confident": False,
            "entities": [],
            "entity_ids": [],
            "facets": [],
            "facet_names": [],
            "scope_warning": "no_confirmed_service_broad_retrieval",
            "heading_ranking": [],
        }
        pipeline.understanding.analyze = lambda *_args, **_kwargs: plan

        result = pipeline.retrieve(
            "Berapa biayanya?",
            previous_heading="PERPANJANGAN IZIN TINGGAL TERBATAS",
            previous_question="Bagaimana cara memperpanjang KITAS?",
            previous_context="Informasi layanan perpanjangan ITAS.",
        )

        self.assertEqual(result["status"], "found")
        self.assertTrue(result["found"])

    def test_confident_heading_evidence_is_not_rejected_even_when_intent_is_uncertain(self):
        pipeline = self._make_pipeline()
        plan = {
            "query_scope": "specific",
            "resolution_reason": "service_confirmed_by_channels",
            "predicted_intent": "specific",
            "intent_similarity": 0.53,
            "intent_margin": 0.004,
            "uncertain_intent": True,
            "domain_confident": True,
            "top_heading": "Visa Service",
            "heading_similarity_margin": 0.025,
            "domain_heading_margin": 0.01,
            "entities": [{"heading_id": "H1", "heading": "Visa Service"}],
            "entity_ids": ["H1"],
            "facets": [],
            "facet_names": [],
            "subheading_ids": [],
            "scope_warning": None,
            "heading_ranking": [],
            "heading_catalog": [],
        }
        pipeline.understanding.analyze = lambda *_args, **_kwargs: plan

        result = pipeline.retrieve("Bagaimana prosedur layanan visa?")

        self.assertEqual(result["status"], "found")
        self.assertTrue(result["found"])
        self.assertEqual(result["query_scope"], "specific")


if __name__ == "__main__":
    unittest.main(verbosity=2)

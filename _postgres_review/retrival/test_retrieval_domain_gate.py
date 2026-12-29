from __future__ import annotations

import unittest

from retrival.retrieval_pipeline import RetrievalPipeline


class EmptyHeadingCollection:
    def get(self, *, include=None, **kwargs):
        return {"ids": [], "documents": [], "metadatas": [], "embeddings": []}


class HighScoreChunkCollection:
    def count(self):
        return 1

    def query(self, *, query_embeddings, n_results, where=None, include=None, **kwargs):
        return {
            "ids": [["C-IMMIGRATION"]],
            "documents": [["Immigration service evidence."]],
            "metadatas": [[{
                "heading_id": "H1",
                "heading": "Visa Service",
                "subheading_id": "S1",
                "subheading": "Procedure",
            }]],
            "distances": [[0.20]],  # cosine score 0.80
        }


class StubDomainGate:
    def __init__(self, status):
        self.statuses = list(status) if isinstance(status, (list, tuple)) else [status]
        self.calls = 0

    def classify(self, _embedding):
        index = min(self.calls, len(self.statuses) - 1)
        status = self.statuses[index]
        self.calls += 1
        return {
            "status": status,
            "domain_score": 0.80 if status == "IN_DOMAIN" else 0.40,
            "out_domain_score": 0.80 if status == "OUT_OF_DOMAIN" else 0.40,
            "domain_margin": 0.40 if status == "IN_DOMAIN" else (-0.40 if status == "OUT_OF_DOMAIN" else 0.0),
            "min_domain_similarity": 0.55,
            "min_out_domain_similarity": 0.55,
            "min_margin": 0.03,
        }


class ModelDiagnosticHeadingCollection(EmptyHeadingCollection):
    def diagnostics(self):
        return {"embedding_models": ["embedding-model-A"]}


class ModelDiagnosticChunkCollection(HighScoreChunkCollection):
    def diagnostics(self):
        return {"embedding_models": ["embedding-model-B"]}


class RetrievalDomainGateTests(unittest.TestCase):
    def test_pipeline_rejects_mixed_heading_and_chunk_embedding_models(self):
        with self.assertRaisesRegex(RuntimeError, "tidak konsisten"):
            RetrievalPipeline(
                heading_collection=ModelDiagnosticHeadingCollection(),
                chunk_collection=ModelDiagnosticChunkCollection(),
                embedding_fn=lambda _question: [1.0, 0.0],
                normalizer_fn=lambda question: question,
                domain_gate=StubDomainGate("IN_DOMAIN"),
            )

    def test_squ_uses_the_same_chunk_threshold_as_semantic_retriever(self):
        pipeline = RetrievalPipeline(
            heading_collection=EmptyHeadingCollection(),
            chunk_collection=HighScoreChunkCollection(),
            embedding_fn=lambda _question: [1.0, 0.0],
            normalizer_fn=lambda question: question,
            retriever_options={"min_score_threshold": 0.37},
            domain_gate=StubDomainGate("IN_DOMAIN"),
        )
        self.assertAlmostEqual(pipeline.retriever.min_score_threshold, 0.37)
        self.assertAlmostEqual(pipeline.understanding.chunk_min_similarity, 0.37)

    def _make_pipeline(self, domain_status):
        return RetrievalPipeline(
            heading_collection=EmptyHeadingCollection(),
            chunk_collection=HighScoreChunkCollection(),
            embedding_fn=lambda _question: [1.0, 0.0],
            normalizer_fn=lambda question: question,
            retriever_options={"min_score_threshold": 0.30},
            domain_gate=StubDomainGate(domain_status),
        )

    def test_clear_ood_stops_before_probe_and_chunk_search(self):
        pipeline = self._make_pipeline("OUT_OF_DOMAIN")
        analyze_calls = []
        probe_calls = []
        search_calls = []
        original_analyze = pipeline.understanding.analyze
        original_probe = pipeline.retriever.probe
        original_search = pipeline.retriever.search

        def tracked_analyze(*args, **kwargs):
            analyze_calls.append(True)
            return original_analyze(*args, **kwargs)

        def tracked_probe(*args, **kwargs):
            probe_calls.append(True)
            return original_probe(*args, **kwargs)

        def tracked_search(*args, **kwargs):
            search_calls.append(True)
            return original_search(*args, **kwargs)

        pipeline.understanding.analyze = tracked_analyze
        pipeline.retriever.probe = tracked_probe
        pipeline.retriever.search = tracked_search

        result = pipeline.retrieve("Bagaimana cara memperbaiki motherboard laptop?")

        self.assertEqual(result["status"], "out_of_domain")
        self.assertEqual(result["query_scope"], "out_of_domain")
        self.assertFalse(result["found"])
        self.assertEqual(result["query_plan"]["domain_status"], "OUT_OF_DOMAIN")
        self.assertEqual(result["query_plan"]["entities"], [])
        self.assertEqual(result["query_plan"]["heading_ranking"], [])
        self.assertEqual(analyze_calls, [])
        self.assertEqual(probe_calls, [])
        self.assertEqual(search_calls, [])
        self.assertFalse(result["candidate_diagnostics"]["probe_executed"])
        self.assertFalse(result["candidate_diagnostics"]["semantic_search_executed"])
        self.assertTrue(result["candidate_diagnostics"]["heading_ranking_skipped"])
        self.assertEqual(result["candidate_diagnostics"]["final_chunk_count"], 0)
        self.assertEqual(result["relevant_chunks"], [])
        self.assertEqual(result["raw_results"], [])
        self.assertEqual(result["audit_candidates"], [])

    def test_uncertain_domain_withholds_chunks_from_llm(self):
        pipeline = self._make_pipeline("UNCERTAIN")
        result = pipeline.retrieve("Pertanyaan yang domainnya belum jelas.")

        self.assertEqual(result["status"], "domain_uncertain")
        self.assertEqual(result["query_scope"], "domain_uncertain")
        self.assertFalse(result["found"])
        self.assertEqual(result["query_plan"]["domain_status"], "UNCERTAIN")
        self.assertTrue(result["candidate_diagnostics"]["semantic_search_executed"])
        self.assertEqual(result["candidate_diagnostics"]["final_chunk_count"], 0)
        self.assertEqual(result["relevant_chunks"], [])
        self.assertEqual(len(result["raw_results"]), 1)

    def test_previous_ood_question_and_answer_do_not_bypass_domain_gate(self):
        pipeline = self._make_pipeline("OUT_OF_DOMAIN")
        analyze_calls = []
        original_analyze = pipeline.understanding.analyze

        def tracked_analyze(*args, **kwargs):
            analyze_calls.append(True)
            return original_analyze(*args, **kwargs)

        pipeline.understanding.analyze = tracked_analyze
        result = pipeline.retrieve(
            "Bagaimana cara memperbaiki motherboard?",
            previous_question="Apa syarat perpanjangan KITAS?",
            previous_context=(
                "Maaf, informasi perbaikan motherboard tidak tersedia dalam "
                "knowledge base layanan keimigrasian."
            ),
        )

        self.assertEqual(result["status"], "out_of_domain")
        self.assertFalse(result["found"])
        self.assertEqual(analyze_calls, [])
        self.assertFalse(result["candidate_diagnostics"]["probe_executed"])
        self.assertFalse(result["candidate_diagnostics"]["semantic_search_executed"])
        self.assertTrue(result["candidate_diagnostics"]["heading_ranking_skipped"])

    def test_previous_heading_does_not_bypass_explicit_ood_query(self):
        pipeline = self._make_pipeline("OUT_OF_DOMAIN")

        result = pipeline.retrieve(
            "Bagaimana cara memperbaiki motherboard laptop?",
            previous_heading="PERPANJANGAN IZIN TINGGAL TERBATAS",
            previous_question="Bagaimana cara memperpanjang KITAS?",
            previous_context="Informasi layanan keimigrasian.",
        )

        self.assertEqual(result["status"], "out_of_domain")
        self.assertFalse(result["found"])
        self.assertEqual(pipeline.domain_gate.calls, 1)
        self.assertFalse(result["candidate_diagnostics"]["probe_executed"])

    def test_ambiguous_followup_is_resolved_with_previous_question_and_heading(self):
        embedded_texts = []
        pipeline = self._make_pipeline(["UNCERTAIN", "IN_DOMAIN"])
        pipeline.embedding_fn = lambda value: embedded_texts.append(value) or [1.0, 0.0]
        pipeline.domain_gate = StubDomainGate(["UNCERTAIN", "IN_DOMAIN"])

        result = pipeline.retrieve(
            "Berapa biayanya?",
            previous_heading="PERPANJANGAN IZIN TINGGAL TERBATAS",
            previous_question="Bagaimana cara memperpanjang KITAS?",
        )

        self.assertEqual(pipeline.domain_gate.calls, 2)
        self.assertEqual(len(embedded_texts), 2)
        self.assertIn("Pertanyaan lanjutan saat ini: Berapa biayanya?", embedded_texts[1])
        self.assertIn("PERPANJANGAN IZIN TINGGAL TERBATAS", embedded_texts[1])
        self.assertEqual(result["query_plan"]["domain_status"], "IN_DOMAIN")
        self.assertEqual(result["query_plan"]["domain_status_source"], "contextual_follow_up")
        self.assertTrue(result["query_plan"]["contextualized_followup"])
        self.assertTrue(result["found"])


if __name__ == "__main__":
    unittest.main(verbosity=2)

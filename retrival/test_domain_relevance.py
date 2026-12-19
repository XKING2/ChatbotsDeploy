from __future__ import annotations

import unittest

from retrival.domain_relevance import DOMAIN_REFERENCES, SemanticDomainGate


class PrototypeEmbedding:
    def __call__(self, text: str):
        for key, value in DOMAIN_REFERENCES["in_domain"].items():
            if text == value:
                return [1.0, 0.0]
        for key, value in DOMAIN_REFERENCES["out_of_domain"].items():
            if text == value:
                return [0.0, 1.0]
        raise AssertionError(f"Unexpected prototype text: {text}")


class SemanticDomainGateTests(unittest.TestCase):
    def setUp(self):
        self.gate = SemanticDomainGate(
            embedding_fn=PrototypeEmbedding(),
            min_domain_similarity=0.55,
            min_out_domain_similarity=0.55,
            min_margin=0.03,
            cache_path=None,
        )

    def test_strong_immigration_semantic_match_is_in_domain(self):
        result = self.gate.classify([1.0, 0.0])
        self.assertEqual(result["status"], "IN_DOMAIN")
        self.assertAlmostEqual(result["domain_score"], 1.0)
        self.assertAlmostEqual(result["out_domain_score"], 0.0)

    def test_strong_non_immigration_semantic_match_is_out_of_domain(self):
        result = self.gate.classify([0.0, 1.0])
        self.assertEqual(result["status"], "OUT_OF_DOMAIN")
        self.assertAlmostEqual(result["domain_score"], 0.0)
        self.assertAlmostEqual(result["out_domain_score"], 1.0)

    def test_close_prototype_scores_are_uncertain_not_forced_to_a_class(self):
        result = self.gate.classify([1.0, 1.0])
        self.assertEqual(result["status"], "UNCERTAIN")
        self.assertAlmostEqual(result["domain_margin"], 0.0)

    def test_invalid_thresholds_are_rejected(self):
        with self.assertRaises(ValueError):
            SemanticDomainGate(
                embedding_fn=PrototypeEmbedding(),
                min_domain_similarity=1.2,
                cache_path=None,
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)

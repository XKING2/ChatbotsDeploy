from __future__ import annotations

import math
import unittest

from retrival.semantic_query_understanding import SemanticQueryUnderstanding


class EmptyHeadingCollection:
    def get(self, *, include=None, **kwargs):
        return {"ids": [], "documents": [], "metadatas": [], "embeddings": []}


def unit_vector_for_cosine(score: float):
    return [float(score), math.sqrt(max(0.0, 1.0 - float(score) ** 2))]


class RetrievalDomainConfidenceTests(unittest.TestCase):
    def _understanding(self):
        return SemanticQueryUnderstanding(
            heading_collection=EmptyHeadingCollection(),
            embedding_fn=lambda _text: [1.0, 0.0],
            entity_min_similarity=0.55,
            facet_min_similarity=0.55,
            domain_heading_margin=0.02,
            intent_cache_path=None,
        )

    def test_motherboard_scores_do_not_confirm_passport_heading(self):
        understanding = self._understanding()
        understanding._records = {
            "entity": [
                {
                    "heading_id": "H-MPASPOR",
                    "name": "M-PASPOR",
                    "record_type": "alias",
                    "matched_text": "cara urus paspor rusak di m-paspor",
                    "embedding": unit_vector_for_cosine(0.52070),
                },
                {
                    "heading_id": "H-PASPOR-RUSAK",
                    "name": "PENGGANTIAN PASPOR RI KARENA RUSAK",
                    "record_type": "alias",
                    "matched_text": "urus paspor rusak",
                    "embedding": unit_vector_for_cosine(0.50338),
                },
            ],
            "facet": [
                {
                    "heading_id": "H-MPASPOR",
                    "subheading_id": "S-MPASPOR",
                    "name": "M-Paspor dapat digunakan untuk paspor hilang atau rusak",
                    "embedding": unit_vector_for_cosine(0.49239),
                },
            ],
            "heading_catalog": [
                {"heading_id": f"H{i}", "heading": f"Service {i}"}
                for i in range(6)
            ],
        }
        probe = [
            {"heading_id": "H-MPASPOR", "heading": "M-PASPOR", "score": 0.51457},
            {"heading_id": "H-PASPOR-RUSAK", "heading": "PENGGANTIAN PASPOR RI KARENA RUSAK", "score": 0.50803},
        ]

        ranked = understanding.rank_headings([1.0, 0.0], chunk_probe=probe)
        scope, entities, reason = understanding._decide_scope(
            {"intent": "uncertain", "uncertain": True},
            ranked,
        )

        self.assertEqual(scope, "broad")
        self.assertEqual(entities, [])
        self.assertEqual(reason, "no_confirmed_service")
        self.assertFalse(understanding._domain_evidence(ranked)["domain_confident"])
        top = next(row for row in ranked if row["heading_id"] == "H-MPASPOR")
        self.assertFalse(top["heading_confirmed"])
        self.assertEqual(top["qualified_channels"], [])
        self.assertAlmostEqual(top["raw_name_similarity"], 0.52070, places=5)

    def test_strong_kitas_heading_and_supporting_channels_can_be_confirmed(self):
        understanding = self._understanding()
        understanding._records = {
            "entity": [
                {
                    "heading_id": "H-KITAS",
                    "name": "PERPANJANGAN IZIN TINGGAL TERBATAS",
                    "record_type": "heading",
                    "matched_text": "PERPANJANGAN IZIN TINGGAL TERBATAS",
                    "embedding": unit_vector_for_cosine(0.74866),
                },
                {
                    "heading_id": "H-KITAP",
                    "name": "PERPANJANGAN IZIN TINGGAL TETAP (KITAP)",
                    "record_type": "heading",
                    "matched_text": "PERPANJANGAN IZIN TINGGAL TETAP (KITAP)",
                    "embedding": unit_vector_for_cosine(0.72269),
                },
            ],
            "facet": [
                {
                    "heading_id": "H-KITAS",
                    "subheading_id": "S-KITAS",
                    "name": "Sistem Mekanisme dan Prosedur Perpanjangan ITAS",
                    "embedding": unit_vector_for_cosine(0.71),
                },
                {
                    "heading_id": "H-KITAP",
                    "subheading_id": "S-KITAP",
                    "name": "Sistem Mekanisme dan Prosedur Perpanjangan ITAP",
                    "embedding": unit_vector_for_cosine(0.68),
                },
            ],
            "heading_catalog": [
                {"heading_id": f"H{i}", "heading": f"Service {i}"}
                for i in range(6)
            ],
        }
        probe = [
            {"heading_id": "H-KITAS", "heading": "PERPANJANGAN IZIN TINGGAL TERBATAS", "score": 0.73341},
            {"heading_id": "H-KITAP", "heading": "PERPANJANGAN IZIN TINGGAL TETAP (KITAP)", "score": 0.70},
        ]

        ranked = understanding.rank_headings([1.0, 0.0], chunk_probe=probe)
        scope, entities, reason = understanding._decide_scope(
            {"intent": "uncertain", "uncertain": True},
            ranked,
        )

        self.assertEqual(scope, "specific")
        self.assertEqual([item["heading_id"] for item in entities], ["H-KITAS"])
        self.assertEqual(reason, "service_confirmed_by_thresholds")
        self.assertTrue(understanding._domain_evidence(ranked)["domain_confident"])
        self.assertAlmostEqual(
            understanding._domain_evidence(ranked)["heading_similarity_margin"],
            0.74866 - 0.72269,
            places=5,
        )

    def test_alias_record_must_pass_its_own_threshold(self):
        understanding = SemanticQueryUnderstanding(
            heading_collection=EmptyHeadingCollection(),
            embedding_fn=lambda _text: [1.0, 0.0],
            entity_min_similarity=0.55,
            facet_min_similarity=0.55,
            domain_heading_margin=0.02,
            intent_cache_path=None,
        )
        understanding.alias_min_similarity = 0.60
        understanding._records = {
            "entity": [
                {
                    "heading_id": "H1",
                    "name": "Service One",
                    "record_type": "alias",
                    "matched_text": "generic repair request",
                    "embedding": unit_vector_for_cosine(0.56),
                },
                {
                    "heading_id": "H1",
                    "name": "Service One",
                    "record_type": "heading",
                    "matched_text": "Service One",
                    "embedding": unit_vector_for_cosine(0.55),
                },
            ],
            "facet": [
                {
                    "heading_id": "H1",
                    "subheading_id": "S1",
                    "name": "Service procedure",
                    "embedding": unit_vector_for_cosine(0.70),
                },
            ],
            "heading_catalog": [{"heading_id": "H1", "heading": "Service One"}],
        }

        ranked = understanding.rank_headings([1.0, 0.0], chunk_probe=[])
        row = ranked[0]
        self.assertAlmostEqual(row["name_similarity"], 0.55, places=5)
        self.assertEqual(row["matched_record_type"], "heading")


if __name__ == "__main__":
    unittest.main(verbosity=2)

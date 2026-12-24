from __future__ import annotations

import unittest

from retrival.retrieval_pipeline import RetrievalPipeline


class RetrievalPipelineUncertainEvidenceTests(unittest.TestCase):
    def test_uncertain_context_reports_selected_heading_and_flag(self):
        plan = {
            "query_scope": "specific",
            "resolution_reason": "no_confirmed_service",
            "predicted_intent": "specific",
            "uncertain_intent": True,
            "domain_status": "IN_DOMAIN_WITH_UNCERTAINTY",
            "domain_uncertain_with_heading_evidence": True,
            "entities": [
                {"heading_id": "H-VOA", "heading": "PERPANJANGAN VISA ON ARRIVAL"}
            ],
            "entity_ids": ["H-VOA"],
            "facets": [
                {"subheading_id": "S-PROSEDUR", "facet": "Prosedur"}
            ],
            "facet_names": ["Prosedur"],
        }
        context = RetrievalPipeline._context(plan, [
            {
                "type": "chunk",
                "heading_id": "H-VOA",
                "heading": "PERPANJANGAN VISA ON ARRIVAL",
                "subheading_id": "S-PROSEDUR",
                "subheading": "Prosedur",
            }
        ])
        self.assertTrue(context["domain_uncertain_with_heading_evidence"])
        self.assertEqual(context["selected_headings"], ["PERPANJANGAN VISA ON ARRIVAL"])
        self.assertEqual(context["heading"], "PERPANJANGAN VISA ON ARRIVAL")
        self.assertEqual(context["subheading"], "Prosedur")


if __name__ == "__main__":
    unittest.main(verbosity=2)

from __future__ import annotations

import json
import unittest

from LLM.context_formatter import format_context
from LLM.prompt_builder import build_prompt


class UncertainResponsePromptTests(unittest.TestCase):
    def test_uncertain_metadata_reaches_prompt_and_preserves_provenance(self):
        retrieval_result = {
            "found": True,
            "status": "found",
            "query_scope": "specific",
            "context": {
                "query_scope": "specific",
                "heading": "PERPANJANGAN VISA ON ARRIVAL",
                "heading_id": "H-VOA",
                "selected_headings": ["PERPANJANGAN VISA ON ARRIVAL"],
                "domain_uncertain_with_heading_evidence": True,
                "uncertain_intent": True,
            },
            "relevant_chunks": [
                {
                    "id": "C-VOA-01",
                    "type": "chunk",
                    "heading": "PERPANJANGAN VISA ON ARRIVAL",
                    "heading_id": "H-VOA",
                    "subheading": "Prosedur Perpanjangan",
                    "subheading_id": "S-VOA-PROCEDURE",
                    "content": "Dokumen menjelaskan tahapan perpanjangan Visa on Arrival.",
                    "source": "SOP.pdf",
                    "page_start": 4,
                }
            ],
        }

        context = format_context(retrieval_result)
        payload = json.loads(context)
        self.assertTrue(payload["domain_uncertain_with_heading_evidence"])
        self.assertTrue(payload["uncertain_intent"])
        self.assertEqual(payload["contexts"][0]["heading"], "PERPANJANGAN VISA ON ARRIVAL")
        self.assertEqual(payload["contexts"][0]["subheading"], "Prosedur Perpanjangan")

        prompt = build_prompt(
            question="Bagaimana prosesnya?",
            context=context,
            evidence_verification={
                "decision": "INSUFFICIENT",
                "supported_aspects": [],
                "unsupported_aspects": ["Detail yang diminta belum seluruhnya didukung"],
            },
        )
        self.assertIn("PERTANYAAN UNCERTAIN DENGAN TEMUAN HEADING", prompt)
        self.assertIn("Prosedur Perpanjangan", prompt)
        self.assertIn("PERPANJANGAN VISA ON ARRIVAL", prompt)
        self.assertIn("jangan jadikan permintaan maaf sebagai keseluruhan jawaban", prompt.lower())


if __name__ == "__main__":
    unittest.main(verbosity=2)

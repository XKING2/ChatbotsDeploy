from __future__ import annotations

import json
import unittest
from unittest.mock import patch

from LLM.evidence_verifier import (
    EvidenceVerificationError,
    _extract_json_object,
    normalize_verification,
    verify_evidence,
)


class EvidenceVerifierTests(unittest.TestCase):
    def test_valid_sufficient_verdict_is_normalized(self):
        result = normalize_verification({
            "decision": "sufficient",
            "supported_aspects": ["Persyaratan yang tertulis dalam SOP"],
            "unsupported_aspects": [],
            "rationale": "Isi chunk menjelaskan persyaratan.",
        })
        self.assertEqual(result["decision"], "SUFFICIENT")
        self.assertEqual(len(result["supported_aspects"]), 1)

    def test_sufficient_without_supported_aspect_fails_closed(self):
        with self.assertRaises(EvidenceVerificationError):
            normalize_verification({
                "decision": "SUFFICIENT",
                "supported_aspects": [],
                "unsupported_aspects": [],
            })

    def test_partial_requires_supported_and_unsupported_aspects(self):
        with self.assertRaises(EvidenceVerificationError):
            normalize_verification({
                "decision": "PARTIAL",
                "supported_aspects": ["Biaya"],
                "unsupported_aspects": [],
            })

    def test_insufficient_verdict_gets_fallback_reason(self):
        result = normalize_verification({
            "decision": "INSUFFICIENT",
            "supported_aspects": [],
            "unsupported_aspects": [],
        })
        self.assertEqual(result["decision"], "INSUFFICIENT")
        self.assertTrue(result["unsupported_aspects"])

    def test_parser_accepts_json_fenced_response(self):
        fence = chr(96) * 3
        raw = fence + 'json\n{"decision":"INSUFFICIENT","supported_aspects":[],"unsupported_aspects":["tidak ada"],"rationale":"tidak didukung"}\n' + fence
        payload = _extract_json_object(raw)
        self.assertEqual(payload["decision"], "INSUFFICIENT")

    def test_empty_context_is_insufficient_without_calling_model(self):
        context = json.dumps({"found": False, "contexts": []})
        with patch("LLM.evidence_verifier.generate_answer") as generate:
            result = verify_evidence("Apa syarat layanan ini?", context)
        generate.assert_not_called()
        self.assertEqual(result["decision"], "INSUFFICIENT")


if __name__ == "__main__":
    unittest.main(verbosity=2)

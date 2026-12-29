from __future__ import annotations

import unittest
from unittest.mock import patch

from LLM.chatbot import ImmigrationChatbot


class StubRetrievalPipeline:
    def retrieve(self, question, **kwargs):
        return {
            "found": True,
            "status": "found",
            "domain_relevant": True,
            "query_scope": "specific",
            "context": {
                "query_scope": "specific",
                "heading": "PERPANJANGAN IZIN TINGGAL TERBATAS",
                "heading_id": "H-KITAS",
                "selected_headings": ["PERPANJANGAN IZIN TINGGAL TERBATAS"],
            },
            "relevant_chunks": [{
                "id": "C-001",
                "type": "chunk",
                "content": "Informasi prosedur perpanjangan ITAS tersedia.",
                "heading": "PERPANJANGAN IZIN TINGGAL TERBATAS",
                "heading_id": "H-KITAS",
                "subheading": "Prosedur",
                "subheading_id": "S-PROSEDUR",
                "score": 0.82,
                "source": "SOP.pdf",
                "page_start": 2,
            }],
            "results": [],
            "top3": [],
            "best_candidate": {
                "id": "C-001",
                "type": "chunk",
                "heading": "PERPANJANGAN IZIN TINGGAL TERBATAS",
                "heading_id": "H-KITAS",
                "subheading": "Prosedur",
                "score": 0.82,
            },
            "raw_results": [],
            "timings": {},
            "candidate_diagnostics": {},
        }


class ChatbotEvidenceGateTests(unittest.TestCase):
    def _verdict(self, decision):
        if decision == "PARTIAL":
            return {
                "decision": decision,
                "supported_aspects": ["Prosedur perpanjangan ITAS"],
                "unsupported_aspects": ["Biaya layanan"],
                "rationale": "Biaya tidak tercantum.",
            }
        return {
            "decision": "INSUFFICIENT",
            "supported_aspects": [],
            "unsupported_aspects": ["Hak bekerja di perusahaan lain"],
            "rationale": "Chunk hanya membahas perpanjangan ITAS.",
        }

    def test_insufficient_question_with_relevant_chunk_generates_grounded_finding(self):
        bot = ImmigrationChatbot(
            retrieval_pipeline=StubRetrievalPipeline(),
            evidence_verifier=lambda _q, _context: self._verdict("INSUFFICIENT"),
        )
        with patch(
            "LLM.chatbot.generate_answer",
            return_value=(
                "Pada heading **PERPANJANGAN IZIN TINGGAL TERBATAS**, "
                "subheading **Prosedur** memuat informasi tentang perpanjangan ITAS. "
                "Namun, dokumen ini tidak menjelaskan hak bekerja di perusahaan lain."
            ),
        ) as generate:
            result = bot.ask("Apakah pemegang ITAS boleh bekerja di perusahaan lain?")

        generate.assert_called_once()
        prompt = generate.call_args.args[0]
        self.assertIn("PERPANJANGAN IZIN TINGGAL TERBATAS", prompt)
        self.assertIn("Prosedur", prompt)
        self.assertIn("jelaskan temuan dokumen yang relevan", prompt)
        self.assertTrue(result["found"])
        self.assertEqual(result["evidence_verification"]["decision"], "INSUFFICIENT")
        self.assertEqual(
            result["evidence_verification"]["response_mode"],
            "grounded_finding_with_limits",
        )
        self.assertTrue(result["llm_generation_called"])

    def test_partial_evidence_is_sent_with_explicit_answer_limits(self):
        bot = ImmigrationChatbot(
            retrieval_pipeline=StubRetrievalPipeline(),
            evidence_verifier=lambda _q, _context: self._verdict("PARTIAL"),
        )
        with patch("LLM.chatbot.generate_answer", return_value="Prosedur tersedia, tetapi biaya belum ditemukan.") as generate:
            result = bot.ask("Jelaskan prosedur dan biaya perpanjangan ITAS.")

        generate.assert_called_once()
        prompt = generate.call_args.args[0]
        self.assertIn("HASIL PEMERIKSAAN KECUKUPAN BUKTI", prompt)
        self.assertIn("Biaya layanan", prompt)
        self.assertTrue(result["found"])
        self.assertEqual(result["evidence_verification"]["decision"], "PARTIAL")
        self.assertTrue(result["llm_generation_called"])

    def test_verification_error_prevents_final_llm_generation(self):
        def fail_verification(_q, _context):
            raise RuntimeError("judge unavailable")

        bot = ImmigrationChatbot(
            retrieval_pipeline=StubRetrievalPipeline(),
            evidence_verifier=fail_verification,
        )
        with patch("LLM.chatbot.generate_answer") as generate:
            result = bot.ask("Apa prosedur perpanjangan ITAS?")

        generate.assert_not_called()
        self.assertFalse(result["found"])
        self.assertEqual(result["status"], "evidence_check_error")
        self.assertEqual(result["evidence_verification"]["decision"], "VERIFICATION_ERROR")


if __name__ == "__main__":
    unittest.main(verbosity=2)

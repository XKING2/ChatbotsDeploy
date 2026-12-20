from __future__ import annotations

import unittest
from unittest.mock import patch

from LLM.chatbot import ImmigrationChatbot
from LLM.out_of_domain_response import (
    build_out_of_domain_response,
    detect_question_language,
)


class OutOfDomainResponseTests(unittest.TestCase):
    def test_indonesian_response_names_the_requested_topic_and_stays_indonesian(self):
        question = "Gimana cara perbaiki motherboard?"
        answer = build_out_of_domain_response(question)

        self.assertEqual(detect_question_language(question), "id")
        self.assertIn("perbaikan motherboard", answer)
        self.assertIn("layanan keimigrasian", answer)
        self.assertIn("pertanyaan umum", answer)
        self.assertNotIn("Sorry", answer)
        self.assertNotIn("申し訳", answer)
        self.assertNotIn("抱歉", answer)

    def test_english_response_names_the_requested_topic_and_stays_english(self):
        question = "How can I repair a motherboard?"
        answer = build_out_of_domain_response(question)

        self.assertEqual(detect_question_language(question), "en")
        self.assertIn("motherboard repair", answer)
        self.assertIn("immigration-service knowledge base", answer)
        self.assertNotIn("Maaf", answer)
        self.assertNotIn("申し訳", answer)

    def test_japanese_response_uses_japanese_only(self):
        question = "マザーボードを修理するにはどうすればいいですか？"
        answer = build_out_of_domain_response(question)

        self.assertEqual(detect_question_language(question), "ja")
        self.assertIn("マザーボードを修理する", answer)
        self.assertIn("このチャットボット", answer)
        self.assertNotIn("Sorry", answer)
        self.assertNotIn("Maaf", answer)

    def test_chinese_response_uses_chinese_only(self):
        question = "如何修理主板？"
        answer = build_out_of_domain_response(question)

        self.assertEqual(detect_question_language(question), "zh")
        self.assertIn("修理主板", answer)
        self.assertIn("移民服务", answer)
        self.assertNotIn("Sorry", answer)
        self.assertNotIn("Maaf", answer)

    def test_russian_response_uses_russian_only(self):
        question = "Как починить материнскую плату?"
        answer = build_out_of_domain_response(question)

        self.assertEqual(detect_question_language(question), "ru")
        self.assertIn("починить материнскую плату", answer)
        self.assertIn("иммиграционных услуг", answer)
        self.assertNotIn("Sorry", answer)
        self.assertNotIn("Maaf", answer)

    def test_empty_topic_still_explains_chatbot_scope(self):
        answer = build_out_of_domain_response("???")
        self.assertIn("outside this chatbot's scope", answer)
        self.assertNotIn("Maaf", answer)

    def test_out_of_domain_path_does_not_call_final_llm(self):
        class StubOutOfDomainPipeline:
            def retrieve(self, question, **kwargs):
                return {
                    "found": False,
                    "status": "out_of_domain",
                    "domain_relevant": False,
                    "query_scope": "out_of_domain",
                    "context": None,
                    "relevant_chunks": [],
                    "results": [],
                    "top3": [],
                    "best_candidate": None,
                    "raw_results": [],
                    "timings": {},
                    "candidate_diagnostics": {
                        "query_scope": "out_of_domain",
                        "domain_rejection_reason": "semantic_domain_prototypes_reject_query",
                    },
                }

        bot = ImmigrationChatbot(retrieval_pipeline=StubOutOfDomainPipeline())
        question = "Gimana cara perbaiki motherboard?"
        with patch("LLM.chatbot.generate_answer") as generate:
            result = bot.ask(question)

        generate.assert_not_called()
        self.assertFalse(result["found"])
        self.assertEqual(result["status"], "out_of_domain")
        self.assertIn("perbaikan motherboard", result["answer"])
        self.assertNotIn("Sorry", result["answer"])


if __name__ == "__main__":
    unittest.main(verbosity=2)

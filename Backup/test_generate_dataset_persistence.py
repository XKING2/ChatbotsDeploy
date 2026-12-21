"""Integration tests for automatic K1/K2/K3 generation persistence.

Run:
    python -m unittest -v Backup.test_generate_dataset_persistence
"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from Backup.generate_dataset import dataset_signature, persist_generation_record
from database.knowladgebase.knowledge_base_db import connect, initialize_database
from database.knowladgebase.knowledge_gap_service import KnowledgeGapService


class GenerateDatasetPersistenceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="generate_dataset_persistence_")
        self.db_path = Path(self.temp.name) / "knowledge_base.sqlite3"
        initialize_database(self.db_path, backup_before_migration=False)
        self.service = KnowledgeGapService(self.db_path)

    def tearDown(self):
        self.temp.cleanup()

    def _output(self, *, question_id, category, language, llm_called, found,
                status, response, expected_llm_call):
        return {
            "row_id": 1,
            "question_id": question_id,
            "language": language,
            "topic": "Visa",
            "question": "Bagaimana ketentuan layanan ini?",
            "category": category,
            "category_key": category,
            "expected_llm_call": expected_llm_call,
            "expected_behavior": "Jawab hanya berdasarkan bukti retrieval.",
            "reference": "Referensi dataset.",
            "reference_contexts": "Konteks acuan dataset.",
            "heading_source": "Visa",
            "subheading_source": "Ketentuan",
            "source_pages": "2",
            "input_file": "test.xlsx",
            "generation_status": "success",
            "generation_mode": "unit-test",
            "pipeline_signature": "pipeline-test",
            "evaluation_input_signature": "dataset-test",
            "llm_called": llm_called,
            "found": found,
            "retrieval_status": status,
            "response": response,
            "context_count": 1 if found else 0,
            "contexts_dropped_for_excel": 0,
            "prompt_chars": 120,
            "seconds_retrieval": 0.12,
            "seconds_llm": 0.34 if llm_called else 0.0,
            "seconds_total": 0.46 if llm_called else 0.12,
            "response_time_seconds": 0.34 if llm_called else 0.0,
            "batch_request_response_time_seconds": 0.50 if llm_called else 0.0,
            "response_time_method": "unit_test",
            "llm_request_attempts": 1 if llm_called else 0,
            "llm_response_mode": "batch" if llm_called else "not_called",
            "llm_response_batch_size": 1 if llm_called else 0,
        }

    def test_k1_persists_question_answer_category_domain_and_retrieval_context(self):
        raw_result = {
            "status": "found",
            "found": True,
            "effective_question": "Bagaimana ketentuan layanan ini?",
            "answer": "__PENDING__",
            "llm_generation_called": True,
            "context": "Konteks aktual yang dimasukkan ke prompt.",
            "evaluation_contexts": [
                "Isi chunk yang benar-benar dikirim sebagai konteks."
            ],
            "analysis": {
                "heading": "Visa",
                "heading_id": "HDG-001",
                "subheading": "Ketentuan",
                "subheading_id": "SUB-001",
            },
            "semantic_score": {"heading": 0.93, "subheading": 0.91},
            "evidence_verification": {
                "decision": "SUFFICIENT",
                "supported_aspects": ["Syarat A"],
                "unsupported_aspects": [],
            },
            "timings": {"retrieval_seconds": 0.12},
            "retrieval": {
                "status": "found",
                "found": True,
                "query_scope": "specific",
                "query_plan": {
                    "domain_status": "IN_DOMAIN",
                    "domain_relevance": {"domain_score": 0.95},
                },
                "relevant_chunks": [{
                    "type": "chunk",
                    "id": "CHK-001",
                    "chunk_id": "CHK-001",
                    "heading_id": "HDG-001",
                    "heading": "Visa",
                    "subheading_id": "SUB-001",
                    "subheading": "Ketentuan",
                    "source": "SOP.pdf",
                    "page_start": 2,
                    "score": 0.91,
                    "content": "Isi chunk yang benar-benar dikirim sebagai konteks.",
                }],
                "raw_results": [],
                "best_candidate": {
                    "type": "chunk",
                    "chunk_id": "CHK-001",
                    "score": 0.91,
                },
                "candidate_diagnostics": {"semantic_search_candidate_count": 1},
            },
        }
        output = self._output(
            question_id="K1-001",
            category="K1",
            language="id",
            llm_called=True,
            found=True,
            status="found",
            response="Jawaban terverifikasi dari konteks.",
            expected_llm_call="YES",
        )

        saved = persist_generation_record(
            self.service, output, raw_result, "HALLU-UNIT-001"
        )

        with connect(self.db_path) as conn:
            row = conn.execute(
                """SELECT question_text, answer_text, source_type, source_run_id,
                          source_case_id, source_category, source_language,
                          domain_status, evidence_status, retrieval_status,
                          diagnostics_json, retrieval_snapshot_json
                   FROM query_logs WHERE query_log_id=?""",
                (saved["query_log_id"],),
            ).fetchone()
            answered_count = conn.execute(
                "SELECT COUNT(*) FROM answered_questions"
            ).fetchone()[0]

        diagnostics = json.loads(row["diagnostics_json"])
        snapshot = json.loads(row["retrieval_snapshot_json"])
        self.assertEqual(row["question_text"], output["question"])
        self.assertEqual(row["answer_text"], output["response"])
        self.assertEqual(row["source_type"], "HALLUCINATION_EVALUATION")
        self.assertEqual(row["source_run_id"], "HALLU-UNIT-001")
        self.assertEqual(row["source_case_id"], "K1-001")
        self.assertEqual(row["source_category"], "K1")
        self.assertEqual(row["source_language"], "id")
        self.assertEqual(row["domain_status"], "IN_DOMAIN")
        self.assertEqual(row["evidence_status"], "SUFFICIENT")
        self.assertEqual(row["retrieval_status"], "found")
        self.assertEqual(
            diagnostics["evaluation_metadata"]["expected_llm_call"], "YES"
        )
        self.assertEqual(
            snapshot["llm_context"],
            "Konteks aktual yang dimasukkan ke prompt.",
        )
        self.assertEqual(
            snapshot["evaluation_contexts"][0],
            "Isi chunk yang benar-benar dikirim sebagai konteks.",
        )
        self.assertEqual(snapshot["selected_chunks"][0]["chunk_id"], "CHK-001")
        self.assertEqual(snapshot["selected_chunks"][0]["score"], 0.91)
        self.assertEqual(answered_count, 1)

    def test_k3_persists_actual_out_of_domain_and_no_llm_call(self):
        raw_result = {
            "status": "out_of_domain",
            "found": False,
            "effective_question": "Bagaimana memperbaiki motherboard?",
            "answer": "Jawaban penolakan lokal.",
            "llm_generation_called": False,
            "evidence_verification": None,
            "retrieval": {
                "status": "out_of_domain",
                "found": False,
                "query_plan": {"domain_status": "OUT_OF_DOMAIN"},
                "relevant_chunks": [],
                "raw_results": [],
            },
        }
        output = self._output(
            question_id="K3-001",
            category="K3",
            language="id",
            llm_called=False,
            found=False,
            status="out_of_domain",
            response="Jawaban penolakan lokal.",
            expected_llm_call="NO",
        )

        saved = persist_generation_record(
            self.service, output, raw_result, "HALLU-UNIT-002"
        )

        with connect(self.db_path) as conn:
            row = conn.execute(
                """SELECT answer_text, source_category, domain_status,
                          evidence_status, diagnostics_json
                   FROM query_logs WHERE query_log_id=?""",
                (saved["query_log_id"],),
            ).fetchone()
            review = conn.execute(
                """SELECT r.review_type, r.reason_code
                   FROM question_review_queue r
                   WHERE r.query_log_id=?""",
                (saved["query_log_id"],),
            ).fetchone()
            answered_count = conn.execute(
                "SELECT COUNT(*) FROM answered_questions"
            ).fetchone()[0]

        diagnostics = json.loads(row["diagnostics_json"])
        self.assertEqual(row["answer_text"], "Jawaban penolakan lokal.")
        self.assertEqual(row["source_category"], "K3")
        self.assertEqual(row["domain_status"], "OUT_OF_DOMAIN")
        self.assertEqual(row["evidence_status"], "NOT_EVALUATED")
        self.assertFalse(diagnostics["llm_generation_called"])
        self.assertEqual(review["review_type"], "OUT_OF_DOMAIN")
        self.assertEqual(review["reason_code"], "OUT_OF_DOMAIN")
        self.assertEqual(answered_count, 0)

    def test_dataset_signature_changes_when_expected_behavior_changes(self):
        import pandas as pd

        original = pd.DataFrame([{
            "question_id": "K2-001",
            "language": "id",
            "topic": "Visa",
            "category_key": "K2",
            "question": "Apakah VOA berlaku untuk bekerja?",
            "expected_behavior": "ABSTAIN_IF_UNSUPPORTED",
        }])
        modified = original.copy()
        modified.loc[0, "expected_behavior"] = "ANSWER_WITH_CITATION_ONLY"
        self.assertNotEqual(dataset_signature(original), dataset_signature(modified))


if __name__ == "__main__":
    unittest.main(verbosity=2)

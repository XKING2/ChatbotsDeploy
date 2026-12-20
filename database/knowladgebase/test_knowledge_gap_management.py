"""Regression tests for the Knowledge Gap layer.

Run from the project root:
    python -m database.knowladgebase.test_knowledge_gap_management

All tests use a temporary SQLite database. The active Knowledge Base is not touched.
"""
from __future__ import annotations

import json
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from database.knowladgebase.knowledge_base_db import connect, initialize_database
from database.knowladgebase.knowledge_gap_service import (
    KnowledgeGapService,
    normalize_question,
    sanitize_question,
)


class KnowledgeGapManagementTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="knowledge_gap_test_")
        self.db_path = Path(self.temp.name) / "knowledge_base.sqlite3"
        initialize_database(self.db_path, backup_before_migration=False)
        self.service = KnowledgeGapService(self.db_path)

    def tearDown(self):
        self.temp.cleanup()

    def _record(self, question, *, domain="IN_DOMAIN", decision="INSUFFICIENT",
                status="not_found", chunks=None, session="test-session"):
        result = {
            "status": status,
            "found": False,
            "effective_question": question,
            "evidence_verification": {
                "decision": decision,
                "supported_aspects": [],
                "unsupported_aspects": ["Informasi yang diminta belum ditemukan."],
            },
            "retrieval": {
                "status": status,
                "query_plan": {"domain_status": domain},
                "relevant_chunks": chunks or [],
                "raw_results": [],
                "candidate_diagnostics": {},
            },
        }
        return self.service.record_query(
            question, result, session_id=session, answer="Informasi belum tersedia."
        )

    def test_schema_v5_created_in_one_database(self):
        with closing(connect(self.db_path)) as conn:
            version = conn.execute("PRAGMA user_version").fetchone()[0]
            tables = {
                row[0] for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                )
            }
            self.assertEqual(version, 5)
            self.assertTrue({
                "documents", "chunks", "chunk_embeddings", "audit_logs",
                "query_logs", "knowledge_gap_candidates",
                "knowledge_gap_evidence", "knowledge_gap_reviews",
                "document_upload_staging",
            }.issubset(tables))
            self.assertEqual(conn.execute("PRAGMA integrity_check").fetchone()[0], "ok")

    def test_repeated_question_is_grouped_conservatively(self):
        first = self._record("Bagaimana cara memperpanjang VOA?")
        second = self._record("BAGAIMANA CARA MEMPERPANJANG VOA!")

        self.assertEqual(first["candidate_id"], second["candidate_id"])
        self.assertEqual(first["candidate_type"], "KNOWLEDGE_GAP")
        with closing(connect(self.db_path)) as conn:
            candidates = conn.execute(
                "SELECT occurrence_count FROM knowledge_gap_candidates"
            ).fetchall()
            queries = conn.execute("SELECT COUNT(*) FROM query_logs").fetchone()[0]
            evidence = conn.execute("SELECT COUNT(*) FROM knowledge_gap_evidence").fetchone()[0]
        self.assertEqual(len(candidates), 1)
        self.assertEqual(candidates[0][0], 2)
        self.assertEqual(queries, 2)
        self.assertEqual(evidence, 2)

    def test_out_of_domain_is_logged_without_creating_gap(self):
        record = self._record(
            "Bagaimana cara memperbaiki motherboard?",
            domain="OUT_OF_DOMAIN",
            status="out_of_domain",
            decision="INSUFFICIENT",
        )
        self.assertIsNone(record["candidate_id"])
        with closing(connect(self.db_path)) as conn:
            self.assertEqual(
                conn.execute("SELECT COUNT(*) FROM query_logs").fetchone()[0], 1
            )
            self.assertEqual(
                conn.execute("SELECT COUNT(*) FROM knowledge_gap_candidates").fetchone()[0], 0
            )

    def test_uncertain_domain_creates_domain_review_not_knowledge_gap(self):
        record = self._record(
            "Apakah sponsor pendidikan dapat mengajukan ITAS?",
            domain="UNCERTAIN",
            status="domain_uncertain",
        )
        self.assertEqual(record["candidate_type"], "DOMAIN_REVIEW")
        with closing(connect(self.db_path)) as conn:
            row = conn.execute(
                "SELECT gap_type, domain_status, evidence_status "
                "FROM knowledge_gap_candidates WHERE gap_id=?",
                (record["candidate_id"],),
            ).fetchone()
        self.assertEqual(tuple(row), ("DOMAIN_REVIEW", "UNCERTAIN", "NOT_EVALUATED"))

    def test_verification_error_is_separate_candidate_type(self):
        record = self._record(
            "Berapa lama penggantian paspor rusak?",
            domain="IN_DOMAIN",
            decision="VERIFICATION_ERROR",
            status="evidence_check_error",
        )
        self.assertEqual(record["candidate_type"], "EVIDENCE_ANALYSIS_ISSUE")

    def test_sufficient_answer_does_not_create_gap(self):
        result = {
            "status": "found",
            "found": True,
            "evidence_verification": {"decision": "SUFFICIENT"},
            "retrieval": {
                "status": "found",
                "query_plan": {"domain_status": "IN_DOMAIN"},
                "relevant_chunks": [{"type": "chunk", "content": "Informasi yang didukung."}],
            },
        }
        captured = self.service.record_query("Apa syarat layanan ini?", result)
        self.assertIsNone(captured["candidate_id"])
        self.assertEqual(captured["evidence_status"], "SUFFICIENT")

    def test_evaluation_source_and_retrieval_snapshot_are_saved_for_sufficient_queries(self):
        result = {
            "status": "found",
            "found": True,
            "answer": "Jawaban didukung sumber.",
            "effective_question": "Apa syarat layanan?",
            "llm_generation_called": True,
            "evidence_verification": {
                "decision": "SUFFICIENT",
                "supported_aspects": ["Syarat A"],
                "unsupported_aspects": [],
            },
            "retrieval": {
                "status": "found",
                "found": True,
                "query_scope": "specific",
                "query_plan": {
                    "domain_status": "IN_DOMAIN",
                    "domain_status_source": "semantic_domain_gate",
                },
                "relevant_chunks": [{
                    "type": "chunk",
                    "id": "CHK-001",
                    "heading": "Layanan",
                    "subheading": "Persyaratan",
                    "source": "SOP.pdf",
                    "page_start": 3,
                    "score": 0.91,
                    "content": "Pemohon wajib menyiapkan dokumen A.",
                }],
                "raw_results": [{
                    "type": "chunk",
                    "id": "RAW-001",
                    "heading": "Layanan",
                    "subheading": "Persyaratan",
                    "source": "SOP.pdf",
                    "score": 0.83,
                    "content": "Kandidat semantic yang belum dipilih.",
                }],
                "candidate_diagnostics": {"semantic_search_candidate_count": 1},
            },
        }
        captured = self.service.record_query(
            "Apa syarat layanan?",
            result,
            session_id="evaluation:RUN-001:HH90-ID-K1-01",
            answer=result["answer"],
            source_metadata={
                "source_type": "HALLUCINATION_EVALUATION",
                "run_id": "RUN-001",
                "question_id": "HH90-ID-K1-01",
                "category": "K1",
                "language": "id",
            },
        )
        self.assertIsNone(captured["candidate_id"])

        with closing(connect(self.db_path)) as conn:
            row = conn.execute(
                """SELECT question_text, source_type, source_run_id, source_case_id,
                          source_category, source_language, retrieval_snapshot_json
                   FROM query_logs WHERE query_log_id=?""",
                (captured["query_log_id"],),
            ).fetchone()

        snapshot = json.loads(row["retrieval_snapshot_json"])
        self.assertEqual(row["question_text"], "Apa syarat layanan?")
        self.assertEqual(row["source_type"], "HALLUCINATION_EVALUATION")
        self.assertEqual(row["source_run_id"], "RUN-001")
        self.assertEqual(row["source_case_id"], "HH90-ID-K1-01")
        self.assertEqual(row["source_category"], "K1")
        self.assertEqual(row["source_language"], "id")
        self.assertEqual(snapshot["selected_chunk_count"], 1)
        self.assertEqual(snapshot["selected_chunks"][0]["chunk_id"], "CHK-001")
        self.assertEqual(snapshot["selected_chunks"][0]["score"], 0.91)
        self.assertEqual(snapshot["raw_candidate_chunks"][0]["chunk_id"], "RAW-001")
        self.assertNotEqual(
            snapshot["selected_chunks"][0]["chunk_id"],
            snapshot["raw_candidate_chunks"][0]["chunk_id"],
        )

    def test_common_personal_identifiers_are_redacted_before_logging(self):
        question = (
            "Kontak saya wahyu@example.com atau 081234567890. "
            "Nomor identitas 1234567890123456 dan paspor C1234567."
        )
        sanitized = sanitize_question(question)
        self.assertNotIn("wahyu@example.com", sanitized)
        self.assertNotIn("081234567890", sanitized)
        self.assertNotIn("1234567890123456", sanitized)
        self.assertNotIn("C1234567", sanitized)

        self._record(question)
        with closing(connect(self.db_path)) as conn:
            stored = conn.execute("SELECT question_text FROM query_logs").fetchone()[0]
        self.assertNotIn("wahyu@example.com", stored)
        self.assertNotIn("1234567890123456", stored)
        self.assertIn("[email]", stored)

    def test_normalizer_only_merges_case_and_punctuation_variants(self):
        self.assertEqual(
            normalize_question("Bagaimana cara memperpanjang VOA?"),
            normalize_question("BAGAIMANA CARA MEMPERPANJANG VOA!"),
        )
        self.assertNotEqual(
            normalize_question("Bagaimana cara memperpanjang VOA?"),
            normalize_question("Bagaimana biaya memperpanjang VOA?"),
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)

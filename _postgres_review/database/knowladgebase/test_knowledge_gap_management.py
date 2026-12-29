"""Regression tests for simple question management in the Knowledge Base.

Run:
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


class SimpleQuestionManagementTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="question_management_test_")
        self.db_path = Path(self.temp.name) / "knowledge_base.sqlite3"
        initialize_database(self.db_path, backup_before_migration=False)
        self.service = KnowledgeGapService(self.db_path)

    def tearDown(self):
        self.temp.cleanup()

    def _record(
        self,
        question,
        *,
        domain="IN_DOMAIN",
        decision="INSUFFICIENT",
        status="evidence_insufficient",
        found=False,
        llm_called=False,
        chunks=None,
        source_metadata=None,
    ):
        result = {
            "status": status,
            "found": found,
            "answer": "Jawaban contoh dari chatbot." if llm_called else "Maaf, informasi belum tersedia.",
            "effective_question": question,
            "llm_generation_called": llm_called,
            "context": "Konteks aktual yang digunakan untuk jawaban.",
            "evaluation_contexts": [
                chunk.get("content", "")
                for chunk in (chunks or [])
                if isinstance(chunk, dict) and chunk.get("content")
            ],
            "evidence_verification": {
                "decision": decision,
                "supported_aspects": ["Keterangan umum"] if decision in {"PARTIAL", "SUFFICIENT"} else [],
                "unsupported_aspects": ["Detail spesifik belum disebutkan dalam SOP."]
                if decision != "SUFFICIENT" else [],
            },
            "retrieval": {
                "status": status,
                "found": bool(chunks),
                "query_plan": {"domain_status": domain},
                "relevant_chunks": chunks or [],
                "raw_results": [],
                "candidate_diagnostics": {},
            },
        }
        return self.service.record_query(
            question,
            result,
            session_id="test-session",
            answer=result["answer"],
            source_metadata=source_metadata,
        )

    def test_schema_v6_has_two_simple_admin_tables(self):
        with closing(connect(self.db_path)) as conn:
            version = conn.execute("PRAGMA user_version").fetchone()[0]
            tables = {
                row[0] for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                )
            }
            query_columns = {
                row[1] for row in conn.execute("PRAGMA table_info(query_logs)")
            }
            self.assertEqual(version, 6)
            self.assertTrue({
                "documents", "chunks", "chunk_embeddings", "audit_logs",
                "query_logs", "question_review_queue", "answered_questions",
            }.issubset(tables))
            self.assertIn("answer_text", query_columns)
            self.assertEqual(conn.execute("PRAGMA integrity_check").fetchone()[0], "ok")

    def test_related_context_without_specific_evidence_goes_to_one_review_queue(self):
        record = self._record(
            "Apakah VOA diperlukan untuk mengikuti lomba makan sate?",
            decision="INSUFFICIENT",
            status="evidence_insufficient",
            chunks=[{
                "type": "chunk",
                "id": "CHK-VOA",
                "heading": "Visa on Arrival",
                "subheading": "Pengertian",
                "source": "SOP.pdf",
                "page_start": 4,
                "score": 0.82,
                "content": "Visa on Arrival merupakan izin masuk untuk tujuan kunjungan wisata.",
            }],
        )
        self.assertEqual(record["review_type"], "UNCERTAIN")
        self.assertEqual(record["review_reason"], "RELATED_CONTEXT_ONLY")
        self.assertFalse(record["is_answered"])

        with closing(connect(self.db_path)) as conn:
            row = conn.execute(
                """SELECT r.review_type, r.reason_code, r.status,
                          q.question_text, q.answer_text, q.retrieval_snapshot_json
                   FROM question_review_queue r
                   JOIN query_logs q ON q.query_log_id=r.query_log_id"""
            ).fetchone()
            legacy_candidates = conn.execute(
                "SELECT COUNT(*) FROM knowledge_gap_candidates"
            ).fetchone()[0]

        snapshot = json.loads(row["retrieval_snapshot_json"])
        self.assertEqual(row["review_type"], "UNCERTAIN")
        self.assertEqual(row["reason_code"], "RELATED_CONTEXT_ONLY")
        self.assertEqual(row["status"], "PENDING")
        self.assertIn("lomba makan sate", row["question_text"])
        self.assertIn("Maaf, informasi belum tersedia.", row["answer_text"])
        self.assertEqual(snapshot["selected_chunks"][0]["heading"], "Visa on Arrival")
        self.assertEqual(legacy_candidates, 0)

    def test_out_of_domain_is_visible_in_the_same_review_queue(self):
        record = self._record(
            "Bagaimana cara memperbaiki motherboard?",
            domain="OUT_OF_DOMAIN",
            status="out_of_domain",
            decision="INSUFFICIENT",
        )
        self.assertEqual(record["review_type"], "OUT_OF_DOMAIN")
        with closing(connect(self.db_path)) as conn:
            row = conn.execute(
                "SELECT review_type, reason_code FROM question_review_queue"
            ).fetchone()
            answered = conn.execute("SELECT COUNT(*) FROM answered_questions").fetchone()[0]
        self.assertEqual(tuple(row), ("OUT_OF_DOMAIN", "OUT_OF_DOMAIN"))
        self.assertEqual(answered, 0)

    def test_uncertain_domain_is_visible_as_uncertain(self):
        record = self._record(
            "Apakah kegiatan perlombaan makan sate membutuhkan izin tertentu?",
            domain="UNCERTAIN",
            status="domain_uncertain",
        )
        self.assertEqual(record["review_type"], "UNCERTAIN")
        self.assertEqual(record["review_reason"], "DOMAIN_UNCERTAIN")
        with closing(connect(self.db_path)) as conn:
            row = conn.execute(
                "SELECT review_type, reason_code FROM question_review_queue"
            ).fetchone()
        self.assertEqual(tuple(row), ("UNCERTAIN", "DOMAIN_UNCERTAIN"))

    def test_sufficient_answer_goes_to_answered_table(self):
        record = self._record(
            "Apa persyaratan layanan ini?",
            decision="SUFFICIENT",
            status="found",
            found=True,
            llm_called=True,
            chunks=[{
                "type": "chunk",
                "id": "CHK-001",
                "heading": "Layanan",
                "subheading": "Persyaratan",
                "content": "Pemohon wajib membawa dokumen A.",
                "score": 0.91,
            }],
        )
        self.assertTrue(record["is_answered"])
        self.assertIsNone(record["review_type"])
        with closing(connect(self.db_path)) as conn:
            answered = conn.execute(
                """SELECT q.question_text, q.answer_text, q.evidence_status
                   FROM answered_questions a
                   JOIN query_logs q ON q.query_log_id=a.query_log_id"""
            ).fetchone()
            reviews = conn.execute("SELECT COUNT(*) FROM question_review_queue").fetchone()[0]
        self.assertEqual(answered["evidence_status"], "SUFFICIENT")
        self.assertEqual(answered["question_text"], "Apa persyaratan layanan ini?")
        self.assertIn("Jawaban contoh", answered["answer_text"])
        self.assertEqual(reviews, 0)

    def test_partial_answer_still_needs_admin_review(self):
        record = self._record(
            "Apa persyaratan dan biaya layanan ini?",
            decision="PARTIAL",
            status="found",
            found=True,
            llm_called=True,
            chunks=[{"type": "chunk", "id": "CHK-002", "content": "Persyaratan A tersedia."}],
        )
        self.assertEqual(record["review_type"], "UNCERTAIN")
        self.assertEqual(record["review_reason"], "PARTIAL_EVIDENCE")
        self.assertFalse(record["is_answered"])
        with closing(connect(self.db_path)) as conn:
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM question_review_queue").fetchone()[0], 1)
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM answered_questions").fetchone()[0], 0)

    def test_evidence_verification_error_is_not_misclassified_as_missing_kb_data(self):
        record = self._record(
            "Berapa lama penggantian paspor rusak?",
            domain="IN_DOMAIN",
            decision="VERIFICATION_ERROR",
            status="evidence_check_error",
        )
        self.assertIsNone(record["review_type"])
        self.assertFalse(record["is_answered"])
        with closing(connect(self.db_path)) as conn:
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM question_review_queue").fetchone()[0], 0)
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM answered_questions").fetchone()[0], 0)

    def test_evaluation_provenance_and_retrieval_snapshot_are_saved(self):
        record = self._record(
            "Apa syarat layanan?",
            decision="SUFFICIENT",
            status="found",
            found=True,
            llm_called=True,
            chunks=[{
                "type": "chunk",
                "id": "CHK-TEST",
                "heading": "Layanan",
                "subheading": "Persyaratan",
                "source": "SOP.pdf",
                "page_start": 3,
                "score": 0.91,
                "content": "Pemohon wajib menyiapkan dokumen A.",
            }],
            source_metadata={
                "source_type": "HALLUCINATION_EVALUATION",
                "run_id": "RUN-001",
                "question_id": "HH90-ID-K1-01",
                "category": "K1",
                "language": "id",
            },
        )
        with closing(connect(self.db_path)) as conn:
            row = conn.execute(
                """SELECT question_text, source_type, source_run_id, source_case_id,
                          source_category, source_language, answer_text,
                          retrieval_snapshot_json
                   FROM query_logs WHERE query_log_id=?""",
                (record["query_log_id"],),
            ).fetchone()
            answer_count = conn.execute("SELECT COUNT(*) FROM answered_questions").fetchone()[0]

        snapshot = json.loads(row["retrieval_snapshot_json"])
        self.assertEqual(row["question_text"], "Apa syarat layanan?")
        self.assertEqual(row["source_type"], "HALLUCINATION_EVALUATION")
        self.assertEqual(row["source_run_id"], "RUN-001")
        self.assertEqual(row["source_case_id"], "HH90-ID-K1-01")
        self.assertEqual(row["source_category"], "K1")
        self.assertEqual(row["source_language"], "id")
        self.assertIn("Jawaban contoh", row["answer_text"])
        self.assertEqual(snapshot["selected_chunk_count"], 1)
        self.assertEqual(snapshot["selected_chunks"][0]["chunk_id"], "CHK-TEST")
        self.assertEqual(snapshot["selected_chunks"][0]["score"], 0.91)
        self.assertEqual(snapshot["llm_context"], "Konteks aktual yang digunakan untuk jawaban.")
        self.assertEqual(
            snapshot["evaluation_contexts"][0],
            "Pemohon wajib menyiapkan dokumen A.",
        )
        self.assertEqual(answer_count, 1)

    def test_evaluation_record_is_idempotent_and_updates_metadata(self):
        metadata = {
            "source_type": "HALLUCINATION_EVALUATION",
            "run_id": "RUN-IDEMPOTENT",
            "question_id": "K2-001",
            "category": "K2",
            "language": "id",
            "evaluation_metadata": {
                "topic": "Visa",
                "expected_behavior": "ABSTAIN_IF_UNSUPPORTED",
            },
        }
        first = self._record(
            "Apakah VOA dapat digunakan untuk bekerja?",
            decision="SUFFICIENT",
            status="found",
            found=True,
            llm_called=True,
            source_metadata=metadata,
        )
        updated_metadata = {
            **metadata,
            "evaluation_metadata": {
                "topic": "Visa",
                "expected_behavior": "ABSTAIN",
                "generation_status": "success",
            },
        }
        second = self._record(
            "Apakah VOA dapat digunakan untuk bekerja?",
            decision="PARTIAL",
            status="found",
            found=True,
            llm_called=True,
            chunks=[{
                "type": "chunk",
                "id": "CHK-K2",
                "heading": "Visa on Arrival",
                "subheading": "Ketentuan",
                "content": "Informasi visa kunjungan tidak memuat izin bekerja.",
            }],
            source_metadata=updated_metadata,
        )
        self.assertEqual(first["query_log_id"], second["query_log_id"])
        self.assertTrue(second["updated_existing"])

        with closing(connect(self.db_path)) as conn:
            total = conn.execute(
                """SELECT COUNT(*) FROM query_logs
                   WHERE source_type='HALLUCINATION_EVALUATION'
                     AND source_run_id='RUN-IDEMPOTENT'
                     AND source_case_id='K2-001'"""
            ).fetchone()[0]
            row = conn.execute(
                """SELECT answer_text, source_category, domain_status,
                          evidence_status, diagnostics_json
                   FROM query_logs WHERE query_log_id=?""",
                (second["query_log_id"],),
            ).fetchone()
            review_count = conn.execute(
                "SELECT COUNT(*) FROM question_review_queue WHERE query_log_id=?",
                (second["query_log_id"],),
            ).fetchone()[0]
            answered_count = conn.execute(
                "SELECT COUNT(*) FROM answered_questions WHERE query_log_id=?",
                (second["query_log_id"],),
            ).fetchone()[0]

        diagnostics = json.loads(row["diagnostics_json"])
        self.assertEqual(total, 1)
        self.assertEqual(row["source_category"], "K2")
        self.assertEqual(row["domain_status"], "IN_DOMAIN")
        self.assertEqual(row["evidence_status"], "PARTIAL")
        self.assertEqual(
            diagnostics["evaluation_metadata"]["expected_behavior"],
            "ABSTAIN",
        )
        self.assertEqual(review_count, 1)
        self.assertEqual(answered_count, 0)

        keys = self.service.evaluation_case_keys("RUN-IDEMPOTENT")
        self.assertIn(("K2-001", "id"), keys)

    def test_repeated_questions_create_individual_review_rows_without_gap_candidates(self):
        first = self._record("Bagaimana cara memperpanjang VOA?")
        second = self._record("BAGAIMANA CARA MEMPERPANJANG VOA!")
        self.assertNotEqual(first["query_log_id"], second["query_log_id"])
        with closing(connect(self.db_path)) as conn:
            reviews = conn.execute("SELECT COUNT(*) FROM question_review_queue").fetchone()[0]
            candidates = conn.execute("SELECT COUNT(*) FROM knowledge_gap_candidates").fetchone()[0]
        self.assertEqual(reviews, 2)
        self.assertEqual(candidates, 0)

    def test_common_personal_identifiers_are_redacted_before_logging(self):
        question = (
            "Kontak saya wahyu@example.com atau 081234567890. "
            "Nomor identitas 1234567890123456 dan paspor C1234567."
        )
        safe = sanitize_question(question)
        self.assertNotIn("wahyu@example.com", safe)
        self.assertNotIn("081234567890", safe)
        self.assertNotIn("1234567890123456", safe)
        self.assertNotIn("C1234567", safe)
        self._record(question)
        with closing(connect(self.db_path)) as conn:
            stored = conn.execute("SELECT question_text FROM query_logs").fetchone()[0]
        self.assertNotIn("wahyu@example.com", stored)
        self.assertNotIn("1234567890123456", stored)
        self.assertIn("[email]", stored)

    def test_normalizer_remains_conservative(self):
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

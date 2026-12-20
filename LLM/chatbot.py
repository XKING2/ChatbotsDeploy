import json
import os
import time

from retrival.retrieval_pipeline import RetrievalPipeline
from LLM.context_formatter import format_context
from LLM.prompt_builder import build_prompt
from LLM.generator import generate_answer, LLMUnavailableError
from LLM.evidence_verifier import verify_evidence
from LLM.rate_limiter import RateLimiter
from util.terminal_report import (
    terminal_detail, terminal_note, terminal_retrieval, terminal_section,
    terminal_stage, with_terminal_report,
)


OUT_OF_DOMAIN_MESSAGE = (
    "Maaf, saya hanya dapat membantu pertanyaan yang informasinya tersedia dalam "
    "basis pengetahuan layanan keimigrasian.\n\n"
    "Sorry, I can only help with questions covered by the immigration-service "
    "knowledge base.\n\n"
    "申し訳ありませんが、出入国管理サービスの知識ベースにある情報に関する質問のみお答えできます。\n\n"
    "Извините, я могу помочь только с вопросами, информация по которым есть в "
    "базе знаний иммиграционной службы.\n\n"
    "抱歉，我只能回答出入境服务知识库中所包含的问题。"
)

NOT_FOUND_MESSAGE = (
    "Maaf, saya belum menemukan informasi yang sesuai dalam dokumen "
    "knowledge base yang tersedia. Silakan perjelas pertanyaan atau hubungi "
    "petugas layanan imigrasi untuk konfirmasi.\n\n"
    "Sorry, I could not find matching information in the available knowledge "
    "base. Please clarify your question or contact an immigration officer.\n\n"
    "申し訳ありません。利用可能な知識ベースに該当する情報が見つかりませんでした。質問を具体的にするか、入国管理局の担当者にご確認ください。\n\n"
    "Извините, в доступной базе знаний не удалось найти подходящую информацию. "
    "Уточните вопрос или обратитесь к сотруднику иммиграционной службы.\n\n"
    "抱歉，在现有知识库中未找到匹配的信息。请进一步明确问题，或联系移民服务人员确认。"
)

SEARCH_ERROR_MESSAGE = (
    "Maaf, terjadi gangguan pada sistem pencarian atau pemrosesan informasi. "
    "Silakan coba lagi beberapa saat lagi.\n\n"
    "Sorry, the search or information-processing system ran into a problem. "
    "Please try again in a moment.\n\n"
    "申し訳ありません、検索または情報処理システムにエラーが発生しました。しばらく経ってからもう一度お試しください。\n\n"
    "Извините, в системе поиска или обработки информации произошел сбой. "
    "Пожалуйста, попробуйте еще раз чуть позже.\n\n"
    "抱歉，搜索或信息处理系统出现故障。请稍后再试。"
)

EMPTY_QUESTION_MESSAGE = (
    "Silakan masukkan pertanyaan terlebih dahulu.\n\n"
    "Please enter your question first.\n\n"
    "まずご質問を入力してください。\n\n"
    "Пожалуйста, сначала введите ваш вопрос.\n\n"
    "请先输入您的问题。"
)

SHOW_SEMANTIC_SCORE_IN_ANSWER = False

# Batas chunk yang DIKIRIM ke LLM (prompt lebih pendek = jawaban lebih cepat, 504 lebih jarang).
# Retrieval sudah memfilter dan mengurutkan chunk berdasarkan cosine score.
# Prompt hanya memakai sejumlah chunk teratas. 0 = tanpa batas.
try:
    LLM_MAX_CONTEXT_CHUNKS = int(os.getenv("LLM_MAX_CONTEXT_CHUNKS", "4"))
except ValueError:
    LLM_MAX_CONTEXT_CHUNKS = 4


def _limit_llm_chunks(retrieval_result, limit):
    """Salinan hasil retrieval dengan relevant_chunks dipangkas (katalog heading tidak dihitung)."""
    if not limit or limit < 1:
        return retrieval_result
    chunks = retrieval_result.get("relevant_chunks") or []
    catalog = [c for c in chunks if c.get("type") == "heading_catalog"]
    real = [c for c in chunks if c.get("type") != "heading_catalog"]
    if len(real) <= limit:
        return retrieval_result
    trimmed = dict(retrieval_result)
    trimmed["relevant_chunks"] = catalog + real[:limit]
    return trimmed


def _semantic_scores(analysis):
    """Ambil skor cosine heading dan subheading untuk jalur specific lama."""
    heading_id = analysis.get("heading_id")
    heading_score = next(
        (
            item.get("best_cosine")
            for item in (analysis.get("heading_result") or {}).get("results", [])
            if heading_id is not None
            and str(item.get("heading_id")) == str(heading_id)
        ),
        None,
    )
    return {
        "heading": heading_score,
        "subheading": analysis.get("subheading_score"),
    }


def _fmt_score(value):
    return f"{value:.4f}" if isinstance(value, (int, float)) else "-"


def _context_has_content(context):
    """format_context menghasilkan JSON object dengan found dan contexts."""
    try:
        payload = json.loads(context)
    except (TypeError, ValueError):
        return bool((context or "").strip())

    if not isinstance(payload, dict):
        return False
    contexts = payload.get("contexts")
    return bool(payload.get("found")) and isinstance(contexts, list) and bool(contexts)


class ImmigrationChatbot:
    def __init__(self, retrieval_pipeline=None, evidence_verifier=None):
        self.retrieval_pipeline = retrieval_pipeline or RetrievalPipeline()
        # Verifikasi bukti wajib aktif secara default. Dependency injection hanya
        # disediakan agar perilaku dapat diuji tanpa memanggil API Gemini.
        self.evidence_verifier = evidence_verifier or verify_evidence
        self.rate_limiter = RateLimiter(max_requests=5, period=60)

    @with_terminal_report
    def ask(
        self,
        question,
        previous_heading=None,
        previous_question=None,
        previous_answer=None,
        evaluation=False,
        previous_heading_id=None,
        previous_entity=None,  # alias lama, dipertahankan untuk kompatibilitas
    ):
        previous_heading = previous_heading or previous_entity

        if not isinstance(question, str) or not question.strip():
            terminal_section(
                "Input Pertanyaan & Query Embedding",
                "Memeriksa apakah user sudah memberikan pertanyaan yang dapat diproses.",
            )
            terminal_note("Pertanyaan kosong atau bukan teks. Normalisasi, embedding, retrieval, dan LLM tidak dijalankan.", level="warning")
            terminal_detail("Status query embedding", "Dilewati - input tidak valid")
            return {
                "question": question,
                "answer": EMPTY_QUESTION_MESSAGE,
                "found": False,
                "status": "empty_question",
                "query_scope": None,
            }

        effective_question = question
        t_start = time.perf_counter()

        # PENTING: teruskan pertanyaan dan jawaban sebelumnya.
        # RetrievalPipeline memerlukannya untuk follow-up seperti:
        # "layanan lain yang memiliki biaya yang sama".
        retrieval_result = self.retrieval_pipeline.retrieve(
            effective_question,
            previous_heading=previous_heading,
            previous_heading_id=previous_heading_id,
            previous_question=previous_question,
            previous_context=previous_answer,
        )

        analysis = retrieval_result.get("context") or {}
        query_scope = retrieval_result.get("query_scope") or analysis.get(
            "query_scope", "unknown"
        )
        coverage = retrieval_result.get("coverage") or analysis.get("coverage")
        selected_headings = (
            analysis.get("selected_headings")
            or retrieval_result.get("selected_headings")
            or []
        )

        semantic_score = _semantic_scores(analysis)

        # Bagian 1: ringkasan proses retrieval (dibuat dari diagnostik hasil pipeline).
        terminal_retrieval(retrieval_result)

        terminal_section(
            "LLM & Pembentukan Jawaban",
            "Kelompok ini memeriksa bukti retrieval, membentuk context JSON, menyusun instruksi/prompt, mengatur antrean API, lalu meminta Gemini menghasilkan jawaban.",
        )
        terminal_detail(
            "Konteks percakapan",
            "Pertanyaan lanjutan" if previous_question or previous_answer else "Pertanyaan baru",
        )

        t_format = t_evidence = t_rate_wait = t_llm = 0.0
        evidence_verification = None
        llm_generation_called = False
        found = bool(retrieval_result.get("found"))
        retrieval_status = retrieval_result.get("status") or "not_found"
        status = retrieval_status
        prompt = None
        evidence_question_used = effective_question

        if not found and retrieval_status == "domain_uncertain":
            # This is a deliberate abstention: no confirmed Heading + evidence
            # pair passed the threshold. Do not use the rejected candidate pool.
            terminal_note(
                "Domain belum dapat dipastikan dan tidak ada Heading terkonfirmasi dengan Chunk yang lolos threshold. LLM tidak dipanggil.",
                level="warning",
            )
            terminal_detail("Status pemanggilan LLM", "Dilewati - bukti heading tidak cukup")
            answer = NOT_FOUND_MESSAGE
            context = "Belum ada heading terkonfirmasi dengan bukti chunk yang memenuhi ambang retrieval."
        elif not found:
            terminal_note(
                "Tahap pembuatan jawaban dengan LLM dilewati karena retrieval belum menghasilkan bukti yang dapat dipakai.",
                level="warning",
            )
            terminal_detail("Status pemanggilan LLM", "Dilewati - tidak ada context valid")
            if retrieval_status in {"search_error", "embedding_failed"}:
                answer = SEARCH_ERROR_MESSAGE
            elif retrieval_status == "out_of_domain":
                answer = OUT_OF_DOMAIN_MESSAGE
            else:
                answer = NOT_FOUND_MESSAGE
            context = "Tidak ada informasi relevan yang lolos validasi retrieval."
        else:
            limited_retrieval = _limit_llm_chunks(
                retrieval_result, LLM_MAX_CONTEXT_CHUNKS
            )
            source_chunks = [
                item for item in (retrieval_result.get("relevant_chunks") or [])
                if item.get("type") == "chunk"
            ]
            llm_chunks = [
                item for item in (limited_retrieval.get("relevant_chunks") or [])
                if item.get("type") == "chunk"
            ]

            with terminal_stage(
                "Menyusun context JSON dari hasil retrieval",
                "Potongan terpilih dibungkus menjadi struktur JSON berisi isi informasi, asal Heading/Subheading, sumber dokumen, halaman, dan metadata pencarian.",
                component="LLM.context_formatter.format_context()",
            ):
                t_mark = time.perf_counter()
                context = format_context(limited_retrieval)
                t_format = time.perf_counter() - t_mark
                terminal_detail("Potongan dari hasil pencarian", len(source_chunks))
                terminal_detail("Potongan yang dikirim ke AI", len(llm_chunks))
                terminal_detail("Ukuran context JSON", f"{len(context):,} karakter")
                try:
                    context_payload = json.loads(context)
                    contexts = context_payload.get("contexts") or []
                    source_headings = list(dict.fromkeys(
                        item.get("heading") for item in contexts
                        if isinstance(item, dict) and item.get("heading")
                    ))
                    terminal_detail("Objek context yang terbentuk", len(contexts))
                    terminal_detail("Heading sumber dalam context", ", ".join(source_headings) or "-")
                    terminal_detail("Flag found pada context", context_payload.get("found"))
                except (TypeError, ValueError, AttributeError):
                    terminal_detail("Struktur context", "Bukan JSON object yang dapat dibaca")

            if not _context_has_content(context):
                found = False
                status = "context_empty"
                answer = NOT_FOUND_MESSAGE
                terminal_note(
                    "Konteks tidak berisi bukti yang dapat digunakan. AI tidak dipanggil.",
                    level="warning",
                )
            else:
                # Chunk yang lolos cosine threshold belum otomatis membuktikan
                # bahwa jawaban yang diminta tersedia. Periksa entailment sebelum
                # generasi jawaban final.
                try:
                    with terminal_stage(
                        "Evidence Sufficiency Gate",
                        "Memeriksa apakah isi Chunk benar-benar mendukung setiap aspek pertanyaan. Kemiripan topik saja tidak cukup untuk mengizinkan generasi.",
                        component="LLM.evidence_verifier.verify_evidence()",
                    ):
                        t_rate_mark = time.perf_counter()
                        self.rate_limiter.wait()
                        t_rate_wait += time.perf_counter() - t_rate_mark
                        evidence_question_used = (
                            (retrieval_result.get("query_plan") or {}).get("retrieval_query_used")
                            or effective_question
                        )
                        t_mark = time.perf_counter()
                        evidence_verification = self.evidence_verifier(
                            evidence_question_used, context
                        )
                        t_evidence = time.perf_counter() - t_mark
                        if not isinstance(evidence_verification, dict):
                            raise ValueError("Evidence verifier tidak mengembalikan objek keputusan.")
                        evidence_decision = str(
                            evidence_verification.get("decision") or ""
                        ).upper()
                        if evidence_decision not in {"SUFFICIENT", "PARTIAL", "INSUFFICIENT"}:
                            raise ValueError("Keputusan Evidence Sufficiency Gate tidak valid.")
                        terminal_detail("Evidence decision", evidence_decision)
                        terminal_detail(
                            "Aspek didukung",
                            ", ".join(evidence_verification.get("supported_aspects") or []) or "-",
                        )
                        terminal_detail(
                            "Aspek belum didukung",
                            ", ".join(evidence_verification.get("unsupported_aspects") or []) or "-",
                        )
                        retrieval_result["evidence_verification"] = evidence_verification
                        retrieval_result["answerability"] = evidence_decision
                except Exception as exc:
                    found = False
                    status = "evidence_check_error"
                    answer = SEARCH_ERROR_MESSAGE
                    retrieval_result["found"] = False
                    retrieval_result["status"] = "evidence_check_error"
                    evidence_verification = {
                        "decision": "VERIFICATION_ERROR",
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                    retrieval_result["evidence_verification"] = evidence_verification
                    terminal_note(
                        "Pemeriksaan kecukupan bukti gagal. Sistem memilih tidak membuat jawaban agar tidak berisiko mengarang informasi.",
                        level="error",
                    )
                else:
                    if evidence_decision == "INSUFFICIENT":
                        # Do not let a metadata-only heading become an answer.
                        # But when the current context contains a real, high-score
                        # chunk, let Gemini explain the document finding and its
                        # limits instead of returning a passive generic apology.
                        if llm_chunks:
                            evidence_verification = dict(evidence_verification)
                            evidence_verification["response_mode"] = "grounded_finding_with_limits"
                            retrieval_result["evidence_verification"] = evidence_verification
                            retrieval_result["answerability"] = "INSUFFICIENT_WITH_RELEVANT_FINDING"
                            terminal_note(
                                "Bukti belum menjawab seluruh pertanyaan, tetapi dokumen memuat temuan relevan. LLM diminta menjelaskan temuan berdasarkan Heading/Subheading beserta batas informasinya.",
                                level="warning",
                            )
                            terminal_detail("Status pemanggilan LLM", "Dilanjutkan - jawaban temuan terbatas")
                        else:
                            found = False
                            status = "evidence_insufficient"
                            answer = NOT_FOUND_MESSAGE
                            retrieval_result["found"] = False
                            retrieval_result["status"] = "evidence_insufficient"
                            retrieval_result["answerability"] = "INSUFFICIENT"
                            terminal_note(
                                "Tidak ada Chunk berisi bukti yang dapat ditampilkan. Generasi LLM dilewati.",
                                level="warning",
                            )
                            terminal_detail("Status pemanggilan LLM", "Dilewati - bukti tidak ditemukan")
                    if evidence_decision != "INSUFFICIENT" or llm_chunks:
                        with terminal_stage(
                            "Menyusun prompt dan aturan jawaban",
                            "Menggabungkan pertanyaan pengguna, konteks percakapan untuk resolusi rujukan, context JSON, hasil pemeriksaan bukti, serta batasan agar Gemini hanya menjawab berdasarkan isi dokumen.",
                            component="LLM.prompt_builder.build_prompt()",
                        ):
                            prompt = build_prompt(
                                question=effective_question,
                                context=context,
                                previous_question=previous_question,
                                previous_answer=previous_answer,
                                evidence_verification=evidence_verification,
                            )
                            terminal_detail("Ukuran prompt akhir", f"{len(prompt):,} karakter")
                            terminal_detail("Context yang disertakan", f"{len(context):,} karakter")
                            terminal_detail("Pertanyaan disertakan", f"{len(effective_question):,} karakter")
                            terminal_detail("Riwayat percakapan disertakan", "Ya" if previous_question or previous_answer else "Tidak")
                            terminal_detail("Batas jawaban", evidence_decision)

                        with terminal_stage(
                            "Mengatur antrean dan batas permintaan API",
                            "Memastikan permintaan tidak melampaui batas frekuensi pemanggilan layanan AI yang ditetapkan aplikasi.",
                            component="RateLimiter.wait()",
                        ):
                            t_mark = time.perf_counter()
                            self.rate_limiter.wait()
                            t_rate_wait += time.perf_counter() - t_mark

                        with terminal_stage(
                            "Generasi jawaban oleh Gemini",
                            "Prompt final hanya dikirim setelah bukti dinyatakan mencukupi atau cukup untuk jawaban parsial.",
                            component="LLM.generator.generate_answer() -> Gemini API",
                        ):
                            t_mark = time.perf_counter()
                            llm_generation_called = True
                            try:
                                answer = generate_answer(prompt)
                                status = "found"
                                terminal_detail("Status generasi", "Berhasil")
                                terminal_detail("Panjang jawaban", f"{len(answer)} karakter")
                            except LLMUnavailableError as exc:
                                terminal_note(
                                    f"Layanan AI tidak tersedia: {exc}",
                                    level="error",
                                )
                                answer = SEARCH_ERROR_MESSAGE
                                found = False
                                status = "llm_unavailable"
                            t_llm = time.perf_counter() - t_mark

        timings = dict(retrieval_result.get("timings") or {})
        timings.update(
            {
                "evidence_verification": t_evidence,
                "rate_limiter_wait": t_rate_wait,
                "llm_generate": t_llm,
                "format_context": t_format,
                "total": time.perf_counter() - t_start,
            }
        )

        llm_context_chunk_count = len(llm_chunks) if prompt else 0

        if found and SHOW_SEMANTIC_SCORE_IN_ANSWER:
            answer = (
                f"{answer}\n\nScore semantic: heading {_fmt_score(semantic_score['heading'])}"
                f" | subheading {_fmt_score(semantic_score['subheading'])}"
            )

        best = retrieval_result.get("best_candidate") or {}
        response = {
            "semantic_score": semantic_score,
            "timings": timings,
            "llm_context_chunk_count": llm_context_chunk_count,
            "question": question,
            "effective_question": effective_question,
            "analysis": analysis,
            "retrieval": retrieval_result,
            "context": context,
            "prompt": prompt,
            "answer": answer,
            "heading": analysis.get("heading"),
            "heading_id": analysis.get("heading_id"),
            "entity": analysis.get("heading"),  # alias nama lama
            "retrieved_heading": best.get("heading"),
            "retrieved_heading_id": best.get("heading_id"),
            "retrieved_subheading": best.get("subheading"),
            "retrieved_subheading_id": best.get("subheading_id"),
            "selected_headings": selected_headings,
            "query_scope": query_scope,
            "scope_info": retrieval_result.get("scope_info"),
            "coverage": coverage,
            "found": found,
            # Gunakan status aktual setelah formatter, bukan selalu status awal
            # dari retrieval. Ini mencegah found=False tetapi status='found'.
            "status": status,
            "evidence_verification": evidence_verification,
            "evidence_question_used": evidence_question_used if evidence_verification else None,
            "llm_generation_called": llm_generation_called,
        }

        if evaluation:
            # Urutan konteks mengikuti semantic cosine ranking dari retrieval.
            # Katalog heading (global) bukan teks KB, jadi hanya chunk asli yang diambil.
            response["evaluation_contexts"] = [
                item.get("content") or item.get("document") or ""
                for item in retrieval_result.get("relevant_chunks", [])
                if item.get("type") != "heading_catalog"
            ]
            response["retrieved_score"] = best.get("score")

        return response
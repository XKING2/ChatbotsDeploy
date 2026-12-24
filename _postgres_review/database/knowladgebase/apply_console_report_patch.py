from __future__ import annotations

import argparse
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path.cwd()
PATCH_ROOT = Path(__file__).resolve().parent
BACKUP_ROOT = ROOT / "backup" / "admin_console_report"

FILES = [
    Path("database/knowladgebase/admin_api.py"),
    Path("database/knowladgebase/single_master_service.py"),
    Path("database/knowladgebase/test_admin_api.py"),
    Path("static/js/admin-knowledge.js"),
    Path("templates/adminpage.html"),
    Path("static/css/auth.css"),
    Path("app.py"),
]


def read(path: Path) -> str:
    target = ROOT / path
    if not target.is_file():
        raise FileNotFoundError(f"File proyek tidak ditemukan: {path}")
    return target.read_text(encoding="utf-8")


def _replace_one(text: str, pattern: str, replacement: str, label: str, flags=0) -> str:
    changed, count = re.subn(pattern, lambda _match: replacement, text, count=1, flags=flags)
    if count != 1:
        raise RuntimeError(f"Anchor tidak cocok tepat satu kali: {label} (ditemukan {count}).")
    return changed


ADMIN_UPDATE_CHUNK = r'''@admin_kb_bp.put("/chunks/<chunk_id>")
@login_required
def update_chunk(chunk_id: str):
    """Edit satu Chunk; embedding dibuat lebih dulu, lalu teks/vector dikomit bersama."""
    report = ConsoleReporter("ADMIN | PERBAIKAN CHUNK")
    stage = "VALIDASI INPUT DAN TARGET"
    payload = request.get_json(silent=True) or {}
    display_text = payload.get("display_text")
    if not isinstance(display_text, str) or not display_text.strip():
        error = ValueError("Isi chunk tidak boleh kosong.")
        report.fail(stage, error)
        return _error(str(error))
    display_text = display_text.strip()
    if len(display_text) > 100000:
        error = ValueError("Isi chunk terlalu panjang (maksimal 100.000 karakter).")
        report.fail(stage, error)
        return _error(str(error), 413)

    conn = _connect()
    try:
        initial = _load_chunk_for_embedding(conn, chunk_id)
        if initial is None:
            report.fail(stage, LookupError("Chunk tidak ditemukan."))
            return _error("Chunk tidak ditemukan.", 404)
        initial_snapshot = dict(initial)
        embedding_rows = conn.execute(
            "SELECT COUNT(*) FROM chunk_embeddings WHERE chunk_id=?", (chunk_id,)
        ).fetchone()[0]
    finally:
        conn.close()

    old_display = initial_snapshot["display_text"]
    changed_text = old_display != display_text
    marker = "Informasi:\n"
    if changed_text:
        if marker not in initial_snapshot["retrieval_text"]:
            report.fail("PENYUSUNAN RETRIEVAL TEXT", ValueError("Penanda 'Informasi:' tidak ditemukan."))
            return _error(
                "Retrieval text chunk ini tidak memiliki penanda 'Informasi:'; "
                "perubahan dibatalkan agar konteks tidak rusak.",
                409,
            )
        retrieval_prefix = initial_snapshot["retrieval_text"].split(marker, 1)[0]
        retrieval_text = retrieval_prefix + marker + display_text
        content_hash = compute_hash(retrieval_text)
        embedding_input_hash = hashlib.sha256(retrieval_text.encode("utf-8")).hexdigest()
    else:
        retrieval_text = initial_snapshot["retrieval_text"]
        content_hash = initial_snapshot["content_hash"]
        embedding_input_hash = initial_snapshot["embedding_input_hash"]

    report.header({
        "Dokumen": initial_snapshot["original_filename"],
        "Heading": initial_snapshot["heading_text"],
        "Subheading": initial_snapshot["subheading_text"],
        "Chunk": f"{initial_snapshot['chunk_index']}/{initial_snapshot['total_chunks']}",
        "Chunk ID": chunk_id,
    })
    report.step(1, 5, "IDENTIFIKASI TARGET", "OK", details={
        "Jumlah embedding lama": embedding_rows,
        "Panjang teks lama": f"{len(old_display):,} karakter",
    })
    report.step(2, 5, "PEMERIKSAAN PERUBAHAN", "UPDATE" if changed_text else "TETAP", details={
        "Teks berubah": changed_text,
        "Panjang teks baru": f"{len(display_text):,} karakter",
        "Panjang retrieval text": f"{len(retrieval_text):,} karakter",
        "Embedding input hash": embedding_input_hash[:16],
    })

    actor = _actor()
    try:
        stage = "PEMBUATAN EMBEDDING"
        model = _get_active_embedding_model()
        check_conn = _connect()
        try:
            existing = check_conn.execute(
                """SELECT 1 FROM chunk_embeddings
                   WHERE chunk_id=? AND embedding_model=? AND task_type=? AND input_hash=?""",
                (chunk_id, model, "", embedding_input_hash),
            ).fetchone()
        finally:
            check_conn.close()

        if not changed_text and existing is not None:
            report.step(3, 5, "EMBEDDING", "SUDAH VALID", details={
                "Model": model,
                "Tindakan": "Tidak ada pembuatan vector baru",
            })
            report.step(4, 5, "DATABASE SQLITE", "TIDAK DIPERLUKAN")
            report.step(5, 5, "AUDIT DAN VERIFIKASI", "TIDAK ADA PERUBAHAN")
            report.finish("TIDAK ADA PERUBAHAN", details={"Chunk ID": chunk_id})
            return jsonify({
                "success": True,
                "unchanged": True,
                "embedding_created": False,
                "message": "Isi Chunk dan embedding sudah sesuai; tidak ada perubahan.",
            })

        embed_started = report.mark()
        vector_model, task_type, vector_blob, dimension = _create_embedding_vector(retrieval_text)
        if vector_model != model:
            raise RuntimeError("Model embedding aktif berubah saat proses berjalan. Silakan ulangi.")
        report.step(3, 5, "PEMBUATAN EMBEDDING", "BERHASIL", details={
            "Provider": "Gemini Embedding",
            "Model": vector_model,
            "Dimensi vector": dimension,
            "Ukuran vector": f"{len(vector_blob):,} byte",
        }, started_at=embed_started)

        stage = "TRANSAKSI SQLITE"
        save_started = report.mark()
        invalidated_count = 0
        old_embeddings = []
        conn = _connect()
        try:
            with transaction(conn):
                row = _load_chunk_for_embedding(conn, chunk_id)
                if row is None:
                    raise LookupError("Chunk tidak ditemukan ketika akan disimpan.")
                if (
                    row["embedding_input_hash"] != initial_snapshot["embedding_input_hash"]
                    or row["display_text"] != old_display
                ):
                    raise RuntimeError("Chunk berubah oleh proses lain. Muat ulang data sebelum menyimpan kembali.")

                current_valid = conn.execute(
                    """SELECT 1 FROM chunk_embeddings
                       WHERE chunk_id=? AND embedding_model=? AND task_type=? AND input_hash=?""",
                    (chunk_id, vector_model, task_type, embedding_input_hash),
                ).fetchone()
                now = utc_now()
                if changed_text:
                    old_values = {
                        "display_text": row["display_text"],
                        "retrieval_text": row["retrieval_text"],
                        "content_hash": row["content_hash"],
                        "embedding_input_hash": row["embedding_input_hash"],
                    }
                    new_values = {
                        "display_text": display_text,
                        "retrieval_text": retrieval_text,
                        "content_hash": content_hash,
                        "embedding_input_hash": embedding_input_hash,
                    }
                    old_embeddings = conn.execute(
                        "SELECT * FROM chunk_embeddings WHERE chunk_id=?", (chunk_id,)
                    ).fetchall()
                    for embedding in old_embeddings:
                        snapshot = _embedding_snapshot(embedding)
                        write_audit_log(
                            conn,
                            actor_id=actor.actor_id,
                            actor_name=actor.name,
                            actor_type=actor.actor_type,
                            action="DELETE",
                            entity_type="chunk_embeddings",
                            entity_id=f"{chunk_id}::{embedding['embedding_model']}::{embedding['task_type']}",
                            document_id=row["document_id"],
                            changed_fields=list(snapshot),
                            old_values=snapshot,
                            new_values={},
                            description=f"Menginvalidasi embedding chunk {chunk_id} karena isi chunk diubah.",
                        )
                    if old_embeddings:
                        conn.execute("DELETE FROM chunk_embeddings WHERE chunk_id=?", (chunk_id,))
                    current_valid = None
                    conn.execute(
                        """UPDATE chunks SET display_text=?, retrieval_text=?, content_hash=?,
                               embedding_input_hash=?, updated_at=? WHERE chunk_id=?""",
                        (display_text, retrieval_text, content_hash, embedding_input_hash, now, chunk_id),
                    )
                    write_audit_log(
                        conn,
                        actor_id=actor.actor_id,
                        actor_name=actor.name,
                        actor_type=actor.actor_type,
                        action="UPDATE",
                        entity_type="chunks",
                        entity_id=chunk_id,
                        document_id=row["document_id"],
                        changed_fields=list(new_values),
                        old_values=old_values,
                        new_values=new_values,
                        description=(
                            f"Admin memperbaiki chunk {row['chunk_index']}/{row['total_chunks']} "
                            f"pada {row['original_filename']} > {row['heading_text']} > {row['subheading_text']}."
                        ),
                    )
                else:
                    _delete_stale_embeddings(
                        conn,
                        chunk_id=chunk_id,
                        document_id=row["document_id"],
                        expected_hash=embedding_input_hash,
                        actor=actor,
                    )

                if current_valid is None:
                    _insert_chunk_embedding(
                        conn,
                        chunk_id=chunk_id,
                        document_id=row["document_id"],
                        model=vector_model,
                        task_type=task_type,
                        vector_blob=vector_blob,
                        dimension=dimension,
                        input_hash=embedding_input_hash,
                        actor=actor,
                    )

                saved = conn.execute(
                    """SELECT COUNT(*) FROM chunk_embeddings
                       WHERE chunk_id=? AND embedding_model=? AND task_type=? AND input_hash=?""",
                    (chunk_id, vector_model, task_type, embedding_input_hash),
                ).fetchone()[0]
                if saved != 1:
                    raise RuntimeError("Verifikasi embedding di dalam transaksi gagal.")
                invalidated_count = len(old_embeddings)
        finally:
            conn.close()

        report.step(4, 5, "PENYIMPANAN SQLITE", "COMMIT", details={
            "Teks Chunk": "Diperbarui" if changed_text else "Tidak berubah",
            "Embedding lama diinvalidasi": invalidated_count,
            "Embedding baru disimpan": 1,
            "Transaksi": "COMMIT berhasil",
        }, started_at=save_started)
        report.step(5, 5, "AUDIT DAN VERIFIKASI", "OK", details={
            "Audit perubahan Chunk": "Tersimpan",
            "Audit embedding": "Tersimpan",
            "Input hash": "Cocok dengan retrieval text terbaru",
        })
        embedding_created = current_valid is None
        report.finish("EDIT CHUNK BERHASIL", details={
            "Dokumen": initial_snapshot["original_filename"],
            "Bagian": f"{initial_snapshot['heading_text']} > {initial_snapshot['subheading_text']}",
            "Chunk": f"{initial_snapshot['chunk_index']}/{initial_snapshot['total_chunks']}",
            "Model embedding": vector_model,
            "Dimensi": dimension,
        })
    except Exception as error:
        logger.exception("Gagal memperbarui Chunk %s", chunk_id)
        report.fail(stage, error, rolled_back=(stage == "TRANSAKSI SQLITE"))
        return _error(
            f"Gagal menyimpan perubahan Chunk. Data lama dipertahankan. Detail: {error}",
            503 if stage == "PEMBUATAN EMBEDDING" else 500,
        )

    return jsonify({
        "success": True,
        "unchanged": not changed_text,
        "embedding_created": embedding_created,
        "embedding_model": vector_model,
        "vector_dimension": dimension,
        "invalidated_embeddings": invalidated_count,
        "message": (
            "Chunk berhasil diperbarui dan embedding baru berhasil dibuat."
            if changed_text else
            "Isi Chunk tidak berubah; embedding yang hilang berhasil dibuat ulang."
        ),
    })
'''

SINGLE_MASTER_METHOD = r'''    def partial_update_pdf(
        self,
        pdf_path: str | Path,
        *,
        actor: AuditActor,
        category: str | None = None,
    ) -> dict[str, Any]:
        """Update hanya pasangan Heading/Subheading yang ada di PDF patch."""
        from collections import Counter
        from .console_report import ConsoleReporter

        report = ConsoleReporter("ADMIN | UPLOAD PDF PARTIAL UPDATE")
        stage = "VALIDASI PDF"
        source = Path(pdf_path).expanduser().resolve()
        if not source.is_file():
            error = FileNotFoundError(f"PDF update tidak ditemukan: {source}")
            report.fail(stage, error)
            raise error
        if source.suffix.casefold() != ".pdf":
            error = ValueError("File update harus berformat PDF.")
            report.fail(stage, error)
            raise error
        if actor is None:
            error = ValueError("Actor wajib ditentukan untuk partial update.")
            report.fail(stage, error)
            raise error
        actor.validate()

        master = self._master_document()
        upload_hash, upload_size = self._file_sha256(source)
        batch_id = f"BATCH-PARTIAL-{uuid.uuid4().hex}"
        report.header({
            "File update": source.name,
            "Dokumen induk": master["original_filename"],
            "Document ID": master["document_id"],
            "Ukuran PDF": f"{upload_size / (1024 * 1024):.2f} MB",
            "SHA-256": upload_hash[:20],
            "Mode": "PARTIAL UPDATE | satu dokumen induk",
        })
        self._start_batch(
            batch_id=batch_id,
            document_id=master["document_id"],
            operation="UPDATE",
            actor=actor,
            file_hash_before=master.get("file_sha256"),
            file_hash_after=upload_hash,
        )

        try:
            stage = "EKSTRAKSI PDF"
            mark = report.mark()
            parsed = self.parser_fn(str(source))
            if not parsed:
                raise RuntimeError("PDF update tidak menghasilkan blok teks.")
            raw_block_count = len(parsed)
            report.step(1, 7, "EKSTRAKSI PDF", "OK", details={
                "Blok teks terbaca": raw_block_count,
                "File": source.name,
            }, started_at=mark)

            stage = "PREPROCESSING"
            mark = report.mark()
            parsed = self.preprocess_fn(parsed)
            if not parsed:
                raise RuntimeError("Tidak ada teks setelah preprocessing.")
            cleaned_block_count = len(parsed)
            report.step(2, 7, "PEMBERSIHAN TEKS", "OK", details={
                "Blok sebelum": raw_block_count,
                "Blok sesudah": cleaned_block_count,
                "Blok kosong/terbuang": max(0, raw_block_count - cleaned_block_count),
            }, started_at=mark)

            stage = "PEMETAAN HEADING DAN SUBHEADING"
            mark = report.mark()
            from database.section_builder import build_sections
            from database.heading_builder import collect_headings
            sections = build_sections(
                parsed,
                document_name=master["original_filename"],
                category=category or self.category,
            )
            if not sections:
                raise RuntimeError(
                    "PDF update tidak memiliki struktur Heading/Subheading yang valid. "
                    "Tidak ada perubahan yang disimpan."
                )
            by_heading: dict[str, list[dict[str, Any]]] = {}
            for section in sections:
                by_heading.setdefault(section["heading_id"], []).append(section)
            sections = [section for grouped in by_heading.values() for section in grouped]
            headings = collect_headings(sections)
            headings = self._merge_existing_subheadings(master["document_id"], headings)
            (
                heading_ids, subheading_ids, heading_aliases,
                subheading_aliases, heading_alias_ids, subheading_alias_ids,
            ) = self._resolve_master_ids(headings)
            heading_aliases, subheading_aliases = self._prepare_aliases(
                headings, heading_aliases, subheading_aliases
            )
            plan = self._build_plan(
                document_id=master["document_id"],
                sections=sections,
                headings=headings,
                heading_ids=heading_ids,
                subheading_ids=subheading_ids,
                heading_aliases=heading_aliases,
                subheading_aliases=subheading_aliases,
                heading_alias_ids=heading_alias_ids,
                subheading_alias_ids=subheading_alias_ids,
            )
            plan["_sections"] = sections
            self._map_partial_plan_to_master(plan, master["document_id"])
            report.step(3, 7, "STRUKTUR DOKUMEN", "OK", details={
                "Section ditemukan": len(sections),
                "Heading unik": len(headings),
                "Subheading pada PDF update": sum(len(item["subheadings"]) for item in headings),
                "Kemunculan Heading berulang": "Digabung untuk pemetaan",
            }, started_at=mark)

            stage = "IDENTIFIKASI TARGET UPDATE"
            mark = report.mark()
            target_actions = Counter()
            target_notes = []
            conn = connect(self.db_path)
            try:
                for section in sections:
                    section_id = int(section["section_id"])
                    document_subheading_id = plan["section_to_docsub"].get(section_id)
                    if not document_subheading_id:
                        raise RuntimeError(
                            f"Relasi Subheading tidak ditemukan untuk section {section_id}."
                        )
                    old_rows = conn.execute(
                        "SELECT chunk_index, content_hash, embedding_input_hash FROM chunks WHERE document_subheading_id=?",
                        (document_subheading_id,),
                    ).fetchall()
                    old_by_index = {int(row["chunk_index"]): row for row in old_rows}
                    new_chunks = [
                        item for item in plan["chunks"]
                        if item["document_subheading_id"] == document_subheading_id
                    ]
                    created = updated = unchanged = 0
                    new_indices = set()
                    for chunk in new_chunks:
                        index = int(chunk["chunk_index"])
                        new_indices.add(index)
                        old = old_by_index.get(index)
                        if old is None:
                            created += 1
                        elif (
                            old["content_hash"] != chunk["content_hash"]
                            or old["embedding_input_hash"] != chunk["embedding_input_hash"]
                        ):
                            updated += 1
                        else:
                            unchanged += 1
                    deleted = len(set(old_by_index) - new_indices)
                    if not old_rows:
                        action = "TAMBAH"
                    elif updated or deleted:
                        action = "UPDATE"
                    elif created:
                        action = "TAMBAH"
                    else:
                        action = "TIDAK BERUBAH"
                    target_actions[action] += 1
                    target_notes.append({
                        "action": action,
                        "heading": section["heading"],
                        "subheading": section["subheading"],
                        "old_chunks": len(old_rows),
                        "new_chunks": len(new_chunks),
                        "created": created,
                        "updated": updated,
                        "unchanged": unchanged,
                        "deleted": deleted,
                    })
            finally:
                conn.close()
            report.step(4, 7, "BAGIAN YANG DISENTUH", "OK", details={
                "Subheading target": len(target_notes),
                "TAMBAH": target_actions.get("TAMBAH", 0),
                "UPDATE": target_actions.get("UPDATE", 0),
                "TIDAK BERUBAH": target_actions.get("TIDAK BERUBAH", 0),
            }, started_at=mark)
            for item in target_notes:
                report.note(
                    f"{item['action']}: {item['heading']} > {item['subheading']} | "
                    f"chunk lama={item['old_chunks']}, baru={item['new_chunks']}, "
                    f"tambah={item['created']}, update={item['updated']}, "
                    f"tetap={item['unchanged']}, hapus={item['deleted']}"
                )

            stage = "PEMBUATAN EMBEDDING"
            mark = report.mark()
            embedding_model = self._resolve_embedding_model()
            required_vectors = len(plan["chunks"]) + len(plan["metadata_inputs"])
            missing, missing_texts = self._load_reusable_vectors(
                plan, embedding_model=embedding_model
            )
            missing_by_type = Counter(item["target"] for item in missing)
            reused_vectors = max(0, required_vectors - len(missing))
            self._create_missing_vectors(missing, missing_texts)
            dimensions = sorted({len(item["vector"]) for item in missing if item.get("vector") is not None})
            report.step(5, 7, "EMBEDDING DAN VECTOR", "OK", details={
                "Model": embedding_model,
                "Vector dibutuhkan": required_vectors,
                "Vector digunakan ulang": reused_vectors,
                "Vector dibuat baru": len(missing),
                "Perincian vector baru": dict(missing_by_type),
                "Dimensi vector baru": dimensions or "Semua menggunakan vector lama",
            }, started_at=mark)

            vector_lookup = {
                (item["target"], item["entity_id"]): item["vector"]
                for item in missing
            }
            for chunk in plan["chunks"]:
                if "vector" not in chunk:
                    chunk["vector"] = vector_lookup[("CHUNK", chunk["chunk_id"])]
            for item in plan["metadata_inputs"]:
                if "vector" not in item:
                    item["vector"] = vector_lookup[(item["entity_type"], item["entity_id"])]

            summary_extra = {
                "mode": "PARTIAL_UPDATE",
                "source_pdf": source.name,
                "source_pdf_sha256": upload_hash,
                "source_pdf_size_bytes": upload_size,
                "updated_sections": [
                    {"heading": section["heading"], "subheading": section["subheading"]}
                    for section in sections
                ],
                "target_actions": dict(target_actions),
                "target_details": target_notes,
                "embedding_model": embedding_model,
                "embedding_vectors_required": required_vectors,
                "embedding_vectors_reused": reused_vectors,
                "embedding_vectors_generated": len(missing),
                "embedding_vectors_by_target": dict(missing_by_type),
                "document_metadata_changed": False,
            }
            stage = "PENYIMPANAN SQLITE"
            mark = report.mark()
            conn = connect(self.db_path)
            try:
                from .knowledge_base_db import transaction
                with transaction(conn):
                    summary = self._write_document_and_structure(
                        conn,
                        document={
                            "document_id": master["document_id"],
                            "original_filename": master["original_filename"],
                            "stored_filename": master["stored_filename"],
                            "file_path": master["file_path"],
                            "file_sha256": master["file_sha256"],
                            "file_size_bytes": master["file_size_bytes"],
                        },
                        plan=plan,
                        batch_id=batch_id,
                        actor=actor,
                        embedding_model=embedding_model,
                        partial_update=True,
                        summary_extra=summary_extra,
                    )
            finally:
                conn.close()
            report.step(6, 7, "TRANSAKSI KNOWLEDGE BASE", "COMMIT", details={
                "Chunk dibuat": summary.get("chunks_created", 0),
                "Chunk diperbarui": summary.get("chunks_updated", 0),
                "Chunk tidak berubah": summary.get("chunks_unchanged", 0),
                "Chunk dihapus pada target": sum(item["deleted"] for item in target_notes),
                "Bagian lain": "Dipertahankan",
                "Dokumen baru": "Tidak dibuat",
            }, started_at=mark)
            report.step(7, 7, "AUDIT DAN PENYELESAIAN", "OK", details={
                "Batch ID": batch_id,
                "Status batch": "SUCCEEDED",
                "Dokumen aktif": "Tetap satu dokumen induk",
            })
            report.finish("PARTIAL UPDATE BERHASIL", details={
                "Dokumen induk": master["original_filename"],
                "Subheading target": len(target_notes),
                "Chunk dibuat/diperbarui/tetap": (
                    f"{summary.get('chunks_created', 0)}/"
                    f"{summary.get('chunks_updated', 0)}/"
                    f"{summary.get('chunks_unchanged', 0)}"
                ),
                "Embedding baru/digunakan ulang": f"{len(missing)}/{reused_vectors}",
                "Batch ID": batch_id,
            })
            return {
                "success": True,
                "mode": "PARTIAL_UPDATE",
                "document_id": master["document_id"],
                "batch_id": batch_id,
                "source_pdf": source.name,
                "summary": summary,
            }
        except Exception as error:
            try:
                self._finish_batch(
                    batch_id,
                    status="FAILED",
                    actor=actor,
                    document_id=master["document_id"],
                    summary={"mode": "PARTIAL_UPDATE", "source_pdf": source.name},
                    error_message=f"{type(error).__name__}: {error}",
                )
            except Exception:
                pass
            report.fail(stage, error, rolled_back=(stage == "TRANSAKSI SQLITE"))
            raise
'''

JS_UPLOAD_HANDLER = r'''        const uploadForm = $("#uploadForm");
        uploadForm?.addEventListener("submit", async event => {
            event.preventDefault();
            const fileInput = $("#document");
            const file = fileInput?.files?.[0];
            if (!file) {
                notify("warning", "Pilih PDF terlebih dahulu", "PDF update diperlukan untuk menentukan bagian yang akan diperbarui.");
                return;
            }
            const isPdf = file.type === "application/pdf" || file.name.toLowerCase().endsWith(".pdf");
            if (!isPdf) {
                notify("error", "Format tidak valid", "Silakan pilih dokumen PDF.");
                return;
            }

            const button = $("#uploadButton");
            const buttonLabel = button?.querySelector("span");
            const loadingOverlay = $("#ingestLoading");
            let data = null;
            let operationError = null;

            if (button) button.disabled = true;
            if (buttonLabel) buttonLabel.textContent = "Memproses partial update…";
            loadingOverlay?.classList.add("active");
            loadingOverlay?.setAttribute("aria-hidden", "false");
            document.body.classList.add("ak-ingest-busy");

            try {
                const response = await fetch(uploadForm.action, {
                    method: "POST",
                    credentials: "same-origin",
                    body: new FormData(uploadForm),
                });
                try { data = await response.json(); }
                catch { throw new Error(`Server mengembalikan respons tidak valid (${response.status}).`); }
                if (!response.ok || data.success === false) {
                    throw new Error(data.message || `Update gagal (${response.status}).`);
                }
                uploadForm.reset();
                fileInput?.dispatchEvent(new Event("change"));
                await Promise.all([loadSummary(), loadDocuments(), loadAudit()]);
                if (state.documentId) await loadTree(state.documentId);
            } catch (error) {
                operationError = error;
            } finally {
                // Tutup overlay SEBELUM SweetAlert ditampilkan agar tidak tertutup layer loading.
                loadingOverlay?.classList.remove("active");
                loadingOverlay?.setAttribute("aria-hidden", "true");
                document.body.classList.remove("ak-ingest-busy");
                if (button) button.disabled = false;
                if (buttonLabel) buttonLabel.textContent = "Terapkan Update ke Dokumen Induk";
            }

            if (operationError) {
                notify("error", "Gagal menerapkan update", operationError.message);
                return;
            }
            const summary = data?.result?.summary || {};
            const detail = [
                `Chunk baru: ${summary.chunks_created ?? 0}`,
                `diperbarui: ${summary.chunks_updated ?? 0}`,
                `tidak berubah: ${summary.chunks_unchanged ?? 0}`,
                `embedding baru: ${summary.embedding_vectors_generated ?? "—"}`,
                "dokumen baru: 0",
            ].join(" · ");
            notify("success", "Partial update berhasil", detail);
        });
'''


def build_admin_api(text: str) -> str:
    if "from .console_report import ConsoleReporter" not in text:
        anchor = "from .ingestion_service import _pack_vector"
        if anchor not in text:
            raise RuntimeError("Import anchor admin_api.py tidak ditemukan.")
        text = text.replace(anchor, anchor + "\nfrom .console_report import ConsoleReporter", 1)
    pattern = (
        r'@admin_kb_bp\.put\("/chunks/<chunk_id>"\)\n@login_required\n'
        r'def update_chunk\(chunk_id: str\):.*?'
        r'(?=\n\n@admin_kb_bp\.post\("/chunks/<chunk_id>/rebuild-embedding"\))'
    )
    return _replace_one(text, pattern, ADMIN_UPDATE_CHUNK.rstrip(), "fungsi update_chunk", re.S)


def build_single_master(text: str) -> str:
    if "from .console_report import ConsoleReporter" not in text:
        anchor = "from .knowledge_base_repository import AuditActor"
        if anchor not in text:
            raise RuntimeError("Import anchor single_master_service.py tidak ditemukan.")
        text = text.replace(anchor, anchor + "\nfrom .console_report import ConsoleReporter", 1)
    pattern = r'^    def partial_update_pdf\(.*?(?=\Z)'
    return _replace_one(text, pattern, SINGLE_MASTER_METHOD.rstrip(), "fungsi partial_update_pdf", re.S | re.M)



ADMIN_API_TEST_METHOD = r'''    def test_update_chunk_invalidates_old_embedding_and_writes_audit(self):
        with patch.object(
            admin_api, "_get_active_embedding_model", return_value="test-embedding-v1"
        ), patch.object(
            admin_api,
            "_create_embedding_vector",
            return_value=("test-embedding-v1", "", b"\x00" * 8, 2),
        ):
            response = self.client.put(
                "/admin/api/knowledge-base/chunks/CHK-1",
                json={"display_text": "Syarat terbaru."},
            )
        self.assertEqual(response.status_code, 200, response.json)
        self.assertEqual(response.json["invalidated_embeddings"], 1)
        self.assertTrue(response.json["embedding_created"])

        conn = sqlite3.connect(self.db_path)
        try:
            chunk = conn.execute(
                "SELECT display_text, retrieval_text, embedding_input_hash FROM chunks WHERE chunk_id='CHK-1'"
            ).fetchone()
            embeddings = conn.execute(
                """SELECT embedding_model, input_hash, vector_dimension
                   FROM chunk_embeddings WHERE chunk_id='CHK-1'"""
            ).fetchall()
            chunk_audit_count = conn.execute(
                "SELECT COUNT(*) FROM audit_logs WHERE entity_type='chunks' AND entity_id='CHK-1' AND action='UPDATE'"
            ).fetchone()[0]
            embedding_audit_count = conn.execute(
                """SELECT COUNT(*) FROM audit_logs
                   WHERE entity_type='chunk_embeddings' AND entity_id LIKE 'CHK-1::%'"""
            ).fetchone()[0]

            self.assertEqual(chunk[0], "Syarat terbaru.")
            self.assertTrue(chunk[1].endswith("Informasi:\nSyarat terbaru."))
            self.assertEqual(len(embeddings), 1)
            self.assertEqual(embeddings[0][0], "test-embedding-v1")
            self.assertEqual(embeddings[0][1], chunk[2])
            self.assertEqual(embeddings[0][2], 2)
            self.assertEqual(chunk_audit_count, 1)
            self.assertEqual(embedding_audit_count, 2)
        finally:
            conn.close()
'''


def build_test_admin_api(text: str) -> str:
    """Keep an already-modernized deterministic test, or upgrade the legacy test.

    Earlier Admin API test patches renamed the case to
    ``test_update_chunk_replaces_old_embedding_and_writes_audit`` and already
    mock the embedding provider. The previous anchor only recognized the old
    method name, so it incorrectly aborted preflight on that valid file.
    """
    if "from unittest.mock import patch" not in text:
        if "import unittest\n" not in text:
            raise RuntimeError("Import anchor unittest pada test_admin_api.py tidak ditemukan.")
        text = text.replace("import unittest\n", "import unittest\nfrom unittest.mock import patch\n", 1)

    already_modern = (
        "def test_update_chunk_replaces_old_embedding_and_writes_audit(self):" in text
        and "self.assertEqual(len(embeddings), 1)" in text
        and "_create_embedding_vector" in text
        and "patch.object" in text
        and "embedding_failure_keeps_old_chunk_and_embedding" in text
    )
    if already_modern:
        return text

    # Support both the legacy test name and intermediate renamed variants.
    pattern = (
        r'^    def test_update_chunk_[A-Za-z0-9_]+\(self\):.*?'
        r'(?=^    def test_|^if __name__|\Z)'
    )
    matches = list(re.finditer(pattern, text, re.S | re.M))
    if len(matches) != 1:
        raise RuntimeError(
            "Anchor test edit Chunk tidak cocok secara aman: "
            f"ditemukan {len(matches)} metode test_update_chunk_. "
            "File test dibiarkan utuh; sesuaikan secara manual jika memiliki beberapa test edit Chunk."
        )
    match = matches[0]
    return text[:match.start()] + ADMIN_API_TEST_METHOD + "\n\n" + text[match.end():]
def build_js(text: str) -> str:
    if "// CONSOLE REPORT PATCH: upload overlay" not in text:
        pattern = (
            r'        const uploadForm = \$\("#uploadForm"\);\n'
            r'        uploadForm\?\.addEventListener\("submit", async event => \{.*?'
            r'        \}\);\n(?=        \$\("#closeChunkEditor"\))'
        )
        replacement = "        // CONSOLE REPORT PATCH: upload overlay\n" + JS_UPLOAD_HANDLER
        text = _replace_one(text, pattern, replacement, "handler partial-update JavaScript", re.S)
    return text


def build_template(text: str) -> str:
    old = '    <script src="{{ url_for(\'static\', filename=\'js/admin.js\') }}" defer></script>\n'
    if old in text:
        text = text.replace(old, "", 1)
    return text


def build_css(text: str) -> str:
    if "/* KANIMCHAT CONSOLE REPORT PATCH */" not in text:
        text += """

/* KANIMCHAT CONSOLE REPORT PATCH */
.ingest-loading { z-index: 100000 !important; }
#swal2-container { z-index: 100010 !important; }
body.ak-ingest-busy { overflow: hidden; }
"""
    return text


def build_app(text: str) -> str:
    if "import logging" not in text:
        text = text.replace("import os\n", "import logging\nimport os\n", 1)
    marker = "app = Flask(__name__)"
    if "class _QuietAdminReadRequestFilter" not in text:
        if marker not in text:
            raise RuntimeError("Anchor inisialisasi Flask tidak ditemukan di app.py")
        filter_code = '''app = Flask(__name__)


class _QuietAdminReadRequestFilter(logging.Filter):
    """Hide successful read-only Knowledge Base GETs; keep writes and errors visible."""
    def filter(self, record):
        message = record.getMessage()
        is_admin_read = '"GET /admin/api/knowledge-base/' in message
        is_success = '" 200 ' in message
        return not (is_admin_read and is_success)


# Keep the terminal focused on processing reports, not repeated dashboard polling.
_werkzeug_logger = logging.getLogger("werkzeug")
if not any(isinstance(item, _QuietAdminReadRequestFilter) for item in _werkzeug_logger.filters):
    _werkzeug_logger.addFilter(_QuietAdminReadRequestFilter())
'''
        text = text.replace(marker, filter_code, 1)
    return text


def transformations() -> dict[Path, tuple[str, callable]]:
    return {
        Path("database/knowladgebase/admin_api.py"): ("fungsi update_chunk dan import ConsoleReporter", build_admin_api),
        Path("database/knowladgebase/single_master_service.py"): ("fungsi partial_update_pdf dan import ConsoleReporter", build_single_master),
        Path("database/knowladgebase/test_admin_api.py"): ("uji edit Chunk dengan mock embedding dan ekspektasi vector baru", build_test_admin_api),
        Path("static/js/admin-knowledge.js"): ("handler upload AJAX dengan loading overlay tunggal", build_js),
        Path("templates/adminpage.html"): ("hapus handler upload lama admin.js", build_template),
        Path("static/css/auth.css"): ("z-index loading dan SweetAlert", build_css),
        Path("app.py"): ("filter GET sukses agar terminal tidak bising", build_app),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Patch laporan terminal dan loading Admin KanimChat.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--check", action="store_true", help="Periksa semua anchor tanpa mengubah file.")
    group.add_argument("--apply", action="store_true", help="Backup lalu terapkan patch.")
    args = parser.parse_args()

    try:
        planned = {}
        for path, (description, builder) in transformations().items():
            source = read(path)
            transformed = builder(source)
            if transformed == source:
                state = "SUDAH SESUAI"
            else:
                state = "SIAP"
            planned[path] = (source, transformed, description)
            print(f"[{state}] {path} — {description}")

        reporter_candidates = (
            PATCH_ROOT / "console_report.py",
            PATCH_ROOT / "database" / "knowladgebase" / "console_report.py",
        )
        reporter_source = next((path for path in reporter_candidates if path.is_file()), None)
        if reporter_source is None:
            raise FileNotFoundError("console_report.py tidak ditemukan di dalam paket patch.")

        if args.check:
            print("\nADMIN CONSOLE REPORT PATCH CHECK: READY")
            print("Tidak ada file proyek yang diubah.")
            return 0

        # Windows Path.__str__ uses backslashes. Flatten both separators so every
        # backup is a single file directly inside BACKUP_ROOT (no missing nested
        # backup\database\... directories).
        def backup_name(relative_path: Path) -> str:
            return relative_path.as_posix().replace("/", "__") + ".bak"

        BACKUP_ROOT.mkdir(parents=True, exist_ok=True)
        backup_map: dict[Path, Path] = {}
        original_existence: dict[Path, bool] = {}

        # Prepare every backup before modifying any project file.
        for path in planned:
            target = ROOT / path
            if not target.is_file():
                raise FileNotFoundError(f"File target hilang sebelum apply: {path}")
            backup = BACKUP_ROOT / backup_name(path)
            if not backup.exists():
                shutil.copy2(target, backup)
            backup_map[target] = backup
            original_existence[target] = True

        report_target = ROOT / "database/knowladgebase/console_report.py"
        same_report_file = reporter_source.resolve() == report_target.resolve()
        if not same_report_file:
            original_existence[report_target] = report_target.exists()
            if report_target.exists():
                report_backup = BACKUP_ROOT / backup_name(Path("database/knowladgebase/console_report.py"))
                if not report_backup.exists():
                    shutil.copy2(report_target, report_backup)
                backup_map[report_target] = report_backup

        replaced_targets: list[Path] = []
        try:
            # Write each text file to a temporary sibling and atomically replace it.
            for path, (_source, transformed, _description) in planned.items():
                target = ROOT / path
                temp_name = None
                try:
                    with tempfile.NamedTemporaryFile(
                        mode="w", encoding="utf-8", newline="\n",
                        prefix=f".{target.name}.", suffix=".tmp",
                        dir=str(target.parent), delete=False,
                    ) as temporary:
                        temp_name = temporary.name
                        temporary.write(transformed)
                        temporary.flush()
                        os.fsync(temporary.fileno())
                    os.replace(temp_name, target)
                    replaced_targets.append(target)
                    print(f"[DITERAPKAN] {path}")
                finally:
                    if temp_name and os.path.exists(temp_name):
                        os.unlink(temp_name)

            if not same_report_file:
                report_target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(reporter_source, report_target)
                replaced_targets.append(report_target)
            print("[TERSEDIA] database/knowladgebase/console_report.py")
            print(f"\nPATCH SELESAI. Backup source: {BACKUP_ROOT}")
            return 0
        except Exception:
            # Roll back any already replaced files if a later write fails.
            for target in reversed(replaced_targets):
                backup = backup_map.get(target)
                if backup and backup.exists():
                    shutil.copy2(backup, target)
                elif not original_existence.get(target, True) and target.exists():
                    target.unlink()
            raise
        return 0
    except Exception as error:
        print(f"\nPATCH DIBATALKAN: {type(error).__name__}: {error}", file=sys.stderr)
        print("Tidak ada file yang diubah bila preflight gagal.", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

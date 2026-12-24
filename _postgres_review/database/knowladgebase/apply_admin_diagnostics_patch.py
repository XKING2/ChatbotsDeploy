from __future__ import annotations

import argparse
import shutil
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path.cwd()


def require_once(source: str, old: str, new: str, label: str) -> str:
    count = source.count(old)
    if count != 1:
        raise RuntimeError(
            f"Anchor tidak cocok untuk {label}: ditemukan {count} kali, diharapkan tepat 1. "
            "Tidak ada file yang diubah. Pastikan source sesuai branch terbaru."
        )
    return source.replace(old, new, 1)


def insert_after_once(source: str, anchor: str, addition: str, label: str) -> str:
    count = source.count(anchor)
    if count != 1:
        raise RuntimeError(
            f"Anchor tidak cocok untuk {label}: ditemukan {count} kali, diharapkan tepat 1. "
            "Tidak ada file yang diubah."
        )
    return source.replace(anchor, anchor + addition, 1)


def patch_single_master_service(source: str) -> str:
    source = require_once(
        source,
        "import hashlib\nimport uuid\nfrom pathlib import Path\nfrom typing import Any\n",
        "import hashlib\nimport json\nimport time\nimport uuid\nfrom datetime import datetime\nfrom pathlib import Path\nfrom typing import Any\n",
        "single_master_service imports",
    )
    helper_anchor = 'DEFAULT_MASTER_FILENAME = "dataset_sop_kanim.pdf"\n'
    helper = '''\n\ndef _terminal_log(phase: str, message: str, **details: Any) -> None:\n    """Write readable, flushed progress messages to the Flask terminal."""\n    timestamp = datetime.now().astimezone().strftime("%H:%M:%S")\n    extra = " | ".join(f"{key}={value}" for key, value in details.items() if value is not None)\n    suffix = f" | {extra}" if extra else ""\n    print(f"[{timestamp}] [KB][PARTIAL UPDATE][{phase}] {message}{suffix}", flush=True)\n'''
    source = insert_after_once(source, helper_anchor, helper, "single master terminal logger")

    source = require_once(
        source,
        """        actor.validate()\n\n        master = self._master_document()\n        upload_hash, upload_size = self._file_sha256(source)\n        batch_id = f"BATCH-PARTIAL-{uuid.uuid4().hex}"\n""",
        """        actor.validate()\n        operation_started = time.perf_counter()\n        stage = "validasi dan persiapan"\n        _terminal_log(\n            "MULAI", "Permintaan partial update diterima.",\n            file=source.name, actor_type=actor.actor_type,\n        )\n\n        master = self._master_document()\n        upload_hash, upload_size = self._file_sha256(source)\n        batch_id = f"BATCH-PARTIAL-{uuid.uuid4().hex}"\n        _terminal_log(\n            "DOKUMEN INDUK", "Target update sudah dipastikan.",\n            master=master["original_filename"], document_id=master["document_id"],\n            file_size_mb=f"{upload_size / (1024 * 1024):.2f}",\n            sha256=upload_hash[:16], active_document_count=1,\n        )\n""",
        "single master start details",
    )

    source = require_once(
        source,
        """        try:\n            parsed = self.parser_fn(str(source))\n            if not parsed:\n                raise RuntimeError("PDF update tidak menghasilkan blok teks.")\n            parsed = self.preprocess_fn(parsed)\n            if not parsed:\n                raise RuntimeError("Tidak ada teks setelah preprocessing.")\n""",
        """        try:\n            stage = "ekstraksi teks PDF"\n            stage_started = time.perf_counter()\n            _terminal_log("1/7 EKSTRAKSI", "Membaca teks dan blok PDF.", file=source.name)\n            parsed = self.parser_fn(str(source))\n            if not parsed:\n                raise RuntimeError("PDF update tidak menghasilkan blok teks.")\n            raw_block_count = len(parsed)\n            _terminal_log(\n                "1/7 EKSTRAKSI", "Ekstraksi PDF selesai.",\n                raw_blocks=raw_block_count, elapsed_seconds=f"{time.perf_counter() - stage_started:.2f}",\n            )\n\n            stage = "preprocessing teks"\n            stage_started = time.perf_counter()\n            parsed = self.preprocess_fn(parsed)\n            if not parsed:\n                raise RuntimeError("Tidak ada teks setelah preprocessing.")\n            _terminal_log(\n                "2/7 PREPROCESSING", "Pembersihan teks selesai.",\n                blocks_before=raw_block_count, blocks_after=len(parsed),\n                elapsed_seconds=f"{time.perf_counter() - stage_started:.2f}",\n            )\n""",
        "single master parser and preprocessing logs",
    )

    source = require_once(
        source,
        """            if not sections:\n                raise RuntimeError(\n                    "PDF update tidak memiliki struktur Heading/Subheading yang valid. "\n                    "Tidak ada perubahan yang disimpan."\n                )\n\n            # A repeated Heading in one update is merged into one logical group.\n""",
        """            if not sections:\n                raise RuntimeError(\n                    "PDF update tidak memiliki struktur Heading/Subheading yang valid. "\n                    "Tidak ada perubahan yang disimpan."\n                )\n\n            raw_section_count = len(sections)\n            _terminal_log(\n                "3/7 STRUKTUR", "Heading dan Subheading berhasil dideteksi.",\n                sections=raw_section_count,\n                unique_headings=len({item[\"heading_id\"] for item in sections}),\n                unique_subheadings=len({(item[\"heading_id\"], item[\"subheading_id\"]) for item in sections}),\n            )\n            # A repeated Heading in one update is merged into one logical group.\n""",
        "single master structure count log",
    )

    source = require_once(
        source,
        """            sections = [section for grouped in by_heading.values() for section in grouped]\n\n            headings = collect_headings(sections)\n""",
        """            sections = [section for grouped in by_heading.values() for section in grouped]\n            _terminal_log(\n                "3/7 STRUKTUR", "Kemunculan Heading berulang pada PDF update digabung untuk pemetaan.",\n                heading_groups=len(by_heading), sections_after_grouping=len(sections),\n            )\n\n            headings = collect_headings(sections)\n""",
        "single master repeated heading log",
    )

    source = require_once(
        source,
        """            plan[\"_sections\"] = sections\n            self._map_partial_plan_to_master(plan, master[\"document_id\"])\n\n            embedding_model = self._resolve_embedding_model()\n            missing, missing_texts = self._load_reusable_vectors(\n                plan, embedding_model=embedding_model\n            )\n            self._create_missing_vectors(missing, missing_texts)\n""",
        """            plan[\"_sections\"] = sections\n            self._map_partial_plan_to_master(plan, master[\"document_id\"])\n            stage = "pemetaan target Heading/Subheading"\n            self._log_partial_targets(plan, sections, master[\"document_id\"])\n\n            stage = "pembuatan dan penggunaan ulang embedding"\n            embedding_model = self._resolve_embedding_model()\n            missing, missing_texts = self._load_reusable_vectors(\n                plan, embedding_model=embedding_model\n            )\n            total_vector_targets = len(plan[\"chunks\"]) + len(plan[\"metadata_inputs\"])\n            missing_by_target: dict[str, int] = {}\n            for item in missing:\n                key = str(item.get(\"target\") or \"UNKNOWN\")\n                missing_by_target[key] = missing_by_target.get(key, 0) + 1\n            _terminal_log(\n                "5/7 EMBEDDING", "Memeriksa vector yang dapat digunakan ulang.",\n                model=embedding_model, vector_targets=total_vector_targets,\n                reused=total_vector_targets - len(missing), missing=len(missing),\n                missing_breakdown=missing_by_target,\n            )\n            embedding_started = time.perf_counter()\n            self._create_missing_vectors(missing, missing_texts)\n            dimensions = sorted({len(item[\"vector\"]) for item in missing if item.get(\"vector\")})\n            _terminal_log(\n                "5/7 EMBEDDING", "Embedding siap untuk disimpan.",\n                generated_vectors=len(missing), dimensions=dimensions or "menggunakan cache",\n                elapsed_seconds=f"{time.perf_counter() - embedding_started:.2f}",\n            )\n""",
        "single master embedding logs",
    )

    source = require_once(
        source,
        """            summary_extra = {\n                \"mode\": \"PARTIAL_UPDATE\",\n                \"source_pdf\": source.name,\n                \"source_pdf_sha256\": upload_hash,\n                \"source_pdf_size_bytes\": upload_size,\n                \"updated_sections\": [\n                    {\"heading\": section[\"heading\"], \"subheading\": section[\"subheading\"]}\n                    for section in sections\n                ],\n                \"document_metadata_changed\": False,\n            }\n""",
        """            summary_extra = {\n                \"mode\": \"PARTIAL_UPDATE\",\n                \"source_pdf\": source.name,\n                \"source_pdf_sha256\": upload_hash,\n                \"source_pdf_size_bytes\": upload_size,\n                \"updated_sections\": [\n                    {\"heading\": section[\"heading\"], \"subheading\": section[\"subheading\"]}\n                    for section in sections\n                ],\n                \"document_metadata_changed\": False,\n                \"embedding_model\": embedding_model,\n                \"embedding_vectors_required\": total_vector_targets,\n                \"embedding_vectors_generated\": len(missing),\n                \"embedding_vectors_reused\": total_vector_targets - len(missing),\n                \"embedding_vectors_by_target\": missing_by_target,\n            }\n""",
        "single master embedding summary fields",
    )

    source = require_once(
        source,
        """            conn = connect(self.db_path)\n            try:\n                from .knowledge_base_db import transaction\n                with transaction(conn):\n                    summary = self._write_document_and_structure(\n""",
        """            stage = "penyimpanan transaksi SQLite"\n            _terminal_log(\n                "6/7 PENYIMPANAN", "Menulis perubahan ke transaksi SQLite.",\n                touched_subheadings=len(plan[\"document_subheadings\"]),\n                chunks_in_update=len(plan[\"chunks\"]),\n                preserved_unmentioned_sections=True,\n            )\n            conn = connect(self.db_path)\n            try:\n                from .knowledge_base_db import transaction\n                with transaction(conn):\n                    summary = self._write_document_and_structure(\n""",
        "single master transaction log",
    )

    source = require_once(
        source,
        """            finally:\n                conn.close()\n\n            return {\n                \"success\": True,\n                \"mode\": \"PARTIAL_UPDATE\",\n""",
        """            finally:\n                conn.close()\n\n            _terminal_log(\n                "7/7 SELESAI", "Partial update berhasil dikomit ke SQLite.",\n                batch_id=batch_id, master=master[\"original_filename\"],\n                chunks_created=summary.get(\"chunks_created\", 0),\n                chunks_updated=summary.get(\"chunks_updated\", 0),\n                chunks_unchanged=summary.get(\"chunks_unchanged\", 0),\n                elapsed_seconds=f"{time.perf_counter() - operation_started:.2f}",\n            )\n            _terminal_log("RINGKASAN", json.dumps(summary, ensure_ascii=False, sort_keys=True))\n\n            return {\n                \"success\": True,\n                \"mode\": \"PARTIAL_UPDATE\",\n""",
        "single master success log",
    )

    source = require_once(
        source,
        """        except Exception as error:\n            self._finish_batch(\n                batch_id,\n""",
        """        except Exception as error:\n            _terminal_log(\n                "GAGAL", "Partial update dibatalkan; data sebelumnya dipertahankan.",\n                stage=stage, batch_id=batch_id,\n                error=f"{type(error).__name__}: {error}",\n                elapsed_seconds=f"{time.perf_counter() - operation_started:.2f}",\n            )\n            self._finish_batch(\n                batch_id,\n""",
        "single master failure log",
    )

    method_anchor = "    def partial_update_pdf(\n"
    method = '''    def _log_partial_targets(\n        self, plan: dict[str, Any], sections: list[dict[str, Any]], master_document_id: str\n    ) -> None:\n        """Show exactly which Heading/Subheading pair will be added or replaced."""\n        conn = connect(self.db_path)\n        counts = {"TAMBAH": 0, "UPDATE": 0, "TIDAK BERUBAH": 0}\n        try:\n            for section in sections:\n                section_id = int(section["section_id"])\n                document_subheading_id = plan["section_to_docsub"][section_id]\n                existing = conn.execute(\n                    "SELECT 1 FROM document_subheadings WHERE document_subheading_id=?",\n                    (document_subheading_id,),\n                ).fetchone()\n                old_rows = conn.execute(\n                    "SELECT chunk_index, content_hash FROM chunks "\n                    "WHERE document_subheading_id=? ORDER BY chunk_index",\n                    (document_subheading_id,),\n                ).fetchall()\n                new_rows = [\n                    item for item in plan["chunks"]\n                    if item["document_subheading_id"] == document_subheading_id\n                ]\n                old_signature = [(int(row["chunk_index"]), row["content_hash"]) for row in old_rows]\n                new_signature = [(int(item["chunk_index"]), item["content_hash"]) for item in new_rows]\n                if existing is None:\n                    status = "TAMBAH"\n                elif old_signature == new_signature:\n                    status = "TIDAK BERUBAH"\n                else:\n                    status = "UPDATE"\n                counts[status] += 1\n                _terminal_log(\n                    "4/7 TARGET", f"{status}: {section['heading']} > {section['subheading']}",\n                    old_chunks=len(old_rows), new_chunks=len(new_rows),\n                )\n        finally:\n            conn.close()\n        _terminal_log("4/7 TARGET", "Pemetaan target selesai.", **counts)\n\n'''
    source = require_once(source, method_anchor, method + method_anchor, "single master target logger method")
    return source


def patch_ingestion_service(source: str) -> str:
    source = require_once(
        source,
        "import struct\nimport uuid\n",
        "import struct\nimport time\nimport uuid\n",
        "ingestion service time import",
    )
    helper_anchor = "TASK_TYPE = \"\"\nDEFAULT_CATEGORY = \"Layanan Imigrasi\"\n"
    helper = '''\n\ndef _terminal_log(message: str, **details: Any) -> None:\n    timestamp = time.strftime("%H:%M:%S")\n    extra = " | ".join(f"{key}={value}" for key, value in details.items() if value is not None)\n    suffix = f" | {extra}" if extra else ""\n    print(f"[{timestamp}] [KB][SQLITE INGEST] {message}{suffix}", flush=True)\n'''
    source = insert_after_once(source, helper_anchor, helper, "ingestion service terminal logger")

    source = require_once(
        source,
        """        if not missing:\n            return\n        if self.embedding_fn is None:\n""",
        """        if not missing:\n            _terminal_log("Tidak ada vector baru yang perlu dibuat; seluruh input cocok dengan cache/database.")\n            return\n        target_counts: dict[str, int] = {}\n        for item in missing:\n            key = str(item.get("target") or "UNKNOWN")\n            target_counts[key] = target_counts.get(key, 0) + 1\n        _terminal_log(\n            "Memulai pembuatan embedding yang belum tersedia.",\n            vectors=len(missing), targets=target_counts, batch_size=self.embedding_batch_size,\n        )\n        embedding_started = time.perf_counter()\n        if self.embedding_fn is None:\n""",
        "ingestion missing vector start log",
    )
    source = require_once(
        source,
        """        if len(dimensions) > 1:\n            raise RuntimeError("Dimensi vector dalam satu batch tidak konsisten.")\n""",
        """        if len(dimensions) > 1:\n            raise RuntimeError("Dimensi vector dalam satu batch tidak konsisten.")\n        _terminal_log(\n            "Pembuatan embedding selesai.", vectors=len(missing),\n            dimensions=sorted(dimensions),\n            elapsed_seconds=f"{time.perf_counter() - embedding_started:.2f}",\n        )\n""",
        "ingestion missing vector completion log",
    )
    source = require_once(
        source,
        """        if summary_extra:\n            summary.update(summary_extra)\n        if partial_update:\n""",
        """        if summary_extra:\n            summary.update(summary_extra)\n        _terminal_log(\n            "Ringkasan perubahan siap sebelum commit.",\n            mode="PARTIAL_UPDATE" if partial_update else "FULL_INGEST",\n            heading_occurrences=summary.get("headings"),\n            subheading_occurrences=summary.get("subheadings"),\n            chunks_created=chunk_created, chunks_updated=chunk_updated,\n            chunks_unchanged=chunk_unchanged, chunks_total=len(plan["chunks"]),\n            embeddings_requested=len(plan["chunks"]) + len(plan["metadata_inputs"]),\n        )\n        if partial_update:\n""",
        "ingestion SQL write summary log",
    )
    source = require_once(
        source,
        """        desired_chunk_ids = {item[\"chunk_id\"] for item in plan[\"chunks\"]}
        if partial_update:
""",
        """        desired_chunk_ids = {item[\"chunk_id\"] for item in plan[\"chunks\"]}
        chunk_deleted = 0
        if partial_update:
""",
        "ingestion count stale chunk deletions",
    )
    source = require_once(
        source,
        """                self._delete_chunk(
                    conn, old_chunk[\"chunk_id\"], actor=actor,
                    document_id=document_id, batch_id=batch_id,
                )

        chunk_created = chunk_updated = chunk_unchanged = 0
""",
        """                self._delete_chunk(
                    conn, old_chunk[\"chunk_id\"], actor=actor,
                    document_id=document_id, batch_id=batch_id,
                )
                chunk_deleted += 1

        chunk_created = chunk_updated = chunk_unchanged = 0
""",
        "ingestion increment stale chunk deletions",
    )
    source = require_once(
        source,
        """            \"chunks_unchanged\": chunk_unchanged,
            \"chunks_total\": len(plan[\"chunks\"]),
""",
        """            \"chunks_unchanged\": chunk_unchanged,
            \"chunks_deleted\": chunk_deleted,
            \"chunks_total\": len(plan[\"chunks\"]),
""",
        "ingestion summary deleted count",
    )
    return source


def patch_admin_api(source: str) -> str:
    source = require_once(
        source,
        "import sqlite3\nimport tempfile\n",
        "import sqlite3\nimport tempfile\nimport time\nfrom datetime import datetime\n",
        "admin API diagnostic imports",
    )
    source = require_once(
        source,
        "logger = logging.getLogger(__name__)\n\nadmin_kb_bp = Blueprint(\n",
        """logger = logging.getLogger(__name__)\n\n\ndef _terminal_log(scope: str, message: str, **details: Any) -> None:\n    timestamp = datetime.now().astimezone().strftime("%H:%M:%S")\n    extra = " | ".join(f"{key}={value}" for key, value in details.items() if value is not None)\n    suffix = f" | {extra}" if extra else ""\n    print(f"[{timestamp}] [KB][ADMIN][{scope}] {message}{suffix}", flush=True)\n\n\nadmin_kb_bp = Blueprint(\n""",
        "admin API terminal logger",
    )

    source = require_once(
        source,
        """    old_display = initial_snapshot[\"display_text\"]\n    changed_text = old_display != display_text\n""",
        """    old_display = initial_snapshot[\"display_text\"]\n    changed_text = old_display != display_text\n    edit_started = time.perf_counter()\n    _terminal_log(\n        "CHUNK EDIT", "Permintaan edit Chunk diterima.",\n        chunk_id=chunk_id, document=initial_snapshot.get("original_filename"),\n        heading=initial_snapshot.get("heading_text"),\n        subheading=initial_snapshot.get("subheading_text"),\n        chunk_index=f"{initial_snapshot.get('chunk_index')}/{initial_snapshot.get('total_chunks')}",\n        text_changed=changed_text, old_chars=len(old_display), new_chars=len(display_text),\n    )\n""",
        "admin direct chunk edit start log",
    )
    source = require_once(
        source,
        """        if not changed_text and existing is not None:\n            return jsonify({\n""",
        """        if not changed_text and existing is not None:\n            _terminal_log(\n                \"CHUNK EDIT\", \"Tidak ada perubahan; teks dan embedding sudah sesuai.\",\n                chunk_id=chunk_id, embedding_model=model,\n                elapsed_seconds=f\"{time.perf_counter() - edit_started:.2f}\",\n            )\n            return jsonify({\n""",
        "admin direct chunk unchanged log",
    )
    source = require_once(
        source,
        """        # Generate BEFORE committing the content edit. If Gemini fails, the old\n        # content and its prior embedding rows remain untouched.\n        vector_model, task_type, vector_blob, dimension = _create_embedding_vector(retrieval_text)\n        if vector_model != model:\n""",
        """        # Generate BEFORE committing the content edit. If Gemini fails, the old\n        # content and its prior embedding rows remain untouched.\n        _terminal_log(\n            "CHUNK EDIT", "Membuat embedding untuk retrieval_text terbaru sebelum menyimpan perubahan.",\n            model=model, retrieval_chars=len(retrieval_text),\n            old_embedding_exists=bool(existing),\n        )\n        embedding_started = time.perf_counter()\n        vector_model, task_type, vector_blob, dimension = _create_embedding_vector(retrieval_text)\n        _terminal_log(\n            "CHUNK EDIT", "Embedding berhasil dibuat.", model=vector_model,\n            dimension=dimension, elapsed_seconds=f"{time.perf_counter() - embedding_started:.2f}",\n        )\n        if vector_model != model:\n""",
        "admin direct chunk embedding logs",
    )
    source = require_once(
        source,
        """    except Exception as error:\n        logger.exception("Gagal membuat embedding untuk chunk %s", chunk_id)\n        return _error(\n""",
        """    except Exception as error:\n        logger.exception("Gagal membuat embedding untuk chunk %s", chunk_id)\n        _terminal_log(\n            "CHUNK EDIT", "Gagal membuat embedding; teks lama dan embedding lama tidak diubah.",\n            chunk_id=chunk_id, error=f"{type(error).__name__}: {error}",\n        )\n        return _error(\n""",
        "admin direct chunk embedding failure log",
    )
    source = require_once(
        source,
        """    conn = _connect()\n    try:\n        with transaction(conn):\n            row = _load_chunk_for_embedding(conn, chunk_id)\n""",
        """    _terminal_log(\n        "CHUNK EDIT", "Memulai transaksi SQLite untuk mengganti teks dan menyimpan vector.",\n        chunk_id=chunk_id,\n    )\n    conn = _connect()\n    try:\n        with transaction(conn):\n            row = _load_chunk_for_embedding(conn, chunk_id)\n""",
        "admin direct chunk transaction start log",
    )
    source = require_once(
        source,
        """    return jsonify({\n        \"success\": True,\n        \"unchanged\": not changed_text,\n        \"embedding_created\": current_valid is None,\n""",
        """    _terminal_log(\n        "CHUNK EDIT", "Perubahan Chunk dan embedding sudah dikomit ke SQLite.",\n        chunk_id=chunk_id, text_changed=changed_text,\n        invalidated_embeddings=len(old_embeddings) if changed_text else 0,\n        embedding_model=vector_model, vector_dimension=dimension,\n        elapsed_seconds=f"{time.perf_counter() - edit_started:.2f}",\n    )\n    return jsonify({\n        \"success\": True,\n        \"unchanged\": not changed_text,\n        \"embedding_created\": current_valid is None,\n""",
        "admin direct chunk success log",
    )

    source = require_once(
        source,
        """    except sqlite3.IntegrityError as error:\n        return _error(f\"Perubahan ditolak oleh aturan database: {error}\", 409)\n    except Exception:\n        logger.exception(\"Gagal menyimpan perubahan dan embedding chunk %s\", chunk_id)\n        return _error(\"Gagal menyimpan Chunk beserta embedding. Periksa log aplikasi.\", 500)\n""",
        """    except sqlite3.IntegrityError as error:\n        _terminal_log(\n            \"CHUNK EDIT\", \"Transaksi ditolak oleh constraint SQLite.\",\n            chunk_id=chunk_id, error=f\"{type(error).__name__}: {error}\",\n        )\n        return _error(f\"Perubahan ditolak oleh aturan database: {error}\", 409)\n    except Exception as error:\n        logger.exception(\"Gagal menyimpan perubahan dan embedding chunk %s\", chunk_id)\n        _terminal_log(\n            \"CHUNK EDIT\", \"Transaksi gagal; perubahan dibatalkan.\",\n            chunk_id=chunk_id, error=f\"{type(error).__name__}: {error}\",\n        )\n        return _error(\"Gagal menyimpan Chunk beserta embedding. Periksa log aplikasi.\", 500)\n""",
        "admin direct chunk transaction failure logs",
    )
    source = require_once(
        source,
        """        \"invalidated_embeddings\": len(old_embeddings) if changed_text else 0,\n        \"message\": (\n""",
        """        \"invalidated_embeddings\": len(old_embeddings) if changed_text else 0,\n        \"document\": initial_snapshot.get(\"original_filename\"),\n        \"heading\": initial_snapshot.get(\"heading_text\"),\n        \"subheading\": initial_snapshot.get(\"subheading_text\"),\n        \"chunk_index\": initial_snapshot.get(\"chunk_index\"),\n        \"old_text_length\": len(old_display),\n        \"new_text_length\": len(display_text),\n        \"message\": (\n""",
        "admin direct chunk response detail",
    )

    source = require_once(
        source,
        """    try:\n        # Upload content is temporary input only. It is not registered as a new\n""",
        """    started = time.perf_counter()\n    _terminal_log(\n        "PDF UPDATE", "Upload partial update diterima.",\n        filename=filename, actor=getattr(current_user, \"email\", \"Admin\"),\n    )\n    try:\n        # Upload content is temporary input only. It is not registered as a new\n""",
        "admin partial endpoint begin log",
    )
    source = require_once(
        source,
        """            size = temp_path.stat().st_size\n            if size <= 0:\n""",
        """            size = temp_path.stat().st_size\n            _terminal_log(\n                "PDF UPDATE", "File sementara siap diproses.",\n                filename=filename, size_mb=f\"{size / (1024 * 1024):.2f}\",\n                stored_as_temporary=True,\n            )\n            if size <= 0:\n""",
        "admin partial endpoint file log",
    )
    source = require_once(
        source,
        """            service = SingleMasterDocumentService(db_path=DB_PATH)\n            result = service.partial_update_pdf(temp_path, actor=_actor())\n\n        return jsonify({\n""",
        """            service = SingleMasterDocumentService(db_path=DB_PATH)\n            result = service.partial_update_pdf(temp_path, actor=_actor())\n\n        summary = result.get(\"summary\") or {}\n        _terminal_log(\n            "PDF UPDATE", "Request selesai dengan status berhasil.",\n            batch_id=result.get(\"batch_id\"),\n            chunks_created=summary.get(\"chunks_created\", 0),\n            chunks_updated=summary.get(\"chunks_updated\", 0),\n            chunks_unchanged=summary.get(\"chunks_unchanged\", 0),\n            elapsed_seconds=f\"{time.perf_counter() - started:.2f}\",\n        )\n        return jsonify({\n""",
        "admin partial endpoint success log",
    )
    source = require_once(
        source,
        """    except (FileNotFoundError, LookupError, ValueError, RuntimeError) as error:\n        return _error(str(error), 409 if isinstance(error, RuntimeError) else 400)\n    except Exception:\n        return _error("Gagal memperbarui Knowledge Base. Periksa log aplikasi.", 500)\n""",
        """    except (FileNotFoundError, LookupError, ValueError, RuntimeError) as error:\n        _terminal_log(\n            "PDF UPDATE", "Request gagal dan tidak dinyatakan berhasil.",\n            error=f\"{type(error).__name__}: {error}\",\n            elapsed_seconds=f\"{time.perf_counter() - started:.2f}\",\n        )\n        return _error(str(error), 409 if isinstance(error, RuntimeError) else 400)\n    except Exception as error:\n        logger.exception("Gagal memperbarui Knowledge Base melalui PDF partial update.")\n        _terminal_log(\n            "PDF UPDATE", "Kesalahan tak terduga saat partial update.",\n            error=f\"{type(error).__name__}: {error}\",\n            elapsed_seconds=f\"{time.perf_counter() - started:.2f}\",\n        )\n        return _error("Gagal memperbarui Knowledge Base. Periksa log aplikasi.", 500)\n""",
        "admin partial endpoint failure logs",
    )
    return source


def patch_admin_js(source: str) -> str:
    marker_start = '        const uploadForm = $("#uploadForm");\n'
    marker_end = '        $("#closeChunkEditor")?.addEventListener'
    if source.count(marker_start) != 1 or source.count(marker_end) != 1:
        raise RuntimeError("Blok uploadForm di admin-knowledge.js tidak cocok; patch dibatalkan.")
    start = source.index(marker_start)
    end = source.index(marker_end, start)
    new_block = '''        const uploadForm = $("#uploadForm");\n        uploadForm?.addEventListener("submit", async event => {\n            event.preventDefault();\n            const fileInput = $("#document");\n            const file = fileInput?.files?.[0];\n            if (!file) {\n                await notify("warning", "Pilih PDF terlebih dahulu", "PDF update diperlukan untuk menentukan bagian yang akan diperbarui.");\n                return;\n            }\n            const isPdf = file.type === "application/pdf" || file.name.toLowerCase().endsWith(".pdf");\n            if (!isPdf) {\n                await notify("error", "Format tidak valid", "Pilih file PDF.");\n                return;\n            }\n            if (file.size <= 0 || file.size > 50 * 1024 * 1024) {\n                await notify("error", "Ukuran PDF tidak valid", "Ukuran file harus lebih dari 0 dan maksimal 50 MB.");\n                return;\n            }\n\n            const button = $("#uploadButton");\n            const buttonLabel = button?.querySelector("span");\n            const overlay = $("#ingestLoading");\n            const loadingTitle = $("#ingestLoadingTitle");\n            const loadingDescription = $("#ingestLoadingDescription");\n            const originalLabel = buttonLabel?.textContent || "Terapkan Update ke Dokumen Induk";\n            let notification = null;\n\n            if (button) button.disabled = true;\n            if (buttonLabel) buttonLabel.textContent = "Memproses partial update…";\n            if (loadingTitle) loadingTitle.textContent = "Memperbarui dokumen induk…";\n            if (loadingDescription) loadingDescription.textContent = "Sistem sedang membaca PDF, mencocokkan Heading/Subheading, menyiapkan embedding, dan menyimpan hanya bagian yang ditargetkan.";\n            overlay?.classList.add("active");\n            overlay?.setAttribute("aria-hidden", "false");\n            document.body.classList.add("ak-ingest-running");\n\n            try {\n                const response = await fetch(uploadForm.action, {\n                    method: "POST",\n                    credentials: "same-origin",\n                    body: new FormData(uploadForm),\n                });\n                let data;\n                try { data = await response.json(); }\n                catch { throw new Error(`Server mengembalikan respons tidak valid (${response.status}).`); }\n                if (!response.ok || data.success === false) {\n                    throw new Error(data.message || `Update gagal (${response.status}).`);\n                }\n\n                uploadForm.reset();\n                fileInput?.dispatchEvent(new Event("change"));\n                const summary = data.result?.summary || {};\n                const updatedSections = summary.updated_sections || [];\n                const sectionText = updatedSections.length\n                    ? updatedSections.map(item => `• ${item.heading} > ${item.subheading}`).join("\\n")\n                    : "Bagian target berhasil diproses.";\n                const detail = [\n                    `Dokumen induk: ${data.result?.source_pdf || "dokumen induk"}`,\n                    `Bagian diproses: ${updatedSections.length}`,\n                    `Chunk baru: ${summary.chunks_created ?? 0}`,\n                    `Chunk diperbarui: ${summary.chunks_updated ?? 0}`,\n                    `Chunk tidak berubah: ${summary.chunks_unchanged ?? 0}`,\n                    "Dokumen baru: 0 (PDF hanya dipakai sebagai sumber update).",\n                    "", "Target perubahan:", sectionText,\n                ].join("\\n");\n\n                // Backend update sudah commit. Refresh UI dilakukan sebelum alert,\n                // tetapi kegagalan refresh tidak boleh mengubah status update menjadi gagal.\n                try {\n                    await Promise.all([loadSummary(), loadDocuments(), loadAudit()]);\n                    if (state.documentId) await loadTree(state.documentId);\n                    if (state.documentSubheadingId) await loadChunks();\n                } catch (refreshError) {\n                    console.warn("Partial update berhasil, tetapi refresh tampilan gagal:", refreshError);\n                }\n                notification = {\n                    icon: "success",\n                    title: "Partial update berhasil",\n                    text: detail,\n                };\n            } catch (error) {\n                notification = {\n                    icon: "error",\n                    title: "Gagal menerapkan update",\n                    text: error.message || "Terjadi kesalahan saat memproses PDF.",\n                };\n            } finally {\n                // Tutup overlay SEBELUM SweetAlert dipanggil agar hasil tidak tertutup.\n                overlay?.classList.remove("active");\n                overlay?.setAttribute("aria-hidden", "true");\n                document.body.classList.remove("ak-ingest-running");\n                if (button) button.disabled = false;\n                if (buttonLabel) buttonLabel.textContent = originalLabel;\n            }\n\n            if (notification) {\n                await notify(notification.icon, notification.title, notification.text);\n            }\n        });\n'''
    source = source[:start] + new_block + source[end:]
    old_detail = '                    `Chunk tidak berubah: ${summary.chunks_unchanged ?? 0}`,\n                    "Dokumen baru: 0 (PDF hanya dipakai sebagai sumber update).",'
    new_detail = '                    `Chunk tidak berubah: ${summary.chunks_unchanged ?? 0}`,\n                    `Chunk lama yang diganti/dihapus pada target: ${summary.chunks_deleted ?? 0}`,\n                    `Embedding dibuat: ${summary.embedding_vectors_generated ?? 0}`,\n                    `Embedding digunakan ulang: ${summary.embedding_vectors_reused ?? 0}`,\n                    `Model embedding: ${summary.embedding_model || "—"}`,\n                    "Dokumen baru: 0 (PDF hanya dipakai sebagai sumber update).",'
    if source.count(old_detail) != 1:
        raise RuntimeError("Anchor detail SweetAlert upload tidak cocok; patch dibatalkan.")
    source = source.replace(old_detail, new_detail, 1)

    source = require_once(
        source,
        """            await Promise.all([loadChunks(), loadSummary()]);\n            notify(\"success\", \"Perubahan tersimpan\", data.message || \"Chunk berhasil diperbarui.\");\n""",
        """            await Promise.all([loadChunks(), loadSummary()]);\n            const target = state.editingChunk || {};\n            const embeddingStatus = data.embedding_created\n                ? `dibuat ulang (${data.embedding_model || \"model aktif\"}, ${data.vector_dimension || \"?\"} dimensi)`\n                : \"sudah tersedia dan sesuai dengan teks terbaru\";\n            const detail = [\n                `Dokumen: ${data.document || target.original_filename || \"dokumen induk\"}`,\n                `Heading: ${data.heading || target.heading_text || \"—\"}`,\n                `Subheading: ${data.subheading || target.subheading_text || \"—\"}`,\n                `Chunk: ${data.chunk_index || target.chunk_index || \"—\"}`,\n                `Panjang teks: ${data.old_text_length ?? \"—\"} → ${data.new_text_length ?? \"—\"} karakter`,\n                `Embedding: ${embeddingStatus}`,\n                `Embedding lama diinvalidasi: ${data.invalidated_embeddings ?? 0}`,\n            ].join(\"\\n\");\n            notify(\"success\", \"Perubahan tersimpan\", `${data.message || \"Chunk berhasil diperbarui.\"}\\n\\n${detail}`);\n""",
        "admin direct Chunk popup detail",
    )
    return source


def patch_template(source: str) -> str:
    source = require_once(
        source,
        '<form id="uploadForm" method="POST" action="{{ url_for(\'admin_kb.partial_update\') }}" enctype="multipart/form-data" class="admin-upload-form">',
        '<form id="uploadForm" data-ajax-upload="true" method="POST" action="{{ url_for(\'admin_kb.partial_update\') }}" enctype="multipart/form-data" class="admin-upload-form">',
        "admin upload form ajax marker",
    )
    source = require_once(
        source,
        '<div class="ak-dialog-warning"><strong>Embedding akan diinvalidasi</strong><span>Setelah teks disimpan, vector lama dihapus karena tidak lagi mewakili isi chunk yang baru.</span></div>',
        '<div class="ak-dialog-warning"><strong>Embedding diperbarui otomatis</strong><span>Sistem membuat embedding untuk teks terbaru terlebih dahulu. Jika proses embedding gagal, teks lama tetap dipertahankan.</span></div>',
        "admin chunk edit note",
    )
    source = require_once(
        source,
        '<div id="ingestLoading" class="ingest-loading" role="dialog" aria-modal="true" aria-labelledby="ingestLoadingTitle" aria-describedby="ingestLoadingDescription">\n    <div class="ingest-loading-box"><div class="ak-spinner"></div><h3 id="ingestLoadingTitle">Sedang memproses dokumen...</h3><p id="ingestLoadingDescription">PDF sedang diproses dan dimasukkan ke Knowledge Base.</p><span>Mohon tunggu dan jangan tutup halaman ini.</span></div>\n</div>',
        '<div id="ingestLoading" class="ingest-loading" role="dialog" aria-modal="true" aria-hidden="true" aria-labelledby="ingestLoadingTitle" aria-describedby="ingestLoadingDescription">\n    <div class="ingest-loading-box"><div class="ak-spinner"></div><h3 id="ingestLoadingTitle">Memperbarui dokumen induk...</h3><p id="ingestLoadingDescription">Sistem sedang membaca PDF dan menyiapkan perubahan terarah.</p><span>Mohon tunggu dan jangan tutup halaman ini.</span></div>\n</div>',
        "admin upload overlay copy",
    )
    source = require_once(
        source,
        '<script src="{{ url_for(\'static\', filename=\'js/admin.js\') }}" defer></script>\n',
        '',
        "remove legacy upload JS double-submit handler",
    )
    return source


def patch_css(source: str) -> str:
    addition = '''\n\n/* Keep SweetAlert result dialogs above any application loading layer. */\n.swal2-container {\n    z-index: 10020 !important;\n}\n\n/* The AJAX upload controller owns this overlay's lifecycle. */\n.ingest-loading {\n    z-index: 9990;\n}\n\nbody.ak-ingest-running {\n    overflow: hidden;\n}\n'''
    if ".swal2-container {" in source:
        raise RuntimeError("Aturan SweetAlert z-index sudah ada; periksa CSS sebelum patch.")
    return source.rstrip() + addition


PATCHES = {
    Path("database/knowladgebase/single_master_service.py"): patch_single_master_service,
    Path("database/knowladgebase/ingestion_service.py"): patch_ingestion_service,
    Path("database/knowladgebase/admin_api.py"): patch_admin_api,
    Path("static/js/admin-knowledge.js"): patch_admin_js,
    Path("templates/adminpage.html"): patch_template,
    Path("static/css/admin-knowledge.css"): patch_css,
}


def main() -> int:
    parser = argparse.ArgumentParser(description="Add clear SQLite ingestion/edit diagnostics and fix the upload loading/SweetAlert overlay.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="Validate all source anchors; no files are changed.")
    mode.add_argument("--apply", action="store_true", help="Apply patch after validating all source files.")
    args = parser.parse_args()

    transformed: dict[Path, str] = {}
    for relative, transform in PATCHES.items():
        path = ROOT / relative
        if not path.is_file():
            print(f"[MISSING] {relative}")
            return 2
        original = path.read_text(encoding="utf-8")
        try:
            updated = transform(original)
        except Exception as error:
            print(f"[CHECK FAILED] {relative}: {error}")
            return 3
        transformed[path] = updated
        print(f"[OK] {relative}: semua anchor ditemukan dan perubahan dapat diterapkan.")

    if args.check:
        print("\nADMIN DIAGNOSTICS PATCH CHECK: READY")
        print("Tidak ada file yang diubah.")
        return 0

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_root = ROOT / "backup" / f"admin_diagnostics_before_{timestamp}"
    backup_root.mkdir(parents=True, exist_ok=False)
    written: list[Path] = []
    try:
        for path, updated in transformed.items():
            relative = path.relative_to(ROOT)
            backup_path = backup_root / relative
            backup_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, backup_path)
        for path, updated in transformed.items():
            path.write_text(updated, encoding="utf-8", newline="\n")
            written.append(path)
    except Exception:
        for path in written:
            relative = path.relative_to(ROOT)
            backup_path = backup_root / relative
            if backup_path.exists():
                shutil.copy2(backup_path, path)
        print("[ROLLBACK] Penerapan tidak lengkap; file yang sudah ditulis dipulihkan dari backup.")
        raise

    print("\nADMIN DIAGNOSTICS PATCH: APPLIED")
    print(f"Backup: {backup_root.relative_to(ROOT)}")
    print("Database Knowledge Base tidak diubah.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

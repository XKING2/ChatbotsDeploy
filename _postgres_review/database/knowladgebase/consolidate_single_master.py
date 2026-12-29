"""Consolidate restored PDF fragments into the single master KB document.

Dry-run is the default. Use --apply only after reviewing the displayed plan.
The PDF files on disk are not moved or deleted. Child document rows are removed
only after their Subheading rows and chunks are re-linked to the master.
"""
from __future__ import annotations

import argparse
import json
import uuid
from collections import defaultdict
from pathlib import Path
from typing import Any

from .knowledge_base_db import DB_PATH, connect, transaction, utc_now, write_audit_log

DEFAULT_MASTER_FILENAME = "dataset_sop_kanim.pdf"
DEFAULT_SOURCE_FILENAMES = ("test update data.pdf", "test update data2.pdf")


def _norm_filename(value: str) -> str:
    return Path(str(value or "").replace("\\", "/")).name.casefold()


def build_plan(
    db_path: str | Path | None = None,
    *,
    master_filename: str = DEFAULT_MASTER_FILENAME,
    source_filenames: tuple[str, ...] = DEFAULT_SOURCE_FILENAMES,
) -> dict[str, Any]:
    conn = connect(db_path or DB_PATH)
    try:
        documents = [dict(row) for row in conn.execute("SELECT * FROM documents ORDER BY created_at, document_id")]
        active_docs = [row for row in documents if row["status"] == "ACTIVE"]
        master_matches = [row for row in active_docs if _norm_filename(row["original_filename"]) == _norm_filename(master_filename)]
        if len(master_matches) != 1:
            raise RuntimeError(
                f"Dokumen induk '{master_filename}' harus ditemukan tepat satu kali sebagai ACTIVE; "
                f"ditemukan {len(master_matches)}."
            )
        master = master_matches[0]
        expected_sources = {_norm_filename(name) for name in source_filenames}
        source_docs = [row for row in active_docs if row["document_id"] != master["document_id"]]
        actual_sources = {_norm_filename(row["original_filename"]) for row in source_docs}
        if actual_sources != expected_sources:
            raise RuntimeError(
                "Daftar dokumen aktif tidak sama dengan dokumen yang disepakati. "
                f"Diharapkan: {sorted(expected_sources)}; ditemukan: {sorted(actual_sources)}. "
                "Tidak ada perubahan dilakukan."
            )

        duplicate_groups = conn.execute(
            """SELECT heading_id, COUNT(*) AS occurrence_count,
                      GROUP_CONCAT(display_order) AS orders
               FROM document_headings WHERE document_id=?
               GROUP BY heading_id HAVING COUNT(*)>1""",
            (master["document_id"],),
        ).fetchall()
        collapse_groups = []
        for group in duplicate_groups:
            rows = conn.execute(
                """SELECT dh.document_heading_id, dh.display_order, dh.page_start,
                          dh.page_end, h.heading_text
                   FROM document_headings dh JOIN headings h ON h.heading_id=dh.heading_id
                   WHERE dh.document_id=? AND dh.heading_id=?
                   ORDER BY dh.display_order""",
                (master["document_id"], group["heading_id"]),
            ).fetchall()
            orders = [int(row["display_order"]) for row in rows]
            if orders != list(range(min(orders), min(orders) + len(orders))):
                raise RuntimeError(
                    f"Heading '{rows[0]['heading_text']}' muncul tidak berurutan pada display_order {orders}. "
                    "Konsolidasi otomatis dihentikan agar urutan dokumen tidak berubah."
                )
            collapse_groups.append({
                "heading_id": group["heading_id"],
                "heading_text": rows[0]["heading_text"],
                "document_heading_ids": [row["document_heading_id"] for row in rows],
                "display_orders": orders,
            })

        source_details = []
        conflicts = []
        for source in source_docs:
            heading_rows = conn.execute(
                "SELECT * FROM document_headings WHERE document_id=? ORDER BY display_order",
                (source["document_id"],),
            ).fetchall()
            sub_count = chunk_count = 0
            for heading in heading_rows:
                target_heading = conn.execute(
                    """SELECT document_heading_id FROM document_headings
                       WHERE document_id=? AND heading_id=? ORDER BY display_order LIMIT 1""",
                    (master["document_id"], heading["heading_id"]),
                ).fetchone()
                if target_heading is None:
                    raise RuntimeError(
                        f"Heading '{heading['heading_id']}' dari '{source['original_filename']}' "
                        "tidak ditemukan pada dokumen induk. Konsolidasi dibatalkan agar "
                        "materi sumber tidak terhapus. Tambahkan/mapping Heading ini dahulu."
                    )
                sub_rows = conn.execute(
                    "SELECT * FROM document_subheadings WHERE document_heading_id=? ORDER BY display_order",
                    (heading["document_heading_id"],),
                ).fetchall()
                for sub in sub_rows:
                    existing = conn.execute(
                        """SELECT document_subheading_id FROM document_subheadings
                           WHERE document_heading_id=? AND subheading_id=?""",
                        (target_heading["document_heading_id"], sub["subheading_id"]),
                    ).fetchone()
                    if existing:
                        conflicts.append({
                            "source": source["original_filename"],
                            "subheading_id": sub["subheading_id"],
                            "existing_document_subheading_id": existing["document_subheading_id"],
                        })
                    sub_count += 1
                    chunk_count += conn.execute(
                        "SELECT COUNT(*) FROM chunks WHERE document_subheading_id=?",
                        (sub["document_subheading_id"],),
                    ).fetchone()[0]
            source_details.append({
                "document_id": source["document_id"],
                "filename": source["original_filename"],
                "subheadings_to_move": sub_count,
                "chunks_to_move": chunk_count,
            })
        if conflicts:
            raise RuntimeError(
                "Ada pasangan Heading/Subheading yang sudah ada di dokumen induk. "
                "Konsolidasi dibatalkan agar konten tidak tertimpa: "
                + json.dumps(conflicts, ensure_ascii=False)
            )
        return {
            "master": {
                "document_id": master["document_id"],
                "filename": master["original_filename"],
                "file_path": master["file_path"],
            },
            "active_document_count_before": len(active_docs),
            "source_documents": source_details,
            "duplicate_headings_to_collapse": collapse_groups,
            "total_chunks_to_move": sum(item["chunks_to_move"] for item in source_details),
            "total_subheadings_to_move": sum(item["subheadings_to_move"] for item in source_details),
        }
    finally:
        conn.close()


def _collapse_duplicate_headings(conn, master_id: str, batch_id: str, actor_name: str) -> list[str]:
    rows = conn.execute(
        """SELECT heading_id, COUNT(*) AS n FROM document_headings
           WHERE document_id=? GROUP BY heading_id HAVING COUNT(*)>1""",
        (master_id,),
    ).fetchall()
    collapsed: list[str] = []
    for group in rows:
        heading_rows = conn.execute(
            """SELECT dh.*, h.heading_text FROM document_headings dh
               JOIN headings h ON h.heading_id=dh.heading_id
               WHERE dh.document_id=? AND dh.heading_id=? ORDER BY dh.display_order""",
            (master_id, group["heading_id"]),
        ).fetchall()
        orders = [int(row["display_order"]) for row in heading_rows]
        if orders != list(range(min(orders), min(orders) + len(orders))):
            raise RuntimeError("Heading duplikat tidak berurutan; transaksi dibatalkan.")
        keep = heading_rows[0]
        heading_ids = [row["document_heading_id"] for row in heading_rows]
        placeholders = ",".join("?" for _ in heading_ids)
        sub_rows = conn.execute(
            f"""SELECT ds.* FROM document_subheadings ds
                JOIN document_headings dh ON dh.document_heading_id=ds.document_heading_id
                WHERE ds.document_heading_id IN ({placeholders})
                ORDER BY dh.display_order, ds.display_order, ds.occurrence_no""",
            heading_ids,
        ).fetchall()
        now = utc_now()
        page_starts = [row["page_start"] for row in heading_rows if row["page_start"] is not None]
        page_ends = [row["page_end"] for row in heading_rows if row["page_end"] is not None]
        old_snapshot = [dict(row) for row in heading_rows]

        # Temporarily move child order and occurrence values out of unique-index
        # ranges. This prevents transient collisions while rows are reassigned
        # from duplicate Heading occurrences into the keeper occurrence.
        conn.execute(
            f"UPDATE document_subheadings SET display_order=display_order+1000000, "
            f"occurrence_no=occurrence_no+1000000 WHERE document_heading_id IN ({placeholders})",
            heading_ids,
        )
        occurrence_by_subheading: dict[str, int] = defaultdict(int)
        for display_order, sub in enumerate(sub_rows, start=1):
            occurrence_by_subheading[sub["subheading_id"]] += 1
            conn.execute(
                """UPDATE document_subheadings
                   SET document_heading_id=?, occurrence_no=?, display_order=?
                   WHERE document_subheading_id=?""",
                (keep["document_heading_id"], occurrence_by_subheading[sub["subheading_id"]], display_order,
                 sub["document_subheading_id"]),
            )
        conn.execute(
            """UPDATE document_headings SET page_start=?, page_end=?
               WHERE document_heading_id=?""",
            (min(page_starts) if page_starts else None, max(page_ends) if page_ends else None,
             keep["document_heading_id"]),
        )
        for duplicate in heading_rows[1:]:
            write_audit_log(
                conn, actor_id=None, actor_name=actor_name, actor_type="SYSTEM",
                action="DELETE", entity_type="document_headings",
                entity_id=duplicate["document_heading_id"], document_id=master_id,
                batch_id=batch_id, changed_fields=list(dict(duplicate)),
                old_values=dict(duplicate), new_values={},
                description=(
                    f"Menggabungkan kemunculan Heading '{keep['heading_text']}' "
                    "ke satu kelompok dalam dokumen induk."
                ),
            )
            conn.execute(
                "DELETE FROM document_headings WHERE document_heading_id=?",
                (duplicate["document_heading_id"],),
            )
        write_audit_log(
            conn, actor_id=None, actor_name=actor_name, actor_type="SYSTEM",
            action="UPDATE", entity_type="document_headings",
            entity_id=keep["document_heading_id"], document_id=master_id,
            batch_id=batch_id,
            changed_fields=["page_start", "page_end", "merged_occurrences"],
            old_values={"occurrences": old_snapshot},
            new_values={"occurrence_no": 1, "merged_occurrences": len(heading_rows),
                        "page_start": min(page_starts) if page_starts else None,
                        "page_end": max(page_ends) if page_ends else None},
            description=f"Menyatukan {len(heading_rows)} kemunculan Heading '{keep['heading_text']}' menjadi satu.",
        )
        collapsed.append(keep["heading_id"])
    return collapsed


def consolidate(
    db_path: str | Path | None = None,
    *,
    master_filename: str = DEFAULT_MASTER_FILENAME,
    source_filenames: tuple[str, ...] = DEFAULT_SOURCE_FILENAMES,
) -> dict[str, Any]:
    plan = build_plan(
        db_path,
        master_filename=master_filename,
        source_filenames=source_filenames,
    )
    master_id = plan["master"]["document_id"]
    actor_name = "Single Master Consolidation"
    batch_id = f"BATCH-SINGLE-MASTER-{uuid.uuid4().hex}"
    conn = connect(db_path or DB_PATH)
    try:
        with transaction(conn):
            now = utc_now()
            master_hash = conn.execute(
                "SELECT file_sha256 FROM documents WHERE document_id=?", (master_id,)
            ).fetchone()[0]
            conn.execute(
                """INSERT INTO ingestion_batches (
                    batch_id, document_id, operation, status, started_by_id,
                    started_by_name, actor_type, started_at, file_hash_before,
                    file_hash_after, result_summary, error_message
                ) VALUES (?, ?, 'UPDATE', 'PROCESSING', NULL, ?, 'SYSTEM', ?, ?, ?, '{}', NULL)""",
                (batch_id, master_id, actor_name, now, master_hash, master_hash),
            )
            write_audit_log(
                conn, actor_id=None, actor_name=actor_name, actor_type="SYSTEM",
                action="UPDATE", entity_type="ingestion_batches", entity_id=batch_id,
                document_id=master_id, batch_id=batch_id,
                changed_fields=["operation", "status", "master_document"],
                old_values={}, new_values={"operation": "SINGLE_MASTER_CONSOLIDATION", "master": plan["master"]},
                description="Memulai konsolidasi seluruh dokumen aktif ke satu dokumen induk Knowledge Base.",
            )

            collapsed = _collapse_duplicate_headings(conn, master_id, batch_id, actor_name)
            moved_subheadings = 0
            moved_chunks = 0
            merged_source_names = []

            # Read source documents in the order shown in the plan.
            for source_detail in plan["source_documents"]:
                source_id = source_detail["document_id"]
                source_name = source_detail["filename"]
                merged_source_names.append(source_name)
                source_headings = conn.execute(
                    "SELECT * FROM document_headings WHERE document_id=? ORDER BY display_order",
                    (source_id,),
                ).fetchall()
                for source_heading in source_headings:
                    target_heading = conn.execute(
                        """SELECT * FROM document_headings
                           WHERE document_id=? AND heading_id=? ORDER BY display_order LIMIT 1""",
                        (master_id, source_heading["heading_id"]),
                    ).fetchone()
                    if target_heading is None:
                        next_order = conn.execute(
                            "SELECT COALESCE(MAX(display_order),0)+1 FROM document_headings WHERE document_id=?",
                            (master_id,),
                        ).fetchone()[0]
                        target_heading_id = f"DOC-HDG-MASTER-{uuid.uuid4().hex}"
                        conn.execute(
                            """INSERT INTO document_headings (
                                document_heading_id, document_id, heading_id, occurrence_no,
                                display_order, page_start, page_end, created_at
                            ) VALUES (?, ?, ?, 1, ?, NULL, NULL, ?)""",
                            (target_heading_id, master_id, source_heading["heading_id"], next_order, now),
                        )
                        target_heading = conn.execute(
                            "SELECT * FROM document_headings WHERE document_heading_id=?",
                            (target_heading_id,),
                        ).fetchone()
                        write_audit_log(
                            conn, actor_id=None, actor_name=actor_name, actor_type="SYSTEM",
                            action="CREATE", entity_type="document_headings",
                            entity_id=target_heading_id, document_id=master_id, batch_id=batch_id,
                            changed_fields=["document_id", "heading_id", "display_order"],
                            old_values={}, new_values={"document_id": master_id,
                                "heading_id": source_heading["heading_id"], "display_order": next_order},
                            description=f"Menambahkan Heading '{source_heading['heading_id']}' ke dokumen induk dari sumber update.",
                        )

                    source_subs = conn.execute(
                        "SELECT * FROM document_subheadings WHERE document_heading_id=? ORDER BY display_order, occurrence_no",
                        (source_heading["document_heading_id"],),
                    ).fetchall()
                    for sub in source_subs:
                        duplicate = conn.execute(
                            """SELECT document_subheading_id FROM document_subheadings
                               WHERE document_heading_id=? AND subheading_id=?""",
                            (target_heading["document_heading_id"], sub["subheading_id"]),
                        ).fetchone()
                        if duplicate is not None:
                            raise RuntimeError(
                                f"Subheading {sub['subheading_id']} sudah ada di master. "
                                "Transaksi dibatalkan; konten tidak ditimpa otomatis."
                            )
                        next_sub_order = conn.execute(
                            """SELECT COALESCE(MAX(display_order),0)+1
                               FROM document_subheadings WHERE document_heading_id=?""",
                            (target_heading["document_heading_id"],),
                        ).fetchone()[0]
                        next_occurrence = conn.execute(
                            """SELECT COALESCE(MAX(occurrence_no),0)+1
                               FROM document_subheadings
                               WHERE document_heading_id=? AND subheading_id=?""",
                            (target_heading["document_heading_id"], sub["subheading_id"]),
                        ).fetchone()[0]
                        chunk_count = conn.execute(
                            "SELECT COUNT(*) FROM chunks WHERE document_subheading_id=?",
                            (sub["document_subheading_id"],),
                        ).fetchone()[0]
                        old_sub = dict(sub)
                        old_chunk_pages = [dict(row) for row in conn.execute(
                            "SELECT chunk_id, page_start, page_end FROM chunks WHERE document_subheading_id=?",
                            (sub["document_subheading_id"],),
                        ).fetchall()]
                        conn.execute(
                            """UPDATE document_subheadings
                               SET document_heading_id=?, occurrence_no=?, display_order=?,
                                   page_start=NULL, page_end=NULL
                               WHERE document_subheading_id=?""",
                            (target_heading["document_heading_id"], next_occurrence,
                             next_sub_order, sub["document_subheading_id"]),
                        )
                        # Page numbers in a one-section update PDF are not page numbers
                        # in the master PDF. Keep the chunk IDs and vectors, clear only pages.
                        conn.execute(
                            """UPDATE chunks SET page_start=NULL, page_end=NULL
                               WHERE document_subheading_id=?""",
                            (sub["document_subheading_id"],),
                        )
                        write_audit_log(
                            conn, actor_id=None, actor_name=actor_name, actor_type="SYSTEM",
                            action="UPDATE", entity_type="document_subheadings",
                            entity_id=sub["document_subheading_id"], document_id=master_id,
                            batch_id=batch_id,
                            changed_fields=["document_heading_id", "occurrence_no", "display_order", "page_start", "page_end"],
                            old_values={**old_sub, "source_document_id": source_id, "source_filename": source_name},
                            new_values={"document_heading_id": target_heading["document_heading_id"],
                                "occurrence_no": next_occurrence, "display_order": next_sub_order,
                                "page_start": None, "page_end": None},
                            description=f"Memindahkan Subheading dari '{source_name}' ke dokumen induk.",
                        )
                        for page_row in old_chunk_pages:
                            if page_row["page_start"] is not None or page_row["page_end"] is not None:
                                write_audit_log(
                                    conn, actor_id=None, actor_name=actor_name, actor_type="SYSTEM",
                                    action="UPDATE", entity_type="chunks", entity_id=page_row["chunk_id"],
                                    document_id=master_id, batch_id=batch_id,
                                    changed_fields=["page_start", "page_end"],
                                    old_values={"page_start": page_row["page_start"], "page_end": page_row["page_end"]},
                                    new_values={"page_start": None, "page_end": None},
                                    description="Menghapus nomor halaman lokal dari PDF fragmen saat materi digabung ke dokumen induk.",
                                )
                        moved_subheadings += 1
                        moved_chunks += chunk_count

                    # The source Heading occurrence is now empty; record its removal
                    # before the source document is deleted (which cascades the row).
                    write_audit_log(
                        conn, actor_id=None, actor_name=actor_name, actor_type="SYSTEM",
                        action="DELETE", entity_type="document_headings",
                        entity_id=source_heading["document_heading_id"], document_id=source_id,
                        batch_id=batch_id, changed_fields=list(dict(source_heading)),
                        old_values=dict(source_heading), new_values={},
                        description=f"Menghapus kemunculan Heading sumber '{source_name}' setelah seluruh Subheading dipindahkan ke dokumen induk.",
                    )

                write_audit_log(
                    conn, actor_id=None, actor_name=actor_name, actor_type="SYSTEM",
                    action="DELETE", entity_type="documents", entity_id=source_id,
                    document_id=source_id, batch_id=batch_id,
                    changed_fields=["document_id", "original_filename", "status"],
                    old_values={"document_id": source_id, "original_filename": source_name, "status": "ACTIVE"},
                    new_values={},
                    description=(
                        f"Menghapus record dokumen sumber '{source_name}' setelah semua Subheading dan Chunk "
                        "dipindahkan ke dokumen induk. File fisik tidak dihapus."
                    ),
                )
                conn.execute("DELETE FROM documents WHERE document_id=?", (source_id,))

            # Validate the promised one-document state inside the same transaction.
            remaining = conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
            active_remaining = conn.execute(
                "SELECT COUNT(*) FROM documents WHERE status='ACTIVE'"
            ).fetchone()[0]
            if active_remaining != 1:
                raise RuntimeError(
                    f"Validasi gagal: tersisa {active_remaining} dokumen ACTIVE, seharusnya satu."
                )
            summary = {
                "mode": "SINGLE_MASTER_DOCUMENT",
                "master_document_id": master_id,
                "master_filename": plan["master"]["filename"],
                "merged_source_documents": merged_source_names,
                "collapsed_heading_ids": collapsed,
                "subheadings_moved": moved_subheadings,
                "chunks_moved": moved_chunks,
                "documents_remaining_total": remaining,
                "active_documents_remaining": active_remaining,
                "source_pdf_files_physically_deleted": False,
            }
            conn.execute(
                "UPDATE documents SET updated_at=? WHERE document_id=?",
                (utc_now(), master_id),
            )
            conn.execute(
                """UPDATE ingestion_batches
                   SET status='SUCCEEDED', finished_at=?, result_summary=?, error_message=NULL
                   WHERE batch_id=?""",
                (utc_now(), json.dumps(summary, ensure_ascii=False), batch_id),
            )
            write_audit_log(
                conn, actor_id=None, actor_name=actor_name, actor_type="SYSTEM",
                action="UPDATE", entity_type="ingestion_batches", entity_id=batch_id,
                document_id=master_id, batch_id=batch_id,
                changed_fields=["status", "result_summary"], old_values={"status": "PROCESSING"},
                new_values={"status": "SUCCEEDED", "result_summary": summary},
                description="Konsolidasi berhasil. Knowledge Base sekarang memiliki satu dokumen induk aktif.",
            )
        return {"success": True, "batch_id": batch_id, "summary": summary}
    finally:
        conn.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="Konsolidasikan Knowledge Base menjadi satu dokumen induk.")
    parser.add_argument("--apply", action="store_true", help="Jalankan perubahan. Tanpa flag ini hanya dry-run.")
    parser.add_argument("--db-path", default=None, help="Opsional untuk pengujian; default memakai knowledge_base.sqlite3 utama.")
    parser.add_argument("--master-filename", default=DEFAULT_MASTER_FILENAME)
    parser.add_argument("--source-filename", action="append", dest="source_filenames")
    args = parser.parse_args()
    sources = tuple(args.source_filenames or DEFAULT_SOURCE_FILENAMES)
    plan = build_plan(args.db_path, master_filename=args.master_filename, source_filenames=sources)
    print("RENCANA KONSOLIDASI SINGLE MASTER")
    print(json.dumps(plan, ensure_ascii=False, indent=2))
    if not args.apply:
        print("\nDRY-RUN: tidak ada data yang diubah. Tambahkan --apply setelah meninjau rencana.")
        return 0
    result = consolidate(args.db_path, master_filename=args.master_filename, source_filenames=sources)
    print("\nKONSOLIDASI BERHASIL")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

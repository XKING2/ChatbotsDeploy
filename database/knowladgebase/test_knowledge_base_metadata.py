"""Uji repository alias dan embedding metadata pada database sementara."""
from __future__ import annotations

import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path

from .knowledge_base_db import initialize_database, connect
from .knowledge_base_repository import AuditActor, KnowledgeBaseRepository
from .knowledge_base_metadata_repository import KnowledgeBaseMetadataRepository


def check(ok: bool, message: str) -> None:
    if not ok:
        raise AssertionError(message)
    print(f"[PASS] {message}")


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="kb_metadata_test_") as temp:
        db_path = Path(temp) / "metadata_test.sqlite3"
        initialize_database(db_path)
        repo = KnowledgeBaseRepository(db_path)
        meta = KnowledgeBaseMetadataRepository(db_path)
        actor = AuditActor(name="Admin Metadata Test", actor_type="ADMIN", actor_id=55)
        system = AuditActor(name="KB Worker", actor_type="SYSTEM")

        doc = repo.create_document(
            original_filename="SOP_Metadata.pdf", stored_filename="sop_metadata.pdf",
            file_path="data/pdf/sop_metadata.pdf", actor=actor,
        )
        doc_heading = repo.create_heading_occurrence(
            doc["document_id"], "PERPANJANGAN VISA ON ARRIVAL", display_order=1,
            actor=actor, page_start=1, page_end=5,
        )
        heading_id = doc_heading["heading"]["heading_id"]
        doc_sub = repo.create_subheading_occurrence(
            doc_heading["document_heading"]["document_heading_id"], "Persyaratan",
            display_order=1, actor=actor, page_start=2, page_end=3,
        )
        subheading_id = doc_sub["subheading"]["subheading_id"]

        # 1-2) Alias heading dan subheading bisa dibuat, dibaca, serta memiliki scope.
        heading_alias = meta.create_alias(
            "Perpanjangan VOA", alias_scope="HEADING", heading_id=heading_id, actor=actor,
        )
        sub_alias = meta.create_alias(
            "Syarat VOA", alias_scope="SUBHEADING", heading_id=heading_id,
            subheading_id=subheading_id, actor=actor,
        )
        check(heading_alias["alias_scope"] == "HEADING" and sub_alias["alias_scope"] == "SUBHEADING",
              "Alias Heading dan Subheading tersimpan dengan scope serta relasi induk yang benar.")
        check(len(meta.list_aliases(heading_id=heading_id)) == 2 and len(meta.list_aliases(subheading_id=subheading_id)) == 1,
              "Alias dapat dibaca berdasarkan Heading maupun Subheading.")

        # 3) Duplikasi alias secara case-insensitive ditolak oleh unique index.
        duplicate_rejected = False
        try:
            meta.create_alias("  PERPANJANGAN   VOA ", alias_scope="HEADING", heading_id=heading_id, actor=actor)
        except sqlite3.IntegrityError:
            duplicate_rejected = True
        check(duplicate_rejected, "Alias duplikat setelah normalisasi ditolak.")

        # 4-6) Simpan vector untuk tiga tipe metadata.
        h_text = "Heading: PERPANJANGAN VISA ON ARRIVAL | Alias: Perpanjangan VOA"
        s_text = "Heading: PERPANJANGAN VISA ON ARRIVAL | Subheading: Persyaratan"
        a_text = "Heading: PERPANJANGAN VISA ON ARRIVAL | Alias: Perpanjangan VOA"
        meta.save_metadata_embedding("HEADING", heading_id, "model-test", [0.1, 0.2, 0.3], input_text=h_text, actor=system, task_type="RETRIEVAL_DOCUMENT")
        meta.save_metadata_embedding("SUBHEADING", subheading_id, "model-test", [0.4, 0.5], input_text=s_text, actor=system, task_type="RETRIEVAL_DOCUMENT")
        meta.save_metadata_embedding("ALIAS", heading_alias["alias_id"], "model-test", [0.6, 0.7, 0.8, 0.9], input_text=a_text, actor=system, task_type="RETRIEVAL_DOCUMENT")
        check(len(meta.get_metadata_embeddings("HEADING", heading_id)) == 1,
              "Embedding Heading dapat disimpan dan dibaca kembali.")
        check(len(meta.get_metadata_embeddings("SUBHEADING", subheading_id)) == 1,
              "Embedding Subheading dapat disimpan dan dibaca kembali.")
        check(len(meta.get_metadata_embeddings("ALIAS", heading_alias["alias_id"])) == 1,
              "Embedding Alias dapat disimpan dan dibaca kembali.")

        # 7) Model tambahan didukung selama input_text sama.
        meta.save_metadata_embedding("HEADING", heading_id, "model-test-2", [0.2, 0.4], input_text=h_text, actor=system)
        check(len(meta.get_metadata_embeddings("HEADING", heading_id)) == 2,
              "Satu metadata mendukung beberapa model embedding untuk input yang sama.")

        # 8) Input text baru menghapus vector model yang stale.
        new_h_text = h_text + " | Revisi"
        meta.save_metadata_embedding("HEADING", heading_id, "model-test", [0.9, 0.8, 0.7], input_text=new_h_text, actor=system)
        h_vectors = meta.get_metadata_embeddings("HEADING", heading_id)
        check(len(h_vectors) == 1 and h_vectors[0]["input_hash"],
              "Perubahan input_text menginvalidasi seluruh vector Heading yang lama.")

        # 9) Alias update menghapus vector alias dan (jika scope Heading) vector Heading.
        meta.update_alias(heading_alias["alias_id"], "VOA Extension", actor=actor)
        check(meta.get_metadata_embeddings("ALIAS", heading_alias["alias_id"]) == [],
              "Perubahan teks alias menginvalidasi embedding alias lama.")
        check(meta.get_metadata_embeddings("HEADING", heading_id) == [],
              "Perubahan alias Heading menginvalidasi embedding Heading yang bergantung padanya.")

        # 10) Embedding bisa dibuat ulang pada input baru.
        meta.save_metadata_embedding("ALIAS", heading_alias["alias_id"], "model-test", [0.3, 0.4], input_text="VOA Extension", actor=system)
        check(len(meta.get_metadata_embeddings("ALIAS", heading_alias["alias_id"])) == 1,
              "Embedding alias baru dapat disimpan setelah perubahan input.")

        # 11) Rename Heading invalidasi embedding turunannya.
        meta.save_metadata_embedding("HEADING", heading_id, "model-test", [0.1, 0.2], input_text="Old heading vector", actor=system)
        meta.save_metadata_embedding("SUBHEADING", subheading_id, "model-test", [0.2, 0.3], input_text="Old subheading vector", actor=system)
        meta.save_metadata_embedding("ALIAS", sub_alias["alias_id"], "model-test", [0.3, 0.4], input_text="Old alias vector", actor=system)
        repo.rename_heading(heading_id, "PERPANJANGAN ELEKTRONIK VISA ON ARRIVAL", actor=actor)
        check(meta.get_metadata_embeddings("HEADING", heading_id) == []
              and meta.get_metadata_embeddings("SUBHEADING", subheading_id) == []
              and meta.get_metadata_embeddings("ALIAS", sub_alias["alias_id"]) == [],
              "Rename Heading menginvalidasi embedding Heading, Subheading, dan Alias di bawahnya.")

        # 12) Rename Subheading invalidasi subheading, alias, serta parent heading.
        meta.save_metadata_embedding("HEADING", heading_id, "model-test", [0.1, 0.2], input_text="Heading before sub rename", actor=system)
        meta.save_metadata_embedding("SUBHEADING", subheading_id, "model-test", [0.2, 0.3], input_text="Subheading before rename", actor=system)
        meta.save_metadata_embedding("ALIAS", sub_alias["alias_id"], "model-test", [0.3, 0.4], input_text="Alias before rename", actor=system)
        repo.rename_subheading(subheading_id, "Ketentuan Persyaratan", actor=actor)
        check(meta.get_metadata_embeddings("HEADING", heading_id) == []
              and meta.get_metadata_embeddings("SUBHEADING", subheading_id) == []
              and meta.get_metadata_embeddings("ALIAS", sub_alias["alias_id"]) == [],
              "Rename Subheading menginvalidasi vector Subheading, aliasnya, dan Heading induk.")

        # 13) Delete alias memiliki audit dan vector turunannya tidak tersisa.
        meta.save_metadata_embedding("ALIAS", sub_alias["alias_id"], "model-test", [0.5, 0.6], input_text="delete me", actor=system)
        meta.delete_alias(sub_alias["alias_id"], actor=actor)
        deleted_alias_missing = False
        try:
            meta.get_metadata_embeddings("ALIAS", sub_alias["alias_id"])
        except LookupError:
            deleted_alias_missing = True
        check(meta.list_aliases(subheading_id=subheading_id) == [] and deleted_alias_missing,
              "Penghapusan alias menghapus vector turunannya dan alias tidak lagi bisa dibaca.")

        # 14) Vector tidak valid tidak boleh menulis data/audit parsial.
        before_audit = len(meta.list_audit_logs(limit=1000))
        invalid_rejected = False
        try:
            meta.save_metadata_embedding("HEADING", heading_id, "bad-model", [float("nan")], input_text="bad", actor=system)
        except ValueError:
            invalid_rejected = True
        check(invalid_rejected and len(meta.list_audit_logs(limit=1000)) == before_audit,
              "Vector tidak valid ditolak sebelum perubahan atau audit parsial.")

        # 15-16) Audit create/update/delete dan integritas.
        audit = meta.list_audit_logs(limit=1000)
        audit_entities = {row["entity_type"] for row in audit}
        with closing(connect(db_path)) as conn:
            integrity = conn.execute("PRAGMA integrity_check").fetchone()[0]
            fk_errors = conn.execute("PRAGMA foreign_key_check").fetchall()
        check("aliases" in audit_entities and "heading_embeddings" in audit_entities
              and "subheading_embeddings" in audit_entities and "alias_embeddings" in audit_entities,
              "Audit history mencatat alias dan semua jenis embedding metadata.")
        check(integrity == "ok" and not fk_errors,
              "integrity_check = ok dan foreign_key_check = 0 error.")

        print("\nSEMUA PENGUJIAN ALIAS/EMBEDDING METADATA LULUS.")
        print("Database utama tidak digunakan.")


if __name__ == "__main__":
    main()

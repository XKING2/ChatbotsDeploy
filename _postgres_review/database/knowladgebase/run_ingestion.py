"""CLI untuk menjalankan ingestion satu PDF langsung ke SQLite Knowledge Base.

Contoh:
  python -m database.knowladgebase.run_ingestion data/pdf/Dataset_SOP_Kanim.pdf
  python -m database.knowladgebase.run_ingestion data/pdf/SOP.pdf --actor-name "Admin Kanim" --actor-id 7
  python -m database.knowladgebase.run_ingestion data/pdf/SOP.pdf --db-path data/Knowladge_base/test_ingestion.sqlite3

Catatan: CLI ini belum menggantikan endpoint upload Flask dan belum menulis
kembali ke ChromaDB. Retrieval lama tetap menggunakan koleksi Chroma yang ada.
"""
from __future__ import annotations

import argparse
import json

from .ingestion_service import SQLiteKnowledgeBaseIngestionService
from .knowledge_base_repository import AuditActor


def main() -> int:
    parser = argparse.ArgumentParser(description="Ingest PDF ke SQLite Knowledge Base.")
    parser.add_argument("pdf_path", help="Path PDF yang akan di-ingest.")
    parser.add_argument("--document-id", default=None, help="ID dokumen untuk update eksplisit.")
    parser.add_argument("--db-path", default=None, help="Path database uji/tujuan; jika kosong memakai KNOWLEDGE_DB_PATH dari config.py.")
    parser.add_argument("--embedding-model", default=None, help="Nama model embedding; default memakai route aktif di config.py.")
    parser.add_argument("--actor-id", default=None, help="ID admin pelaku perubahan.")
    parser.add_argument("--actor-name", default="CLI Administrator", help="Nama admin pelaku perubahan.")
    parser.add_argument("--actor-type", choices=("ADMIN", "SYSTEM"), default="ADMIN")
    parser.add_argument("--category", default=None, help="Kategori teks retrieval; default Layanan Imigrasi.")
    args = parser.parse_args()

    actor = AuditActor(
        name=args.actor_name,
        actor_type=args.actor_type,
        actor_id=args.actor_id,
    )
    service = SQLiteKnowledgeBaseIngestionService(
        db_path=args.db_path,
        embedding_model=args.embedding_model,
    )
    result = service.ingest_pdf(
        args.pdf_path,
        actor=actor,
        document_id=args.document_id,
        category=args.category,
    )
    print("\nINGESTION SQLITE BERHASIL")
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

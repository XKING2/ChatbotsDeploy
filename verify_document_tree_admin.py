from getpass import getpass
from pathlib import Path
import re

from app import app

source = Path("database/knowladgebase/admin_api.py").read_text(
    encoding="utf-8"
)

patch_found = bool(re.search(
    r"GROUP BY\s+ds\.document_subheading_id,"
    r"\s*ds\.subheading_id,"
    r".*?s\.subheading_text",
    source,
    re.DOTALL
))

print("GROUP BY PATCH:", "DETECTED" if patch_found else "NOT DETECTED")

client = app.test_client()

email = input("Email admin: ").strip()
password = getpass("Password admin (hidden): ")

login = client.post(
    "/admin/login",
    data={"email": email, "password": password},
    follow_redirects=False
)

password = None

print("\nLogin HTTP:", login.status_code)

summary = client.get("/admin/api/knowledge-base/summary")

if summary.status_code != 200:
    raise SystemExit("LOGIN FAILED — akses summary ditolak.")

documents_response = client.get(
    "/admin/api/knowledge-base/documents"
)

if documents_response.status_code != 200:
    raise SystemExit("Gagal membaca daftar dokumen.")

documents = documents_response.get_json().get("documents", [])

print("\n" + "=" * 75)
print("DOCUMENT TREE POSTGRESQL VALIDATION")
print("=" * 75)

all_passed = True

for document in documents:
    document_id = document["document_id"]

    response = client.get(
        f"/admin/api/knowledge-base/documents/{document_id}/tree"
    )

    data = response.get_json(silent=True) or {}

    print("\nDocument:", document["original_filename"])
    print("HTTP:", response.status_code)

    if response.status_code != 200 or not data.get("success"):
        all_passed = False
        print("FAIL:", data)
        continue

    headings = data.get("headings", [])

    subheadings = sum(
        len(item.get("subheadings", []))
        for item in headings
    )

    chunks = sum(
        int(sub.get("chunk_count", 0))
        for item in headings
        for sub in item.get("subheadings", [])
    )

    print("Headings:", len(headings))
    print("Subheadings:", subheadings)
    print("Chunks:", chunks)
    print("RESULT: PASS")

print("\n" + "=" * 75)
print("FINAL RESULT:", "PASS" if all_passed else "FAIL")
print("=" * 75)

if not patch_found:
    raise SystemExit("PATCH BELUM TERDETEKSI. Periksa admin_api.py.")

if not all_passed:
    raise SystemExit(1)

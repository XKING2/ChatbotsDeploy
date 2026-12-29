from getpass import getpass
from app import app

client = app.test_client()

email = input("Email admin: ").strip()
password = getpass("Password admin (hidden): ")

client.post(
    "/admin/login",
    data={"email": email, "password": password},
    follow_redirects=False,
)
password = None

response = client.get("/admin/api/knowledge-base/summary")

print("=" * 75)
print("KNOWLEDGE BASE SUMMARY — POSTGRESQL VALIDATION")
print("=" * 75)

print("HTTP:", response.status_code)

data = response.get_json(silent=True) or {}

if response.status_code != 200 or not data.get("success"):
    print("ERROR:", data)
    raise SystemExit(1)

for key in (
    "database",
    "database_type",
    "database_name",
    "database_schema",
    "database_size_bytes",
    "database_size_label",
    "database_size_scope",
):
    print(f"{key}: {data.get(key)}")

print("\nTABLE COUNTS:")
for table, count in data.get("counts", {}).items():
    print(f"{table}: {count}")

print("\nRESULT:", "PASS" if (
    data.get("database_type") == "postgresql"
    and data.get("database_schema") == "kb"
    and data.get("database_size_scope") == "schema"
) else "CHECK")

if not (
    data.get("database_type") == "postgresql"
    and data.get("database_schema") == "kb"
    and data.get("database_size_scope") == "schema"
):
    raise SystemExit(1)

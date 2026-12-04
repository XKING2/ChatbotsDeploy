from google import genai
from google.genai import types
from config import GEMINI_API_KEY, LLM_MODEL

client = genai.Client(
    api_key=GEMINI_API_KEY,
    http_options=types.HttpOptions(api_version="v1beta")
)

print("=== MODEL YANG DIDUKUNG ===")

models = list(client.models.list())

for model in models:
    if "generateContent" in (model.supported_actions or []):
        print(f"[SUPPORTED] {model.name}")

print("\n=== TEST MODEL CONFIG ===")
print(f"Model: {LLM_MODEL}")

try:
    response = client.models.generate_content(
        model=LLM_MODEL,
        contents="Balas hanya: TEST BERHASIL"
    )
    print("[SUCCESS]", response.text)

except Exception as e:
    print("[FAILED]", e)
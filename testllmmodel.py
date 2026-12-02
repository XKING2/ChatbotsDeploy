import os
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv(override=True)

MODEL_ID = "gemini-3-flash-preview"
API_VERSION = (os.getenv("GOOGLE_GENAI_API_VERSION", "v1beta") or "v1beta").strip()
API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    raise RuntimeError("GEMINI_API_KEY tidak ditemukan di .env")

client = genai.Client(
    api_key=API_KEY,
    http_options=types.HttpOptions(
        api_version=API_VERSION,
        timeout=20000,
    ),
)

print(f"Menguji model : {MODEL_ID}")
print(f"API version   : {API_VERSION}")

try:
    response = client.models.generate_content(
        model=MODEL_ID,
        contents="Balas hanya dengan teks: TEST BERHASIL",
        config=types.GenerateContentConfig(max_output_tokens=20),
    )
    print("\n[BERHASIL]")
    print(response.text)
except Exception as error:
    print("\n[GAGAL]")
    print(type(error).__name__)
    print(str(error))

import json
import re

from LLM.generator import generate_json_content, LLMUnavailableError

# ============================================================
# CONFIG
# ============================================================

BATCH_SIZE = 20
MAX_ALIASES = 20

ALIAS_LANGUAGES = [
    "Indonesian",
    "English",
    "Mandarin Chinese",
    "Japanese",
    "Russian",
]


# ============================================================
# PROMPT
# ============================================================

# Daftar acuan. LLM hanya boleh memakainya bila relevan dengan layanan.
# Tambahkan singkatan lain yang benar-benar dipakai di domain Anda.
ABBREVIATION_GLOSSARY = """
Referensi singkatan dan istilah populer
(gunakan HANYA yang relevan dengan layanan ini, jangan disalin semua):
- GV = Golden Visa
- KITAS / ITAS = (Kartu) Izin Tinggal Terbatas
- KITAP / ITAP = (Kartu) Izin Tinggal Tetap
- VITAS = Visa Izin Tinggal Terbatas
- VOA / e-VOA = Visa on Arrival / electronic Visa on Arrival
- REP = Re-entry Permit (izin masuk kembali)
- EPO = Exit Permit Only (izin keluar sekali jalan)
- SPLP = Surat Perjalanan Laksana Paspor
- M-Paspor = aplikasi permohonan paspor
- WNA / WNI = Warga Negara Asing / Warga Negara Indonesia
- Kanim = Kantor Imigrasi
- TPI = Tempat Pemeriksaan Imigrasi
- Rudenim = Rumah Detensi Imigrasi
- Ditjenim = Direktorat Jenderal Imigrasi
- SKTT = Surat Keterangan Tempat Tinggal
- STM = Surat Tanda Melapor
""".strip()

ALIAS_STYLE = f"""
Gaya alias (penting):
1. Natural: tulis seperti orang sungguhan menyebut atau mencari layanan
   ini di chat, bukan terjemahan kaku atau bahasa formal dokumen.
2. Sertakan jika benar-benar dipakai orang:
   a. Singkatan resmi maupun populer (contoh: GV untuk Golden Visa).
   b. Kepanjangan lengkap dari singkatan pada nama asli, dan sebaliknya.
   c. Bahasa sehari-hari dan gaul anak muda yang sopan
      (contoh: "bikin paspor", "urus visa", "perpanjang KITAS").
   d. Variasi ejaan yang umum (contoh: "e-paspor", "epaspor",
      "paspor elektronik").
   e. Terjemahan natural ke bahasa: {", ".join(ALIAS_LANGUAGES)}.
3. Akurasi singkatan:
   - Hanya pakai singkatan yang benar-benar dikenal dan umum dipakai.
   - Jangan mengarang singkatan baru. Jika ragu, jangan dimasukkan.
   - Singkatan harus merujuk ke layanan yang SAMA PERSIS. Jangan pakai
     nama atau singkatan layanan lain (contoh: KITAS bukan KITAP).
   - Jangan memakai kata yang terlalu umum dan bisa berarti banyak
     layanan (contoh: "visa" atau "paspor" saja).
4. Tidak ada kata kasar. Alias berupa frasa pendek.
5. Urutkan dari yang paling mungkin diketik pengguna.

{ABBREVIATION_GLOSSARY}
""".strip()


def _heading_prompt(heading_names):
    return f"""
Anda adalah ahli pengolahan bahasa untuk chatbot layanan keimigrasian.

Buat alias atau variasi penyebutan untuk setiap heading berikut.

Ketentuan umum:
1. Maksimal {MAX_ALIASES} alias untuk setiap heading.
2. Alias harus memiliki makna yang sama dengan heading.
3. Jangan membuat informasi baru.
4. Jangan mengulang nama heading asli.
5. Alias heading berupa nama atau sebutan layanan, bukan kalimat tanya.
6. Hasil harus berupa JSON valid.
7. Gunakan nama heading asli sebagai key.
8. Value setiap key harus berupa array string.

{ALIAS_STYLE}

Data heading:

{json.dumps(heading_names, ensure_ascii=False)}

Format:

{{
    "Nama Heading": [
        "alias 1",
        "alias 2"
    ]
}}
"""


def _subheading_prompt(subheadings):
    data = [
        {
            "heading_id": item["heading_id"],
            "heading": item["heading"],
            "subheading_id": item["subheading_id"],
            "subheading": item["subheading"],
        }
        for item in subheadings
    ]

    return f"""
Anda adalah ahli pengolahan bahasa untuk chatbot layanan keimigrasian.

Buat alias untuk setiap subheading berdasarkan konteks heading
induknya.

Ketentuan umum:
1. Buat 5 sampai 15 alias jika memungkinkan.
2. Maksimal {MAX_ALIASES} alias untuk setiap subheading.
3. Alias harus sesuai dengan konteks heading induk.
4. Boleh berupa sebutan singkat atau pertanyaan singkat yang natural
   (contoh: "syarat GV apa aja", "biaya perpanjang KITAS").
5. Jangan mengubah makna subheading.
6. Jangan mengulang nama subheading asli.
7. Jangan membuat informasi baru.
8. Hasil harus berupa JSON valid.
9. Gunakan heading_id::subheading_id sebagai key.

{ALIAS_STYLE}

Data:

{json.dumps(data, ensure_ascii=False)}

Format:

{{
    "heading_id::subheading_id": [
        "alias 1",
        "alias 2"
    ]
}}
"""


# ============================================================
# GEMINI REQUEST POLICY
# Client, API version, model, key rotation and retries are delegated
# to LLM.generator so chatbot and alias generation share one policy.


# ERROR HANDLING
# ============================================================

def _get_error_code(error):
    code = getattr(error, "code", None)

    if code is None:
        code = getattr(error, "status_code", None)

    if code is None:
        code = getattr(
            getattr(error, "response", None), "status_code", None
        )

    try:
        return int(code) if code is not None else None
    except (TypeError, ValueError):
        return None


def _is_retryable_error(error):
    if _get_error_code(error) in (408, 429, 500, 502, 503, 504):
        return True

    message = str(error).upper()

    return any(
        keyword in message
        for keyword in (
            "UNAVAILABLE",
            "RESOURCE_EXHAUSTED",
            "TOO MANY REQUESTS",
            "INTERNAL SERVER ERROR",
            "SERVICE UNAVAILABLE",
            "DEADLINE EXCEEDED",
            "TIMED OUT",
            "TIMEOUT",
            "CONNECTION RESET",
            "CONNECTION ERROR",
        )
    )


def _retry_delay(attempt, error):
    if _get_error_code(error) == 429:
        return MAX_RETRY_DELAY

    return min(INITIAL_RETRY_DELAY * (2 ** attempt), MAX_RETRY_DELAY)


# ============================================================
# GEMINI REQUEST
# ============================================================

def _clean_json_response(response_text):
    if not isinstance(response_text, str):
        return None

    text = response_text.strip()

    if not text:
        return None

    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)

    try:
        result = json.loads(text)
    except json.JSONDecodeError:
        return None

    return result if isinstance(result, dict) else None


def _generate_content_with_failover(prompt):
    # Use exactly the same model, API version and API-key policy as chat.
    try:
        response_text = generate_json_content(prompt)
        return _clean_json_response(response_text)
    except LLMUnavailableError as error:
        print(f"[ALIAS] Generator LLM utama tidak tersedia: {error}")
        return None
    except Exception as error:
        print(f"[ALIAS] Gagal menghasilkan alias: {type(error).__name__}: {error}")
        return None


# ============================================================
# ALIAS CLEANING
# ============================================================

def _normalize_text(text):
    return " ".join(str(text or "").split())


def _clean_alias_list(aliases, original_name=None, max_aliases=MAX_ALIASES):
    if not isinstance(aliases, list):
        return []

    cleaned = []
    seen = set()

    original = (
        _normalize_text(original_name).casefold()
        if original_name
        else None
    )

    for alias in aliases:
        if not isinstance(alias, str):
            continue

        alias = _normalize_text(alias)

        if not alias:
            continue

        key = alias.casefold()

        if key == original or key in seen:
            continue

        seen.add(key)
        cleaned.append(alias)

        if len(cleaned) >= max_aliases:
            break

    return cleaned


# ============================================================
# PUBLIC API
# ============================================================

def generate_heading_aliases_batch(heading_names):
    """
    Output: {"Nama Heading": ["alias 1", "alias 2"]}

    Key hasil memakai nama heading seperti yang dikirim pemanggil.
    """

    originals = {}

    for name in heading_names:
        normalized = _normalize_text(name)

        if normalized:
            originals.setdefault(normalized, name)

    names = list(originals)
    results = {}

    for start in range(0, len(names), BATCH_SIZE):
        batch = names[start:start + BATCH_SIZE]

        print(f"[ALIAS] Heading batch {start // BATCH_SIZE + 1}")

        response = _generate_content_with_failover(_heading_prompt(batch))

        if not isinstance(response, dict):
            continue

        for heading in batch:
            aliases = response.get(heading)

            if aliases is None:
                continue

            results[originals[heading]] = _clean_alias_list(
                aliases, original_name=heading
            )

    return results


def generate_subheading_aliases_batch(subheadings):
    """
    Output: {"heading_id::subheading_id": ["alias 1", "alias 2"]}
    """

    fields = ("heading_id", "heading", "subheading_id", "subheading")

    valid_items = [
        item
        for item in subheadings
        if isinstance(item, dict) and all(item.get(f) for f in fields)
    ]

    results = {}

    for start in range(0, len(valid_items), BATCH_SIZE):
        batch = valid_items[start:start + BATCH_SIZE]

        print(f"[ALIAS] Subheading batch {start // BATCH_SIZE + 1}")

        response = _generate_content_with_failover(
            _subheading_prompt(batch)
        )

        if not isinstance(response, dict):
            continue

        for item in batch:
            key = f"{item['heading_id']}::{item['subheading_id']}"
            aliases = response.get(key)

            if aliases is None:
                continue

            results[key] = _clean_alias_list(
                aliases, original_name=item["subheading"]
            )

    return results
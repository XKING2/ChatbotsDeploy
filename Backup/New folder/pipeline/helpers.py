"""Fungsi kecil umum: mengubah jarak Chroma menjadi skor, membaca nominal rupiah, dan regular expression."""

import re


_LATIN_TERM = re.compile(r"[a-z0-9]{3,}")

# Angka harus mempunyai penanda mata uang/satuan atau konteks biaya di
# sekitarnya. Ini mencegah nomor halaman, tahun, nomor formulir, dan durasi
# otomatis dianggap sebagai nominal biaya.
_MONEY_RE = re.compile(
    r"(?<![\w])(?:(?P<currency>rp\.?|idr|rupiah)\s*)?"
    r"(?P<number>\d{1,3}(?:[.,]\d{3})+|\d{5,}|\d+)"
    r"(?:\s*(?P<unit>ribu|rb|k|juta|jt))?",
    re.IGNORECASE,
)

def _score(distance):
    try:
        return None if distance is None else 1.0 - float(distance)
    except (TypeError, ValueError):
        return None

def _parse_number_token(value, unit=None):
    """Normalisasi nominal umum Indonesia/Inggris ke integer rupiah."""
    value = str(value or "").strip()
    if not value:
        return None

    # Titik/koma yang diikuti tiga digit diperlakukan sebagai pemisah ribuan.
    if "." in value and "," in value:
        decimal_sep = "." if value.rfind(".") > value.rfind(",") else ","
        thousands_sep = "," if decimal_sep == "." else "."
        value = value.replace(thousands_sep, "")
        if decimal_sep == ",":
            value = value.replace(",", ".")
    elif "." in value or "," in value:
        sep = "." if "." in value else ","
        parts = value.split(sep)
        if len(parts[-1]) == 3:
            value = "".join(parts)
        else:
            value = value.replace(sep, ".")

    try:
        number = float(value)
    except ValueError:
        return None

    unit = (unit or "").casefold()
    if unit in {"ribu", "rb", "k"}:
        number *= 1_000
    elif unit in {"juta", "jt"}:
        number *= 1_000_000
    return int(round(number))

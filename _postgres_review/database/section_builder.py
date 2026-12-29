"""Membentuk section dari marker Heading/Sub Heading di hasil parsing PDF.

Tetap kompatibel dengan pemanggil lama: bila metadata dokumen tidak diberikan,
nama/kategori default lama tetap digunakan. Pipeline SQLite meneruskan nama file
aktual sebagai document_name agar nama dokumen tidak lagi hardcode.
"""
from __future__ import annotations

import re

from database.hashing import compute_hash

DEFAULT_DOCUMENT_NAME = "Knowledge Base Kantor Imigrasi"
DEFAULT_CATEGORY = "Layanan Imigrasi"

HEADING_PATTERN = re.compile(r"^Heading\s*:\s*(.+?)\s*$", re.IGNORECASE)
SUBHEADING_PATTERN = re.compile(r"^Sub\s*Heading\s*:\s*(.+?)\s*$", re.IGNORECASE)
CONTENT_PATTERN = re.compile(r"^Content\s*:\s*(.*)$", re.IGNORECASE)


def clean_marker_text(pattern: re.Pattern[str], text: str) -> str:
    match = pattern.match(text.strip())
    return match.group(1).strip() if match else text.strip()


def is_separator(text: str) -> bool:
    value = text.strip()
    return len(value) > 5 and set(value) == {"="}


def generate_heading_id(heading: str) -> str:
    return "head_" + compute_hash(" ".join(heading.strip().casefold().split()))[:12]


def generate_subheading_id(heading: str, subheading: str) -> str:
    key = (
        f"{' '.join(heading.strip().casefold().split())}::"
        f"{' '.join(subheading.strip().casefold().split())}"
    )
    return "sub_" + compute_hash(key)[:12]


def save_section(
    sections: list[dict],
    heading: str | None,
    subheading: str | None,
    page_start: int | None,
    page_end: int | None,
    content: list[str],
    occurrences: dict[str, int],
    *,
    document_name: str,
    category: str,
) -> None:
    if not heading or not subheading or not content:
        return

    clean_content = " ".join(part.strip() for part in content if part and part.strip())
    if not clean_content:
        return

    heading = heading.strip()
    subheading = subheading.strip()
    heading_id = generate_heading_id(heading)
    subheading_id = generate_subheading_id(heading, subheading)
    occurrences[subheading_id] = occurrences.get(subheading_id, 0) + 1

    sections.append({
        "section_id": len(sections) + 1,
        "source": "knowledge_base",
        "document": document_name,
        "category": category,
        "heading_id": heading_id,
        "heading": heading,
        "subheading_id": subheading_id,
        "subheading": subheading,
        "subheading_occurrence": occurrences[subheading_id],
        "page_start": page_start,
        "page_end": page_end,
        "content": clean_content,
    })


def build_sections(
    parsed_data: list[dict],
    document_name: str | None = None,
    category: str | None = None,
) -> list[dict]:
    """Kelompokkan hasil parser menjadi section Heading > Subheading.

    document_name/category menjadi parameter agar setiap PDF menyimpan metadata
    yang tepat, bukan memakai konstanta global yang sama untuk semua file.
    """
    sections: list[dict] = []
    occurrences: dict[str, int] = {}
    document_name = (document_name or DEFAULT_DOCUMENT_NAME).strip()
    category = (category or DEFAULT_CATEGORY).strip()

    current_heading = None
    current_subheading = None
    current_content: list[str] = []
    page_start = None
    page_end = None

    def save_current() -> None:
        save_section(
            sections,
            current_heading,
            current_subheading,
            page_start,
            page_end,
            current_content,
            occurrences,
            document_name=document_name,
            category=category,
        )

    for item in parsed_data:
        text = (item.get("text") or "").strip()
        page = item.get("page")
        if not text or is_separator(text):
            continue

        if HEADING_PATTERN.match(text):
            save_current()
            current_heading = clean_marker_text(HEADING_PATTERN, text)
            current_subheading = None
            current_content = []
            page_start = None
            page_end = None
            continue

        if SUBHEADING_PATTERN.match(text):
            save_current()
            current_subheading = clean_marker_text(SUBHEADING_PATTERN, text)
            current_content = []
            page_start = page
            page_end = page
            continue

        if current_heading and current_subheading:
            if CONTENT_PATTERN.match(text):
                text = clean_marker_text(CONTENT_PATTERN, text)
            if text:
                current_content.append(text)
                if page_start is None:
                    page_start = page
                page_end = page

    save_current()
    return sections

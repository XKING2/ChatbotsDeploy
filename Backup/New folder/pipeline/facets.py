"""Menilai apakah sebuah chunk cocok dengan facet pertanyaan dan apakah subheading-nya ringkasan layanan."""

from retrival.pipeline.markers import (
    FACET_CONTENT_MARKERS,
    FACET_SUBHEADING_MARKERS,
    SERVICE_LIST_GENERIC_SUBHEADING_MARKERS,
    SERVICE_OVERVIEW_SUBHEADING_MARKERS,
)
from retrival.pipeline.query_scope import QueryScopeMixin


class FacetMixin:
    """Menilai apakah sebuah chunk cocok dengan facet pertanyaan dan apakah subheading-nya ringkasan layanan."""

    @classmethod
    def _facet_match_source(cls, item, facet):
        """Kembalikan sumber bukti facet: subheading, content, atau None.

        Label subheading merupakan sinyal struktural yang lebih kuat daripada
        kata yang kebetulan muncul di isi chunk. Content hanya menjadi fallback
        ketika heading tersebut tidak menyediakan subheading untuk facet itu.
        """
        subheading = str(item.get("subheading") or "")
        content = str(item.get("content") or "")
        sub_markers = FACET_SUBHEADING_MARKERS.get(facet, (facet,))
        content_markers = FACET_CONTENT_MARKERS.get(facet, (facet,))
        if cls._contains_marker(subheading, sub_markers):
            return "subheading"
        if cls._contains_marker(content, content_markers):
            return "content"
        return None

    @classmethod
    def _facet_matches(cls, item, facet):
        """Kompatibilitas boolean untuk pemeriksaan facet."""
        return cls._facet_match_source(item, facet) is not None

    @classmethod
    def _facet_content_is_strong_support(cls, item, facet):
        """Validasi tambahan untuk bukti isi di luar subheading utama.

        Suplemen hanya ditambahkan bila isi chunk menyatakan fakta yang cukup
        eksplisit. Untuk persyaratan, misalnya, frasa 'wajib melampirkan' lebih
        kuat daripada sekadar kata 'dokumen'.
        """
        content = str(item.get("content") or "")
        if facet == "persyaratan":
            markers = (
                "persyaratan utama", "syarat dokumen", "dokumen wajib",
                "wajib melampirkan", "wajib dilampirkan",
                "harus melampirkan", "harus menyertakan",
                "required documents", "must submit", "must provide",
                "must include", "necessary documents",
            )
            return cls._contains_marker(content, markers)
        if facet == "biaya":
            return bool(QueryScopeMixin._amount_values(
                content, require_cost_context=True))
        return False

    @classmethod
    def _service_overview_match(cls, item):
        """Apakah subheading cukup representatif untuk menjelaskan suatu layanan."""
        subheading = str(item.get("subheading") or "")
        return cls._contains_marker(subheading, SERVICE_OVERVIEW_SUBHEADING_MARKERS)

    @classmethod
    def _generic_service_subheading(cls, item):
        subheading = str(item.get("subheading") or "")
        return cls._contains_marker(subheading, SERVICE_LIST_GENERIC_SUBHEADING_MARKERS)

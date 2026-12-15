"""Memilih chunk untuk konteks: subheading utama + runner-up (_assemble), lalu menambah chunk berskor dekat (_rescue)."""

from retrival.pipeline.settings import (
    HEADING_CHUNK_TOP_K,
    MAX_RELEVANT_CHUNKS,
    PRIMARY_SUBHEADING_MAX_CHUNKS,
    RESCUE_MARGIN,
    RESCUE_MAX_CHUNKS,
    RESCUE_SCOPED_MARGIN,
    RESCUE_SCOPED_MAX_CHUNKS,
    RUNNER_UP_MAX_CHUNKS,
    RUNNER_UP_RATIO,
)


class AssembleMixin:
    """Memilih chunk untuk konteks: subheading utama + runner-up (_assemble), lalu menambah chunk berskor dekat (_rescue)."""

    def _assemble(self, embedding, context, scoped_chunks, catalog):
        """Pilih context relevan; jangan memasukkan semua chunk satu subheading.

        Chunk subheading utama diambil berdasarkan skor cosine. Subheading
        runner-up hanya ditambahkan jika skor RRF-nya cukup dekat. Tidak ada
        lagi penambahan chunk acak dari sisa heading.
        """
        heading_id = context.get("heading_id")
        subheading_id = context.get("subheading_id")
        scoped_chunks = list(scoped_chunks or [])
        scored = {c["id"]: c for c in scoped_chunks if c.get("id")}

        def full(sid):
            items = []
            for rid, doc, meta, score in self.chunk_retrieval.get_all_scored(
                    embedding, heading_id, sid):
                known = scored.get(rid)
                if score is None and known:
                    score = known.get("score")
                items.append(self._chunk_item(rid, doc, meta, score, catalog))
            return items

        # Jika subheading belum terpilih, gunakan Top-K scoped berdasarkan skor,
        # bukan urutan dokumen/ID Chroma.
        if not subheading_id:
            return sorted(scoped_chunks, key=self._chunk_rank_key)[:HEADING_CHUNK_TOP_K]

        primary = full(subheading_id)
        if not primary:
            primary = [
                item for item in scoped_chunks
                if str(item.get("subheading_id")) == str(subheading_id)
            ]

        primary = sorted(primary, key=self._chunk_rank_key)
        facet_selected = context.get("subheading_match_type") == "facet_subheading"
        primary_role = "facet_primary" if facet_selected else "semantic_primary"
        selected = []
        for item in primary[:PRIMARY_SUBHEADING_MAX_CHUNKS]:
            item = dict(item)
            item["selection_role"] = primary_role
            item["matched_facets"] = list(context.get("selected_subheading_facets") or [])
            selected.append(item)
        seen = {item.get("id") for item in selected}

        candidates = context.get("subheading_candidates") or []
        if facet_selected:
            # Jangan menambahkan runner-up dari facet lain (mis. Persyaratan)
            # ke query yang eksplisit meminta Prosedur. Kandidat alternatif hanya
            # boleh berasal dari subheading yang juga mendukung facet tersebut.
            candidates = [candidate for candidate in candidates
                          if candidate.get("facet_match")]
        if len(candidates) > 1 and candidates[0].get("rrf_score", 0) > 0:
            runner = candidates[1]
            if runner.get("rrf_score", 0) >= RUNNER_UP_RATIO * candidates[0]["rrf_score"]:
                runner_id = runner.get("subheading_id")
                if runner_id and str(runner_id) != str(subheading_id):
                    runner_chunks = full(runner_id)
                    if not runner_chunks:
                        runner_chunks = [
                            item for item in scoped_chunks
                            if str(item.get("subheading_id")) == str(runner_id)
                        ]
                    runner_chunks = sorted(runner_chunks, key=self._chunk_rank_key)
                    runner_added = 0
                    for item in runner_chunks:
                        if item.get("id") not in seen:
                            item = dict(item)
                            item["selection_role"] = "runner_up"
                            item["matched_facets"] = list(runner.get("matched_facets") or [])
                            selected.append(item)
                            seen.add(item.get("id"))
                            runner_added += 1
                        if runner_added >= RUNNER_UP_MAX_CHUNKS:
                            break

        return sorted(selected, key=self._chunk_rank_key)[:MAX_RELEVANT_CHUNKS]

    def _rescue(self, selected, scoped_pool, global_pool, required_facets=None,
                facet_only=False, selected_heading_id=None):
        """Tambahkan chunk berskor dekat juara.

        Jika subheading utama dipilih secara struktural berdasarkan facet,
        rescue dibatasi ke subheading yang mendukung facet tersebut. Ini
        mencegah chunk semantik dari subbagian lain mengotori konteks prosedur,
        persyaratan, biaya, durasi, atau lokasi.
        """
        selected = list(selected)
        scores = [c.get("score") for c in selected if c.get("score") is not None]
        seen = {c.get("id") for c in selected}

        def supports_required_facet(item):
            if not facet_only or not required_facets:
                return True
            if selected_heading_id and str(item.get("heading_id")) != str(selected_heading_id):
                return False
            return any(self._facet_match_source(item, facet) == "subheading"
                       for facet in required_facets)

        def fresh(pool):
            out = []
            for item in pool or []:
                if (item.get("id") not in seen and item.get("score") is not None
                        and supports_required_facet(item)):
                    seen.add(item.get("id"))
                    out.append(item)
            return out

        scoped, other = fresh(scoped_pool), fresh(global_pool)
        pivot = max(scores) if scores else max(
            (c["score"] for c in scoped + other), default=None)
        if pivot is None:
            return selected
        picked = sorted((c for c in scoped if c["score"] >= pivot - RESCUE_SCOPED_MARGIN),
                        key=self._chunk_rank_key)[:RESCUE_SCOPED_MAX_CHUNKS]
        taken = {c.get("id") for c in picked}
        picked += sorted((c for c in other if c["score"] >= pivot - RESCUE_MARGIN
                          and c.get("id") not in taken),
                         key=self._chunk_rank_key)[:RESCUE_MAX_CHUNKS]
        for item in picked:
            item = dict(item)
            item["match_type"] = "rescue"
            item["selection_role"] = "facet_rescue" if facet_only else "semantic_rescue"
            selected.append(item)
        return sorted(selected, key=self._chunk_rank_key)[:MAX_RELEVANT_CHUNKS]

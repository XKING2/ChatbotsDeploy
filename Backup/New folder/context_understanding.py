import re
import threading
from typing import Any, Callable, Optional

from database.chroma_db import get_active_generation, heading_collection
from userquery.query_normalizer import normalize_query

# ============================================================
# KONFIGURASI
# ============================================================

RRF_K = 10               # makin kecil, peringkat atas makin berpengaruh
EXPLICIT_WEIGHT = 2.0    # nama layanan yang disebut langsung = 2 kanal peringkat 1
AGREE_RANK = 3           # "kanal setuju" = heading ada di peringkat <= 3
AGREE_CHANNELS = 2       # jumlah kanal yang harus setuju agar relevan
MAX_REFERENCE_TOKENS = 4 # kata rujukan ("itu", "it") hanya dihitung di kalimat pendek

CJK = re.compile(r"[぀-ヿ㐀-䶿一-鿿가-힯]")

STRONG_FOLLOWUPS = (
    "yang tadi", "yang sebelumnya", "yang dimaksud", "yang tersebut",
    "yang itu", "hal tadi", "hal tersebut", "seperti tadi",
    "seperti sebelumnya", "tadi bagaimana", "kalau begitu", "lalu bagaimana",
    "bagaimana dengan itu", "the previous one", "the one before",
    "as mentioned earlier", "what about that", "how about that",
    "regarding that", "about the same thing", "刚才那个", "之前那个",
    "那个怎么样", "那怎么办", "那么呢", "关于那个", "さっきの", "先ほどの",
    "前のもの", "それについて", "それはどうですか", "ではどうですか",
    "как насчет этого", "что насчет этого", "об этом",
    "как насчет предыдущего", "то же самое",
)

SHORT_FOLLOWUPS = {
    "berapa", "bagaimana", "kapan", "di mana", "dimana", "siapa", "apakah",
    "mengapa", "kenapa", "syaratnya apa", "berapa biayanya", "berapa harganya",
    "bagaimana caranya", "apa saja syaratnya", "apa persyaratannya",
    "dokumen apa saja", "berapa lama", "di mana mengurusnya", "how much",
    "how long", "when", "where", "who", "what are the requirements",
    "what documents are needed", "how do i apply", "how can i apply",
    "what is the cost", "what about the cost", "多少钱", "需要多久", "什么时候",
    "在哪里", "需要什么材料", "有什么要求", "怎么办理", "いくらですか",
    "どのくらいかかりますか", "いつですか", "どこですか", "必要な書類は何ですか",
    "どうすればいいですか", "сколько стоит", "сколько времени", "когда", "где",
    "какие документы нужны", "какие требования", "как подать заявление",
}

REFERENCE_TOKENS = {"ini", "itu", "tersebut", "tadi", "this", "that", "it",
                    "those", "these", "это", "этот", "эта", "эти"}
REFERENCE_CJK = ("这个", "那个", "这些", "那些", "それ", "これ", "あれ", "その")


# ============================================================
# TEKS
# ============================================================

def normalize(text: Any) -> str:
    text = re.sub(r"[^\w\s]", " ", str(text or "").casefold())
    return re.sub(r"\s+", " ", text).strip()


# Bentuk kata yang memang ekuivalen untuk mengenali nama layanan.
# Daftar ini sengaja dibatasi; bukan stemmer umum agar kata yang berbeda makna
# tidak dilebur dan tidak mengubah pencarian semantic.
_TOKEN_VARIANT_GROUPS = (
    {"perpanjang", "perpanjangan", "memperpanjang",
     "extend", "extends", "extended", "extending", "extension", "extensions",
     "renew", "renews", "renewed", "renewing", "renewal", "renewals"},
    {"buat", "membuat", "pembuatan", "bikin"},
    {"apply", "applies", "applied", "applying", "application", "applications"},
)
_TOKEN_CANONICAL = {
    variant: min(group)
    for group in _TOKEN_VARIANT_GROUPS
    for variant in group
}
_ACTION_CANONICAL = {
    _TOKEN_CANONICAL[token]
    for group in _TOKEN_VARIANT_GROUPS
    for token in group
}

# Kata umum tidak boleh menjadi explicit heading sendirian, walaupun kebetulan
# hanya muncul di satu alias dalam snapshot katalog.
_GENERIC_EXPLICIT_TOKENS = {
    "apa", "apakah", "itu", "ini", "yang", "dan", "atau", "untuk", "dari",
    "dengan", "dalam", "pada", "di", "ke", "berapa", "lama", "bagaimana",
    "kapan", "dimana", "mana", "siapa", "mengapa", "kenapa", "proses",
    "cara", "syarat", "persyaratan", "dokumen", "biaya", "tarif", "harga",
    "layanan", "service", "services", "immigration", "imigrasi", "visa",
    "paspor", "passport", "baru", "new", "buat", "membuat", "pembuatan",
    "bikin", "perpanjang", "perpanjangan", "memperpanjang", "extend",
    "extension", "renew", "renewal", "apply", "application", "create",
    "the", "a", "an", "of", "for", "to", "in", "on", "is", "are",
    "what", "how", "when", "where", "who", "which", "do", "does",
}


def _canonical_token(token: str) -> str:
    return _TOKEN_CANONICAL.get(token, token)


def _same_token(left: str, right: str) -> bool:
    return _canonical_token(left) == _canonical_token(right)


def _contains(query: str, target: str) -> bool:
    """
    Kecocokan frasa utuh: target harus muncul sebagai urutan kata di query.
    Teks CJK tetap memakai pencocokan substring karena umumnya tidak berspasi.
    """
    if not query or not target:
        return False

    if CJK.search(target):
        compact_target = target.replace(" ", "")
        return len(compact_target) >= 2 and compact_target in query.replace(" ", "")

    q, t = query.split(), target.split()
    if not t or (len(t) == 1 and len(t[0]) < 3) or len(t) > len(q):
        return False
    return any(q[i:i + len(t)] == t for i in range(len(q) - len(t) + 1))


def _contains_equivalent(query: str, target: str) -> bool:
    """Seperti _contains(), tetapi menerima variasi kata layanan yang terbatas."""
    if _contains(query, target):
        return True
    if not query or not target or CJK.search(target):
        return False

    q, t = query.split(), target.split()
    if not t or len(t) > len(q):
        return False
    return any(
        all(_same_token(q[i + j], token) for j, token in enumerate(t))
        for i in range(len(q) - len(t) + 1)
    )


def _partial_action_phrase_length(query: str, target: str) -> int:
    """Cari frasa parsial >=2 token yang mengandung kata tindakan layanan.

    Ini membuat 'pembuatan KITAS' dapat cocok dengan alias 'buat KITAS baru',
    tanpa menjadikan kata umum seperti 'berapa lama' sebagai explicit match.
    """
    if not query or not target or CJK.search(target):
        return 0

    q, t = query.split(), target.split()
    max_size = min(len(q), len(t))
    for size in range(max_size, 1, -1):
        for qi in range(len(q) - size + 1):
            q_span = q[qi:qi + size]
            if not any(_canonical_token(token) in _ACTION_CANONICAL for token in q_span):
                continue
            for ti in range(len(t) - size + 1):
                t_span = t[ti:ti + size]
                if all(_same_token(a, b) for a, b in zip(q_span, t_span)):
                    return size
    return 0


def _contains_action_entity_pair(query: str, target: str) -> bool:
    """Cocokkan tindakan + nama layanan meski urutannya tidak berdampingan.

    Contoh: 'extension of KITAS' cocok dengan alias 'KITAS extension'.
    Pasangan harus memiliki kata tindakan dan minimal satu istilah layanan lain,
    sehingga kata umum 'extension' atau akronim 'KITAS' saja tidak cukup.
    """
    if not query or not target or CJK.search(target):
        return False

    q_tokens, t_tokens = query.split(), target.split()
    q_actions = {_canonical_token(t) for t in q_tokens
                 if _canonical_token(t) in _ACTION_CANONICAL}
    t_actions = {_canonical_token(t) for t in t_tokens
                 if _canonical_token(t) in _ACTION_CANONICAL}
    if not (q_actions & t_actions):
        return False

    q_entities = {
        _canonical_token(t) for t in q_tokens
        if len(t) >= 3 and t not in _GENERIC_EXPLICIT_TOKENS
        and _canonical_token(t) not in _ACTION_CANONICAL
    }
    t_entities = {
        _canonical_token(t) for t in t_tokens
        if len(t) >= 3 and t not in _GENERIC_EXPLICIT_TOKENS
        and _canonical_token(t) not in _ACTION_CANONICAL
    }
    return bool(q_entities & t_entities)


# ============================================================
# KATALOG (diambil dari Chroma, dimuat ulang saat generation berganti)
# ============================================================

class Catalog:
    def __init__(self, generation, headings, subheadings, patterns):
        self.generation = generation
        self.headings = headings          # {heading_id: nama}
        self.subheadings = subheadings    # {subheading_id: {name, heading_id}}
        self.patterns = patterns          # [(heading_id, teks_ternormalisasi)]
        self._ids_by_name = {normalize(n): i for i, n in headings.items()}

        # Token index dipakai hanya untuk istilah unik/khusus. Token umum seperti
        # KITAS yang muncul pada beberapa layanan tidak boleh mengunci satu heading.
        self._token_heading_ids = {}
        for hid, pattern in self.patterns:
            if CJK.search(pattern):
                continue
            for token in set(pattern.split()):
                canonical = _canonical_token(token)
                self._token_heading_ids.setdefault(canonical, set()).add(str(hid))

    def heading_name(self, heading_id):
        return self.headings.get(str(heading_id)) if heading_id else None

    def heading_id(self, name):
        return self._ids_by_name.get(normalize(name)) if name else None

    def subheading(self, subheading_id):
        return self.subheadings.get(str(subheading_id)) if subheading_id else None

    @classmethod
    def load(cls, generation):
        # Sumber katalog tetap collection ChromaDB aktif, bukan knowledge_index.json.
        data = heading_collection.get(include=["documents", "metadatas"])
        headings, subheadings, aliases = {}, {}, []

        for rid, doc, meta in zip(data["ids"], data["documents"], data["metadatas"]):
            meta = meta or {}
            kind = meta.get("type")
            hid = str(meta.get("heading_id") or (rid if kind == "heading" else ""))

            if kind == "heading" and hid:
                headings[hid] = str(meta.get("heading") or doc or "").strip()
            elif kind == "subheading":
                sid = str(meta.get("subheading_id") or rid)
                subheadings[sid] = {
                    "name": str(meta.get("subheading") or doc or "").strip(),
                    "heading_id": hid,
                }
            elif kind == "alias" and hid:
                alias_scope = meta.get("alias_scope")
                # Alias heading biasanya tidak memiliki subheading_id. Tetap
                # dukung alias lama yang belum menyimpan alias_scope, tetapi
                # jangan memasukkan alias subheading ke resolver heading.
                is_heading_alias = (
                    alias_scope == "heading"
                    or (not alias_scope and not meta.get("subheading_id"))
                )
                if is_heading_alias:
                    aliases.append((hid, str(meta.get("alias") or "").strip()))

        # Gunakan nama heading lengkap, versi tanpa keterangan dalam kurung,
        # dan alias heading. Akronim di dalam kurung TIDAK dijadikan pola mandiri:
        # misalnya 'KITAS' sendiri ambigu antara pembuatan dan perpanjangan.
        names = []
        for hid, name in headings.items():
            names.append((hid, name))
            without_parentheses = re.sub(r"\([^()]*\)", " ", name)
            if normalize(without_parentheses) != normalize(name):
                names.append((hid, without_parentheses))
        names += aliases

        patterns = sorted({(str(hid), normalize(value)) for hid, value in names
                           if normalize(value)})
        return cls(generation, headings, subheadings, patterns)

    def _explicit_match_scores(self, texts):
        """Skor kecocokan eksplisit per heading tanpa memaksa token ambigu.

        Prioritas:
          3 = nama/alias frasa lengkap (termasuk variasi bentuk kata terbatas)
          2 = frasa tindakan parsial yang spesifik, mis. 'pembuatan KITAS'
          1 = istilah teknis unik, mis. 'SKIM' atau 'Affidavit'
        """
        normalized_texts = [normalize(value) for value in texts or [] if normalize(value)]
        scores = {}
        matched_lengths = {}

        for hid, target in self.patterns:
            phrase_hit = any(_contains_equivalent(query, target)
                             for query in normalized_texts)
            partial_length = 0
            action_entity_hit = False
            if not phrase_hit:
                partial_length = max(
                    (_partial_action_phrase_length(query, target)
                     for query in normalized_texts),
                    default=0,
                )
                action_entity_hit = any(
                    _contains_action_entity_pair(query, target)
                    for query in normalized_texts
                )

            if phrase_hit:
                token_count = len(target.split())
                score = (3, token_count, len(target))
                matched_length = len(target)
            elif partial_length:
                score = (2, partial_length, partial_length)
                matched_length = partial_length
            elif action_entity_hit:
                score = (2, 2, len(target))
                matched_length = 2
            else:
                continue

            hid = str(hid)
            if score > scores.get(hid, (0, 0, 0)):
                scores[hid] = score
                matched_lengths[hid] = matched_length

        # Fallback istilah satu kata hanya aktif bila token itu unik di seluruh
        # katalog heading. Ini membuat 'SKIM' dan 'Affidavit' dikenali, tetapi
        # tidak membiarkan 'KITAS' memilih heading pembuatan secara sembarang.
        for query in normalized_texts:
            # Jangan membuang seluruh fallback hanya karena query mengandung
            # CJK. Istilah Latin seperti Affidavit, SKIM, atau akronim layanan
            # tetap perlu dievaluasi pada pertanyaan campuran CJK + Latin.
            for token in re.findall(r"[a-z0-9]{3,}", query.casefold()):
                canonical = _canonical_token(token)
                if len(canonical) < 3 or canonical in _GENERIC_EXPLICIT_TOKENS:
                    continue
                owners = self._token_heading_ids.get(canonical, set())
                if len(owners) != 1:
                    continue
                hid = next(iter(owners))
                score = (1, 1, len(canonical))
                if score > scores.get(hid, (0, 0, 0)):
                    scores[hid] = score
                    matched_lengths[hid] = len(canonical)

        return scores, matched_lengths

    def find_all_explicit(self, texts):
        """Semua heading yang disebut eksplisit; dipakai untuk multi-entity/hybrid.

        Tidak mengubah kontrak pemanggil: seluruh entity yang benar-benar eksplisit
        tetap dikembalikan. Istilah ambigu yang hanya cocok sebagai akronim umum
        (mis. KITAS) tidak dihitung sebagai entity tunggal.
        """
        scores, lengths = self._explicit_match_scores(texts)
        if not scores:
            return [], 0
        ordered = sorted(scores, key=lambda hid: (tuple(-part for part in scores[hid]), hid))
        longest = max(lengths.values(), default=0)
        return ordered, longest

    def find_explicit(self, texts):
        """Heading paling spesifik; kandidat seri tetap dikembalikan bersama."""
        scores, lengths = self._explicit_match_scores(texts)
        if not scores:
            return [], 0
        best_score = max(scores.values())
        selected = sorted(hid for hid, score in scores.items() if score == best_score)
        longest = max((lengths.get(hid, 0) for hid in selected), default=0)
        return selected, longest


# ============================================================
# CONTEXT UNDERSTANDING (tanpa state per pertanyaan: aman multi-thread)
# ============================================================

class ContextUnderstanding:

    def __init__(self):
        self._catalog = None
        self._lock = threading.Lock()

    def catalog(self) -> Catalog:
        try:
            generation = get_active_generation()
        except Exception:
            if self._catalog is not None:
                return self._catalog
            raise

        if self._catalog is None or self._catalog.generation != generation:
            with self._lock:
                if self._catalog is None or self._catalog.generation != generation:
                    self._catalog = Catalog.load(generation)
        return self._catalog

    # ---------------------------------------------------- follow-up
    @staticmethod
    def is_contextual_followup(question: str, has_previous: bool = True) -> bool:
        """
        Lanjutan dari topik sebelumnya. Kata rujukan seperti "itu"/"it" hanya
        dihitung pada kalimat pendek, supaya "paspor yang hilang itu bisa
        diganti?" atau "...if it expires" tidak dianggap lanjutan.
        """
        query = normalize(question)
        if not has_previous or not query:
            return False

        if any(_contains(query, normalize(p)) for p in STRONG_FOLLOWUPS):
            return True
        if query in {normalize(p) for p in SHORT_FOLLOWUPS}:
            return True

        tokens = query.split()
        if re.match(r"^(apa|apakah) itu\b", query):
            return False
        if len(tokens) <= MAX_REFERENCE_TOKENS and REFERENCE_TOKENS & set(tokens):
            return True
        return len(query) <= 12 and any(r in query for r in REFERENCE_CJK)

    # ---------------------------------------------------- ranking
    @staticmethod
    def _ranks(items, key="heading_id"):
        """{id: posisi terbaik} dari daftar yang sudah terurut (terbaik dulu)."""
        ranks = {}
        for position, item in enumerate(items or [], start=1):
            value = item.get(key)
            if value:
                ranks.setdefault(str(value), position)
        return ranks

    @staticmethod
    def _best_scores(items, key="heading_id"):
        scores = {}
        for item in items or []:
            value, score = item.get(key), item.get("score")
            if value and score is not None:
                scores[str(value)] = max(scores.get(str(value), score), score)
        return scores

    @staticmethod
    def _channel(items, key="heading_id"):
        """
        {id: (peringkat terbaik, kedekatan 0..1)}. Kedekatan = skor relatif
        terhadap rentang skor di kanal itu (min-max), sehingga kandidat
        "ikut-ikutan" di peringkat bawah tidak menyaingi kandidat yang
        benar-benar menonjol. Tanpa ambang skor tetap.
        """
        scores = [i.get("score") for i in items or [] if i.get("score") is not None]
        lo, hi = (min(scores), max(scores)) if scores else (0.0, 0.0)
        out = {}
        for position, item in enumerate(items or [], start=1):
            value = item.get(key)
            if not value or str(value) in out:
                continue
            score = item.get("score")
            closeness = 1.0 if (score is None or hi - lo < 1e-6) else (score - lo) / (hi - lo)
            out[str(value)] = (position, closeness)
        return out

    def rank_headings(self, heading_results, alias_results, subheading_results,
                      chunk_results, explicit_ids):
        """RRF berbobot: tiap heading mendapat satu suara terbaik per kanal."""
        channels = {
            "heading": self._channel(heading_results),
            "alias": self._channel(alias_results),
            "subheading": self._channel(subheading_results),
            "chunk": self._channel(chunk_results),
            "explicit": {hid: (1, 1.0) for hid in explicit_ids},
        }
        cosine = {}
        for items in (heading_results, alias_results, subheading_results,
                      chunk_results):
            for hid, score in self._best_scores(items).items():
                cosine[hid] = max(cosine.get(hid, score), score)

        ranked = []
        for hid in {h for votes in channels.values() for h in votes}:
            votes = {c: v[hid] for c, v in channels.items() if hid in v}
            weighted = sum(
                (EXPLICIT_WEIGHT if c == "explicit" else 1.0)
                * (0.5 + 0.5 * closeness) / (RRF_K + rank)
                for c, (rank, closeness) in votes.items()
            )
            ranks = {c: rank for c, (rank, _) in votes.items()}
            ranked.append({
                "heading_id": hid,
                "score": weighted,
                "rrf_score": weighted,
                "channel_ranks": ranks,
                "sources": sorted(ranks),
                "source_count": len(ranks),
                "best_cosine": cosine.get(hid),
            })

        ranked.sort(key=lambda r: (-r["rrf_score"], -r["source_count"],
                                   -(r["best_cosine"] or 0.0), r["heading_id"]))
        return ranked

    @staticmethod
    def _matched_subheading_facets(subheading, requested_facets, facet_markers):
        """Cocokkan facet pertanyaan dengan nama subheading tanpa mengubah skor RRF."""
        normalized_subheading = normalize(subheading)
        if not normalized_subheading:
            return []

        matched = []
        for facet in requested_facets or []:
            markers = (facet_markers or {}).get(facet, (facet,))
            for marker in markers:
                normalized_marker = normalize(marker)
                if normalized_marker and _contains(normalized_subheading, normalized_marker):
                    matched.append(facet)
                    break
        return matched

    def rank_subheadings(self, heading_id, subheading_results, alias_results,
                         chunk_results, catalog, requested_facets=None,
                         facet_subheading_markers=None):
        """Rank subheading dengan RRF, tetapi dahulukan struktur SOP yang cocok
        dengan facet yang secara eksplisit diminta.

        Selain kandidat hasil semantic search, semua subheading di dalam heading
        terpilih diperiksa dari katalog. Ini memungkinkan subheading prosedur atau
        persyaratan ditemukan walaupun tidak masuk Top-K semantic subheading.
        """
        evidence = {}

        def feed(channel, items):
            for position, item in enumerate(items or [], start=1):
                sid = item.get("subheading_id")
                if not sid or str(item.get("heading_id")) != str(heading_id):
                    continue
                slot = evidence.setdefault(
                    str(sid), {"ranks": {}, "cosine": None, "item": item}
                )
                slot["ranks"].setdefault(channel, position)
                score = item.get("score")
                if score is not None and (slot["cosine"] is None
                                          or score > slot["cosine"]):
                    slot["cosine"] = score

        feed("subheading", subheading_results)
        feed("alias", alias_results)
        feed("chunk", chunk_results)

        # Tambahkan kandidat struktural yang cocok dengan facet, sekalipun tidak
        # ditemukan oleh Top-K semantic. _assemble() nantinya mengambil seluruh
        # chunk pada subheading terpilih dan menghitung cosine terhadap query.
        requested_facets = list(dict.fromkeys(requested_facets or []))
        if requested_facets:
            for sid, info in (getattr(catalog, "subheadings", {}) or {}).items():
                if str(info.get("heading_id")) != str(heading_id):
                    continue
                name = str(info.get("name") or "")
                matches = self._matched_subheading_facets(
                    name, requested_facets, facet_subheading_markers
                )
                if not matches:
                    continue
                evidence.setdefault(str(sid), {
                    "ranks": {}, "cosine": None,
                    "item": {"subheading": name, "heading_id": str(heading_id)},
                })

        candidates = []
        for sid, slot in evidence.items():
            info = catalog.subheading(sid)
            name = (slot["item"].get("subheading")
                    or (info["name"] if info else None))
            matched_facets = self._matched_subheading_facets(
                name, requested_facets, facet_subheading_markers
            )
            candidates.append({
                "subheading_id": sid,
                "subheading": name,
                "rrf_score": sum(1.0 / (RRF_K + r) for r in slot["ranks"].values()),
                "channel_ranks": slot["ranks"],
                "channel_count": len(slot["ranks"]),
                "score": slot["cosine"],
                "matched_facets": matched_facets,
                "facet_match": bool(matched_facets),
                "match_type": "facet_subheading" if matched_facets else "rrf",
            })

        # Facet cocok menjadi prioritas struktural; di antara kandidat yang
        # sama-sama cocok, RRF dan ranking chunk tetap menjadi tie-breaker.
        candidates.sort(key=lambda c: (
            -len(c["matched_facets"]),
            -c["rrf_score"],
            c["channel_ranks"].get("chunk", 99),
            c["channel_ranks"].get("subheading", 99),
            c["subheading_id"],
        ))
        return candidates

    # ---------------------------------------------------- analisis
    def analyze(
        self,
        question,
        previous_heading=None,
        previous_heading_id=None,
        normalized_question=None,
        query_embedding=None,
        heading_results=None,
        alias_results=None,
        subheading_results=None,
        chunk_results=None,
        scoped_chunks: Optional[Callable[[str], list]] = None,
        language_info=None,  # diabaikan; bahasa dikenali LLM
        requested_facets=None,
        facet_subheading_markers=None,
    ):
        catalog = self.catalog()
        normalized_question = (
            normalized_question if normalized_question is not None
            else normalize_query(question)
        )
        texts = [t for t in dict.fromkeys(
            (normalize(question), normalize(normalized_question))) if t]

        previous_id = (
            str(previous_heading_id)
            if previous_heading_id and str(previous_heading_id) in catalog.headings
            else catalog.heading_id(previous_heading)
        )

        explicit_ids, _ = catalog.find_explicit(texts)
        is_followup = bool(
            previous_id and not explicit_ids and any(
                self.is_contextual_followup(t, True) for t in texts)
        )

        ranked = self.rank_headings(
            heading_results, alias_results, subheading_results,
            chunk_results, explicit_ids,
        )
        top = ranked[0] if ranked else None
        by_id = {r["heading_id"]: r for r in ranked}

        if is_followup:
            selected_id, reason = previous_id, "follow_up_context"
        elif explicit_ids:
            # Nama layanan yang disebut langsung menang atas kebetulan
            # peringkat; bila ada beberapa yang sama panjang, pilih yang
            # peringkatnya terbaik.
            selected_id = next(r["heading_id"] for r in ranked
                               if r["heading_id"] in explicit_ids)
            reason = "explicit_heading"
        elif top:
            selected_id, reason = top["heading_id"], "rrf_retrieval"
        else:
            selected_id, reason = None, "no_heading_candidates"

        # Relevan bila lanjutan, disebut langsung, atau beberapa kanal
        # sama-sama menempatkan heading ini di peringkat atas.
        selected = by_id.get(selected_id)
        # Pada katalog kecil, "peringkat 3" tidak berarti apa-apa; batasi
        # menjadi sepertiga jumlah heading.
        agree_rank = min(AGREE_RANK, max(1, len(catalog.headings) // 3))
        agreeing = sum(
            1 for r in (selected or {}).get("channel_ranks", {}).values()
            if r <= agree_rank
        )
        domain_relevant = bool(selected_id) and (
            is_followup
            or selected_id in explicit_ids
            or agreeing >= AGREE_CHANNELS
        )

        subheading_candidates, scoped = [], []
        if domain_relevant:
            if callable(scoped_chunks):
                scoped = scoped_chunks(selected_id) or []
            subheading_candidates = self.rank_subheadings(
                selected_id, subheading_results, alias_results, scoped, catalog,
                requested_facets=requested_facets,
                facet_subheading_markers=facet_subheading_markers,
            )
        best = subheading_candidates[0] if subheading_candidates else None

        heading = catalog.heading_name(selected_id) or (
            previous_heading if selected_id and selected_id == previous_id else None
        )

        candidates = [
            {**r, "heading": catalog.heading_name(r["heading_id"])} for r in ranked
        ]

        return {
            "question": question,
            "normalized_question": normalized_question,

            "heading": heading,
            "heading_id": selected_id,

            "detected_heading": (
                catalog.heading_name(top["heading_id"]) if top else None),
            "detected_score": top["rrf_score"] if top else None,
            "explicit_heading": (
                catalog.heading_name(explicit_ids[0])
                if len(explicit_ids) == 1 else None),
            "ambiguous_candidates": (
                [catalog.heading_name(h) for h in explicit_ids]
                if len(explicit_ids) > 1 else []),

            "previous_heading": previous_heading,
            "previous_heading_id": previous_id,
            "is_followup": is_followup,

            "domain_relevant": domain_relevant,
            "resolution_reason": reason,
            "agreeing_channels": agreeing,

            "headings": [c["heading"] for c in candidates if c["heading"]],
            "heading_result": {
                "found": bool(candidates),
                "status": "found" if candidates else "not_found",
                "results": candidates,
                "top3": candidates[:3],
            },

            "subheading": best["subheading"] if best else None,
            "subheading_id": best["subheading_id"] if best else None,
            "subheading_score": best["score"] if best else None,
            "subheading_match_type": (
                best.get("match_type") if best and best.get("facet_match")
                else ("rrf_" + "+".join(sorted(best["channel_ranks"]))
                      if best else None)),
            "selected_subheading_facets": best.get("matched_facets", []) if best else [],
            "requested_facets": list(dict.fromkeys(requested_facets or [])),
            "subheading_candidates": subheading_candidates[:8],

            "query_embedding": query_embedding,
            "anchored_topic": None,
        }
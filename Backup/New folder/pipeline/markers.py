"""Daftar kata penanda (marker) per bahasa: pertanyaan daftar/lintas layanan, biaya, facet (biaya/persyaratan/prosedur/durasi/lokasi), dan stopword."""

GLOBAL_LIST_MARKERS = (
    "apa saja", "sebutkan", "daftar", "seluruh", "semua", "masing masing",
    "all", "list", "every", "which services", "what services",
    "有哪些", "全部", "所有", "すべて", "一覧", "どんなサービス",
    "利用できるサービス", "サービス一覧", "какие услуги",
    "какие иммиграционные услуги", "все услуги",
)

GLOBAL_CROSS_MARKERS = (
    "semua layanan", "seluruh layanan", "layanan apa saja", "apa saja layanan",
    "layanan lain", "layanan lainnya", "layanan yang berkaitan",
    "layanan terkait", "berbagai layanan", "selain", "antar layanan",
    "di berbagai layanan", "all services",
    "other services", "across services", "compare", "bandingkan",
    "perbedaan antara", "dibandingkan", "哪些服务", "他のサービス",
)

# Konektor yang menunjukkan bahwa dua nama layanan yang disebut dalam query
# memang sedang dibahas bersama. "atau/or" sengaja tidak dimasukkan karena
# sering dipakai untuk membandingkan dua istilah di dalam SATU layanan.
MULTI_ENTITY_CONNECTORS = (
    "dan", "serta", "maupun", "beserta", "bersama", "and", "as well as",
    "along with", "together with", "与", "和", "及", "以及", "及び",
    "ならびに", "と", "и", "а также",
)

# Frasa perbandingan lintas entitas dalam bahasa-bahasa dataset.
MULTI_ENTITY_COMPARE_MARKERS = (
    "perbedaan antara", "perbedaan", "bandingkan", "dibandingkan",
    "compare", "compare between", "difference between", "differences between",
    "versus", "vs", "antara", "比较", "区别", "差异", "对比",
    "違い", "比較", "сравнить", "сравнение", "разница между", "отличие между",
)

# Permintaan lintas layanan yang tidak selalu menyebutkan dua nama layanan.
GLOBAL_BROAD_CROSS_MARKERS = (
    "semua layanan", "seluruh layanan", "layanan apa saja", "apa saja layanan",
    "layanan lain", "layanan lainnya", "layanan yang berkaitan", "layanan terkait",
    "berbagai layanan", "antar layanan", "di berbagai layanan", "all services",
    "other services", "across services", "related services", "which other services",
    "哪些服务", "他のサービス", "какие другие услуги", "другие услуги",
    "связанные услуги",
)

# Intent yang secara khusus meminta katalog layanan. Untuk intent ini, global
# scan tetap dilakukan, tetapi hasilnya diringkas menjadi perwakilan tiap
# heading layanan, bukan potongan SOP umum yang kebetulan mirip secara semantik.
GLOBAL_SERVICE_LIST_MARKERS = (
    "layanan yang tersedia", "layanan apa saja", "apa saja layanan",
    "jenis layanan", "daftar layanan", "daftar pelayanan",
    "jenis pelayanan", "pelayanan apa saja", "layanan di kantor imigrasi",
    "layanan kantor imigrasi", "service available", "available services",
    "services available", "services offered", "what services",
    "list of services", "types of services", "哪些服务", "提供哪些服务",
    "利用できるサービス", "どんなサービス", "какие услуги доступны",
    "список услуг", "какие иммиграционные услуги", "иммиграционные услуги",
    "какие услуги", "どんなサービス", "利用できるサービス",
    "サービス一覧", "入国管理局のサービス", "移民局提供的服务",
)

# Nama heading ini merupakan kelompok FAQ tambahan, bukan satu jenis layanan.
# Isinya masih dapat dicari oleh global retrieval biasa; hanya dikeluarkan dari
# jawaban yang secara eksplisit meminta katalog layanan.
SERVICE_LIST_EXCLUDED_HEADING_MARKERS = (
    "informasi tambahan",
)

SERVICE_LIST_GROUP_HEADING_MARKERS = ("layanan", "service", "services")

SERVICE_OVERVIEW_SUBHEADING_MARKERS = (
    "pengertian", "definisi", "apa itu", "what is", "definition", "meaning",
    "untuk apa", "fungsi", "jenis layanan", "jenis visa", "jenis splp",
    "produk pelayanan", "deskripsi layanan", "service description",
    "maksud", "penjelasan",
)

SERVICE_LIST_GENERIC_SUBHEADING_MARKERS = (
    "jaminan keamanan", "jaminan keselamatan", "jaminan pelayanan",
    "jumlah pelaksana", "kompetensi pelaksana", "pengawasan internal",
    "penanganan pengaduan", "sarana dan prasarana", "dasar hukum",
    "jangka waktu pelayanan", "biaya", "tarif", "persyaratan",
    "sistem mekanisme dan prosedur",
)

DOMAIN_MARKERS = (
    "layanan", "imigrasi", "keimigrasian", "visa", "paspor", "izin tinggal",
    "voa", "kitas", "kitap", "pnbp", "immigration", "passport", "visa",
    "stay permit", "residence permit", "签证", "护照", "居留", "ビザ",
    "パスポート", "在留", "入国管理", "виза", "паспорт",
    "вид на жительство", "иммиграция", "иммиграционные услуги",
    "移民", "移民局",
)

COST_MARKERS = (
    "biaya", "biayanya", "tarif", "tarifnya", "harga", "harganya",
    "pembayaran", "pnbp", "ongkos",
    "fee", "cost", "price", "charge", "payment", "料金", "費用",
    "费用", "价格", "стоимость", "цена", "оплата",
)

# Marker untuk mengenali aspek yang BENAR-BENAR diminta pengguna.
# Hindari kata "proses" sebagai marker prosedur karena frasa seperti
# "berapa lama proses ..." menanyakan durasi, bukan langkah/prosedur.
FACET_QUERY_MARKERS = {
    "biaya": (
        "biaya", "biayanya", "tarif", "tarifnya", "harga", "harganya",
        "pnbp", "pembayaran", "ongkos",
        "fee", "fees", "cost", "price", "charge", "payment",
        "料金", "費用", "费用", "价格", "стоимость", "цена", "оплата",
    ),
    "persyaratan": (
        "syarat", "syaratnya", "persyaratan", "persyaratannya",
        "persyaratan dokumen", "masa berlaku paspor", "minimal masa berlaku paspor",
        "passport validity", "minimum passport validity", "validity of passport",
        "passport valid for", "旅券の有効期間", "パスポートの有効期間",
        "срок действия паспорта",
        "dokumen apa saja", "dokumen yang diperlukan", "dokumen wajib",
        "berkas yang diperlukan", "requirement", "requirements",
        "required documents", "what documents", "documents needed",
        "what do i need", "材料", "必要書類", "需要什么材料",
        "需要哪些材料", "требования", "какие документы",
    ),
    "prosedur": (
        "prosedur", "prosedurnya", "alur", "langkah", "langkah langkah", "tahapan",
        "bagaimana cara", "cara", "cara mengajukan", "cara membuat",
        "cara memperpanjang", "bagaimana mengurus", "how to", "how do i",
        "how can i", "how can i apply", "steps", "procedure",
        "application procedure", "how is the process",
        "siapa yang menandatangani", "penandatangan", "ditandatangani",
        "persetujuan", "pejabat yang menyetujui", "siapa yang memproses",
        "diteruskan kepada", "diserahkan kepada", "dikembalikan kepada",
        "who signs", "signed by", "signatory", "approving officer",
        "approval authority", "forwarded to", "returned to",
        "手続", "办理流程", "署名", "署名者", "承認", "担当官",
        "как подать", "порядок оформления", "подписывает", "подпись", "утверждение",
    ),
    "durasi": (
        "durasi", "berapa lama", "lama", "jangka waktu", "waktu", "waktunya",
        "waktu penyelesaian", "waktu proses", "berapa hari",
        "masa berlaku izin tinggal", "masa berlaku visa", "izin tinggal berlaku",
        "visa berlaku", "how long", "when", "processing time", "duration",
        "time required", "validity of stay permit", "visa validity period",
        "多久", "多长时间", "办理时间", "什么时候", "どのくらい", "いつ", "期間",
        "срок", "сколько времени", "когда",
    ),
    "lokasi": (
        "lokasi", "alamat", "tempat", "di mana", "dimana", "where",
        "location", "address", "地点", "場所", "адрес", "где",
    ),
}

# Marker evidence dalam isi chunk. Dibuat lebih ketat daripada query markers:
# kata generik seperti "dokumen" atau "waktu" tidak cukup untuk menyatakan
# bahwa sebuah chunk menjawab facet tertentu.
FACET_SUBHEADING_MARKERS = {
    "biaya": ("biaya", "tarif", "pnbp", "fee", "cost", "price", "料金", "費用", "费用", "стоимость"),
    "persyaratan": ("persyaratan", "syarat", "requirements", "required documents", "必要書類", "требования"),
    "prosedur": ("prosedur", "mekanisme", "alur", "procedure", "application steps", "手続", "办理流程", "процедур"),
    "durasi": ("jangka waktu", "durasi", "waktu penyelesaian", "processing time", "duration", "期間", "срок"),
    "lokasi": ("lokasi", "alamat", "tempat", "where to apply", "location", "address", "場所", "адрес"),
}

FACET_CONTENT_MARKERS = {
    "biaya": (
        "biaya", "tarif", "pnbp", "rp.", "rupiah", "idr", "fee", "cost",
        "price", "payment", "料金", "費用", "费用", "стоимость",
    ),
    "persyaratan": (
        "persyaratan", "syarat dokumen", "dokumen wajib", "dokumen yang harus",
        "wajib melampirkan", "harus melampirkan", "harus menyertakan",
        "requirements", "required documents", "must submit", "must provide",
        "必要書類", "требования",
    ),
    "prosedur": (
        "prosedur", "tahap", "langkah", "alur", "mengajukan permohonan",
        "permohonan diajukan", "petugas melakukan", "procedure", "steps",
        "application process", "手続", "办理流程", "процедур",
    ),
    "durasi": (
        "jangka waktu", "waktu penyelesaian", "membutuhkan waktu",
        "memerlukan waktu", "hari kerja", "hari kalender", "lama penyelesaian",
        "processing time", "duration", "business days", "calendar days",
        "需要多久", "期間", "срок",
    ),
    "lokasi": (
        "beralamat", "berlokasi", "alamat kantor", "lokasi pengajuan",
        "kantor imigrasi yang", "where to apply", "located at", "address",
        "場所", "адрес",
    ),
}

GENERIC_HEADING_MARKERS = ("layanan keimigrasian bagi", "informasi tambahan")

_QUERY_STOPWORDS = frozenset(
    "apa yang dan di ke dari untuk dengan dalam pada adalah itu ini atau berapa kapan siapa bagaimana "
    "saja menurut sop dimaksud apakah dapat harus bisa oleh akan sudah telah ada tidak kepada serta "
    "the of is are a an to in for what how when which who does do can must should with and or by "
    "from on at as be it its this that per sop".split()
)

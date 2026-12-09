from retrival.retrieval_pipeline import RetrievalPipeline

pipeline = RetrievalPipeline()

QUESTIONS = [
    "Berapa lama proses perpanjangan KITAS?",
    "Apa persyaratan perpanjangan KITAS?",
    "Bagaimana cara membuat KITAS baru?",
    "Apa itu SKIM?",
    "Berapa lama proses pembuatan Affidavit?",

    # Pengujian fitur pencarian menyeluruh
    "Apa saja layanan yang tersedia di kantor imigrasi?",

    # Pengujian multi-entity
    "Bandingkan SKIM dan Affidavit",

    # Pengujian hybrid
    "Apa persyaratan dan biaya perpanjangan KITAS?",
]


for number, question in enumerate(QUESTIONS, 1):
    print("\n" + "=" * 90)
    print(f"TEST {number}: {question}")
    print("=" * 90)

    result = pipeline.retrieve(question=question)
    context = result.get("context") or {}

    print("Status          :", result.get("status"))
    print("Query Scope     :", result.get("query_scope"))
    print("Found           :", result.get("found"))
    print("Domain Relevant :", result.get("domain_relevant"))

    print("\n--- HEADING RESOLUTION ---")
    print("Selected Heading :", context.get("heading"))
    print("Detected Heading :", context.get("detected_heading"))
    print("Resolution Reason:", context.get("resolution_reason"))
    print("Selected Subheading:", context.get("subheading"))

    print("\n--- SELECTED HEADINGS ---")
    for heading in context.get("selected_headings") or []:
        print("-", heading)

    print("\n--- RETRIEVED CONTEXTS ---")

    chunks = result.get("relevant_chunks") or []

    print("Total Context:", len(chunks))

    for i, chunk in enumerate(chunks[:10], 1):
        print(f"\nContext {i}")
        print("Heading    :", chunk.get("heading"))
        print("Subheading :", chunk.get("subheading"))
        print("Score      :", chunk.get("score"))
        print("Page       :", chunk.get("page_start"))
        print("Content    :", (chunk.get("content") or "")[:500])

    print("\n--- END TEST ---")
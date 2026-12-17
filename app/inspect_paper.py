from document_loader import load_pdf

pdf_path = "data/papers/federated_learning.pdf"
pages = load_pdf(pdf_path)

terms = [
    "feature extractor",
    "computation-limited",
    "local updates",
    "FES scheme",
    "insufficient computation",
    "classifier parameters",
]

for term in terms:
    print(f"\n{'=' * 60}")
    print(f"SEARCH TERM: {term}")
    print("=" * 60)

    found = False

    for page in pages:
        text = page["text"]
        position = text.lower().find(term.lower())

        if position != -1:
            start = max(0, position - 350)
            end = min(len(text), position + 900)

            print(f"\nPage {page['page']}:")
            print(text[start:end].replace("\n", " "))
            found = True

    if not found:
        print("No exact match found.")
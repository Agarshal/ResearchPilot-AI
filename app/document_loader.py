from pathlib import Path
import fitz


def load_pdf(pdf_path: str) -> list[dict]:
    """Extract text from each PDF page, preserving page numbers."""
    path = Path(pdf_path)

    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {path}")

    documents = []

    with fitz.open(path) as pdf:
        for page_number, page in enumerate(pdf, start=1):
            text = page.get_text("text").strip()

            if text:
                documents.append({
                    "source": path.name,
                    "page": page_number,
                    "text": text,
                })

    return documents


def chunk_documents(
    documents: list[dict],
    chunk_size: int = 1200,
    overlap: int = 200,
) -> list[dict]:
    """Split page text into overlapping character-based chunks."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and < chunk_size")

    chunks = []

    for document in documents:
        text = document["text"]
        start = 0

        while start < len(text):
            end = min(start + chunk_size, len(text))
            chunk_text = text[start:end].strip()

            if chunk_text:
                chunks.append({
                    "source": document["source"],
                    "page": document["page"],
                    "text": chunk_text,
                })

            if end == len(text):
                break

            start = end - overlap

    return chunks


if __name__ == "__main__":
    pdf_path = Path("data/papers/federated_learning.pdf")

    pages = load_pdf(str(pdf_path))
    chunks = chunk_documents(pages)

    print(f"Pages with extracted text: {len(pages)}")
    print(f"Chunks created: {len(chunks)}")

    if chunks:
        print("\nFirst chunk metadata:")
        print("Source:", chunks[0]["source"])
        print("Page:", chunks[0]["page"])
        print("\nFirst 500 characters:\n")
        print(chunks[0]["text"][:500])
    else:
        print("No text extracted. This may be a scanned PDF.")

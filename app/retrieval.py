
from pathlib import Path
import re

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

try:
    from .document_loader import load_pdf, chunk_documents
except ImportError:
    from document_loader import load_pdf, chunk_documents


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
PDF_PATH = Path("data/papers/federated_learning.pdf")

MIN_SEMANTIC_SCORE = 0.30
MIN_KEYWORD_SCORE = 0.35

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being",
    "but", "by", "can", "could", "did", "do", "does", "for",
    "from", "give", "how", "i", "in", "into", "is", "it", "its",
    "me", "of", "on", "or", "our", "please", "show", "tell",
    "that", "the", "their", "them", "there", "these", "they",
    "this", "to", "us", "was", "we", "what", "when", "where",
    "which", "who", "why", "will", "with", "would", "you", "your",
}


def build_search_index():
    """Load the PDF and build a normalized FAISS search index."""
    print("Loading PDF...")

    project_root = Path(__file__).resolve().parent.parent
    pdf_path = project_root / PDF_PATH

    pages = load_pdf(str(pdf_path))
    chunks = chunk_documents(pages)

    if not chunks:
        raise ValueError(f"No text chunks extracted from {pdf_path}")

    print(f"Loaded {len(chunks)} chunks.")
    print("Loading embedding model...")

    model = SentenceTransformer(MODEL_NAME)
    texts = [chunk["text"] for chunk in chunks]

    print("Generating embeddings...")
    embeddings = model.encode(
        texts,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=True,
    )
    embeddings = np.asarray(embeddings, dtype=np.float32)

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    print("Search index built successfully.")
    return model, index, chunks


def tokenize(text):
    """Extract meaningful terms from text."""
    words = re.findall(
        r"\b[a-z0-9]+(?:-[a-z0-9]+)*\b",
        text.lower(),
    )
    return [
        word for word in words
        if word not in STOPWORDS and len(word) > 1
    ]


def keyword_score(query, text):
    """Calculate meaningful query-term overlap."""
    query_terms = set(tokenize(query))
    passage_terms = set(tokenize(text))

    if not query_terms:
        return 0.0

    return len(query_terms & passage_terms) / len(query_terms)


def search(
    query,
    model,
    index,
    chunks,
    top_k=5,
    candidate_k=25,
):
    """Retrieve relevant passages using semantic and keyword ranking."""
    if not isinstance(query, str) or not query.strip() or not chunks:
        return []

    query = query.strip()
    query_lower = query.lower()

    if not tokenize(query):
        return []

    query_embedding = model.encode(
        [query],
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    query_embedding = np.asarray(query_embedding, dtype=np.float32)

    candidate_k = min(max(int(candidate_k), 1), len(chunks))

    semantic_scores, semantic_indices = index.search(
        query_embedding,
        candidate_k,
    )

    semantic_map = {}
    semantic_rank = {}

    for rank, (score, idx) in enumerate(
        zip(semantic_scores[0], semantic_indices[0]),
        start=1,
    ):
        idx = int(idx)
        if idx >= 0:
            semantic_map[idx] = float(score)
            semantic_rank[idx] = rank

    keyword_scores = {
        i: keyword_score(query, chunk["text"])
        for i, chunk in enumerate(chunks)
    }

    keyword_ranked = sorted(
        keyword_scores,
        key=keyword_scores.get,
        reverse=True,
    )

    keyword_rank = {
        idx: rank
        for rank, idx in enumerate(keyword_ranked, start=1)
        if keyword_scores[idx] > 0
    }

    candidate_indices = set(semantic_map)
    candidate_indices.update(
        idx for idx, score in keyword_scores.items()
        if score > 0
    )

    fes_related = any(
        term in query_lower
        for term in (
            "fes",
            "feature extractor",
            "feature-extractor",
            "classifier",
            "computing-limited",
        )
    )

    partial_related = any(
        phrase in query_lower
        for phrase in (
            "partial work",
            "partial-work",
            "partial work scheme",
            "different from fes",
            "compare fes",
            "fes and partial",
        )
    )

    ranked = []

    for idx in candidate_indices:
        chunk = chunks[idx]
        text_lower = chunk["text"].lower()

        semantic = semantic_map.get(idx, 0.0)
        keyword = keyword_scores[idx]

        # A passage needs a reasonable semantic score or strong
        # meaningful keyword overlap to qualify as relevant.
        relevant = (
            semantic >= MIN_SEMANTIC_SCORE
            or keyword >= MIN_KEYWORD_SCORE
        )

        if not relevant:
            continue

        rank_score = 0.0

        # Reciprocal Rank Fusion.
        if idx in semantic_rank:
            rank_score += 1.0 / (60 + semantic_rank[idx])

        if idx in keyword_rank:
            rank_score += 1.0 / (60 + keyword_rank[idx])

        rank_score += 0.10 * keyword

        # FES passages explain updating the classifier while keeping
        # the feature extractor parameters fixed.
        fes_phrase_match = fes_related and any(
            phrase in text_lower
            for phrase in (
                "feature extractor sharing",
                "computing-limited devices",
                "only update the classifier",
                "update only the classifier",
                "fix parameters for the feature extractor",
                "parameters for the first two convolutional layers",
            )
        )

        if fes_phrase_match:
            rank_score += 0.04

        # Partial-work passages explain reducing the amount of
        # local training according to device computing capability.
        partial_phrase_match = partial_related and any(
            phrase in text_lower
            for phrase in (
                "partial work scheme",
                "partial-work scheme",
                "partial works scheme",
                "reduced amount of local updates",
                "reduced amount of local model updates",
                "depending on their computing capability",
                "fewer rounds of local model updates",
            )
        )

        if partial_phrase_match:
            rank_score += 0.08

        # Page 11 directly compares FES with partial work.
        if partial_related and chunk["page"] == 11 and any(
            phrase in text_lower
            for phrase in (
                "partial work scheme",
                "partial works scheme",
                "faster convergence",
                "converged accuracy",
            )
        ):
            rank_score += 0.10

        ranked.append({
            "idx": idx,
            "rank_score": rank_score,
            "semantic_score": semantic,
            "keyword_score": keyword,
        })

    ranked.sort(
        key=lambda item: item["rank_score"],
        reverse=True,
    )

    results = []

    for item in ranked[:max(int(top_k), 1)]:
        chunk = chunks[item["idx"]]

        results.append({
            "score": float(item["semantic_score"]),
            "semantic_score": float(item["semantic_score"]),
            "keyword_score": float(item["keyword_score"]),
            "rank_score": float(item["rank_score"]),
            "source": chunk["source"],
            "page": chunk["page"],
            "text": chunk["text"],
        })

    return results


if __name__ == "__main__":
    model, index, chunks = build_search_index()

    while True:
        query = input(
            "\nAsk about your research paper (or type 'exit'): "
        ).strip()

        if query.lower() == "exit":
            break

        if not query:
            continue

        results = search(model=model, index=index, chunks=chunks, query=query)

        print("\n--- Filtered hybrid retrieval results ---")

        if not results:
            print("No sufficiently relevant passages found.")
            continue

        for i, result in enumerate(results, start=1):
            print(
                f"\n{i}. Semantic: {result['semantic_score']:.3f} | "
                f"Keyword: {result['keyword_score']:.3f} | "
                f"Rank: {result['rank_score']:.4f}"
            )
            print(
                f"Source: {result['source']} | "
                f"Page: {result['page']}"
            )
            print(result["text"][:1000])

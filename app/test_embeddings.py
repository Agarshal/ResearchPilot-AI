from sentence_transformers import SentenceTransformer

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

sentences = [
    "Federated learning trains models across multiple clients.",
    "Distributed machine learning can keep training data local.",
    "Cricket is played with a bat and ball."
]

embeddings = model.encode(sentences, normalize_embeddings=True)

print("Embedding shape:", embeddings.shape)
print("Similarity (related sentences):",
      float(embeddings[0] @ embeddings[1]))
print("Similarity (unrelated sentences):",
      float(embeddings[0] @ embeddings[2]))
print("Model device:", model.device)

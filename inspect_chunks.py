
from app.retrieval import build_search_index

model, index, chunks = build_search_index()

print("\n--- RELEVANT PAGE CHUNKS ---")

for chunk in chunks:
    if chunk["page"] in (3, 7, 10, 11):
        print(f"\nPAGE {chunk['page']}")
        print(chunk["text"][:1800])
        print("-" * 60)

"""
Step 3: Generate Embeddings  -> sentence-transformers (all-MiniLM-L6-v2), runs locally, free
Step 4: Store in Vector DB   -> FAISS
"""
from typing import List, Tuple
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer


class VectorStore:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        # Loads once; reused for both indexing and querying so vectors are comparable.
        self.model = SentenceTransformer(model_name)
        self.index = None
        self.chunks: List[str] = []

    def build_index(self, chunks: List[str]) -> None:
        """Embed all chunks and load them into a FAISS index."""
        self.chunks = chunks
        embeddings = self.model.encode(chunks, convert_to_numpy=True, show_progress_bar=False)

        # Normalize so inner product == cosine similarity
        faiss.normalize_L2(embeddings)

        dim = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)  # IP = inner product (cosine after normalization)
        self.index.add(embeddings)

    def search(self, query: str, top_k: int = 3) -> List[Tuple[str, float]]:
        """
        Step 5: Retrieval
        Embed the query the same way, then find the top_k most similar chunks.
        """
        if self.index is None:
            raise RuntimeError("Index not built yet. Call build_index() first.")

        query_vec = self.model.encode([query], convert_to_numpy=True)
        faiss.normalize_L2(query_vec)

        scores, indices = self.index.search(query_vec, top_k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx != -1:
                results.append((self.chunks[idx], float(score)))
        return results


if __name__ == "__main__":
    from loader import load_document
    from chunker import chunk_text

    text = load_document("data/company_policy.txt")
    chunks = chunk_text(text)

    store = VectorStore()
    store.build_index(chunks)

    results = store.search("How many leaves are allowed?", top_k=3)
    for chunk, score in results:
        print(f"\nScore: {score:.4f}")
        print(chunk[:200])

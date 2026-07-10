"""
Mini RAG Q&A System — CLI entry point.

Pipeline:
  1. Load document       (loader.py)
  2. Chunk text           (chunker.py)
  3+4. Embed + store      (vector_store.py)
  5. Retrieve top-k       (vector_store.py)
  6. Generate answer      (generator.py)

Usage:
    python main.py --file data/company_policy.txt
"""
import argparse
from loader import load_document
from chunker import chunk_text
from vector_store import VectorStore
from generator import generate_answer


def build_pipeline(file_path: str) -> VectorStore:
    print(f"[1/4] Loading document: {file_path}")
    text = load_document(file_path)

    print("[2/4] Chunking text...")
    chunks = chunk_text(text, chunk_size=300, overlap=50)
    print(f"      -> {len(chunks)} chunks created")

    print("[3/4] Generating embeddings + building FAISS index...")
    store = VectorStore()
    store.build_index(chunks)
    print("      -> Index ready")

    return store


def main():
    parser = argparse.ArgumentParser(description="Mini RAG Q&A System")
    parser.add_argument("--file", default="data/company_policy.txt", help="Path to TXT/PDF document")
    parser.add_argument("--top_k", type=int, default=3, help="Number of chunks to retrieve")
    args = parser.parse_args()

    store = build_pipeline(args.file)

    print("\n[4/4] Ready! Ask questions about the document. Type 'exit' to quit.\n")
    while True:
        query = input("Your question: ").strip()
        if query.lower() in ("exit", "quit"):
            print("Goodbye!")
            break
        if not query:
            continue

        results = store.search(query, top_k=args.top_k)
        answer = generate_answer(query, results)

        print(f"\nAnswer: {answer}")
        print("\n(Top matching chunks used as context:)")
        for i, (chunk, score) in enumerate(results, 1):
            print(f"  [{i}] score={score:.3f} | {chunk[:100]}...")
        print()


if __name__ == "__main__":
    main()

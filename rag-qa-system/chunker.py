"""
Step 2: Text Chunking
Splits the loaded document into overlapping word-based chunks (200-500 words).
Overlap prevents context from being cut off mid-idea between chunks.
"""
from typing import List


def chunk_text(text: str, chunk_size: int = 300, overlap: int = 50) -> List[str]:
    """
    Split text into chunks of `chunk_size` words with `overlap` words
    shared between consecutive chunks.
    """
    words = text.split()
    chunks = []

    start = 0
    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])
        if chunk.strip():
            chunks.append(chunk)
        start += chunk_size - overlap  # slide window forward, keeping overlap

    return chunks


if __name__ == "__main__":
    from loader import load_document

    text = load_document("data/company_policy.txt")
    chunks = chunk_text(text)
    print(f"Created {len(chunks)} chunks")
    for i, c in enumerate(chunks):
        print(f"\n--- Chunk {i} ({len(c.split())} words) ---")
        print(c[:150], "...")

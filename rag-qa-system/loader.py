"""
Step 1: Document Loading
Loads text content from a TXT or PDF file.
"""
import os
from pypdf import PdfReader


def load_document(file_path: str) -> str:
    """Load raw text from a .txt or .pdf file."""
    ext = os.path.splitext(file_path)[1].lower()

    if ext == ".txt":
        with open(file_path, "r", encoding="utf-8") as f:
            return f.read()

    elif ext == ".pdf":
        reader = PdfReader(file_path)
        # extract_text() can return None/"" for pages with no text layer
        # (e.g. scanned images), so skip those instead of crashing.
        pages = [page.extract_text() or "" for page in reader.pages]
        text = "\n".join(p for p in pages if p.strip())
        if not text.strip():
            raise ValueError(
                f"No extractable text found in {file_path}. "
                "It may be a scanned/image-only PDF, which needs OCR first."
            )
        return text

    else:
        raise ValueError(f"Unsupported file type: {ext}. Use .txt or .pdf")


if __name__ == "__main__":
    # quick manual test
    text = load_document("data/company_policy.txt")
    print(f"Loaded {len(text)} characters")
    print(text[:300])

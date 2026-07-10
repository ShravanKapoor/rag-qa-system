"""
Step 6: Answer Generation
Sends the retrieved chunks + user query to an LLM (Groq's Llama models, free tier)
and asks it to answer ONLY from the given context — no hallucination.

If no GROQ_API_KEY is set, falls back to a simple extractive answer so the
pipeline still runs end-to-end without any API key (useful for a quick demo).
"""
import os
from typing import List, Tuple


PROMPT_TEMPLATE = """You are a helpful assistant that answers questions using ONLY the context below.
If the answer is not present in the context, say "I couldn't find that in the document."
Do not use outside knowledge. Do not make anything up.

Context:
{context}

Question: {question}

Answer:"""


def generate_answer(query: str, retrieved_chunks: List[Tuple[str, float]]) -> str:
    context = "\n\n".join(chunk for chunk, _score in retrieved_chunks)
    api_key = os.environ.get("GROQ_API_KEY")

    if not api_key:
        return _fallback_answer(retrieved_chunks)

    from groq import Groq

    client = Groq(api_key=api_key)
    prompt = PROMPT_TEMPLATE.format(context=context, question=query)

    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
        max_tokens=300,
    )
    return response.choices[0].message.content.strip()


def _fallback_answer(retrieved_chunks: List[Tuple[str, float]]) -> str:
    """No API key available — just surface the single most relevant chunk."""
    if not retrieved_chunks:
        return "I couldn't find that in the document."
    best_chunk, _ = retrieved_chunks[0]
    return f"[No GROQ_API_KEY set — showing best-matching chunk instead of an LLM-generated answer]\n\n{best_chunk}"


if __name__ == "__main__":
    from loader import load_document
    from chunker import chunk_text
    from vector_store import VectorStore

    text = load_document("data/company_policy.txt")
    chunks = chunk_text(text)

    store = VectorStore()
    store.build_index(chunks)

    query = "How many leaves are allowed?"
    results = store.search(query, top_k=3)
    answer = generate_answer(query, results)
    print(answer)

# Mini RAG Q&A System

A small Retrieval-Augmented Generation (RAG) pipeline that answers questions
about a document using only that document's content (no hallucination).

## How it works (the 6-step pipeline)

```
document.txt/.pdf
      │
      ▼
[1] loader.py       → reads raw text from the file
      │
      ▼
[2] chunker.py       → splits text into ~300-word overlapping chunks
      │
      ▼
[3] vector_store.py  → embeds each chunk (sentence-transformers, local model)
      │
      ▼
[4] vector_store.py  → stores embeddings in a FAISS index (cosine similarity)
      │
      ▼
[5] vector_store.py  → embeds the user's query, retrieves top-3 similar chunks
      │
      ▼
[6] generator.py     → sends chunks + question to Llama 3.1 (via Groq) with a
                        strict prompt: "answer ONLY from this context"
      │
      ▼
   Answer
```

### Why these choices
- **sentence-transformers (`all-MiniLM-L6-v2`)** — runs locally, free, no API
  key needed just to embed text. Fast enough for small documents.
- **FAISS** — industry-standard local vector store, no external DB to set up.
- **Groq (Llama 3.1 8B)** — free tier, very fast inference, good for a demo.
  If no `GROQ_API_KEY` is set, the app falls back to just returning the
  best-matching chunk directly, so it still runs end-to-end without any key.
- **Chunking with overlap** — 300-word chunks with 50-word overlap so an
  answer that spans a chunk boundary doesn't get cut in half.
- **Strict prompt** — explicitly tells the LLM not to use outside knowledge,
  which is what satisfies the "no hallucination" requirement.

## Setup (VS Code)

1. **Clone / open the folder in VS Code**

2. **Create a virtual environment** (recommended)
   ```bash
   python -m venv venv
   ```
   Activate it:
   - Windows: `venv\Scripts\activate`
   - Mac/Linux: `source venv/bin/activate`

   In VS Code, also select this venv as your Python interpreter:
   `Ctrl+Shift+P` → "Python: Select Interpreter" → pick the `venv` one.

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **(Optional) Add a Groq API key for real LLM-generated answers**
   - Get a free key at https://console.groq.com
   - Set it as an environment variable:
     - Windows (PowerShell): `$env:GROQ_API_KEY="your_key_here"`
     - Mac/Linux: `export GROQ_API_KEY="your_key_here"`
   - Without a key, the app still works but just returns the most relevant
     chunk instead of a generated answer.

5. **Run it**
   ```bash
   python main.py --file data/company_policy.txt
   ```
   Then type questions at the prompt, e.g. `How many leaves are allowed?`

6. **Try your own document**
   ```bash
   python main.py --file path/to/your_document.pdf
   ```

## Project structure
```
rag-qa-system/
├── data/
│   └── company_policy.txt     # sample document
├── loader.py                  # Step 1: load TXT/PDF
├── chunker.py                 # Step 2: chunk text
├── vector_store.py             # Steps 3-5: embed, store, retrieve
├── generator.py                # Step 6: generate answer via LLM
├── main.py                    # CLI entry point, wires everything together
├── test_queries.txt           # sample Q&A pairs for testing
├── requirements.txt
└── README.md
```

## How to explain this in an interview

1. **"Walk me through the pipeline"** → point at the diagram above, name each
   file, explain retrieval is a *similarity search over vector embeddings*,
   not a keyword search.
2. **"Why chunking?"** → LLMs have context limits, and smaller, focused
   chunks give more precise retrieval than embedding the whole document as
   one vector.
3. **"Why cosine similarity / normalized vectors?"** → it measures the angle
   between vectors (semantic direction), not magnitude, so it's a better
   proxy for "how similar in meaning" than raw distance.
4. **"How do you prevent hallucination?"** → the prompt in `generator.py`
   restricts the model to the retrieved context only, and instructs it to
   say "I couldn't find that" if the context doesn't contain the answer.
5. **"What would you change for production?"** → mention swapping FAISS for
   a managed vector DB (Qdrant/Pinecone) for persistence and scale — you can
   speak to this directly from your Sensation Software Solutions internship
   experience with Qdrant-based RAG pipelines.

## Notes
- This was scaffolded quickly with AI assistance (Claude) as a learning/demo
  exercise — be upfront about that if asked, and focus on being able to
  explain *why* each design choice was made, which matters more in an
  interview than who typed the first draft.

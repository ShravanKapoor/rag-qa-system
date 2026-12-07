<div align="center">

# 🔎 Mini RAG Q&A System

**Ask questions about your own document and get answers grounded only in that document — no made-up facts.**

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![Sentence-Transformers](https://img.shields.io/badge/Sentence--Transformers-FF6F00?style=flat-square)
![FAISS](https://img.shields.io/badge/FAISS-0467DF?style=flat-square&logo=meta&logoColor=white)
![Groq](https://img.shields.io/badge/Groq-Llama_3.1-F55036?style=flat-square)

</div>

A retrieval-augmented generation (RAG) pipeline built from scratch — no LangChain — so every step
is visible: loading, chunking, embedding, vector search and grounded generation. Each step is its
own small Python file you can run and inspect on its own.

## ✨ What it does

- Loads a **.txt or .pdf** document
- Splits it into **overlapping chunks** (300 words, 50-word overlap) so ideas aren't cut in half
- Embeds chunks **locally** with `all-MiniLM-L6-v2` (free, no API key) and indexes them in **FAISS**
- Retrieves the **top-k most similar chunks** (cosine similarity) for each question
- Asks **Llama 3.1 (via Groq)** to answer **only from those chunks** — if the answer isn't there, it says *"I couldn't find that in the document."*
- Shows the **source chunks and similarity scores** under every answer, so you can check it
- **Works without any API key**: it falls back to showing the best-matching chunk

## 🧠 How it works

```mermaid
flowchart LR
    A["📄 Document<br/>.txt / .pdf"] --> B["✂️ Chunk<br/>300 words, 50 overlap"]
    B --> C["🔢 Embed<br/>all-MiniLM-L6-v2"]
    C --> D[("FAISS index")]
    Q["❓ Question"] --> E["🔢 Embed question"]
    E --> D
    D -- "top-k chunks" --> F["🤖 Llama 3.1 (Groq)<br/>answer ONLY from context"]
    F --> G["✅ Answer + sources"]
```

| Step | File | What happens |
|---|---|---|
| 1. Load | `loader.py` | Reads text from a `.txt` or `.pdf` (via `pypdf`) |
| 2. Chunk | `chunker.py` | Sliding window of 300 words with 50 words of overlap |
| 3–4. Embed + store | `vector_store.py` | Normalised embeddings in a FAISS inner-product index (= cosine similarity) |
| 5. Retrieve | `vector_store.py` | Embeds the question the same way and returns the top-k chunks with scores |
| 6. Generate | `generator.py` | Strict "answer only from the context" prompt, temperature 0.2 |
| CLI | `main.py` | Builds the pipeline once, then answers questions in a loop |

## 🚀 Run it

**Needs:** Python 3.10+

```bash
git clone https://github.com/ShravanKapoor/rag-qa-system.git
cd rag-qa-system/rag-qa-system

python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt

# optional — for LLM-written answers (free key at console.groq.com)
export GROQ_API_KEY=your_key      # Windows PowerShell: $env:GROQ_API_KEY="your_key"

python main.py --file data/company_policy.txt --top_k 3
```

Use your own document with `--file path/to/your.pdf`. Type `exit` to quit.

### What a session looks like

```text
Your question: What is the notice period for interns?

Answer: <answer written from the document>

(Top matching chunks used as context:)
  [1] score=0.xxx | <first 100 characters of the chunk>...
  [2] score=0.xxx | ...
  [3] score=0.xxx | ...
```

> 💡 Replace this block with a real run (or a screenshot) — it shows reviewers the system working.

## 🧪 Testing the answers

`test_queries.txt` lists 8 questions about the sample HR policy with their **expected answers**,
including one whose answer is *not* in the document — to check that the system says so instead of
inventing one. Run them through `main.py` and compare.

## 🛣️ Next steps

- [ ] Automatic evaluation: score retrieval hit-rate and answer correctness against `test_queries.txt`
- [ ] Sentence-aware chunking instead of fixed word windows
- [ ] Save the FAISS index to disk so large documents aren't re-embedded on every run
- [ ] A small Streamlit UI with file upload

## 👤 Author

**Shravan Kapoor** — [Portfolio](https://portfolio-shravankapoor1-5863.vercel.app) · [LinkedIn](https://www.linkedin.com/in/shravan-kapoor-b2b78a273/)

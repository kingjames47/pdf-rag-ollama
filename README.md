# PDF RAG Chatbot

A fully local Retrieval-Augmented Generation (RAG) system for querying PDF documents. Built with Streamlit, Ollama, and ChromaDB — no cloud, no API keys, completely private.

---

## Architecture

```
PDFs  ──►  pdfplumber  ──►  Chunker  ──►  ChromaDB (vector store)
                                               │
                                     cosine similarity search
                                               │
User Query ─────────────────────────►  Top-K Chunks
                                               │
                               Multi-turn history + context
                                               │
                                         Ollama LLM (streaming)
                                               │
                                        Streamed Answer
```

| Component | Role |
|---|---|
| `pdfplumber` | Extract text from PDFs |
| Word-based chunker | Split text into overlapping chunks |
| `ChromaDB` | Persistent vector store with idempotent upsert |
| `nomic-embed-text` | Ollama embeddings (auto-fallback to sentence-transformers) |
| Ollama LLM | Generate grounded answers from retrieved context |
| `Streamlit` | Interactive streaming web UI |

---

## Prerequisites

- Python 3.10+
- [Ollama](https://ollama.com/download) installed and running

---

## Quick Start

**1. Install Ollama**

```bash
# macOS / Linux
curl -fsSL https://ollama.com/install.sh | sh

# Windows: download from https://ollama.com/download
```

**2. Pull models**

```bash
# Chat model (pick one)
ollama pull llama3.2
ollama pull mistral
ollama pull gemma2

# Embedding model (optional but recommended)
ollama pull nomic-embed-text
```

**3. Start Ollama**

```bash
ollama serve
```

**4. Clone and install dependencies**

```bash
git clone <your-repo>
cd pdf_rag_chatbot

pip install -r requirements.txt
```

**5. Run the app**

```bash
streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

---

## Project Structure

```
pdf_rag_chatbot/
├── app.py                  # Streamlit UI and main logic
├── requirements.txt        # Python dependencies
├── README.md
├── .streamlit/
│   └── config.toml         # Streamlit theme config
├── data/
│   ├── .gitkeep            # Keeps the data/ folder in version control
│   └── chroma_db/          # Persistent vector database (auto-created at runtime)
└── utils/
    ├── __init__.py
    ├── config.py           # Central configuration
    ├── pdf_processor.py    # PDF extraction and text chunking
    ├── vector_store.py     # ChromaDB wrapper with idempotent upsert
    └── ollama_client.py    # Ollama HTTP API client (blocking + streaming)
```

---

## Configuration

All defaults are in `utils/config.py`:

| Setting | Default | Description |
|---|---|---|
| `chunk_size` | 200 | Words per chunk |
| `chunk_overlap` | 50 | Overlap words between chunks |
| `top_k` | 5 | Chunks retrieved per query |
| `temperature` | 0.1 | LLM sampling temperature |
| `embedding_model` | `nomic-embed-text` | Ollama embedding model |
| `ollama_base_url` | `http://localhost:11434` | Ollama server address |

`chunk_size`, `chunk_overlap`, `top_k`, and `temperature` can also be adjusted live from the Streamlit sidebar.

---

## What Was Fixed

| Issue | Fix |
|---|---|
| Slider labels hidden by CSS | Labels now visible (`label_visibility="visible"`) |
| `stream_generate()` was dead code | Streaming now used in the chat response loop |
| Duplicate indexing on re-upload | SHA-256 file hash check + deterministic chunk IDs + `upsert()` |
| Chunk settings didn't warn about stale index | Sidebar warns when chunk size/overlap changed after indexing |
| No multi-turn memory | Last 5 turns of conversation history passed to the LLM |
| `data/` folder missing from git | `data/.gitkeep` added |
| Unpinned `torch` in requirements | `torch>=2.0.0,<3.0.0` added |

---

## How It Works

**PDF Ingestion**
`pdfplumber` extracts text from each page and normalizes whitespace. Each uploaded file is hashed (SHA-256) to prevent duplicate indexing.

**Chunking**
Text is split into overlapping word-based chunks (default: 200 words, 50-word overlap). Overlap preserves sentence continuity across chunk boundaries.

**Embedding and Indexing**
Each chunk is embedded and stored in ChromaDB using a deterministic ID. Re-indexing the same file is always safe — `upsert()` silently skips existing chunks. If `nomic-embed-text` is available via Ollama, it is used. Otherwise ChromaDB falls back to `sentence-transformers/all-MiniLM-L6-v2`.

**Retrieval**
At query time, the query is embedded and ChromaDB performs a cosine similarity search. The top-K most similar chunks are returned with similarity scores.

**Generation (Streaming)**
Retrieved chunks plus the last 5 conversation turns are injected into a prompt sent to the selected Ollama model. Tokens stream back in real-time:

```
System: Answer ONLY based on the provided context...
User:   [Previous conversation turns]
        Question: <query>
        Context: [Chunk 1]...[Chunk K]
        Answer:
```

---

## Tips

- Best models for RAG: `llama3.2`, `mistral`, `phi3`, `gemma2`
- Upload multiple PDFs — they are all searched together
- Increase Top-K for broader context; decrease for precision
- Keep temperature between 0.0 and 0.2 for factual answers
- ChromaDB data persists across restarts in `data/chroma_db/`
- Use **Clear All** in the sidebar to reset the vector store

---

## Troubleshooting

| Problem | Fix |
|---|---|
| "Ollama not running" | Run `ollama serve` in a terminal |
| No models listed | Pull a model: `ollama pull llama3.2` |
| Slow responses | Use a smaller model like `phi3` or `gemma2:2b` |
| Poor answer quality | Increase Top-K or adjust chunk size |
| ChromaDB errors | Delete `data/chroma_db/` and re-index |
| Answers ignore previous questions | Ensure fewer than 5 prior turns; older history is trimmed |

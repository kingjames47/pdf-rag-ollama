"""
vector_store.py
---------------
Wraps ChromaDB for document storage and similarity search.

Embedding priority:
  1. Ollama's nomic-embed-text (if available)
  2. ChromaDB's built-in sentence-transformer embeddings (fallback)

Duplicate protection:
  Chunk IDs are deterministic (doc_name + chunk_index hash) so re-indexing
  the same file is a no-op — ChromaDB upsert silently skips existing IDs.
"""

import hashlib
from typing import List, Dict, Optional

import chromadb
from chromadb.config import Settings
import requests

from utils.config import APP_CONFIG


def _ollama_embed(texts: List[str], model: str = "nomic-embed-text") -> Optional[List[List[float]]]:
    """
    Call Ollama's /api/embed endpoint to get embeddings.
    Returns None if the model is not available or the call fails.
    """
    try:
        resp = requests.post(
            f"{APP_CONFIG['ollama_base_url']}/api/embed",
            json={"model": model, "input": texts},
            timeout=60,
        )
        if resp.status_code == 200:
            return resp.json().get("embeddings")
    except Exception:
        pass
    return None


class OllamaEmbeddingFunction:
    """Custom ChromaDB-compatible embedding function backed by Ollama."""

    def __init__(self, model: str = "nomic-embed-text"):
        self.model = model
        self._available = self._check_available()

    def _check_available(self) -> bool:
        try:
            resp = requests.get(f"{APP_CONFIG['ollama_base_url']}/api/tags", timeout=5)
            if resp.status_code == 200:
                models = [m["name"].split(":")[0] for m in resp.json().get("models", [])]
                return self.model in models
        except Exception:
            pass
        return False

    def __call__(self, input: List[str]) -> List[List[float]]:  # noqa: A002
        if self._available:
            result = _ollama_embed(input, self.model)
            if result:
                return result
        raise RuntimeError("Ollama embed not available — using ChromaDB default embeddings.")


def _stable_chunk_id(doc_name: str, chunk_index: int, word_start: int) -> str:
    """
    Deterministic chunk ID derived from document name + position.
    Identical content re-indexed = same ID → ChromaDB upsert is a no-op.
    """
    raw = f"{doc_name}::{chunk_index}::{word_start}"
    return hashlib.sha256(raw.encode()).hexdigest()[:32]


class VectorStore:
    """
    Manages a persistent ChromaDB collection for PDF chunks.

    Uses upsert() instead of add() so re-indexing the same document
    is always safe and idempotent.
    """

    def __init__(self):
        self.client = chromadb.PersistentClient(
            path=APP_CONFIG["chroma_db_path"],
            settings=Settings(anonymized_telemetry=False),
        )

        ollama_ef = OllamaEmbeddingFunction(model=APP_CONFIG["embedding_model"])

        if ollama_ef._available:
            print(f"Using Ollama embeddings: {APP_CONFIG['embedding_model']}")
            self.collection = self.client.get_or_create_collection(
                name=APP_CONFIG["collection_name"],
                embedding_function=ollama_ef,
                metadata={"hnsw:space": "cosine"},
            )
            self._using_ollama_embed = True
        else:
            print("nomic-embed-text not found — using default ChromaDB embeddings.")
            print("   To use Ollama embeddings: ollama pull nomic-embed-text")
            self.collection = self.client.get_or_create_collection(
                name=APP_CONFIG["collection_name"],
                metadata={"hnsw:space": "cosine"},
            )
            self._using_ollama_embed = False

    def add_documents(self, chunks: List[Dict], doc_name: str) -> None:
        """
        Upsert a list of chunk dicts into the ChromaDB collection.
        IDs are deterministic — re-uploading the same file is safe and idempotent.
        """
        if not chunks:
            return

        ids = [
            _stable_chunk_id(c["doc_name"], c["chunk_index"], c["word_start"])
            for c in chunks
        ]
        documents = [c["text"] for c in chunks]
        metadatas = [
            {
                "doc_name":    c["doc_name"],
                "chunk_index": c["chunk_index"],
                "word_start":  c["word_start"],
                "word_count":  c["word_count"],
            }
            for c in chunks
        ]

        # upsert = insert or update; skips true duplicates silently
        self.collection.upsert(ids=ids, documents=documents, metadatas=metadatas)

    def search(self, query: str, top_k: int = 5) -> List[Dict]:
        """
        Retrieve the top-k most similar chunks for a query.

        Returns a list of dicts: {text, doc_name, score, chunk_index}
        Similarity is computed as 1 - (cosine_distance / 2), range [0, 1].
        """
        count = self.collection.count()
        if count == 0:
            return []

        k = min(top_k, count)
        results = self.collection.query(
            query_texts=[query],
            n_results=k,
            include=["documents", "metadatas", "distances"],
        )

        output = []
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            similarity = 1 - (dist / 2)
            output.append({
                "text":        doc,
                "doc_name":    meta.get("doc_name", "unknown"),
                "chunk_index": meta.get("chunk_index", 0),
                "score":       round(similarity, 4),
            })

        return output

    def delete_collection(self) -> None:
        """Drop and recreate the collection (full reset)."""
        self.client.delete_collection(APP_CONFIG["collection_name"])

    def get_doc_count(self) -> int:
        return self.collection.count()

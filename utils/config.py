APP_CONFIG = {
    "chunk_size": 200,       # words per chunk
    "chunk_overlap": 50,     # overlapping words between chunks
    "top_k": 5,              # number of chunks to retrieve
    "temperature": 0.1,      # LLM temperature
    "chroma_db_path": "./data/chroma_db",
    "collection_name": "pdf_rag_collection",
    "ollama_base_url": "http://localhost:11434",
    "embedding_model": "nomic-embed-text",   # used if available
}

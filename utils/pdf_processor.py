"""
pdf_processor.py
----------------
Handles PDF text extraction and text chunking with overlap.
"""

import re
from typing import List, Dict
import pdfplumber


def extract_text_from_pdf(file) -> str:
    """
    Extract all text from an uploaded PDF file object (Streamlit UploadedFile
    or any file-like object).

    Returns a single string with all page text joined by newlines.
    """
    full_text = []
    with pdfplumber.open(file) as pdf:
        for page in pdf.pages:
            text = page.extract_text()
            if text:
                full_text.append(text.strip())
    return "\n".join(full_text)


def clean_text(text: str) -> str:
    """Remove excessive whitespace and normalize the text."""
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()


def chunk_text(
    text: str,
    doc_name: str,
    chunk_size: int = 200,
    overlap: int = 50,
) -> List[Dict]:
    """
    Split text into overlapping word-based chunks.

    Args:
        text:       Raw extracted text.
        doc_name:   Source document name (stored as metadata).
        chunk_size: Target number of words per chunk.
        overlap:    Number of words shared between consecutive chunks.

    Returns:
        List of dicts: {text, doc_name, chunk_index, word_start}
    """
    text = clean_text(text)
    words = text.split()

    if not words:
        return []

    chunks = []
    step = max(1, chunk_size - overlap)
    i = 0

    while i < len(words):
        chunk_words = words[i : i + chunk_size]
        chunk_text_str = " ".join(chunk_words)

        # Skip near-empty chunks (e.g. from whitespace-heavy pages)
        if len(chunk_words) >= 10:
            chunks.append({
                "text": chunk_text_str,
                "doc_name": doc_name,
                "chunk_index": len(chunks),
                "word_start": i,
                "word_count": len(chunk_words),
            })

        i += step

    return chunks

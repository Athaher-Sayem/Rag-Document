"""Shared pytest fixtures: synthetic PDFs and an isolated Chroma directory."""
from __future__ import annotations

import math
import re
import sys
import zlib
from pathlib import Path

import pymupdf as fitz
import pytest
from langchain_core.embeddings import Embeddings

# Ensure the project root is importable regardless of invocation directory.
sys.path.insert(0, str(Path(__file__).resolve().parent))


@pytest.fixture
def sample_pdf(tmp_path: Path) -> Path:
    """A 3-page PDF with a large heading and topical body text per page."""
    path = tmp_path / "sample.pdf"
    pages = [
        ("Attention", "The attention mechanism computes weighted sums of value vectors. " * 10),
        ("Transformers", "Transformers stack attention layers with feedforward networks. " * 10),
        ("Scaling", "Scaling laws describe loss as a function of compute data and parameters. " * 10),
    ]
    doc = fitz.open()
    for heading, body in pages:
        page = doc.new_page()
        page.insert_text((72, 72), heading, fontsize=18)
        # insert_textbox wraps within the rectangle so all text stays on-page.
        page.insert_textbox(fitz.Rect(72, 110, 520, 720), body, fontsize=12)
    doc.save(str(path))
    doc.close()
    return path


@pytest.fixture
def long_page_pdf(tmp_path: Path) -> Path:
    """A single page of long, wrapping text that must split with overlap."""
    path = tmp_path / "long.pdf"
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), "LongPage", fontsize=18)
    words = " ".join(f"word{i}" for i in range(240))
    page.insert_textbox(fitz.Rect(72, 110, 520, 720), words, fontsize=12)
    doc.save(str(path))
    doc.close()
    return path


class WordEmbeddings(Embeddings):
    """Counts words, so texts that share words are similar. Needs no key."""

    def embed_query(self, text: str) -> list[float]:
        vector = [0.0] * 256
        for word in re.findall(r"\w+", text.lower()):
            vector[zlib.crc32(word.encode()) % 256] += 1.0
        length = math.hypot(*vector) or 1.0
        return [value / length for value in vector]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(text) for text in texts]


@pytest.fixture
def isolated_chroma(tmp_path: Path, monkeypatch):
    """A new, empty library in a temporary folder, with embeddings that need no key."""
    from app.config import get_settings
    from app.rag import vectordb

    settings = get_settings()
    monkeypatch.setattr(settings, "chroma_dir", str(tmp_path / "chroma"))
    monkeypatch.setattr(settings, "upload_dir", str(tmp_path / "uploads"))
    monkeypatch.setattr(vectordb, "get_embedding_function", WordEmbeddings)
    vectordb.get_vectorstore.cache_clear()
    yield
    vectordb.get_vectorstore.cache_clear()

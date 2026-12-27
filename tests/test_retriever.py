"""Retrieval behavior: source scoping and page diversity.

Runs with the word-counting embeddings from conftest.py, so no key is needed.
"""
from __future__ import annotations

import pytest

from app.rag.chunker import chunk_documents
from app.rag.loader import load_pdf
from app.rag.retriever import retrieve
from app.rag.vectordb import add_documents


@pytest.fixture
def indexed(sample_pdf, isolated_chroma):
    add_documents(chunk_documents(load_pdf(sample_pdf)))
    return sample_pdf


def test_retrieve_returns_tagged_chunks(indexed):
    chunks = retrieve("attention mechanism", source="sample.pdf")
    assert chunks
    for chunk in chunks:
        assert chunk.metadata["source"] == "sample.pdf"
        assert isinstance(chunk.metadata["page"], int)


def test_source_filter_excludes_other_documents(indexed):
    other = chunk_documents(load_pdf(indexed))
    for chunk in other:
        chunk.metadata["source"] = "other.pdf"
    add_documents(other)
    assert {c.metadata["source"] for c in retrieve("transformers", k=20)} == {"sample.pdf", "other.pdf"}
    chunks = retrieve("transformers", source="sample.pdf")
    assert chunks and all(c.metadata["source"] == "sample.pdf" for c in chunks)


def test_mmr_returns_multiple_pages_for_broad_query(indexed):
    chunks = retrieve("attention and transformers and scaling", source="sample.pdf")
    pages = {c.metadata["page"] for c in chunks}
    assert len(pages) >= 2, "MMR should surface chunks from multiple pages"


def test_the_best_match_comes_first(indexed):
    assert retrieve("scaling laws loss compute")[0].metadata["page"] == 3

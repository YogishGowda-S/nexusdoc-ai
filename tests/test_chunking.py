"""Tests for overlapping text chunking and metadata preservation."""

from __future__ import annotations

import pytest

from modules.document_processor import PageContent, ProcessedDocument
from modules.text_chunker import chunk_document, chunk_documents, split_text_with_overlap


def test_split_text_with_overlap_creates_overlapping_segments() -> None:
    sentences = [f"Sentence number {i} provides measurable factual context." for i in range(1, 30)]
    text = " ".join(sentences)

    chunks = split_text_with_overlap(text, chunk_size=260, chunk_overlap=60)
    assert len(chunks) > 2
    assert all(len(c) <= 260 for c in chunks)

    # Verify consecutive chunks share overlapping words
    for prev_chunk, next_chunk in zip(chunks, chunks[1:]):
        prev_tail_words = set(prev_chunk.split()[-8:])
        next_head_words = set(next_chunk.split()[:12])
        assert len(prev_tail_words & next_head_words) >= 1


def test_split_text_validates_parameters() -> None:
    with pytest.raises(ValueError):
        split_text_with_overlap("hello", chunk_size=0, chunk_overlap=0)
    with pytest.raises(ValueError):
        split_text_with_overlap("hello", chunk_size=100, chunk_overlap=100)


def test_chunk_document_preserves_doc_name_and_page_number() -> None:
    doc = ProcessedDocument(
        doc_id="abc123",
        name="annual_review.pdf",
        file_type="PDF",
        size_bytes=1024,
        pages=[
            PageContent(doc_name="annual_review.pdf", page_number=1, text="First page content. " * 25),
            PageContent(doc_name="annual_review.pdf", page_number=2, text="Second page content. " * 25),
        ],
        total_pages=2,
        word_count=150,
        char_count=1000,
    )

    chunks = chunk_document(doc, chunk_size=200, chunk_overlap=40)
    assert len(chunks) >= 4
    assert all(c.doc_name == "annual_review.pdf" for c in chunks)
    assert any(c.page_number == 1 for c in chunks)
    assert any(c.page_number == 2 for c in chunks)
    assert chunks[0].citation_label == "annual_review.pdf (Page 1)"


def test_chunk_documents_aggregates_multiple_docs() -> None:
    d1 = ProcessedDocument(
        doc_id="d1",
        name="doc1.txt",
        file_type="TXT",
        size_bytes=50,
        pages=[PageContent(doc_name="doc1.txt", page_number=None, text="Alpha document text.")],
        total_pages=1,
        word_count=3,
        char_count=20,
    )
    d2 = ProcessedDocument(
        doc_id="d2",
        name="doc2.txt",
        file_type="TXT",
        size_bytes=50,
        pages=[PageContent(doc_name="doc2.txt", page_number=None, text="Beta document text.")],
        total_pages=1,
        word_count=3,
        char_count=19,
    )

    chunks = chunk_documents([d1, d2], chunk_size=500, chunk_overlap=50)
    assert len(chunks) == 2
    assert chunks[0].citation_label == "doc1.txt (Page N/A)"
    assert chunks[1].doc_name == "doc2.txt"

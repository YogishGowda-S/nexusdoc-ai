"""Tests for PDF, DOCX, TXT extraction and edge-case handling."""

from __future__ import annotations

import io
from pathlib import Path

import pymupdf
import pytest
from docx import Document as DocxDocument

from modules.document_processor import (
    MAX_FILE_SIZE_BYTES,
    extract_document,
    sample_document_within_budget,
)


def _make_pdf_bytes(pages: list[str]) -> bytes:
    doc = pymupdf.open()
    for content in pages:
        page = doc.new_page()
        if content:
            page.insert_text((50, 60), content, fontsize=11)
    data = doc.tobytes()
    doc.close()
    return data


def _make_docx_bytes(paragraphs: list[str], with_page_break: bool = False) -> bytes:
    doc = DocxDocument()
    for idx, p in enumerate(paragraphs):
        if with_page_break and idx == 1:
            doc.add_page_break()
        doc.add_paragraph(p)
    table = doc.add_table(rows=2, cols=2)
    table.rows[0].cells[0].text = "Metric"
    table.rows[0].cells[1].text = "Value"
    table.rows[1].cells[0].text = "Latency"
    table.rows[1].cells[1].text = "42ms"
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def test_extract_pdf_preserves_pages_and_stats() -> None:
    pdf_bytes = _make_pdf_bytes(["Alpha page one text.", "Beta page two text."])
    doc = extract_document("report.pdf", pdf_bytes)

    assert doc.name == "report.pdf"
    assert doc.file_type == "PDF"
    assert doc.total_pages == 2
    assert len(doc.pages) == 2
    assert doc.pages[0].page_number == 1
    assert "Alpha page one" in doc.pages[0].text
    assert doc.pages[1].page_number == 2
    assert "Beta page two" in doc.pages[1].text
    assert doc.word_count >= 8
    assert doc.warnings == []


def test_extract_scanned_pdf_warns_gracefully() -> None:
    # Blank/image-only PDF pages have 0 extractable characters
    pdf_bytes = _make_pdf_bytes(["", ""])
    doc = extract_document("scanned.pdf", pdf_bytes)

    assert doc.total_pages == 2
    assert doc.has_text is False
    assert any("scanned image" in w.lower() or "no extractable text" in w.lower() for w in doc.warnings)


def test_extract_docx_with_tables_and_page_breaks() -> None:
    docx_bytes = _make_docx_bytes(
        ["First section policy overview.", "Second section compliance rules."],
        with_page_break=True,
    )
    doc = extract_document("policy.docx", docx_bytes)

    assert doc.file_type == "DOCX"
    assert doc.total_pages == 2
    assert doc.pages[0].page_number == 1
    assert doc.pages[1].page_number == 2
    assert "Latency | 42ms" in doc.full_text


def test_extract_txt_utf8_and_empty_file() -> None:
    txt_bytes = "Solar forecasting improves grid stability.\nWind curtailment drops.".encode("utf-8")
    doc = extract_document("notes.txt", txt_bytes)

    assert doc.file_type == "TXT"
    assert doc.total_pages == 1
    assert doc.pages[0].page_number is None
    assert "Solar forecasting" in doc.full_text

    empty_doc = extract_document("empty.txt", b"")
    assert empty_doc.has_text is False
    assert any("empty" in w.lower() for w in empty_doc.warnings)


def test_unsupported_extension_and_oversized_file() -> None:
    with pytest.raises(ValueError, match="Unsupported file format"):
        extract_document("image.png", b"123")

    with pytest.raises(ValueError, match="exceeds the maximum allowed size"):
        extract_document("huge.txt", b"a" * 2048, max_size_bytes=1024)


def test_sample_document_within_budget_respects_limit() -> None:
    pages = [f"Page {i} " + ("word " * 200) for i in range(1, 11)]
    doc = extract_document("long.pdf", _make_pdf_bytes(pages))
    sampled = sample_document_within_budget(doc, max_chars=2500)
    assert len(sampled) <= 2500
    assert "Page 1" in sampled


def test_bundled_sample_documents_are_valid() -> None:
    sample_dir = Path(__file__).resolve().parent.parent / "sample_documents"
    files = list(sample_dir.iterdir())
    assert len(files) >= 3
    for path in files:
        doc = extract_document(path.name, path.read_bytes())
        assert doc.has_text is True
        assert doc.word_count > 50

"""Meaningful overlapping text chunker preserving document and page metadata."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from modules.document_processor import ProcessedDocument


@dataclass
class TextChunk:
    """A single overlapping chunk linked back to its source document and page."""

    chunk_id: str
    doc_id: str
    doc_name: str
    page_number: Optional[int]
    chunk_index: int
    text: str
    char_count: int
    word_count: int

    @property
    def citation_label(self) -> str:
        """Human-readable source label including page number when available."""
        if self.page_number is not None:
            return f"{self.doc_name} (Page {self.page_number})"
        return f"{self.doc_name} (Page N/A)"


def _find_split_end(text: str, start: int, max_end: int) -> int:
    """Find a clean boundary (paragraph, sentence, or word) near max_end."""
    if max_end >= len(text):
        return len(text)

    min_acceptable = start + max(1, (max_end - start) // 2)

    # Prefer paragraph boundary
    para_break = text.rfind("\n\n", min_acceptable, max_end)
    if para_break != -1:
        return para_break + 2

    # Prefer newline
    line_break = text.rfind("\n", min_acceptable, max_end)
    if line_break != -1:
        return line_break + 1

    # Prefer sentence boundary
    for sep in (". ", "? ", "! ", "; "):
        sent_break = text.rfind(sep, min_acceptable, max_end)
        if sent_break != -1:
            return sent_break + len(sep)

    # Fallback to word boundary
    space_break = text.rfind(" ", min_acceptable, max_end)
    if space_break != -1:
        return space_break + 1

    return max_end


def _align_overlap_start(text: str, raw_start: int, prev_start: int) -> int:
    """Align overlap start to a word boundary so chunks don't start mid-word."""
    if raw_start <= prev_start:
        return prev_start + 1
    if raw_start == 0 or text[raw_start - 1].isspace():
        return raw_start
    next_space = text.find(" ", raw_start)
    if next_space != -1 and next_space < len(text) - 1:
        return next_space + 1
    return raw_start


def split_text_with_overlap(
    text: str,
    chunk_size: int = 900,
    chunk_overlap: int = 180,
) -> list[str]:
    """Split text into meaningful overlapping segments."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and strictly less than chunk_size.")

    cleaned = text.strip()
    if not cleaned:
        return []

    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    text_len = len(cleaned)

    while start < text_len:
        max_end = min(start + chunk_size, text_len)
        end = _find_split_end(cleaned, start, max_end)
        if end <= start:
            end = max_end

        segment = cleaned[start:end].strip()
        if segment:
            chunks.append(segment)

        if end >= text_len:
            break

        raw_next_start = max(start + 1, end - chunk_overlap)
        next_start = _align_overlap_start(cleaned, raw_next_start, start)
        if next_start >= end:
            next_start = max(start + 1, end - chunk_overlap)
        start = next_start

    return chunks


def chunk_document(
    document: ProcessedDocument,
    chunk_size: int = 900,
    chunk_overlap: int = 180,
) -> list[TextChunk]:
    """Create overlapping TextChunk objects for a single ProcessedDocument."""
    result: list[TextChunk] = []
    running_index = 0

    for page in document.pages:
        segments = split_text_with_overlap(
            page.text, chunk_size=chunk_size, chunk_overlap=chunk_overlap
        )
        for seg in segments:
            chunk_id = f"{document.doc_id}_c{running_index}"
            result.append(
                TextChunk(
                    chunk_id=chunk_id,
                    doc_id=document.doc_id,
                    doc_name=document.name,
                    page_number=page.page_number,
                    chunk_index=running_index,
                    text=seg,
                    char_count=len(seg),
                    word_count=len(seg.split()),
                )
            )
            running_index += 1

    return result


def chunk_documents(
    documents: list[ProcessedDocument],
    chunk_size: int = 900,
    chunk_overlap: int = 180,
) -> list[TextChunk]:
    """Chunk a collection of ProcessedDocument instances."""
    all_chunks: list[TextChunk] = []
    for doc in documents:
        all_chunks.extend(
            chunk_document(doc, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        )
    return all_chunks

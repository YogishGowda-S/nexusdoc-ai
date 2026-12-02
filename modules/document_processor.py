"""Document extraction module supporting PDF, DOCX, and TXT files."""

from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import pymupdf
from docx import Document as DocxDocument

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt"}
MAX_FILE_SIZE_BYTES = 25 * 1024 * 1024  # 25 MB per file


@dataclass
class PageContent:
    """Extracted text for a single page or logical document section."""

    doc_name: str
    page_number: Optional[int]
    text: str


@dataclass
class ProcessedDocument:
    """Normalized representation of an uploaded and parsed document."""

    doc_id: str
    name: str
    file_type: str
    size_bytes: int
    pages: list[PageContent] = field(default_factory=list)
    total_pages: int = 0
    word_count: int = 0
    char_count: int = 0
    warnings: list[str] = field(default_factory=list)
    uploaded_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    )

    @property
    def full_text(self) -> str:
        """Return concatenated text across all pages."""
        return "\n\n".join(page.text for page in self.pages if page.text.strip())

    @property
    def has_text(self) -> bool:
        """Return True if any non-whitespace text was extracted."""
        return self.char_count > 0


def sample_document_within_budget(doc: ProcessedDocument, max_chars: int) -> str:
    """
    Build a representative text excerpt from a document within max_chars.

    When a document exceeds max_chars, pages are sampled evenly across the full
    document (start, middle, end) with clear page headers rather than truncating
    only the tail.
    """
    if not doc.pages or max_chars <= 0:
        return ""

    formatted_pages: list[str] = []
    for page in doc.pages:
        p_label = f"Page {page.page_number}" if page.page_number is not None else "Section"
        formatted_pages.append(f"[{doc.name} | {p_label}]\n{page.text}")

    joined = "\n\n".join(formatted_pages)
    if len(joined) <= max_chars:
        return joined

    # Sample pages evenly across the document when full text exceeds budget
    n = len(formatted_pages)
    per_page_budget = max(250, max_chars // min(n, 8))
    selected_indices: list[int] = []
    step = max(1, n // max(1, max_chars // per_page_budget))
    for idx in range(0, n, step):
        selected_indices.append(idx)
    if (n - 1) not in selected_indices:
        selected_indices.append(n - 1)

    parts: list[str] = []
    used = 0
    for idx in selected_indices:
        block = formatted_pages[idx]
        if len(block) > per_page_budget:
            block = block[:per_page_budget].rstrip() + "..."
        if used + len(block) > max_chars and parts:
            break
        parts.append(block)
        used += len(block) + 2

    return "\n\n".join(parts)


def compute_doc_id(file_name: str, file_bytes: bytes) -> str:
    """Compute a deterministic identifier for deduplication and caching."""
    hasher = hashlib.sha256()
    hasher.update(file_name.encode("utf-8", errors="replace"))
    hasher.update(b"::")
    hasher.update(file_bytes)
    return hasher.hexdigest()[:16]


def _clean_text(text: str) -> str:
    """Normalize whitespace and strip null bytes from extracted text."""
    if not text:
        return ""
    cleaned = text.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n")
    lines = [line.rstrip() for line in cleaned.split("\n")]
    # Collapse runs of more than 2 blank lines into 2
    normalized_lines: list[str] = []
    blank_run = 0
    for line in lines:
        if not line.strip():
            blank_run += 1
            if blank_run <= 2:
                normalized_lines.append("")
        else:
            blank_run = 0
            normalized_lines.append(line)
    return "\n".join(normalized_lines).strip()


def _extract_pdf(file_name: str, file_bytes: bytes) -> tuple[list[PageContent], int, list[str]]:
    """Extract per-page text from a PDF using PyMuPDF."""
    pages: list[PageContent] = []
    warnings: list[str] = []

    try:
        pdf_doc = pymupdf.open(stream=file_bytes, filetype="pdf")
    except Exception as exc:
        raise ValueError(f"Could not open PDF '{file_name}': {exc}") from exc

    try:
        if pdf_doc.needs_pass:
            raise ValueError(f"PDF '{file_name}' is password-protected and cannot be read.")

        total_pages = len(pdf_doc)
        if total_pages == 0:
            warnings.append("PDF contains 0 pages.")
            return pages, 0, warnings

        empty_pages = 0
        for idx in range(total_pages):
            page = pdf_doc[idx]
            raw_text = page.get_text("text") or ""
            cleaned = _clean_text(raw_text)
            if cleaned:
                pages.append(PageContent(doc_name=file_name, page_number=idx + 1, text=cleaned))
            else:
                empty_pages += 1

        if not pages:
            warnings.append(
                f"No extractable text found across {total_pages} page(s). "
                "This PDF may be a scanned image without an OCR text layer."
            )
        elif empty_pages > 0:
            warnings.append(
                f"{empty_pages} of {total_pages} page(s) contained no extractable text (possibly images or blank)."
            )

        return pages, total_pages, warnings
    finally:
        pdf_doc.close()


def _paragraph_has_page_break(paragraph) -> bool:
    """Check whether a python-docx paragraph contains an explicit page break."""
    p_pr = paragraph._p.pPr
    if p_pr is not None and p_pr.pageBreakBefore is not None:
        return True
    for run in paragraph.runs:
        for br in run._r.findall(".//{http://schemas.openxmlformats.org/wordprocessingml/2006/main}br"):
            br_type = br.get("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}type")
            if br_type == "page":
                return True
    return False


def _extract_docx(file_name: str, file_bytes: bytes) -> tuple[list[PageContent], int, list[str]]:
    """Extract text from a DOCX file, preserving explicit page breaks and tables."""
    warnings: list[str] = []
    try:
        doc = DocxDocument(io.BytesIO(file_bytes))
    except Exception as exc:
        raise ValueError(f"Could not open DOCX '{file_name}': {exc}") from exc

    page_buckets: list[list[str]] = [[]]
    has_explicit_breaks = False

    for para in doc.paragraphs:
        if _paragraph_has_page_break(para) and page_buckets[-1]:
            has_explicit_breaks = True
            page_buckets.append([])
        text = para.text.strip()
        if text:
            page_buckets[-1].append(text)

    # Include table contents so structured data in DOCX is searchable
    table_blocks: list[str] = []
    for table in doc.tables:
        rows_text: list[str] = []
        for row in table.rows:
            cells = [cell.text.strip().replace("\n", " ") for cell in row.cells]
            if any(cells):
                rows_text.append(" | ".join(cells))
        if rows_text:
            table_blocks.append("\n".join(rows_text))

    if table_blocks:
        page_buckets[-1].append("\n\n".join(table_blocks))

    pages: list[PageContent] = []
    if has_explicit_breaks:
        for idx, bucket in enumerate(page_buckets, start=1):
            cleaned = _clean_text("\n".join(bucket))
            if cleaned:
                pages.append(PageContent(doc_name=file_name, page_number=idx, text=cleaned))
        total_pages = max(len(page_buckets), 1)
    else:
        combined = _clean_text("\n".join(page_buckets[0]))
        if combined:
            pages.append(PageContent(doc_name=file_name, page_number=None, text=combined))
        total_pages = 1 if combined else 0

    if not pages:
        warnings.append("DOCX file contains no extractable text.")

    return pages, total_pages, warnings


def _extract_txt(file_name: str, file_bytes: bytes) -> tuple[list[PageContent], int, list[str]]:
    """Decode and extract text from a plain-text file."""
    warnings: list[str] = []
    decoded: Optional[str] = None
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            decoded = file_bytes.decode(encoding)
            break
        except UnicodeDecodeError:
            continue

    if decoded is None:
        raise ValueError(f"Could not decode text file '{file_name}' with standard encodings.")

    cleaned = _clean_text(decoded)
    if not cleaned:
        warnings.append("Text file is empty or contains only whitespace.")
        return [], 0, warnings

    pages = [PageContent(doc_name=file_name, page_number=None, text=cleaned)]
    return pages, 1, warnings


def extract_document(
    file_name: str,
    file_bytes: bytes,
    max_size_bytes: int = MAX_FILE_SIZE_BYTES,
) -> ProcessedDocument:
    """
    Validate and extract text from PDF, DOCX, or TXT file bytes.

    Raises ValueError for unsupported types, oversized files, or unreadable content.
    """
    if not file_name:
        raise ValueError("File name must not be empty.")

    ext = Path(file_name).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file format '{ext}' for '{file_name}'. "
            f"Supported formats: {', '.join(sorted(SUPPORTED_EXTENSIONS))}."
        )

    size_bytes = len(file_bytes)
    if size_bytes == 0:
        doc_id = compute_doc_id(file_name, file_bytes)
        return ProcessedDocument(
            doc_id=doc_id,
            name=file_name,
            file_type=ext.lstrip(".").upper(),
            size_bytes=0,
            pages=[],
            total_pages=0,
            word_count=0,
            char_count=0,
            warnings=["Uploaded file is empty (0 bytes)."],
        )

    if size_bytes > max_size_bytes:
        max_mb = max_size_bytes / (1024 * 1024)
        raise ValueError(
            f"File '{file_name}' exceeds the maximum allowed size of {max_mb:.1f} MB."
        )

    if ext == ".pdf":
        pages, total_pages, warnings = _extract_pdf(file_name, file_bytes)
    elif ext == ".docx":
        pages, total_pages, warnings = _extract_docx(file_name, file_bytes)
    else:
        pages, total_pages, warnings = _extract_txt(file_name, file_bytes)

    full_text = "\n\n".join(p.text for p in pages)
    word_count = len(full_text.split()) if full_text.strip() else 0
    char_count = len(full_text)

    return ProcessedDocument(
        doc_id=compute_doc_id(file_name, file_bytes),
        name=file_name,
        file_type=ext.lstrip(".").upper(),
        size_bytes=size_bytes,
        pages=pages,
        total_pages=total_pages,
        word_count=word_count,
        char_count=char_count,
        warnings=warnings,
    )

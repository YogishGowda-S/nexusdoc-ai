"""Document-grounded Question Answering with verifiable citations and evidence."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional

from modules.groq_service import GroqService, GroqServiceError, get_model_char_budget
from modules.retriever import RetrievedChunk, TFIDFRetriever


@dataclass
class Citation:
    """Verified citation linking an answer back to an exact retrieved passage."""

    source_id: str
    doc_name: str
    page_number: Optional[int]
    chunk_id: str
    score: float
    excerpt: str
    relationship: str


@dataclass
class QAResult:
    """Structured output of a document-grounded Q&A query."""

    question: str
    answer: str
    is_supported: bool
    support_status: str  # "supported" | "insufficient_evidence" | "error"
    citations: list[Citation] = field(default_factory=list)
    retrieved_chunks: list[RetrievedChunk] = field(default_factory=list)
    response_time_sec: float = 0.0
    model_used: str = ""
    error_message: Optional[str] = None


_QA_SYSTEM_PROMPT = """You are NexusDoc AI, a strictly grounded document intelligence assistant.
Answer the user's question using ONLY the numbered source passages provided below.

Rules you MUST obey:
1. Do NOT use external knowledge or assumptions beyond the provided source passages.
2. If the source passages do not contain sufficient information to answer the question, set "is_supported" to false and state clearly in "answer": "The requested information was not found in the uploaded documents." (optionally explaining what is missing).
3. NEVER invent citations, document names, page numbers, or facts.
4. Only cite source IDs (like "S1", "S2") that appear in the provided context and directly support your answer.
5. Return ONLY a valid JSON object with this exact schema:
{
  "answer": "Clear, concise, well-structured answer grounded in the passages.",
  "is_supported": true,
  "used_sources": [
    {
      "source_id": "S1",
      "relationship": "One sentence explaining how this passage supports the answer."
    }
  ]
}"""


def _build_context_block(
    retrieved: list[RetrievedChunk],
    max_chars: int,
) -> tuple[str, dict[str, RetrievedChunk]]:
    """Format retrieved chunks as numbered sources within the model's char budget."""
    source_map: dict[str, RetrievedChunk] = {}
    parts: list[str] = []
    used_chars = 0

    for idx, item in enumerate(retrieved, start=1):
        sid = f"S{idx}"
        page_label = str(item.chunk.page_number) if item.chunk.page_number is not None else "N/A"
        header = (
            f"[{sid}] Document: {item.chunk.doc_name} | "
            f"Page: {page_label} | Relevance: {item.score:.2f}"
        )
        block = f"{header}\n{item.chunk.text}"
        if used_chars + len(block) > max_chars and parts:
            break
        parts.append(block)
        source_map[sid] = item
        used_chars += len(block) + 2

    return "\n\n---\n\n".join(parts), source_map


def answer_question(
    question: str,
    retriever: TFIDFRetriever,
    groq_service: GroqService,
    chat_history: Optional[list[dict[str, str]]] = None,
    top_k: int = 5,
    min_top_score: float = 0.06,
    doc_ids: Optional[set[str]] = None,
) -> QAResult:
    """Retrieve relevant passages and generate a grounded answer with verified citations."""
    cleaned_q = (question or "").strip()
    if not cleaned_q:
        return QAResult(
            question="",
            answer="Please enter a question about your uploaded documents.",
            is_supported=False,
            support_status="error",
            model_used=groq_service.model,
            error_message="Question cannot be empty.",
        )

    if retriever.chunk_count == 0:
        return QAResult(
            question=cleaned_q,
            answer="No documents are currently indexed. Please upload at least one document first.",
            is_supported=False,
            support_status="insufficient_evidence",
            model_used=groq_service.model,
        )

    start_time = time.perf_counter()
    retrieved = retriever.retrieve(
        cleaned_q, top_k=top_k, min_score=0.03, doc_ids=doc_ids
    )

    if not TFIDFRetriever.has_sufficient_evidence(retrieved, min_top_score=min_top_score):
        elapsed = round(time.perf_counter() - start_time, 3)
        return QAResult(
            question=cleaned_q,
            answer=(
                "Information not found in the uploaded documents. "
                "No uploaded passage had sufficient relevance to answer this question reliably."
            ),
            is_supported=False,
            support_status="insufficient_evidence",
            citations=[],
            retrieved_chunks=retrieved,
            response_time_sec=elapsed,
            model_used=groq_service.model,
        )

    char_budget = max(4000, int(get_model_char_budget(groq_service.model) * 0.7))
    context_text, source_map = _build_context_block(retrieved, max_chars=char_budget)

    messages: list[dict[str, str]] = [{"role": "system", "content": _QA_SYSTEM_PROMPT}]

    # Include up to last 3 conversation turns for follow-up context
    if chat_history:
        for turn in chat_history[-6:]:
            role = turn.get("role")
            content = (turn.get("content") or "").strip()
            if role in ("user", "assistant") and content:
                messages.append({"role": role, "content": content[:800]})

    user_prompt = (
        f"Context Passages:\n{context_text}\n\n"
        f"User Question: {cleaned_q}\n\n"
        "Respond strictly in the required JSON format."
    )
    messages.append({"role": "user", "content": user_prompt})

    try:
        payload, _ = groq_service.chat_json(messages=messages, temperature=0.1, max_tokens=1200)
    except GroqServiceError as exc:
        elapsed = round(time.perf_counter() - start_time, 3)
        return QAResult(
            question=cleaned_q,
            answer=f"Unable to generate answer: {exc.message}",
            is_supported=False,
            support_status="error",
            citations=[],
            retrieved_chunks=retrieved,
            response_time_sec=elapsed,
            model_used=groq_service.model,
            error_message=exc.message,
        )

    elapsed = round(time.perf_counter() - start_time, 3)
    answer_text = str(payload.get("answer") or "").strip()
    is_supported = bool(payload.get("is_supported", False))
    raw_sources = payload.get("used_sources") or []

    # Strictly validate returned source IDs against actual retrieved chunks
    citations: list[Citation] = []
    seen_sids: set[str] = set()
    if isinstance(raw_sources, list):
        for entry in raw_sources:
            if not isinstance(entry, dict):
                continue
            sid = str(entry.get("source_id") or "").strip().upper()
            if sid in source_map and sid not in seen_sids:
                seen_sids.add(sid)
                rc = source_map[sid]
                relationship = str(entry.get("relationship") or "").strip() or (
                    "Retrieved passage used as supporting context."
                )
                citations.append(
                    Citation(
                        source_id=sid,
                        doc_name=rc.chunk.doc_name,
                        page_number=rc.chunk.page_number,
                        chunk_id=rc.chunk.chunk_id,
                        score=rc.score,
                        excerpt=rc.chunk.text,
                        relationship=relationship,
                    )
                )

    if is_supported and not citations:
        # Attach top retrieved passage if model confirmed support without enumerating used_sources
        top_sid = "S1"
        if top_sid in source_map:
            rc = source_map[top_sid]
            citations.append(
                Citation(
                    source_id=top_sid,
                    doc_name=rc.chunk.doc_name,
                    page_number=rc.chunk.page_number,
                    chunk_id=rc.chunk.chunk_id,
                    score=rc.score,
                    excerpt=rc.chunk.text,
                    relationship="Highest-ranked retrieved passage supporting this answer.",
                )
            )

    if not is_supported:
        citations = []
        if not answer_text:
            answer_text = "The requested information was not found in the uploaded documents."
        support_status = "insufficient_evidence"
    else:
        if not answer_text:
            answer_text = "No answer text was returned by the model."
        support_status = "supported"

    return QAResult(
        question=cleaned_q,
        answer=answer_text,
        is_supported=is_supported,
        support_status=support_status,
        citations=citations,
        retrieved_chunks=retrieved,
        response_time_sec=elapsed,
        model_used=groq_service.model,
    )

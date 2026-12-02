"""Live evaluation suite for testing document-grounded QA without fabricated metrics."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

from modules.document_processor import ProcessedDocument
from modules.document_qa import answer_question
from modules.groq_service import GroqService
from modules.retriever import TFIDFRetriever
from modules.text_chunker import TextChunk


@dataclass
class EvalCase:
    """A single test case for evaluating grounded document Q&A."""

    question: str
    expected_supported: bool
    category: str  # "Supported" | "Unsupported"
    target_doc: Optional[str] = None


@dataclass
class EvalCaseResult:
    """Measured outcome of running one evaluation test case."""

    question: str
    category: str
    expected_supported: bool
    retrieved_count: int
    top_score: float
    citation_count: int
    has_citations: bool
    answer_generated: bool
    llm_is_supported: bool
    grounding_match: bool
    response_time_sec: float
    answer_preview: str
    error_message: Optional[str] = None


@dataclass
class EvalSummary:
    """Aggregate metrics computed strictly from actual evaluation runs."""

    total_cases: int
    supported_cases: int
    unsupported_cases: int
    retrieval_hit_rate: float
    citation_availability_rate: float
    answer_generation_success_rate: float
    grounding_alignment_rate: float
    avg_response_time_sec: float
    results: list[EvalCaseResult] = field(default_factory=list)
    ran_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    )
    model_used: str = ""


DEFAULT_UNSUPPORTED_QUESTIONS: list[str] = [
    "What was the exact closing stock price of Apple Inc. on March 14, 1998?",
    "Who won the 2022 FIFA World Cup Golden Boot award and how many goals did they score?",
]


def build_default_eval_cases(
    documents: list[ProcessedDocument],
    chunks: list[TextChunk],
    groq_service: Optional[GroqService] = None,
) -> list[EvalCase]:
    """
    Create realistic evaluation cases from uploaded documents plus out-of-scope unsupported questions.

    If a configured GroqService is provided, generates 2 supported questions directly from
    actual document chunks; otherwise builds keyword-grounded questions from document text.
    """
    cases: list[EvalCase] = []
    valid_docs = [d for d in documents if d.has_text]

    if valid_docs and chunks:
        if groq_service and groq_service.is_configured:
            try:
                sample_blocks = []
                seen_docs: set[str] = set()
                for chunk in chunks:
                    if chunk.doc_name not in seen_docs:
                        seen_docs.add(chunk.doc_name)
                        sample_blocks.append(
                            f"[{chunk.doc_name}]\n{chunk.text[:700]}"
                        )
                    if len(sample_blocks) >= 3:
                        break

                prompt = (
                    "Generate 2 factual questions that are clearly answered by the excerpts below, "
                    "and 1 out-of-domain question that is NOT answered anywhere in these excerpts.\n"
                    'Return JSON: {"supported": ["q1", "q2"], "unsupported": ["q3"]}\n\n'
                    + "\n\n".join(sample_blocks)
                )
                payload, _ = groq_service.chat_json(
                    messages=[
                        {"role": "system", "content": "Return only valid JSON."},
                        {"role": "user", "content": prompt},
                    ],
                    temperature=0.2,
                    max_tokens=500,
                )
                for q in (payload.get("supported") or [])[:3]:
                    if str(q).strip():
                        cases.append(
                            EvalCase(
                                question=str(q).strip(),
                                expected_supported=True,
                                category="Supported",
                            )
                        )
                for q in (payload.get("unsupported") or [])[:2]:
                    if str(q).strip():
                        cases.append(
                            EvalCase(
                                question=str(q).strip(),
                                expected_supported=False,
                                category="Unsupported",
                            )
                        )
            except Exception:
                cases = []

        if not any(c.expected_supported for c in cases):
            # Fallback deterministic extraction from first sentences of up to 2 documents
            for doc in valid_docs[:2]:
                snippet = doc.pages[0].text.split(".")[0].strip()
                words = [w for w in snippet.split() if len(w) > 3][:8]
                topic = " ".join(words) if words else doc.name
                cases.append(
                    EvalCase(
                        question=f"What does {doc.name} state about {topic}?",
                        expected_supported=True,
                        category="Supported",
                        target_doc=doc.name,
                    )
                )

    for uq in DEFAULT_UNSUPPORTED_QUESTIONS:
        if sum(1 for c in cases if not c.expected_supported) >= 2:
            break
        cases.append(
            EvalCase(
                question=uq,
                expected_supported=False,
                category="Unsupported",
            )
        )

    return cases


def run_evaluation(
    cases: list[EvalCase],
    retriever: TFIDFRetriever,
    groq_service: GroqService,
    top_k: int = 4,
) -> EvalSummary:
    """Execute each evaluation case through the real Q&A pipeline and compute observed metrics."""
    if not cases:
        raise ValueError("At least one evaluation case is required.")

    results: list[EvalCaseResult] = []
    for case in cases:
        qa = answer_question(
            question=case.question,
            retriever=retriever,
            groq_service=groq_service,
            chat_history=None,
            top_k=top_k,
        )
        top_score = qa.retrieved_chunks[0].score if qa.retrieved_chunks else 0.0
        answer_generated = qa.support_status != "error" and bool(qa.answer.strip())
        has_citations = len(qa.citations) > 0
        grounding_match = answer_generated and (qa.is_supported == case.expected_supported)

        preview = qa.answer[:180] + ("..." if len(qa.answer) > 180 else "")
        results.append(
            EvalCaseResult(
                question=case.question,
                category=case.category,
                expected_supported=case.expected_supported,
                retrieved_count=len(qa.retrieved_chunks),
                top_score=round(top_score, 4),
                citation_count=len(qa.citations),
                has_citations=has_citations,
                answer_generated=answer_generated,
                llm_is_supported=qa.is_supported,
                grounding_match=grounding_match,
                response_time_sec=qa.response_time_sec,
                answer_preview=preview,
                error_message=qa.error_message,
            )
        )

    total = len(results)
    supported_results = [r for r in results if r.expected_supported]
    unsupported_results = [r for r in results if not r.expected_supported]

    retrieval_hits = sum(1 for r in supported_results if r.retrieved_count > 0)
    retrieval_hit_rate = (
        round((retrieval_hits / len(supported_results)) * 100, 1)
        if supported_results
        else 0.0
    )

    citation_hits = sum(1 for r in supported_results if r.has_citations)
    citation_rate = (
        round((citation_hits / len(supported_results)) * 100, 1)
        if supported_results
        else 0.0
    )

    gen_success = sum(1 for r in results if r.answer_generated)
    gen_success_rate = round((gen_success / total) * 100, 1) if total else 0.0

    grounding_matches = sum(1 for r in results if r.grounding_match)
    grounding_rate = round((grounding_matches / total) * 100, 1) if total else 0.0

    avg_time = round(sum(r.response_time_sec for r in results) / total, 3) if total else 0.0

    return EvalSummary(
        total_cases=total,
        supported_cases=len(supported_results),
        unsupported_cases=len(unsupported_results),
        retrieval_hit_rate=retrieval_hit_rate,
        citation_availability_rate=citation_rate,
        answer_generation_success_rate=gen_success_rate,
        grounding_alignment_rate=grounding_rate,
        avg_response_time_sec=avg_time,
        results=results,
        model_used=groq_service.model,
    )

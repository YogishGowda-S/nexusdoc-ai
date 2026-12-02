"""Document summarization module using Groq LLM."""

from __future__ import annotations

from dataclasses import dataclass, field

from modules.document_processor import ProcessedDocument, sample_document_within_budget
from modules.groq_service import GroqService, get_model_char_budget


@dataclass
class SummaryResult:
    """Structured multi-level summary generated from uploaded documents."""

    doc_names: list[str]
    short_summary: str
    detailed_summary: str
    key_points: list[str] = field(default_factory=list)
    important_findings: list[str] = field(default_factory=list)
    action_items: list[str] = field(default_factory=list)
    response_time_sec: float = 0.0
    model_used: str = ""


_SUMMARIZE_SYSTEM_PROMPT = """You are NexusDoc AI, an expert document analyst.
Produce a strictly grounded, structured summary using ONLY the provided document excerpts.
Do not invent facts, numbers, or recommendations not supported by the text.
If a document does not contain clear action items, state what next steps or considerations are implied or explicitly note none were specified.

Return ONLY valid JSON with this exact schema:
{
  "short_summary": "A concise 2-3 sentence executive overview.",
  "detailed_summary": "A thorough multi-paragraph synthesis covering the main scope, arguments, and conclusions.",
  "key_points": ["Key point 1", "Key point 2"],
  "important_findings": ["Finding 1 with specific details from the text", "Finding 2"],
  "action_items": ["Actionable takeaway or recommendation 1", "Action item 2"]
}"""


def summarize_documents(
    documents: list[ProcessedDocument],
    groq_service: GroqService,
) -> SummaryResult:
    """Generate a structured summary for one or more ProcessedDocument instances."""
    valid_docs = [d for d in documents if d.has_text]
    if not valid_docs:
        raise ValueError("Selected document(s) contain no extractable text to summarize.")

    total_budget = max(4000, int(get_model_char_budget(groq_service.model) * 0.75))
    per_doc_budget = max(1200, total_budget // len(valid_docs))

    context_blocks: list[str] = []
    for doc in valid_docs:
        excerpt = sample_document_within_budget(doc, max_chars=per_doc_budget)
        if excerpt:
            context_blocks.append(f"=== DOCUMENT: {doc.name} ===\n{excerpt}")

    combined_context = "\n\n".join(context_blocks)
    doc_names = [d.name for d in valid_docs]

    messages = [
        {"role": "system", "content": _SUMMARIZE_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"Documents to summarize: {', '.join(doc_names)}\n\n"
                f"{combined_context}\n\n"
                "Generate the structured JSON summary."
            ),
        },
    ]

    payload, elapsed = groq_service.chat_json(
        messages=messages, temperature=0.15, max_tokens=1800
    )

    return SummaryResult(
        doc_names=doc_names,
        short_summary=str(payload.get("short_summary") or "").strip(),
        detailed_summary=str(payload.get("detailed_summary") or "").strip(),
        key_points=_to_str_list(payload.get("key_points")),
        important_findings=_to_str_list(payload.get("important_findings")),
        action_items=_to_str_list(payload.get("action_items")),
        response_time_sec=elapsed,
        model_used=groq_service.model,
    )


def _to_str_list(value: object) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(item).strip() for item in value if str(item).strip()]

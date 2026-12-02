"""Multi-document comparison module using Groq LLM."""

from __future__ import annotations

from dataclasses import dataclass, field

from modules.document_processor import ProcessedDocument, sample_document_within_budget
from modules.groq_service import GroqService, get_model_char_budget


@dataclass
class ComparisonResult:
    """Structured cross-document comparison analysis."""

    doc_names: list[str]
    overall_synthesis: str
    common_information: list[str] = field(default_factory=list)
    major_differences: list[str] = field(default_factory=list)
    contradictions: list[str] = field(default_factory=list)
    unique_findings: dict[str, list[str]] = field(default_factory=dict)
    missing_information: list[str] = field(default_factory=list)
    response_time_sec: float = 0.0
    model_used: str = ""


_COMPARE_SYSTEM_PROMPT = """You are NexusDoc AI, a rigorous multi-document comparison analyst.
Compare ONLY the provided document excerpts accurately and objectively.
Always refer to documents by their exact filenames. Do not invent claims or contradictions that are not supported by the texts.
If there are no direct contradictions, clearly state in "contradictions" that no direct contradictions were observed in the provided excerpts.

Return ONLY valid JSON with this exact schema:
{
  "overall_synthesis": "Concise 2-3 sentence overview of how the documents relate.",
  "common_information": ["Shared topic, metric, or agreement across documents"],
  "major_differences": ["Key difference in scope, approach, numbers, or conclusions"],
  "contradictions": ["Any conflicting claims or data points across documents, or note if none"],
  "unique_findings": {
    "document_name_1": ["Point unique to document_name_1"],
    "document_name_2": ["Point unique to document_name_2"]
  },
  "missing_information": ["Topics covered in one document that are missing from others, or gaps across the set"]
}"""


def compare_documents(
    documents: list[ProcessedDocument],
    groq_service: GroqService,
) -> ComparisonResult:
    """Compare two or more ProcessedDocument instances and return structured differences."""
    valid_docs = [d for d in documents if d.has_text]
    if len(valid_docs) < 2:
        raise ValueError("Please select at least 2 documents with extractable text to compare.")

    total_budget = max(4500, int(get_model_char_budget(groq_service.model) * 0.75))
    per_doc_budget = max(1000, total_budget // len(valid_docs))

    blocks: list[str] = []
    for doc in valid_docs:
        excerpt = sample_document_within_budget(doc, max_chars=per_doc_budget)
        blocks.append(f"=== DOCUMENT: {doc.name} ===\n{excerpt}")

    doc_names = [d.name for d in valid_docs]
    messages = [
        {"role": "system", "content": _COMPARE_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"Compare these {len(doc_names)} documents: {', '.join(doc_names)}\n\n"
                + "\n\n".join(blocks)
                + "\n\nReturn the structured JSON comparison."
            ),
        },
    ]

    payload, elapsed = groq_service.chat_json(
        messages=messages, temperature=0.15, max_tokens=2000
    )

    raw_unique = payload.get("unique_findings")
    unique_map: dict[str, list[str]] = {}
    if isinstance(raw_unique, dict):
        for k, v in raw_unique.items():
            if isinstance(v, list):
                cleaned = [str(item).strip() for item in v if str(item).strip()]
                if cleaned:
                    unique_map[str(k)] = cleaned

    return ComparisonResult(
        doc_names=doc_names,
        overall_synthesis=str(payload.get("overall_synthesis") or "").strip(),
        common_information=_to_list(payload.get("common_information")),
        major_differences=_to_list(payload.get("major_differences")),
        contradictions=_to_list(payload.get("contradictions")),
        unique_findings=unique_map,
        missing_information=_to_list(payload.get("missing_information")),
        response_time_sec=elapsed,
        model_used=groq_service.model,
    )


def _to_list(value: object) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(x).strip() for x in value if str(x).strip()]

"""AI quiz generator grounded in uploaded documents."""

from __future__ import annotations

from dataclasses import dataclass, field

from modules.document_processor import ProcessedDocument, sample_document_within_budget
from modules.groq_service import GroqService, GroqServiceError, get_model_char_budget


@dataclass
class QuizQuestion:
    """A single multiple-choice question with 4 options and explanation."""

    question: str
    options: list[str]
    correct_index: int
    explanation: str
    source_citation: str


@dataclass
class Quiz:
    """Collection of generated MCQ questions from selected documents."""

    title: str
    doc_names: list[str]
    questions: list[QuizQuestion] = field(default_factory=list)
    response_time_sec: float = 0.0
    model_used: str = ""


_QUIZ_SYSTEM_PROMPT = """You are NexusDoc AI, an educational assessment designer.
Create a multiple-choice quiz based STRICTLY on the provided document excerpts.

Rules:
1. Every question MUST be directly answerable from the provided document content.
2. Each question MUST have exactly 4 distinct answer options.
3. "correct_index" MUST be an integer 0, 1, 2, or 3 corresponding to the single correct option.
4. Provide a concise "explanation" citing the relevant document fact and a "source_citation" (document name and page/section if shown).
5. Return ONLY valid JSON matching this schema:
{
  "title": "Short descriptive quiz title",
  "questions": [
    {
      "question": "Clear question text?",
      "options": ["Option A", "Option B", "Option C", "Option D"],
      "correct_index": 0,
      "explanation": "Why Option A is correct based on the text.",
      "source_citation": "filename.pdf (Page 2)"
    }
  ]
}"""


def generate_quiz(
    documents: list[ProcessedDocument],
    groq_service: GroqService,
    num_questions: int = 5,
    difficulty: str = "Intermediate",
) -> Quiz:
    """Generate a grounded MCQ quiz from one or more uploaded documents."""
    valid_docs = [d for d in documents if d.has_text]
    if not valid_docs:
        raise ValueError("Selected document(s) contain no extractable text to generate a quiz.")

    num_questions = max(1, min(int(num_questions), 10))
    total_budget = max(4000, int(get_model_char_budget(groq_service.model) * 0.7))
    per_doc_budget = max(1200, total_budget // len(valid_docs))

    blocks: list[str] = []
    for doc in valid_docs:
        excerpt = sample_document_within_budget(doc, max_chars=per_doc_budget)
        blocks.append(f"=== DOCUMENT: {doc.name} ===\n{excerpt}")

    doc_names = [d.name for d in valid_docs]
    messages = [
        {"role": "system", "content": _QUIZ_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"Generate {num_questions} {difficulty}-level multiple-choice questions "
                f"from: {', '.join(doc_names)}.\n\n"
                + "\n\n".join(blocks)
                + "\n\nReturn strictly valid JSON."
            ),
        },
    ]

    payload, elapsed = groq_service.chat_json(
        messages=messages, temperature=0.25, max_tokens=2200
    )

    raw_questions = payload.get("questions") or []
    questions: list[QuizQuestion] = []
    if isinstance(raw_questions, list):
        for item in raw_questions:
            if not isinstance(item, dict):
                continue
            q_text = str(item.get("question") or "").strip()
            options = [str(o).strip() for o in (item.get("options") or []) if str(o).strip()]
            if not q_text or len(options) != 4:
                continue
            try:
                correct_idx = int(item.get("correct_index"))
            except (TypeError, ValueError):
                continue
            if correct_idx not in (0, 1, 2, 3):
                continue
            explanation = str(item.get("explanation") or "").strip() or "Derived from document text."
            source_cit = str(item.get("source_citation") or doc_names[0]).strip()
            questions.append(
                QuizQuestion(
                    question=q_text,
                    options=options,
                    correct_index=correct_idx,
                    explanation=explanation,
                    source_citation=source_cit,
                )
            )

    if not questions:
        raise GroqServiceError(
            "The model could not generate valid 4-option quiz questions from these excerpts. Try again or select a larger document.",
            code="quiz_generation_failed",
        )

    title = str(payload.get("title") or f"Quiz: {', '.join(doc_names)}").strip()
    return Quiz(
        title=title,
        doc_names=doc_names,
        questions=questions,
        response_time_sec=elapsed,
        model_used=groq_service.model,
    )


def evaluate_quiz_submission(quiz: Quiz, user_answers: dict[int, int]) -> dict:
    """Calculate quiz score, accuracy percentage, and performance summary."""
    total = len(quiz.questions)
    correct = 0
    details: list[dict] = []

    for idx, q in enumerate(quiz.questions):
        selected = user_answers.get(idx)
        is_correct = selected == q.correct_index
        if is_correct:
            correct += 1
        details.append(
            {
                "index": idx + 1,
                "question": q.question,
                "selected_index": selected,
                "selected_option": q.options[selected] if selected is not None and 0 <= selected < 4 else "Unanswered",
                "correct_index": q.correct_index,
                "correct_option": q.options[q.correct_index],
                "is_correct": is_correct,
                "explanation": q.explanation,
                "source_citation": q.source_citation,
            }
        )

    pct = round((correct / total) * 100, 1) if total > 0 else 0.0
    if pct >= 85:
        band = "Excellent Mastery"
    elif pct >= 65:
        band = "Strong Understanding"
    elif pct >= 40:
        band = "Developing Comprehension"
    else:
        band = "Needs Review"

    return {
        "score": correct,
        "total": total,
        "percentage": pct,
        "performance_band": band,
        "details": details,
    }

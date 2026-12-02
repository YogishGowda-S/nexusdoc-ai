"""Tests for citation mapping, missing API key handling, unsupported questions, and error handling."""

from __future__ import annotations

import json
from typing import Any

import pytest

from modules.document_qa import answer_question
from modules.evaluator import EvalCase, run_evaluation
from modules.groq_service import GroqService, GroqServiceError, load_env_config
from modules.quiz_generator import Quiz, QuizQuestion, evaluate_quiz_submission
from modules.retriever import TFIDFRetriever
from modules.text_chunker import TextChunk


class _FakeGroqService(GroqService):
    """Test double that simulates Groq responses without making network calls."""

    def __init__(self, payload: dict[str, Any] | None = None, error: GroqServiceError | None = None) -> None:
        self._api_key = "fake_test_key_not_real"
        self.model = "llama-3.3-70b-versatile"
        self._client = object()  # type: ignore[assignment]
        self._payload = payload or {}
        self._error = error

    def chat_json(self, messages, temperature=0.1, max_tokens=1600):  # type: ignore[override]
        if self._error is not None:
            raise self._error
        return self._payload, 0.12


def _indexed_retriever() -> TFIDFRetriever:
    retriever = TFIDFRetriever()
    retriever.index(
        [
            TextChunk(
                chunk_id="doc1_c0",
                doc_id="doc1",
                doc_name="healthcare_ai_report.pdf",
                page_number=2,
                chunk_index=0,
                text="All clinical LLM summarization pipelines must operate within HIPAA-compliant virtual private clouds.",
                char_count=100,
                word_count=12,
            )
        ]
    )
    return retriever


def test_missing_api_key_handled_gracefully(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "")
    # Prevent load_dotenv from reading a local .env during this test
    monkeypatch.setattr("modules.groq_service.load_dotenv", lambda **kwargs: False)

    service = GroqService()
    assert service.is_configured is False

    qa = answer_question("What compliance is required for clinical LLM pipelines?", _indexed_retriever(), service)
    assert qa.support_status == "error"
    assert qa.error_message is not None
    assert "missing" in qa.error_message.lower()


def test_unsupported_question_refuses_without_fabricating_citations() -> None:
    retriever = _indexed_retriever()
    # Even with a valid-looking fake service, unrelated questions are stopped by retrieval gate
    fake = _FakeGroqService(
        payload={"answer": "Should not be called", "is_supported": True, "used_sources": [{"source_id": "S1"}]}
    )
    qa = answer_question("Who won the 1998 World Cup?", retriever, fake)
    assert qa.is_supported is False
    assert qa.support_status == "insufficient_evidence"
    assert qa.citations == []
    assert "not found" in qa.answer.lower()


def test_citation_mapping_ignores_hallucinated_source_ids() -> None:
    retriever = _indexed_retriever()
    fake = _FakeGroqService(
        payload={
            "answer": "Clinical LLM pipelines must run in HIPAA-compliant VPCs.",
            "is_supported": True,
            "used_sources": [
                {"source_id": "S1", "relationship": "Directly states HIPAA VPC requirement."},
                {"source_id": "S99", "relationship": "Fabricated source id should be dropped."},
            ],
        }
    )

    qa = answer_question("HIPAA clinical LLM pipelines?", retriever, fake)
    assert qa.is_supported is True
    assert qa.support_status == "supported"
    assert len(qa.citations) == 1
    assert qa.citations[0].doc_name == "healthcare_ai_report.pdf"
    assert qa.citations[0].page_number == 2
    assert "HIPAA" in qa.citations[0].excerpt


def test_groq_error_handling_returns_clean_qa_error() -> None:
    retriever = _indexed_retriever()
    fake = _FakeGroqService(
        error=GroqServiceError("Rate limit exceeded", code="rate_limit")
    )
    qa = answer_question("HIPAA clinical LLM pipelines?", retriever, fake)
    assert qa.support_status == "error"
    assert qa.error_message == "Rate limit exceeded"


def test_quiz_scoring_calculation() -> None:
    quiz = Quiz(
        title="Sample Quiz",
        doc_names=["doc.pdf"],
        questions=[
            QuizQuestion("Q1?", ["A", "B", "C", "D"], 1, "B is correct", "doc.pdf (Page 1)"),
            QuizQuestion("Q2?", ["A", "B", "C", "D"], 0, "A is correct", "doc.pdf (Page 2)"),
        ],
    )
    summary = evaluate_quiz_submission(quiz, {0: 1, 1: 2})
    assert summary["score"] == 1
    assert summary["total"] == 2
    assert summary["percentage"] == 50.0


def test_evaluation_pipeline_computes_real_metrics() -> None:
    retriever = _indexed_retriever()
    fake = _FakeGroqService(
        payload={
            "answer": "HIPAA-compliant virtual private clouds are required.",
            "is_supported": True,
            "used_sources": [{"source_id": "S1", "relationship": "States HIPAA compliance."}],
        }
    )
    cases = [
        EvalCase(question="HIPAA clinical LLM pipelines?", expected_supported=True, category="Supported"),
        EvalCase(question="Closing price of AAPL in 1998?", expected_supported=False, category="Unsupported"),
    ]
    summary = run_evaluation(cases, retriever, fake)
    assert summary.total_cases == 2
    assert summary.supported_cases == 1
    assert summary.unsupported_cases == 1
    assert summary.retrieval_hit_rate == 100.0
    assert summary.citation_availability_rate == 100.0
    assert summary.grounding_alignment_rate == 100.0


def test_streamlit_secrets_fallback_and_env_precedence(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("modules.groq_service.load_dotenv", lambda **kwargs: False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_MODEL", raising=False)

    secrets_map = {
        "GROQ_API_KEY": "secret_from_streamlit_cloud",
        "GROQ_MODEL": "openai/gpt-oss-20b",
    }
    monkeypatch.setattr(
        "modules.groq_service._read_streamlit_secret",
        lambda k: secrets_map.get(k),
    )

    key, model = load_env_config()
    assert key == "secret_from_streamlit_cloud"
    assert model == "openai/gpt-oss-20b"

    # Local .env / environment variables must override Streamlit secrets fallback
    monkeypatch.setenv("GROQ_API_KEY", "local_env_key")
    monkeypatch.setenv("GROQ_MODEL", "llama-3.3-70b-versatile")
    key2, model2 = load_env_config()
    assert key2 == "local_env_key"
    assert model2 == "llama-3.3-70b-versatile"

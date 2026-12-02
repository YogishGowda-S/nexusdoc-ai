"""Tests for TF-IDF document retrieval and evidence threshold checks."""

from __future__ import annotations

from modules.retriever import TFIDFRetriever
from modules.text_chunker import TextChunk


def _sample_chunks() -> list[TextChunk]:
    return [
        TextChunk(
            chunk_id="c1",
            doc_id="doc_health",
            doc_name="healthcare_report.pdf",
            page_number=1,
            chunk_index=0,
            text="Clinical decision support systems reduced radiology turnaround time by 28 percent and achieved 94.2 percent sensitivity.",
            char_count=120,
            word_count=16,
        ),
        TextChunk(
            chunk_id="c2",
            doc_id="doc_energy",
            doc_name="grid_ai.txt",
            page_number=None,
            chunk_index=0,
            text="Battery energy storage systems paired with reinforcement learning extend lithium iron phosphate cell lifespan by 14 percent.",
            char_count=124,
            word_count=17,
        ),
        TextChunk(
            chunk_id="c3",
            doc_id="doc_policy",
            doc_name="ai_policy.docx",
            page_number=2,
            chunk_index=0,
            text="All internal knowledge assistants must attach verifiable document names and page numbers to factual claims.",
            char_count=108,
            word_count=15,
        ),
    ]


def test_retriever_ranks_relevant_chunk_first() -> None:
    retriever = TFIDFRetriever()
    retriever.index(_sample_chunks())

    results = retriever.retrieve("What sensitivity did radiology screening achieve?", top_k=3)
    assert len(results) >= 1
    assert results[0].chunk.doc_name == "healthcare_report.pdf"
    assert results[0].chunk.page_number == 1
    assert TFIDFRetriever.has_sufficient_evidence(results) is True


def test_retriever_filters_by_doc_id() -> None:
    retriever = TFIDFRetriever()
    retriever.index(_sample_chunks())

    results = retriever.retrieve(
        "battery storage lifespan",
        top_k=3,
        doc_ids={"doc_health"},
    )
    assert results == []


def test_retriever_handles_unrelated_query_and_empty_corpus() -> None:
    empty_retriever = TFIDFRetriever()
    assert empty_retriever.retrieve("anything") == []

    retriever = TFIDFRetriever()
    retriever.index(_sample_chunks())
    unrelated = retriever.retrieve("medieval castle architecture recipes", top_k=3)
    assert unrelated == []
    assert TFIDFRetriever.has_sufficient_evidence(unrelated) is False

"""TF-IDF based document chunk retrieval engine using scikit-learn."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from modules.text_chunker import TextChunk


@dataclass
class RetrievedChunk:
    """A retrieved chunk paired with its similarity score and rank."""

    chunk: TextChunk
    score: float
    rank: int


class TFIDFRetriever:
    """In-memory TF-IDF retriever over document TextChunk objects."""

    def __init__(self) -> None:
        self._chunks: list[TextChunk] = []
        self._vectorizer: Optional[TfidfVectorizer] = None
        self._matrix = None

    @property
    def chunk_count(self) -> int:
        """Return total indexed chunk count."""
        return len(self._chunks)

    def index(self, chunks: list[TextChunk]) -> None:
        """Fit the TF-IDF vectorizer on all provided chunks."""
        self._chunks = list(chunks)
        self._vectorizer = None
        self._matrix = None

        if not self._chunks:
            return

        corpus = [c.text for c in self._chunks]
        # Try English stop words + unigrams/bigrams first; fall back if vocabulary is empty
        for stop_words in ("english", None):
            try:
                vectorizer = TfidfVectorizer(
                    ngram_range=(1, 2),
                    stop_words=stop_words,
                    sublinear_tf=True,
                    lowercase=True,
                )
                matrix = vectorizer.fit_transform(corpus)
                if matrix.shape[1] > 0:
                    self._vectorizer = vectorizer
                    self._matrix = matrix
                    return
            except ValueError:
                continue

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        min_score: float = 0.05,
        doc_ids: Optional[set[str]] = None,
    ) -> list[RetrievedChunk]:
        """Return top-k chunks ranked by cosine similarity above min_score."""
        if not query or not query.strip():
            return []
        if not self._chunks or self._vectorizer is None or self._matrix is None:
            return []

        query_vec = self._vectorizer.transform([query.strip()])
        if query_vec.nnz == 0:
            # Query terms may not appear in English stopword-filtered vocabulary; try raw token match
            return self._lexical_fallback(query, top_k=top_k, min_score=min_score, doc_ids=doc_ids)

        scores = cosine_similarity(query_vec, self._matrix).ravel()
        ranked_indices = np.argsort(scores)[::-1]

        results: list[RetrievedChunk] = []
        for idx in ranked_indices:
            score = float(scores[idx])
            if score < min_score:
                break
            chunk = self._chunks[int(idx)]
            if doc_ids is not None and chunk.doc_id not in doc_ids:
                continue
            results.append(
                RetrievedChunk(chunk=chunk, score=round(score, 4), rank=len(results) + 1)
            )
            if len(results) >= top_k:
                break

        return results

    def _lexical_fallback(
        self,
        query: str,
        top_k: int,
        min_score: float,
        doc_ids: Optional[set[str]],
    ) -> list[RetrievedChunk]:
        """Fallback token-overlap scorer when TF-IDF query vector is sparse."""
        q_tokens = {tok.strip(".,?!:;\"'()[]{}").lower() for tok in query.split()}
        q_tokens.discard("")
        if not q_tokens:
            return []

        scored: list[tuple[float, TextChunk]] = []
        for chunk in self._chunks:
            if doc_ids is not None and chunk.doc_id not in doc_ids:
                continue
            c_tokens = {tok.strip(".,?!:;\"'()[]{}").lower() for tok in chunk.text.split()}
            overlap = len(q_tokens & c_tokens)
            if overlap > 0:
                score = overlap / len(q_tokens)
                if score >= min_score:
                    scored.append((round(score, 4), chunk))

        scored.sort(key=lambda item: item[0], reverse=True)
        return [
            RetrievedChunk(chunk=chunk, score=score, rank=i + 1)
            for i, (score, chunk) in enumerate(scored[:top_k])
        ]

    @staticmethod
    def has_sufficient_evidence(
        results: list[RetrievedChunk],
        min_top_score: float = 0.08,
    ) -> bool:
        """Determine whether retrieved results meet minimum evidence threshold."""
        if not results:
            return False
        return results[0].score >= min_top_score

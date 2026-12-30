"""Local TF-IDF retrieval (Python standard library only).

TF-IDF scores a chunk for a query by how often the query terms appear in
the chunk (term frequency), weighted by how rare those terms are across
the whole collection (inverse document frequency). Cosine similarity
between the query vector and each chunk vector gives the final score.

This is a deliberately small, dependency-free stand-in for embedding
search: it matches on words rather than meaning, which is exactly the
limitation the roadmap in the README addresses.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from .chunking import Chunk

_TOKEN = re.compile(r"[a-z0-9]+")

STOPWORDS = frozenset(
    """
    a an and are as at be by for from how in is it of on or that the this
    to was what when where which who why with
    """.split()
)


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokens with common stopwords removed."""
    return [t for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS]


@dataclass(frozen=True)
class ScoredChunk:
    chunk: Chunk
    score: float


@runtime_checkable
class Retriever(Protocol):
    """Interface every retriever implements.

    The knowledge base depends only on this protocol, so the local TF-IDF
    retriever can be swapped for an embedding retriever (e.g.
    sentence-transformers + a vector store, or a LangChain retriever
    wrapped in an adapter) without touching chunking, the API, or the
    citation format. A replacement must return chunks ordered by
    descending relevance with a comparable ``score``.
    """

    def search(self, query: str, top_k: int = 3) -> list[ScoredChunk]:
        ...


# A factory builds a fresh retriever whenever the chunk set changes.
RetrieverFactory = Callable[[Sequence[Chunk]], Retriever]


class TfidfRetriever:
    """An in-memory TF-IDF index over a fixed list of chunks."""

    def __init__(self, chunks: list[Chunk]) -> None:
        self.chunks = list(chunks)
        self._vectors: list[dict[str, float]] = []
        self._idf: dict[str, float] = {}
        self._build()

    def _build(self) -> None:
        tokenized = [tokenize(c.text) for c in self.chunks]
        n = len(tokenized)
        doc_freq: Counter[str] = Counter()
        for tokens in tokenized:
            doc_freq.update(set(tokens))
        # Smoothed IDF: always >= ~1, never divides by zero.
        self._idf = {
            term: math.log((1 + n) / (1 + df)) + 1.0
            for term, df in doc_freq.items()
        }
        self._vectors = [self._vectorize(tokens) for tokens in tokenized]

    def _vectorize(self, tokens: list[str]) -> dict[str, float]:
        if not tokens:
            return {}
        counts = Counter(tokens)
        vector = {
            term: (count / len(tokens)) * self._idf.get(term, 0.0)
            for term, count in counts.items()
        }
        norm = math.sqrt(sum(v * v for v in vector.values()))
        if norm == 0:
            return {}
        return {term: v / norm for term, v in vector.items()}

    def search(self, query: str, top_k: int = 3) -> list[ScoredChunk]:
        """Return the ``top_k`` chunks most similar to ``query``.

        Chunks with a zero score (no shared terms) are excluded, so an
        empty result means "nothing in the collection matches".
        """
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        query_vector = self._vectorize(tokenize(query))
        if not query_vector:
            return []
        scored = []
        for chunk, vector in zip(self.chunks, self._vectors):
            # Both vectors are unit-normalised, so the dot product is the
            # cosine similarity.
            score = sum(
                weight * vector.get(term, 0.0)
                for term, weight in query_vector.items()
            )
            if score > 0:
                scored.append(ScoredChunk(chunk=chunk, score=score))
        scored.sort(key=lambda s: (-s.score, s.chunk.chunk_id))
        return scored[:top_k]


# Backwards-compatible alias: the TF-IDF retriever is the index.
TfidfIndex = TfidfRetriever


def tfidf_factory(chunks: Sequence[Chunk]) -> Retriever:
    """Default retriever factory: local, lexical TF-IDF (not embeddings)."""
    return TfidfRetriever(list(chunks))

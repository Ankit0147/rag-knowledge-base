"""Knowledge base: load documents, retrieve chunks, answer with citations.

The "generation" step here is extractive: the answer quotes the most
relevant retrieved passage and cites every source chunk it used. That
keeps the whole pipeline runnable offline with no API key, and the
retrieval/citation contract is the same one an LLM-backed version would
use (see the roadmap in the README).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from .chunking import Chunk, Document, chunk_document
from .retrieval import (
    Retriever,
    RetrieverFactory,
    ScoredChunk,
    tfidf_factory,
    tokenize,
)

SUPPORTED_SUFFIXES = {".md", ".txt"}


@dataclass(frozen=True)
class Answer:
    question: str
    text: str
    citations: list[ScoredChunk]

    def format(self) -> str:
        lines = [f"Q: {self.question}", "", f"A: {self.text}"]
        if self.citations:
            lines += ["", "Sources:"]
            for i, scored in enumerate(self.citations, start=1):
                chunk = scored.chunk
                lines.append(
                    f"  [{i}] {chunk.title} ({chunk.source}, "
                    f"chunk {chunk.index}, score {scored.score:.3f})"
                )
                lines.append(f'      "{chunk.text}"')
        return "\n".join(lines)


def _slugify(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    return slug or "document"


def _title_from_text(text: str, fallback: str) -> str:
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("# "):
            return line[2:].strip()
        if line:
            break
    return fallback


class KnowledgeBase:
    """A small in-memory RAG-style knowledge base."""

    def __init__(
        self,
        max_chars: int = 500,
        overlap_chars: int = 80,
        retriever_factory: RetrieverFactory = tfidf_factory,
    ) -> None:
        self.max_chars = max_chars
        self.overlap_chars = overlap_chars
        # Pluggable retrieval: defaults to local lexical TF-IDF; pass a
        # factory returning an embedding retriever to upgrade (see README).
        self.retriever_factory = retriever_factory
        self.documents: list[Document] = []
        self.chunks: list[Chunk] = []
        self._index: Retriever | None = None

    def add_document(self, document: Document) -> int:
        """Add one document; returns how many chunks it produced."""
        new_chunks = chunk_document(
            document,
            max_chars=self.max_chars,
            overlap_chars=self.overlap_chars,
        )
        self.documents.append(document)
        self.chunks.extend(new_chunks)
        self._index = None  # rebuilt lazily on next search
        return len(new_chunks)

    def load_directory(self, directory: str | Path) -> int:
        """Load every ``.md`` / ``.txt`` file in ``directory``.

        Returns the number of documents loaded. Raises ``FileNotFoundError``
        if the directory does not exist.
        """
        path = Path(directory)
        if not path.is_dir():
            raise FileNotFoundError(f"not a directory: {path}")
        loaded = 0
        for file in sorted(path.iterdir()):
            if file.is_file() and file.suffix.lower() in SUPPORTED_SUFFIXES:
                text = file.read_text(encoding="utf-8")
                self.add_document(
                    Document(
                        doc_id=_slugify(file.stem),
                        title=_title_from_text(text, file.stem),
                        source=file.name,
                        text=text,
                    )
                )
                loaded += 1
        return loaded

    def search(self, query: str, top_k: int = 3) -> list[ScoredChunk]:
        if self._index is None:
            self._index = self.retriever_factory(self.chunks)
        return self._index.search(query, top_k=top_k)

    def ask(self, question: str, top_k: int = 3) -> Answer:
        """Answer ``question`` extractively from the retrieved chunks."""
        results = self.search(question, top_k=top_k)
        if not results:
            return Answer(
                question=question,
                text=(
                    "I could not find anything relevant in the loaded "
                    "documents. Try rephrasing, or add documents that cover "
                    "this topic."
                ),
                citations=[],
            )
        best = results[0].chunk
        excerpt = _best_sentence(best.text, question)
        return Answer(
            question=question,
            text=f"{excerpt} [1]",
            citations=results,
        )


def _best_sentence(text: str, question: str) -> str:
    """Pick the sentence in ``text`` sharing the most terms with the question."""
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
    if not sentences:
        return text.strip()
    question_terms = set(tokenize(question))
    return max(
        sentences,
        key=lambda s: len(question_terms & set(tokenize(s))),
    )

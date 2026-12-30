"""Document model and text chunking.

Chunking splits a long document into smaller, overlapping passages so that
retrieval can point at the specific passage that answers a question instead
of returning a whole file.
"""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Document:
    """A single source document."""

    doc_id: str
    title: str
    source: str  # file name or other human-readable origin
    text: str


@dataclass(frozen=True)
class Chunk:
    """One retrievable passage from a document."""

    chunk_id: str  # e.g. "python-basics#2"
    doc_id: str
    title: str
    source: str
    index: int  # position of the chunk within its document
    text: str


_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


def _split_sentences(text: str) -> list[str]:
    # Markdown headings and blockquotes are metadata/labels, not answerable
    # content; the document title already travels with every citation.
    text = "\n".join(
        line
        for line in text.splitlines()
        if not line.lstrip().startswith(("#", ">"))
    )
    parts: list[str] = []
    for paragraph in re.split(r"\n\s*\n", text.strip()):
        paragraph = " ".join(paragraph.split())
        if not paragraph:
            continue
        parts.extend(s.strip() for s in _SENTENCE_END.split(paragraph) if s.strip())
    return parts


def chunk_document(
    document: Document,
    max_chars: int = 500,
    overlap_chars: int = 80,
) -> list[Chunk]:
    """Split ``document`` into chunks of at most roughly ``max_chars``.

    Sentences are packed greedily. The tail of each chunk (up to
    ``overlap_chars``) is repeated at the start of the next chunk so an
    idea that straddles a boundary is still retrievable from either side.
    A single sentence longer than ``max_chars`` is hard-split.
    """
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")
    if not 0 <= overlap_chars < max_chars:
        raise ValueError("overlap_chars must be >= 0 and < max_chars")

    sentences: list[str] = []
    for sentence in _split_sentences(document.text):
        while len(sentence) > max_chars:
            sentences.append(sentence[:max_chars])
            sentence = sentence[max_chars:]
        if sentence:
            sentences.append(sentence)

    raw_chunks: list[str] = []
    current = ""
    for sentence in sentences:
        candidate = f"{current} {sentence}".strip()
        if len(candidate) <= max_chars or not current:
            current = candidate
        else:
            raw_chunks.append(current)
            tail = current[-overlap_chars:] if overlap_chars else ""
            # Start the next chunk mid-word would look odd; trim to a space.
            if " " in tail:
                tail = tail.split(" ", 1)[1]
            current = f"{tail} {sentence}".strip()
            # Overlap + a long sentence can still exceed the budget.
            while len(current) > max_chars:
                raw_chunks.append(current[:max_chars])
                current = current[max_chars:].strip()
    if current:
        raw_chunks.append(current)

    return [
        Chunk(
            chunk_id=f"{document.doc_id}#{i}",
            doc_id=document.doc_id,
            title=document.title,
            source=document.source,
            index=i,
            text=text,
        )
        for i, text in enumerate(raw_chunks)
    ]

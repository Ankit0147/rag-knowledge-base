"""Offline RAG-style document Q&A with TF-IDF retrieval and citations."""

from .chunking import Chunk, Document, chunk_document
from .knowledge_base import Answer, KnowledgeBase
from .retrieval import (
    Retriever,
    ScoredChunk,
    TfidfIndex,
    TfidfRetriever,
    tfidf_factory,
    tokenize,
)

__all__ = [
    "Answer",
    "Chunk",
    "Document",
    "KnowledgeBase",
    "Retriever",
    "ScoredChunk",
    "TfidfIndex",
    "TfidfRetriever",
    "chunk_document",
    "tfidf_factory",
    "tokenize",
]

__version__ = "0.1.0"

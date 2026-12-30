"""FastAPI layer over the stdlib-only core.

The core package (chunking, retrieval, knowledge base) has no third-party
dependencies; this module is the only place FastAPI is imported, so the
core and its tests run without FastAPI installed.

Run locally:
    pip install -e ".[api]"
    uvicorn rag_kb.api:app --reload

Environment:
    RAG_DOCS_DIR          directory of .md/.txt docs to load at startup
                          (default: sample_docs, if it exists)
    RAG_LOAD_SAMPLE_DOCS  set to "0" to start with an empty knowledge base
"""

from __future__ import annotations

import os
import threading
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from pydantic import BaseModel, Field

from .chunking import Document
from .knowledge_base import SUPPORTED_SUFFIXES, KnowledgeBase, _slugify
from .retrieval import ScoredChunk

MAX_UPLOAD_BYTES = 1_000_000  # 1 MB of text is plenty for this demo API


class IngestRequest(BaseModel):
    title: str = Field(min_length=1, max_length=200)
    text: str = Field(min_length=1, max_length=200_000)
    source: str | None = Field(default=None, max_length=200)


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    top_k: int = Field(default=3, ge=1, le=10)


class CitationOut(BaseModel):
    chunk_id: str
    doc_id: str
    title: str
    source: str
    chunk_index: int
    score: float
    text: str


def _citation(scored: ScoredChunk) -> CitationOut:
    chunk = scored.chunk
    return CitationOut(
        chunk_id=chunk.chunk_id,
        doc_id=chunk.doc_id,
        title=chunk.title,
        source=chunk.source,
        chunk_index=chunk.index,
        score=round(scored.score, 4),
        text=chunk.text,
    )


def create_app(kb: KnowledgeBase | None = None) -> FastAPI:
    """Build the app around ``kb`` (a fresh empty one by default)."""
    knowledge_base = kb if kb is not None else KnowledgeBase()
    lock = threading.Lock()  # ingestion mutates state; serialise access

    app = FastAPI(
        title="rag-knowledge-base",
        description=(
            "Offline RAG-style document Q&A: lexical TF-IDF retrieval "
            "(not semantic embeddings) with extractive, cited answers. "
            "No API key required."
        ),
        version="0.1.0",
    )
    app.state.kb = knowledge_base

    @app.get("/health")
    def health() -> dict:
        with lock:
            return {
                "status": "ok",
                "documents": len(knowledge_base.documents),
                "chunks": len(knowledge_base.chunks),
            }

    @app.get("/documents")
    def list_documents() -> dict:
        with lock:
            counts: dict[str, int] = {}
            for chunk in knowledge_base.chunks:
                counts[chunk.doc_id] = counts.get(chunk.doc_id, 0) + 1
            return {
                "documents": [
                    {
                        "doc_id": doc.doc_id,
                        "title": doc.title,
                        "source": doc.source,
                        "chunks": counts.get(doc.doc_id, 0),
                    }
                    for doc in knowledge_base.documents
                ]
            }

    def _ingest(title: str, source: str, text: str) -> dict:
        with lock:
            doc_id = _slugify(title)
            existing = {d.doc_id for d in knowledge_base.documents}
            suffix = 2
            unique_id = doc_id
            while unique_id in existing:
                unique_id = f"{doc_id}-{suffix}"
                suffix += 1
            added = knowledge_base.add_document(
                Document(doc_id=unique_id, title=title, source=source, text=text)
            )
            return {
                "doc_id": unique_id,
                "title": title,
                "source": source,
                "chunks_added": added,
                "total_documents": len(knowledge_base.documents),
                "total_chunks": len(knowledge_base.chunks),
            }

    @app.post("/documents", status_code=201)
    def ingest_document(payload: IngestRequest) -> dict:
        """Ingest raw text as a new document."""
        return _ingest(
            title=payload.title,
            source=payload.source or "api",
            text=payload.text,
        )

    @app.post("/documents/upload", status_code=201)
    async def upload_document(file: UploadFile = File(...)) -> dict:
        """Ingest an uploaded .md or .txt file."""
        suffix = Path(file.filename or "").suffix.lower()
        if suffix not in SUPPORTED_SUFFIXES:
            raise HTTPException(
                status_code=415,
                detail=f"unsupported file type {suffix!r}; use .md or .txt",
            )
        raw = await file.read(MAX_UPLOAD_BYTES + 1)
        if len(raw) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="file larger than 1 MB")
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            raise HTTPException(
                status_code=422, detail="file is not valid UTF-8 text"
            ) from None
        if not text.strip():
            raise HTTPException(status_code=422, detail="file is empty")
        return _ingest(
            title=Path(file.filename).stem,
            source=file.filename,
            text=text,
        )

    @app.post("/ask")
    def ask(payload: AskRequest) -> dict:
        """Ask a question; answer is extractive and cites its chunks."""
        with lock:
            answer = knowledge_base.ask(payload.question, top_k=payload.top_k)
        return {
            "question": answer.question,
            "answer": answer.text,
            "answer_type": "extractive",
            "citations": [_citation(c).model_dump() for c in answer.citations],
        }

    @app.get("/search")
    def search(
        q: str = Query(min_length=1, max_length=1000),
        top_k: int = Query(default=3, ge=1, le=10),
    ) -> dict:
        """Raw retrieval: ranked chunks without the answer step."""
        with lock:
            results = knowledge_base.search(q, top_k=top_k)
        return {
            "query": q,
            "results": [_citation(c).model_dump() for c in results],
        }

    return app


def _default_app() -> FastAPI:
    kb = KnowledgeBase()
    if os.environ.get("RAG_LOAD_SAMPLE_DOCS", "1") != "0":
        docs_dir = Path(os.environ.get("RAG_DOCS_DIR", "sample_docs"))
        if docs_dir.is_dir():
            kb.load_directory(docs_dir)
    return create_app(kb)


app = _default_app()

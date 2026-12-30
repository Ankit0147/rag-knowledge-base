# rag-knowledge-base

A retrieval-augmented document Q&A backend that runs **fully offline with no
API key**: ingest Markdown/text documents, chunk them, retrieve the most
relevant passages, and answer with cited source chunks — via a FastAPI REST
API or a CLI.

> **Honest scope:** retrieval today is **lexical TF-IDF** (keyword matching,
> implemented from scratch with the Python standard library), **not**
> semantic embeddings, and answers are **extractive** (the most relevant
> sentence from the top chunk, with citations), not LLM-generated. The
> retriever sits behind an interface so embeddings/LangChain/an LLM can be
> plugged in without changing the API — see [Roadmap](#roadmap).

## Problem

Answering questions over a pile of documents usually means either reading
everything yourself or sending your data to a paid LLM API. This project
implements the retrieval half of RAG — ingestion, chunking, indexing,
ranked retrieval, and cited answers — locally and transparently, so every
answer can be traced back to the exact passage it came from.

## Architecture

```mermaid
flowchart LR
    subgraph Clients
        CLI[CLI<br/>python -m rag_kb]
        API[FastAPI REST API<br/>/documents /ask /search]
    end
    subgraph Core["Core package (stdlib only, no API key)"]
        ING[Ingestion<br/>.md / .txt files, uploads, raw text]
        CH[Chunking<br/>sentence packing + overlap]
        RET[Retriever interface]
        TFIDF[TF-IDF retriever<br/>lexical, cosine similarity]
        ANS[Extractive answer<br/>+ cited chunks]
    end
    CLI --> ING
    API --> ING
    ING --> CH --> RET
    RET -.->|default| TFIDF
    RET -.->|future| EMB[sentence-transformers /<br/>LangChain retriever]
    RET --> ANS
```

Module layout:

```
src/rag_kb/
  chunking.py        Document/Chunk models + overlapping sentence chunker
  retrieval.py       Retriever protocol + TF-IDF retriever (stdlib only)
  knowledge_base.py  Load documents, search, extractive cited answers
  evaluation.py      Hit-rate/recall@k + MRR over a labelled question set
  api.py             FastAPI layer (only module that imports FastAPI)
  cli.py             Command-line demo / interactive mode
sample_docs/         3 sample documents (labelled sample data)
eval/eval_set.json   18 labelled evaluation questions
scripts/evaluate.py  Runs the retrieval evaluation
tests/               23 unit tests (unittest)
```

## Features

- **Ingestion**: folder of `.md`/`.txt` files, `POST /documents` (raw text),
  or `POST /documents/upload` (multipart file, type/size validated).
- **Chunking**: sentence-aware packing (~500 chars) with overlap so ideas
  straddling a boundary stay findable; Markdown headings/labels excluded.
- **Retrieval**: TF-IDF with smoothed IDF and cosine similarity, written
  from scratch — no `sklearn`, no downloads, no network.
- **Cited answers**: every answer names its source chunks (document, chunk
  index, score, full chunk text). No match → it says so instead of guessing.
- **Pluggable retriever**: `KnowledgeBase(retriever_factory=...)` accepts any
  object implementing the `Retriever` protocol.
- **Evaluation harness**: labelled questions with hit-rate/recall@k and MRR.
- **Docker + CI**: `Dockerfile` (non-root, healthcheck) and GitHub Actions
  running tests (Python 3.11/3.12) plus a stdlib-only job proving the core
  needs no third-party packages.

## Setup & run

Requires Python ≥ 3.10. The core needs **zero** dependencies:

```bash
# CLI demo (no install needed)
PYTHONPATH=src python3 -m rag_kb --docs sample_docs \
    --query "What does TF-IDF measure?" --top-k 2

# Tests (API tests skip themselves if FastAPI is absent)
python3 -m unittest discover -s tests -v

# Retrieval evaluation
PYTHONPATH=src python3 scripts/evaluate.py
```

REST API (installs FastAPI/uvicorn):

```bash
pip install -e ".[api]"
uvicorn rag_kb.api:app --reload        # loads sample_docs/ by default
# interactive docs at http://127.0.0.1:8000/docs
```

Docker:

```bash
docker build -t rag-knowledge-base .
docker run -p 8000:8000 rag-knowledge-base
```

Configuration is via environment variables — see `.env.example`
(`RAG_DOCS_DIR`, `RAG_LOAD_SAMPLE_DOCS`). No secrets are required.

## Example output (actual, from running the commands above)

CLI:

```text
Loaded 3 document(s), 7 chunk(s) from sample_docs

Q: What does TF-IDF measure?

A: TF-IDF measures how important a word is to one document within a collection. [1]

Sources:
  [1] TF-IDF Explained (tfidf-explained.md, chunk 0, score 0.279)
      "TF-IDF measures how important a word is to one document within a collection. It multiplies term frequency, ..."
  [2] TF-IDF Explained (tfidf-explained.md, chunk 1, score 0.197)
      "several times above a passage that only shares generic words with the query. ..."
```

API:

```bash
curl -s localhost:8000/health
# {"status":"ok","documents":3,"chunks":7}

curl -s -X POST localhost:8000/ask -H 'content-type: application/json' \
  -d '{"question":"What does TF-IDF measure?","top_k":1}'
```

```json
{
  "question": "What does TF-IDF measure?",
  "answer": "TF-IDF measures how important a word is to one document within a collection. [1]",
  "answer_type": "extractive",
  "citations": [
    {
      "chunk_id": "tfidf-explained#0",
      "doc_id": "tfidf-explained",
      "title": "TF-IDF Explained",
      "source": "tfidf-explained.md",
      "chunk_index": 0,
      "score": 0.279,
      "text": "TF-IDF measures how important a word is to one document within a collection. ..."
    }
  ]
}
```

Ingest your own text, then ask about it:

```bash
curl -s -X POST localhost:8000/documents -H 'content-type: application/json' \
  -d '{"title":"Demo Note","text":"Vector databases store embeddings for similarity search."}'
# {"doc_id":"demo-note","title":"Demo Note","source":"api","chunks_added":1,
#  "total_documents":4,"total_chunks":8}
```

Endpoints: `GET /health`, `GET /documents`, `POST /documents`,
`POST /documents/upload`, `POST /ask`, `GET /search?q=...&top_k=...`.

## Retrieval evaluation (measured, small)

`eval/eval_set.json` holds **18 labelled questions** (including paraphrases)
over the 3 sample documents / 7 chunks, each naming the one source file that
should answer it. Measured with `PYTHONPATH=src python3 scripts/evaluate.py`:

| Metric | Result |
| --- | --- |
| hit-rate@1 (= recall@1) | 17/18 = 0.944 |
| hit-rate@3 (= recall@3) | 18/18 = 1.000 |
| MRR | 0.972 |

Read this honestly: the corpus is tiny and the questions were written
against these documents, so this is a regression check, not a benchmark.
The one rank-1 miss is the paraphrase *"Breaking text into pieces before
searching it"* — exactly the synonym gap lexical TF-IDF has and embeddings
fix. The harness is the point: swap the retriever and the same script
measures whether it actually got better.

## Design decisions & trade-offs

- **Stdlib-only core.** TF-IDF, chunking, and evaluation use only the
  standard library, so the project runs anywhere offline with no API key
  and the algorithm is fully inspectable. Cost: lexical matching only —
  no synonym/semantic understanding.
- **Retriever interface, not a framework.** `Retriever` is a small
  `Protocol`; the knowledge base takes a factory. An embedding retriever
  (sentence-transformers + FAISS/Chroma) or a LangChain retriever adapter
  drops in without touching chunking, the API, or citations.
- **Extractive answers.** Quoting the best sentence with citations cannot
  hallucinate and needs no LLM. Cost: answers are verbatim, single-source
  sentences rather than synthesised prose. The retrieved chunks are
  already the exact context an LLM step would consume.
- **In-memory index, rebuilt on change.** Simple and correct for small
  corpora; ingestion invalidates the index and it rebuilds lazily.
  Cost: no persistence and O(chunks) rebuild — fine at demo scale, wrong
  at production scale (that's what a vector store is for).
- **FastAPI only at the edge.** `api.py` is the sole FastAPI import, so
  core tests pass with no third-party packages (CI proves this). A lock
  serialises access since ingestion mutates shared state.

## Roadmap

1. **Embedding retriever**: sentence-transformers (`all-MiniLM-L6-v2`) +
   FAISS behind the existing `Retriever` protocol; re-run the eval harness
   and compare hit-rate@k against the TF-IDF baseline above.
2. **LLM generation**: pass retrieved chunks to an LLM (local or API) to
   synthesise answers while keeping the same citation format; keep
   extractive mode as the offline fallback.
3. **LangChain integration**: adapter exposing this pipeline as a LangChain
   retriever/chain for ecosystem compatibility.
4. **Persistence & scale**: store chunks/vectors (SQLite/Chroma), support
   PDF ingestion, incremental indexing instead of full rebuilds.
5. **Bigger evaluation**: larger, independently-written question set with
   multiple relevant chunks per question (true recall@k, nDCG).

## Tech stack

Python 3.10+ · FastAPI + uvicorn (API layer only) · TF-IDF from scratch
(stdlib) · unittest · Docker · GitHub Actions

## License

MIT — see [LICENSE](LICENSE). Sample documents and evaluation questions in
`sample_docs/` and `eval/` are sample data written for this project.

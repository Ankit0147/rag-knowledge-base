#!/usr/bin/env python3
"""Run the labelled retrieval evaluation over the sample documents.

Usage (from the repo root, no installation needed):
    PYTHONPATH=src python3 scripts/evaluate.py
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rag_kb.evaluation import evaluate, load_eval_set
from rag_kb.knowledge_base import KnowledgeBase


def main() -> int:
    kb = KnowledgeBase()
    loaded = kb.load_directory(ROOT / "sample_docs")
    items = load_eval_set(ROOT / "eval" / "eval_set.json")
    print(
        f"Documents: {loaded}, chunks: {len(kb.chunks)}, "
        f"retriever: lexical TF-IDF (stdlib)"
    )
    report = evaluate(kb, items, ks=(1, 3))
    for result in report.results:
        rank = result.rank if result.rank is not None else "-"
        print(f"  rank {rank}: {result.question} -> {result.retrieved_sources}")
    print(report.format())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

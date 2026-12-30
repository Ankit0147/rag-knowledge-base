"""Command-line interface.

Examples:
    python -m rag_kb --docs sample_docs --query "What is TF-IDF?"
    python -m rag_kb --docs sample_docs            # runs demo questions
    python -m rag_kb --docs sample_docs --interactive
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .knowledge_base import KnowledgeBase

DEMO_QUESTIONS = [
    "How does chunking help retrieval?",
    "What does TF-IDF measure?",
    "Why cite sources in an answer?",
]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rag-kb",
        description="Offline RAG-style document Q&A (TF-IDF retrieval, cited sources).",
    )
    parser.add_argument(
        "--docs",
        default="sample_docs",
        help="directory of .md/.txt documents (default: sample_docs)",
    )
    parser.add_argument("--query", "-q", help="ask a single question")
    parser.add_argument(
        "--top-k", type=int, default=3, help="chunks to cite (default: 3)"
    )
    parser.add_argument(
        "--interactive",
        "-i",
        action="store_true",
        help="ask questions in a loop (Ctrl-D or 'quit' to exit)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    kb = KnowledgeBase()
    try:
        loaded = kb.load_directory(Path(args.docs))
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if loaded == 0:
        print(f"error: no .md/.txt documents found in {args.docs}", file=sys.stderr)
        return 2
    print(
        f"Loaded {loaded} document(s), {len(kb.chunks)} chunk(s) "
        f"from {args.docs}\n"
    )

    if args.query:
        print(kb.ask(args.query, top_k=args.top_k).format())
        return 0

    if args.interactive:
        print("Ask a question (or 'quit'):")
        while True:
            try:
                question = input("> ").strip()
            except EOFError:
                print()
                return 0
            if not question:
                continue
            if question.lower() in {"quit", "exit"}:
                return 0
            print(kb.ask(question, top_k=args.top_k).format())
            print()

    for question in DEMO_QUESTIONS:
        print(kb.ask(question, top_k=args.top_k).format())
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

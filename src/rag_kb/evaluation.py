"""Retrieval evaluation against a small labelled question set.

Each labelled item names the source file that should answer the question.
With one relevant source per question, recall@k and hit-rate@k coincide:
the fraction of questions whose expected source appears in the top-k
retrieved chunks. MRR (mean reciprocal rank of the first chunk from the
expected source) is reported too.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .knowledge_base import KnowledgeBase


@dataclass(frozen=True)
class EvalItem:
    question: str
    expected_source: str


@dataclass(frozen=True)
class EvalResult:
    question: str
    expected_source: str
    retrieved_sources: list[str]
    rank: int | None  # 1-based rank of first expected-source chunk, if any


@dataclass(frozen=True)
class EvalReport:
    results: list[EvalResult]
    ks: tuple[int, ...]

    def hit_rate(self, k: int) -> float:
        if not self.results:
            return 0.0
        hits = sum(1 for r in self.results if r.rank is not None and r.rank <= k)
        return hits / len(self.results)

    @property
    def mrr(self) -> float:
        if not self.results:
            return 0.0
        return sum(1.0 / r.rank for r in self.results if r.rank) / len(self.results)

    def format(self) -> str:
        lines = [
            f"Labelled questions: {len(self.results)}",
        ]
        for k in self.ks:
            hits = sum(
                1 for r in self.results if r.rank is not None and r.rank <= k
            )
            lines.append(
                f"hit-rate@{k} (= recall@{k}, one relevant source/question): "
                f"{hits}/{len(self.results)} = {self.hit_rate(k):.3f}"
            )
        lines.append(f"MRR: {self.mrr:.3f}")
        misses = [r for r in self.results if r.rank is None]
        if misses:
            lines.append("Misses (expected source not retrieved):")
            for r in misses:
                lines.append(
                    f"  - {r.question!r} expected {r.expected_source}, "
                    f"got {r.retrieved_sources or '[]'}"
                )
        return "\n".join(lines)


def load_eval_set(path: str | Path) -> list[EvalItem]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return [
        EvalItem(question=item["question"], expected_source=item["expected_source"])
        for item in data["questions"]
    ]


def evaluate(
    kb: KnowledgeBase,
    items: list[EvalItem],
    ks: tuple[int, ...] = (1, 3),
) -> EvalReport:
    max_k = max(ks)
    results = []
    for item in items:
        retrieved = kb.search(item.question, top_k=max_k)
        sources = [s.chunk.source for s in retrieved]
        rank = next(
            (i for i, s in enumerate(sources, start=1) if s == item.expected_source),
            None,
        )
        results.append(
            EvalResult(
                question=item.question,
                expected_source=item.expected_source,
                retrieved_sources=sources,
                rank=rank,
            )
        )
    return EvalReport(results=results, ks=ks)

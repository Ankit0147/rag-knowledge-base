import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rag_kb.chunking import Document
from rag_kb.evaluation import EvalItem, evaluate, load_eval_set
from rag_kb.knowledge_base import KnowledgeBase

ROOT = Path(__file__).resolve().parents[1]


class EvaluationTests(unittest.TestCase):
    def test_metrics_on_known_data(self):
        kb = KnowledgeBase()
        kb.add_document(
            Document("a", "A", "a.md", "Chunking splits documents into passages.")
        )
        kb.add_document(
            Document("b", "B", "b.md", "Cooking rice needs water and patience.")
        )
        items = [
            EvalItem("How does chunking split documents?", "a.md"),
            EvalItem("Explain orbital mechanics", "b.md"),  # deliberate miss
        ]
        report = evaluate(kb, items, ks=(1, 3))
        self.assertEqual(report.hit_rate(1), 0.5)
        self.assertEqual(report.hit_rate(3), 0.5)
        self.assertEqual(report.mrr, 0.5)

    def test_labelled_eval_set_loads_and_runs(self):
        kb = KnowledgeBase()
        kb.load_directory(ROOT / "sample_docs")
        items = load_eval_set(ROOT / "eval" / "eval_set.json")
        self.assertGreaterEqual(len(items), 10)
        report = evaluate(kb, items, ks=(1, 3))
        # Sanity floor only; the honest measured numbers live in the README
        # and come from scripts/evaluate.py, not from this assertion.
        self.assertGreater(report.hit_rate(3), 0.5)


if __name__ == "__main__":
    unittest.main()

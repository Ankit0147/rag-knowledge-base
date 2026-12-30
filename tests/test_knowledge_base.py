import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rag_kb.chunking import Document
from rag_kb.knowledge_base import KnowledgeBase

SAMPLE_DIR = Path(__file__).resolve().parents[1] / "sample_docs"


class KnowledgeBaseTests(unittest.TestCase):
    def test_ask_returns_cited_answer(self):
        kb = KnowledgeBase()
        kb.add_document(
            Document(
                doc_id="notes",
                title="Notes",
                source="notes.md",
                text="Chunking helps retrieval match specific questions precisely.",
            )
        )
        answer = kb.ask("How does chunking help retrieval?")
        self.assertIn("Chunking helps retrieval", answer.text)
        self.assertTrue(answer.citations)
        self.assertEqual(answer.citations[0].chunk.source, "notes.md")
        self.assertIn("Sources:", answer.format())

    def test_ask_with_no_match_says_so_without_citations(self):
        kb = KnowledgeBase()
        kb.add_document(
            Document(doc_id="a", title="A", source="a.md", text="Cats sleep a lot.")
        )
        answer = kb.ask("Explain orbital mechanics")
        self.assertIn("could not find", answer.text)
        self.assertEqual(answer.citations, [])

    def test_load_directory_loads_sample_docs(self):
        kb = KnowledgeBase()
        loaded = kb.load_directory(SAMPLE_DIR)
        self.assertEqual(loaded, 3)
        self.assertGreater(len(kb.chunks), 0)
        answer = kb.ask("What does TF-IDF measure?")
        self.assertTrue(answer.citations)
        self.assertEqual(answer.citations[0].chunk.source, "tfidf-explained.md")

    def test_load_directory_missing_raises(self):
        with self.assertRaises(FileNotFoundError):
            KnowledgeBase().load_directory("/nonexistent/path/xyz")

    def test_load_directory_ignores_unsupported_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "keep.md").write_text("# Keep\n\nUseful text here.")
            Path(tmp, "skip.png").write_bytes(b"\x89PNG")
            kb = KnowledgeBase()
            self.assertEqual(kb.load_directory(tmp), 1)
            self.assertEqual(kb.documents[0].title, "Keep")


if __name__ == "__main__":
    unittest.main()

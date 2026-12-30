import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rag_kb.chunking import Document, chunk_document


def make_doc(text: str) -> Document:
    return Document(doc_id="doc", title="Doc", source="doc.md", text=text)


class ChunkDocumentTests(unittest.TestCase):
    def test_short_document_is_one_chunk(self):
        chunks = chunk_document(make_doc("One short sentence."))
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].chunk_id, "doc#0")
        self.assertEqual(chunks[0].text, "One short sentence.")

    def test_long_document_splits_within_budget(self):
        text = " ".join(f"Sentence number {i} about retrieval." for i in range(40))
        chunks = chunk_document(make_doc(text), max_chars=200, overlap_chars=40)
        self.assertGreater(len(chunks), 1)
        for chunk in chunks:
            self.assertLessEqual(len(chunk.text), 200)
        self.assertEqual([c.index for c in chunks], list(range(len(chunks))))

    def test_empty_document_produces_no_chunks(self):
        self.assertEqual(chunk_document(make_doc("   \n\n  ")), [])

    def test_very_long_sentence_is_hard_split(self):
        chunks = chunk_document(make_doc("x" * 450), max_chars=200, overlap_chars=0)
        self.assertEqual([len(c.text) for c in chunks], [200, 200, 50])

    def test_markdown_headings_and_quotes_are_not_chunked(self):
        text = "# Title\n\n> A label line.\n\nReal content sentence here."
        chunks = chunk_document(make_doc(text))
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].text, "Real content sentence here.")

    def test_invalid_parameters_raise(self):
        with self.assertRaises(ValueError):
            chunk_document(make_doc("hi"), max_chars=0)
        with self.assertRaises(ValueError):
            chunk_document(make_doc("hi"), max_chars=100, overlap_chars=100)


if __name__ == "__main__":
    unittest.main()

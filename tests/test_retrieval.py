import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rag_kb.chunking import Chunk
from rag_kb.retrieval import TfidfIndex, tokenize


def make_chunk(chunk_id: str, text: str) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        doc_id=chunk_id.split("#")[0],
        title="T",
        source="t.md",
        index=0,
        text=text,
    )


class TokenizeTests(unittest.TestCase):
    def test_lowercases_and_drops_stopwords(self):
        self.assertEqual(tokenize("What is TF-IDF?"), ["tf", "idf"])


class TfidfIndexTests(unittest.TestCase):
    def setUp(self):
        self.index = TfidfIndex(
            [
                make_chunk("a#0", "Chunking splits documents into passages."),
                make_chunk("b#0", "TF-IDF weights rare words more heavily."),
                make_chunk("c#0", "Cooking rice needs water and patience."),
            ]
        )

    def test_relevant_chunk_ranks_first(self):
        results = self.index.search("How does chunking split documents?")
        self.assertTrue(results)
        self.assertEqual(results[0].chunk.chunk_id, "a#0")
        self.assertGreater(results[0].score, 0)

    def test_no_shared_terms_returns_empty(self):
        self.assertEqual(self.index.search("quantum entanglement photons"), [])

    def test_top_k_limits_results(self):
        results = self.index.search("documents words water", top_k=2)
        self.assertLessEqual(len(results), 2)

    def test_empty_query_returns_empty(self):
        self.assertEqual(self.index.search("what is the"), [])

    def test_invalid_top_k_raises(self):
        with self.assertRaises(ValueError):
            self.index.search("chunking", top_k=0)


if __name__ == "__main__":
    unittest.main()

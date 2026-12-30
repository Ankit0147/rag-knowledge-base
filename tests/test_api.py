"""API tests. Skipped cleanly when FastAPI is not installed, so the core
test suite still passes in a stdlib-only environment."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

try:
    from fastapi.testclient import TestClient

    from rag_kb.api import create_app
    from rag_kb.knowledge_base import KnowledgeBase

    HAS_FASTAPI = True
except ImportError:
    HAS_FASTAPI = False


@unittest.skipUnless(HAS_FASTAPI, "FastAPI not installed (core-only env)")
class ApiTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(create_app(KnowledgeBase()))

    def test_health_empty(self):
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["documents"], 0)

    def test_ingest_then_ask_with_citations(self):
        created = self.client.post(
            "/documents",
            json={
                "title": "Chunking Notes",
                "text": "Chunking helps retrieval match specific questions precisely.",
            },
        )
        self.assertEqual(created.status_code, 201)
        self.assertGreaterEqual(created.json()["chunks_added"], 1)

        asked = self.client.post(
            "/ask", json={"question": "How does chunking help retrieval?"}
        )
        self.assertEqual(asked.status_code, 200)
        body = asked.json()
        self.assertEqual(body["answer_type"], "extractive")
        self.assertTrue(body["citations"])
        self.assertEqual(body["citations"][0]["title"], "Chunking Notes")

    def test_upload_markdown_and_reject_other_types(self):
        ok = self.client.post(
            "/documents/upload",
            files={"file": ("notes.md", b"# Notes\n\nTF-IDF weights rare words.", "text/markdown")},
        )
        self.assertEqual(ok.status_code, 201)
        bad = self.client.post(
            "/documents/upload",
            files={"file": ("photo.png", b"\x89PNG", "image/png")},
        )
        self.assertEqual(bad.status_code, 415)

    def test_search_and_validation(self):
        self.client.post(
            "/documents",
            json={"title": "Rice", "text": "Cooking rice needs water."},
        )
        found = self.client.get("/search", params={"q": "cooking rice"})
        self.assertEqual(found.status_code, 200)
        self.assertTrue(found.json()["results"])
        invalid = self.client.post("/ask", json={"question": "", "top_k": 99})
        self.assertEqual(invalid.status_code, 422)


if __name__ == "__main__":
    unittest.main()

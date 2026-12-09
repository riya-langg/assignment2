"""
Unit and integration tests for natural language image search and hybrid retrieval.
"""
import unittest

from backend.search import SearchEngine
from backend.storage import storage_manager


class TestSearchEngine(unittest.TestCase):

    def setUp(self):
        self.search_engine = SearchEngine()
        storage_manager.seed_samples_if_empty()
        self.search_engine.index_all()

    def test_search_sunset_returns_sunset_images(self):
        """Verify natural language query 'sunset' retrieves sunset landscape."""
        results = self.search_engine.search("sunset", limit=5)
        self.assertGreater(len(results), 0)

        # Top results should include sunset images
        titles = [r.image.title.lower() for r in results[:2]]
        has_sunset = any("sunset" in t for t in titles)
        self.assertTrue(has_sunset, f"Expected sunset image in top results, got: {titles}")
        self.assertGreater(results[0].score, 0.5)

    def test_search_mountain_returns_mountain_image(self):
        """Verify natural language query 'mountain' retrieves alpine peak."""
        results = self.search_engine.search("mountain", limit=5)
        self.assertGreater(len(results), 0)

        top_match = results[0]
        self.assertIn("mountain", (top_match.image.title + " " + top_match.image.caption + " " + " ".join(top_match.image.tags)).lower())
        self.assertGreater(top_match.score, 0.5)

    def test_search_puppy_dog(self):
        """Verify query 'cute happy puppy' retrieves golden retriever."""
        results = self.search_engine.search("cute happy puppy dog", limit=5)
        self.assertGreater(len(results), 0)
        self.assertEqual(results[0].image.title, "Golden Retriever Puppy")


if __name__ == "__main__":
    unittest.main()

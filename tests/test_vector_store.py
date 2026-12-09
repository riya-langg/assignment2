"""
Unit tests for vector database implementations: ChromaDB, FAISS, and JSON Vector Index.
"""
import unittest
import numpy as np

from backend.config import DATA_DIR
from backend.vector_store import ChromaVectorStore, FAISSVectorStore, JSONVectorStore, UnifiedVectorStore


class TestVectorStores(unittest.TestCase):

    def test_json_vector_store(self):
        dim = 384
        test_file = DATA_DIR / "test_vector_index.json"
        store = JSONVectorStore(file_path=test_file)
        store.clear()

        # Insert test vectors of standard dim
        vec_a = np.zeros(dim, dtype=np.float32)
        vec_a[0] = 1.0
        vec_b = np.zeros(dim, dtype=np.float32)
        vec_b[1] = 1.0
        store.add_or_update("doc_a", vec_a.tolist(), {"title": "A"})
        store.add_or_update("doc_b", vec_b.tolist(), {"title": "B"})

        self.assertEqual(store.count(), 2)

        # Search matching vec_a
        q = np.zeros(dim, dtype=np.float32)
        q[0] = 0.95
        results = store.search(q.tolist(), top_k=2)
        self.assertEqual(len(results), 2)
        self.assertEqual(results[0][0], "doc_a")
        self.assertGreater(results[0][1], 0.8)

        if test_file.exists():
            test_file.unlink()

    def test_faiss_vector_store(self):
        store = FAISSVectorStore()
        store.clear()

        dim = 384
        vec_a = np.zeros(dim, dtype=np.float32)
        vec_a[0] = 1.0
        vec_b = np.zeros(dim, dtype=np.float32)
        vec_b[1] = 1.0

        store.add_or_update("doc_a", vec_a.tolist(), {"title": "A"})
        store.add_or_update("doc_b", vec_b.tolist(), {"title": "B"})

        self.assertEqual(store.count(), 2)

        q = np.zeros(dim, dtype=np.float32)
        q[0] = 0.95
        results = store.search(q.tolist(), top_k=2)
        self.assertEqual(results[0][0], "doc_a")
        self.assertGreater(results[0][1], 0.8)

    def test_chroma_vector_store(self):
        store = ChromaVectorStore(collection_name="test_collection_unit")
        store.clear()

        dim = 384
        vec_a = np.zeros(dim, dtype=np.float32)
        vec_a[0] = 1.0
        store.add_or_update("doc_a", vec_a.tolist(), {"title": "Sunset"})
        self.assertEqual(store.count(), 1)

        q = np.zeros(dim, dtype=np.float32)
        q[0] = 0.9
        results = store.search(q.tolist(), top_k=1)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0][0], "doc_a")
        self.assertGreater(results[0][1], 0.7)

    def test_unified_vector_store_switching(self):
        unified = UnifiedVectorStore()
        # Test switching between backends
        msg = unified.switch_backend("json")
        self.assertIn("json", msg.lower())
        self.assertEqual(unified.backend_type, "json")

        msg = unified.switch_backend("faiss")
        self.assertIn("faiss", msg.lower())
        self.assertEqual(unified.backend_type, "faiss")

        msg = unified.switch_backend("chroma")
        self.assertIn("chroma", msg.lower())
        self.assertEqual(unified.backend_type, "chroma")



if __name__ == "__main__":
    unittest.main()

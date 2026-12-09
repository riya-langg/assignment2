"""
Integration tests for FastAPI REST endpoints.
"""
import unittest
from fastapi.testclient import TestClient
from backend.config import METADATA_FILE
from backend.storage import storage_manager
from server import app


class TestAPIEndpoints(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)
        cls.backup_metadata = METADATA_FILE.read_bytes() if METADATA_FILE.exists() else None

    @classmethod
    def tearDownClass(cls):
        if cls.backup_metadata:
            METADATA_FILE.write_bytes(cls.backup_metadata)
            storage_manager.load_metadata()

    def test_health_check(self):
        res = self.client.get("/api/health")
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertEqual(data["status"], "healthy")
        self.assertIn("vector_backend", data)
        self.assertGreaterEqual(data["total_images"], 5)

    def test_list_images(self):
        res = self.client.get("/api/images")
        self.assertEqual(res.status_code, 200)
        images = res.json()
        self.assertIsInstance(images, list)
        self.assertGreaterEqual(len(images), 5)

    def test_search_endpoint(self):
        res = self.client.post("/api/search", json={"query": "sunset", "limit": 4})
        self.assertEqual(res.status_code, 200)
        results = res.json()
        self.assertIsInstance(results, list)
        self.assertGreater(len(results), 0)
        self.assertIn("score", results[0])
        self.assertIn("image", results[0])

    def test_presets_endpoint(self):
        res = self.client.get("/api/presets")
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertIn("presets", data)
        self.assertGreaterEqual(len(data["presets"]), 5)

    def test_stats_endpoint(self):
        res = self.client.get("/api/stats")
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertIn("total_images", data)
        self.assertIn("total_versions", data)

    def test_switch_vector_backend(self):
        # Switch to JSON
        res = self.client.post("/api/vector-backend", data={"backend": "json"})
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json()["active_backend"], "json")

        # Switch to FAISS
        res = self.client.post("/api/vector-backend", data={"backend": "faiss"})
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json()["active_backend"], "faiss")

        # Switch back to Chroma
        res = self.client.post("/api/vector-backend", data={"backend": "chroma"})
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json()["active_backend"], "chroma")

    def test_revert_version_endpoint(self):
        imgs = self.client.get("/api/images").json()
        test_img = imgs[0]
        original_active = test_img["active_version_id"]
        # Revert to v0
        res = self.client.post(
            f"/api/images/{test_img['id']}/revert",
            json={"image_id": test_img["id"], "version_id": "v0"}
        )
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json()["active_version_id"], "v0")

        # Restore original active version
        self.client.post(
            f"/api/images/{test_img['id']}/revert",
            json={"image_id": test_img["id"], "version_id": original_active}
        )


if __name__ == "__main__":
    unittest.main()

"""
Unit tests for storage manager, version snapshots, and metadata serialization.
"""
import io
import unittest
from pathlib import Path
from PIL import Image

from backend.config import METADATA_FILE
from backend.storage import StorageManager
from backend.models import ImageMetadata, ImageVersion


class TestStorageManager(unittest.TestCase):

    def setUp(self):
        self.storage = StorageManager()
        self.backup_metadata = METADATA_FILE.read_bytes() if METADATA_FILE.exists() else None

    def tearDown(self):
        if self.backup_metadata:
            METADATA_FILE.write_bytes(self.backup_metadata)
            self.storage.load_metadata()

    def test_library_has_seeded_items(self):
        """Verify initial sample library seeding."""
        images = self.storage.list_images()
        self.assertGreaterEqual(len(images), 5)
        for img in images:
            self.assertTrue(img.id.startswith("img_"))
            self.assertGreaterEqual(len(img.versions), 1)
            self.assertTrue(Path(img.get_active_version().file_path).exists())
            self.assertTrue(Path(img.get_active_version().thumbnail_path).exists())

    def test_version_lineage_and_revert(self):
        """Test adding version and switching active version."""
        images = self.storage.list_images()
        test_img = images[0]
        initial_ver_count = len(test_img.versions)
        original_active_id = test_img.active_version_id

        # Create dummy edit
        dummy_pil = Image.new("RGB", (200, 200), color=(255, 120, 50))
        new_v = self.storage.add_image_version(
            image_id=test_img.id,
            pil_image=dummy_pil,
            prompt="Test synthetic edit",
            engine="unit_test"
        )

        refreshed = self.storage.get_image(test_img.id)
        self.assertEqual(len(refreshed.versions), initial_ver_count + 1)
        self.assertEqual(refreshed.active_version_id, new_v.version_id)

        # Rollback to v0
        self.storage.set_active_version(test_img.id, "v0")
        rolled_back = self.storage.get_image(test_img.id)
        self.assertEqual(rolled_back.active_version_id, "v0")

        # Clean up synthetic test version to keep test environment hermetic
        test_img.versions = [v for v in test_img.versions if v.version_id != new_v.version_id]
        self.storage.set_active_version(test_img.id, original_active_id)
        for p in [Path(new_v.file_path), Path(new_v.thumbnail_path)]:
            if p.exists():
                try:
                    p.unlink()
                except OSError:
                    pass


if __name__ == "__main__":
    unittest.main()

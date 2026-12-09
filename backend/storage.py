"""
Storage manager handling filesystem persistence, image ingestion, version history,
thumbnails generation, and metadata serialization.
"""
import json
import os
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from PIL import Image

from backend.config import (
    DATA_DIR,
    IMAGES_DIR,
    ORIGINALS_DIR,
    VERSIONS_DIR,
    THUMBNAILS_DIR,
    METADATA_FILE,
    SAMPLES_DIR,
)
from backend.exceptions import (
    ImageNotFoundError,
    InvalidImageFormatError,
    StorageError,
    VersionNotFoundError,
)
from backend.models import ImageMetadata, ImageVersion, StorageStats


class StorageManager:
    """Manages local image files, version snapshots, and JSON metadata."""

    def __init__(self):
        self._ensure_directories()
        self._cache: Dict[str, ImageMetadata] = {}
        self.load_metadata()

    def _ensure_directories(self) -> None:
        """Create storage directory tree if missing."""
        for p in [DATA_DIR, IMAGES_DIR, ORIGINALS_DIR, VERSIONS_DIR, THUMBNAILS_DIR]:
            p.mkdir(parents=True, exist_ok=True)

    def _current_timestamp(self) -> str:
        """Return standardized ISO 8601 UTC timestamp."""
        return datetime.now(timezone.utc).isoformat()

    def _normalize_path(self, raw_path: str, default_dir: Path) -> str:
        """Ensure file path is valid and resilient to folder renaming or deployment across platforms."""
        if not raw_path:
            return raw_path
        p = Path(raw_path)
        if p.exists():
            return str(p.resolve())
        candidate = default_dir / p.name
        if candidate.exists():
            return str(candidate.resolve())
        return str(p)

    def load_metadata(self) -> Dict[str, ImageMetadata]:
        """Load and parse the central metadata JSON registry with resilient path resolution."""
        if not METADATA_FILE.exists():
            self._cache = {}
            return self._cache

        try:
            with open(METADATA_FILE, "r", encoding="utf-8") as f:
                raw_data = json.load(f)
                
            self._cache = {}
            rebased = False
            for item in raw_data.get("images", []):
                for v in item.get("versions", []):
                    if "file_path" in v and v["file_path"]:
                        target_dir = ORIGINALS_DIR if v.get("version_number", 0) == 0 else VERSIONS_DIR
                        norm = self._normalize_path(v["file_path"], target_dir)
                        if norm != v["file_path"]:
                            v["file_path"] = norm
                            rebased = True
                    if "thumbnail_path" in v and v["thumbnail_path"]:
                        norm_thumb = self._normalize_path(v["thumbnail_path"], THUMBNAILS_DIR)
                        if norm_thumb != v["thumbnail_path"]:
                            v["thumbnail_path"] = norm_thumb
                            rebased = True
                self._cache[item["id"]] = ImageMetadata(**item)

            if rebased:
                self.save_metadata()

            return self._cache
        except Exception as e:
            # Create a backup before failing
            if METADATA_FILE.exists():
                backup = METADATA_FILE.with_suffix(".json.bak")
                shutil.copy2(METADATA_FILE, backup)
            raise StorageError("load metadata", str(METADATA_FILE), str(e))

    def save_metadata(self) -> None:
        """Atomically persist current library metadata cache to disk."""
        try:
            data = {
                "version": "3.0.0",
                "last_updated": self._current_timestamp(),
                "total_items": len(self._cache),
                "images": [img.model_dump() for img in self._cache.values()]
            }
            temp_file = METADATA_FILE.with_suffix(".tmp")
            with open(temp_file, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            temp_file.replace(METADATA_FILE)
        except Exception as e:
            raise StorageError("save metadata", str(METADATA_FILE), str(e))

    def _generate_thumbnail(self, image_path: Path, thumbnail_path: Path, size: Tuple[int, int] = (320, 320)) -> None:
        """Generate high-quality downscaled preview thumbnail."""
        try:
            with Image.open(image_path) as img:
                img = img.convert("RGB")
                img.thumbnail(size, Image.Resampling.LANCZOS)
                img.save(thumbnail_path, "JPEG", quality=85, optimize=True)
        except Exception as e:
            raise StorageError("generate thumbnail", str(thumbnail_path), str(e))

    def save_uploaded_image(
        self,
        file_bytes: bytes,
        original_filename: str,
        title: Optional[str] = None
    ) -> ImageMetadata:
        """
        Validate, save, and register a new original uploaded image.
        Creates initial version v0 and generates thumbnail.
        """
        image_id = f"img_{uuid.uuid4().hex[:12]}"
        ext = Path(original_filename).suffix.lower()
        if ext not in [".jpg", ".jpeg", ".png", ".webp"]:
            raise InvalidImageFormatError(original_filename)

        clean_ext = ".jpg" if ext in [".jpg", ".jpeg"] else ext
        stored_filename = f"{image_id}_v0{clean_ext}"
        original_path = ORIGINALS_DIR / stored_filename
        thumbnail_filename = f"{image_id}_v0_thumb.jpg"
        thumbnail_path = THUMBNAILS_DIR / thumbnail_filename

        try:
            # Validate with PIL
            import io
            with Image.open(io.BytesIO(file_bytes)) as pil_img:
                pil_img = pil_img.convert("RGB")
                dimensions = pil_img.size
                pil_img.save(original_path, "JPEG", quality=95)
        except Exception as e:
            raise InvalidImageFormatError(original_filename, mime_type=str(e))

        # Create thumbnail
        self._generate_thumbnail(original_path, thumbnail_path)
        size_bytes = original_path.stat().st_size
        ts = self._current_timestamp()

        # Initialize Version 0
        v0 = ImageVersion(
            version_id="v0",
            version_number=0,
            parent_version_id=None,
            created_at=ts,
            file_path=str(original_path),
            thumbnail_path=str(thumbnail_path),
            prompt=None,
            preset_id=None,
            engine="original",
            parameters={},
            dimensions=dimensions,
            size_bytes=size_bytes
        )

        display_title = title.strip() if title and title.strip() else Path(original_filename).stem.replace("_", " ").title()

        metadata = ImageMetadata(
            id=image_id,
            title=display_title,
            original_filename=original_filename,
            mime_type="image/jpeg",
            created_at=ts,
            updated_at=ts,
            caption="",
            short_title=display_title,
            tags=[],
            primary_colors=[],
            dominant_mood="neutral",
            active_version_id="v0",
            versions=[v0],
            has_embedding=False,
            embedding_provider=None,
            dimensions=dimensions,
            size_bytes=size_bytes
        )

        self._cache[image_id] = metadata
        self.save_metadata()
        return metadata

    def add_image_version(
        self,
        image_id: str,
        pil_image: Image.Image,
        prompt: Optional[str] = None,
        preset_id: Optional[str] = None,
        parent_version_id: Optional[str] = None,
        engine: str = "ai",
        parameters: Optional[Dict] = None
    ) -> ImageVersion:
        """
        Record a newly transformed image version in the version tree.
        Generates version snapshot file, thumbnail, and updates metadata.
        """
        if image_id not in self._cache:
            raise ImageNotFoundError(image_id)

        meta = self._cache[image_id]
        parent_vid = parent_version_id or meta.active_version_id
        next_ver_num = len(meta.versions)
        ver_id = f"v{next_ver_num}_{uuid.uuid4().hex[:6]}"

        version_filename = f"{image_id}_{ver_id}.jpg"
        version_path = VERSIONS_DIR / version_filename
        thumbnail_filename = f"{image_id}_{ver_id}_thumb.jpg"
        thumbnail_path = THUMBNAILS_DIR / thumbnail_filename

        try:
            converted = pil_image.convert("RGB")
            dimensions = converted.size
            converted.save(version_path, "JPEG", quality=95)
        except Exception as e:
            raise StorageError("save image version", str(version_path), str(e))

        self._generate_thumbnail(version_path, thumbnail_path)
        size_bytes = version_path.stat().st_size
        ts = self._current_timestamp()

        new_version = ImageVersion(
            version_id=ver_id,
            version_number=next_ver_num,
            parent_version_id=parent_vid,
            created_at=ts,
            file_path=str(version_path),
            thumbnail_path=str(thumbnail_path),
            prompt=prompt,
            preset_id=preset_id,
            engine=engine,
            parameters=parameters or {},
            dimensions=dimensions,
            size_bytes=size_bytes
        )

        meta.versions.append(new_version)
        meta.active_version_id = ver_id
        meta.updated_at = ts
        self.save_metadata()
        return new_version

    def set_active_version(self, image_id: str, version_id: str) -> ImageMetadata:
        """Switch or rollback the currently active display version."""
        if image_id not in self._cache:
            raise ImageNotFoundError(image_id)

        meta = self._cache[image_id]
        version = meta.get_version_by_id(version_id)
        if not version:
            raise VersionNotFoundError(image_id, version_id)

        meta.active_version_id = version_id
        meta.updated_at = self._current_timestamp()
        self.save_metadata()
        return meta

    def update_metadata(self, image_id: str, **kwargs) -> ImageMetadata:
        """Update semantic attributes (caption, tags, colors, mood, embeddings)."""
        if image_id not in self._cache:
            raise ImageNotFoundError(image_id)

        meta = self._cache[image_id]
        for key, value in kwargs.items():
            if hasattr(meta, key):
                setattr(meta, key, value)

        meta.updated_at = self._current_timestamp()
        self.save_metadata()
        return meta

    def get_image(self, image_id: str) -> ImageMetadata:
        """Retrieve single image metadata."""
        if image_id not in self._cache:
            raise ImageNotFoundError(image_id)
        return self._cache[image_id]

    def list_images(self) -> List[ImageMetadata]:
        """Return all images sorted by last update descending."""
        return sorted(
            list(self._cache.values()),
            key=lambda x: x.updated_at,
            reverse=True
        )

    def delete_image(self, image_id: str) -> bool:
        """Delete image, all its versions, and associated files."""
        if image_id not in self._cache:
            raise ImageNotFoundError(image_id)

        meta = self._cache.pop(image_id)

        # Remove physical files
        for version in meta.versions:
            for p in [Path(version.file_path), Path(version.thumbnail_path)]:
                if p.exists():
                    try:
                        p.unlink()
                    except OSError:
                        pass

        self.save_metadata()
        return True

    def get_stats(self, vector_backend: str = "chroma") -> StorageStats:
        """Calculate image library statistics."""
        images = list(self._cache.values())
        total_images = len(images)
        total_versions = sum(len(img.versions) for img in images)
        total_bytes = sum(
            sum(v.size_bytes for v in img.versions)
            for img in images
        )
        total_embedded = sum(1 for img in images if img.has_embedding)

        from backend.config import PRESET_EDITS

        return StorageStats(
            total_images=total_images,
            total_versions=total_versions,
            total_size_mb=round(total_bytes / (1024 * 1024), 2),
            total_embedded=total_embedded,
            vector_backend=vector_backend,
            available_presets=len(PRESET_EDITS)
        )

    def seed_samples_if_empty(self) -> List[ImageMetadata]:
        """Populate initial library with pre-packaged samples if library is fresh."""
        if len(self._cache) > 0:
            return list(self._cache.values())

        if not SAMPLES_DIR.exists():
            return []

        seeded = []
        sample_meta = {
            "sunset_mountain.jpg": {
                "title": "Alpine Peak at Sunset",
                "caption": "A breathtaking alpine mountain peak at dramatic sunset with snow-capped ridges, glowing pink and orange clouds, and a calm reflective glacial lake below.",
                "tags": ["mountain", "sunset", "lake", "reflection", "nature", "snow", "alps", "orange sky", "landscape"],
                "colors": ["#e86c38", "#452e46", "#81a2be"],
                "mood": "dramatic & serene"
            },
            "tropical_beach.jpg": {
                "title": "Tropical Sunset Beach",
                "caption": "A serene tropical beach at golden sunset with gentle turquoise waves, soft white sand, and leaning coconut palm trees.",
                "tags": ["beach", "tropical", "sunset", "ocean", "sea", "palm trees", "sand", "waves", "summer"],
                "colors": ["#f79d5c", "#2a9d8f", "#f4a261"],
                "mood": "relaxing & warm"
            },
            "coffee_desk.jpg": {
                "title": "Minimalist Coffee Workspace",
                "caption": "An aesthetic minimalist coffee cup with latte art on a warm rustic wooden table next to a notebook, spectacles, and fresh green succulent.",
                "tags": ["coffee", "latte art", "workspace", "desk", "minimalist", "wood", "notebook", "morning", "aesthetic"],
                "colors": ["#6f4e37", "#c4a482", "#3a5a40"],
                "mood": "cozy & focused"
            },
            "golden_retriever.jpg": {
                "title": "Golden Retriever Puppy",
                "caption": "A happy adorable golden retriever dog sitting on lush green grass in a public park with autumn leaves in the background under bright sunny day.",
                "tags": ["dog", "golden retriever", "puppy", "pet", "animal", "park", "grass", "cute", "happy", "sunshine"],
                "colors": ["#d4a373", "#588157", "#faedcd"],
                "mood": "joyful & cheerful"
            },
            "outdoor_portrait.jpg": {
                "title": "Golden Hour Outdoor Portrait",
                "caption": "A high quality realistic portrait photo of a young creative professional woman smiling outdoors with soft bokeh park background in warm natural golden hour lighting.",
                "tags": ["portrait", "woman", "person", "smile", "golden hour", "bokeh", "face", "outdoors", "photography"],
                "colors": ["#e07a5f", "#3d405b", "#81b29a"],
                "mood": "warm & radiant"
            }
        }

        for file_path in SAMPLES_DIR.glob("*.jpg"):
            fname = file_path.name
            meta_info = sample_meta.get(fname, {
                "title": file_path.stem.replace("_", " ").title(),
                "caption": f"Sample image of {file_path.stem.replace('_', ' ')}",
                "tags": [file_path.stem.replace("_", " ")],
                "colors": ["#333333", "#aaaaaa"],
                "mood": "vibrant"
            })

            with open(file_path, "rb") as f:
                img_data = f.read()

            new_img = self.save_uploaded_image(
                file_bytes=img_data,
                original_filename=fname,
                title=meta_info["title"]
            )
            # Update with rich captions & tags
            self.update_metadata(
                new_img.id,
                caption=meta_info["caption"],
                short_title=meta_info["title"],
                tags=meta_info["tags"],
                primary_colors=meta_info["colors"],
                dominant_mood=meta_info["mood"]
            )
            seeded.append(self._cache[new_img.id])

        return seeded


# Global singleton instance
storage_manager = StorageManager()

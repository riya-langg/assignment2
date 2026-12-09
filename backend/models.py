"""
Data models and schemas for the AI Image Studio.
Implements robust data structures for version tracking, metadata, search queries, and results.
"""
from typing import Any, Dict, List, Optional, Tuple
from pydantic import BaseModel, Field


class ImageVersion(BaseModel):
    """Represents a specific snapshot in an image's iterative edit history."""
    version_id: str = Field(..., description="Unique version identifier, e.g. v0, v1_17292728")
    version_number: int = Field(0, description="Sequential version counter (0 is original upload)")
    parent_version_id: Optional[str] = Field(None, description="ID of the version this edit branched from")
    created_at: str = Field(..., description="ISO 8601 creation timestamp")
    file_path: str = Field(..., description="Relative or absolute path to the stored image file")
    thumbnail_path: str = Field(..., description="Path to the low-res optimized preview thumbnail")
    prompt: Optional[str] = Field(None, description="Natural language prompt used to generate this version")
    preset_id: Optional[str] = Field(None, description="Preset identifier if generated from a template")
    engine: str = Field("original", description="Processing engine: 'original', 'openai', 'gemini', 'local_filter'")
    parameters: Dict[str, Any] = Field(default_factory=dict, description="Metadata parameters, weights, or filter options")
    dimensions: Tuple[int, int] = Field((0, 0), description="Width and height in pixels")
    size_bytes: int = Field(0, description="File size in bytes")


class ImageMetadata(BaseModel):
    """Complete metadata schema for an image item in the library."""
    id: str = Field(..., description="Unique UUID or slug identifier for the image")
    title: str = Field(..., description="Display title for the image")
    original_filename: str = Field(..., description="Original uploaded filename")
    mime_type: str = Field("image/jpeg", description="MIME content type")
    created_at: str = Field(..., description="Initial upload ISO timestamp")
    updated_at: str = Field(..., description="Last modification ISO timestamp")
    
    # Semantic & Vision Attributes
    caption: str = Field("", description="Detailed natural language description of image content")
    short_title: str = Field("", description="Concise AI-generated or user title")
    tags: List[str] = Field(default_factory=list, description="Extracted semantic keywords and concepts")
    primary_colors: List[str] = Field(default_factory=list, description="Key hex color codes found in image")
    dominant_mood: str = Field("neutral", description="Overall atmosphere or aesthetic tone")
    
    # Versioning
    active_version_id: str = Field("v0", description="ID of current active display version")
    versions: List[ImageVersion] = Field(default_factory=list, description="Full audit history of all versions")
    
    # Embedding status
    has_embedding: bool = Field(False, description="Whether search embeddings have been computed")
    embedding_provider: Optional[str] = Field(None, description="Model/provider used for embeddings")
    
    # Dimensions
    dimensions: Tuple[int, int] = Field((0, 0), description="Original width and height in pixels")
    size_bytes: int = Field(0, description="Original file size in bytes")

    def get_active_version(self) -> Optional[ImageVersion]:
        """Retrieve the currently selected version."""
        for v in self.versions:
            if v.version_id == self.active_version_id:
                return v
        return self.versions[-1] if self.versions else None

    def get_version_by_id(self, version_id: str) -> Optional[ImageVersion]:
        """Retrieve a specific version by its version_id."""
        for v in self.versions:
            if v.version_id == version_id:
                return v
        return None


class SearchQuery(BaseModel):
    """Parameters for natural language and filtered image searches."""
    query: str = Field(..., description="Natural language search prompt, e.g. 'sunset over mountain lake'")
    limit: int = Field(12, ge=1, le=100, description="Maximum number of search results to return")
    min_score: float = Field(0.0, ge=0.0, le=1.0, description="Minimum cosine similarity cutoff")
    backend: Optional[str] = Field(None, description="Vector store override: 'chroma', 'faiss', or 'json'")
    tags: Optional[List[str]] = Field(None, description="Optional tag filter constraints")


class SearchResult(BaseModel):
    """Individual ranked item returned by the retrieval engine."""
    image_id: str
    score: float = Field(..., description="Similarity confidence score normalized from 0.0 to 1.0")
    match_type: str = Field("semantic_dense", description="'semantic_dense', 'hybrid_fused', or 'lexical'")
    matched_terms: List[str] = Field(default_factory=list, description="Key concepts that triggered the match")
    image: ImageMetadata


class EditRequest(BaseModel):
    """Payload for requesting an AI image transformation."""
    image_id: str = Field(..., description="Target image identifier")
    prompt: Optional[str] = Field(None, description="Custom natural language edit instruction")
    preset_id: Optional[str] = Field(None, description="Preset identifier if using curated one-click style")
    parent_version_id: Optional[str] = Field(None, description="Base version to apply edit on (defaults to active)")
    engine: str = Field("auto", description="Preferred engine: 'auto', 'openai', 'gemini', or 'local'")
    parameters: Dict[str, Any] = Field(default_factory=dict, description="Additional generation options")


class RevertVersionRequest(BaseModel):
    """Payload to rollback or set active version."""
    image_id: str
    version_id: str


class StorageStats(BaseModel):
    """Summary metrics of the image library."""
    total_images: int
    total_versions: int
    total_size_mb: float
    total_embedded: int
    vector_backend: str
    available_presets: int

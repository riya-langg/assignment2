"""
FastAPI Application Server for AI Image Studio & Natural Language Search Engine.
Serves REST API, version management, vector search endpoints, and glassmorphic Web UI.
"""
import io
import os
from pathlib import Path
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from backend.config import (
    BASE_DIR,
    DATA_DIR,
    IMAGES_DIR,
    ORIGINALS_DIR,
    VERSIONS_DIR,
    THUMBNAILS_DIR,
    ASSETS_DIR,
    PRESET_EDITS,
    VECTOR_DB_BACKEND,
)
from backend.editor import edit_engine
from backend.exceptions import AppException
from backend.models import (
    EditRequest,
    ImageMetadata,
    RevertVersionRequest,
    SearchQuery,
    SearchResult,
    StorageStats,
)
from backend.search import search_engine
from backend.storage import storage_manager
from backend.vector_store import vector_store

# Modern FastAPI lifespan context manager for startup/shutdown tasks
@asynccontextmanager
async def lifespan(app: FastAPI):
    storage_manager.seed_samples_if_empty()
    search_engine.index_all()
    yield

# Initialize FastAPI App
app = FastAPI(
    title="Lumina AI Image Studio & Semantic Search API",
    description="Week 3: Image Search + Backend Enhancements (ChromaDB/FAISS/JSON, Version Tracking, Vision Captions)",
    version="3.0.0",
    lifespan=lifespan
)

# Enable CORS for local development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Exception handler for custom application exceptions
@app.exception_handler(AppException)
async def app_exception_handler(request: Request, exc: AppException):
    return JSONResponse(status_code=exc.status_code, content=exc.to_dict())


@app.exception_handler(Exception)
async def general_exception_handler(request: Request, exc: Exception):
    return JSONResponse(
        status_code=500,
        content={
            "success": False,
            "error": {
                "code": "INTERNAL_SERVER_ERROR",
                "message": str(exc),
                "status_code": 500,
                "details": {}
            }
        }
    )


# --- API Routes ---

@app.get("/api/health")
def health_check():
    """Verify backend health and active vector engine."""
    return {
        "status": "healthy",
        "version": "3.0.0",
        "vector_backend": vector_store.backend_type,
        "indexed_vectors": vector_store.count(),
        "total_images": len(storage_manager.list_images())
    }


@app.get("/api/stats", response_model=StorageStats)
def get_stats():
    """Retrieve library size, version count, and vector DB metrics."""
    return storage_manager.get_stats(vector_backend=vector_store.backend_type)


@app.get("/api/presets")
def get_presets():
    """Return available curated image editing presets."""
    return {"presets": list(PRESET_EDITS.values())}


@app.get("/api/images", response_model=List[ImageMetadata])
def list_images():
    """List all images in library with active version details."""
    return storage_manager.list_images()


@app.get("/api/images/{image_id}", response_model=ImageMetadata)
def get_image(image_id: str):
    """Retrieve specific image metadata including full version history tree."""
    return storage_manager.get_image(image_id)


@app.post("/api/images/upload", response_model=ImageMetadata)
async def upload_image(
    file: UploadFile = File(...),
    title: Optional[str] = Form(None)
):
    """
    Upload a new image.
    Generates v0, creates thumbnails, extracts captions/tags, and computes vector embeddings.
    """
    file_bytes = await file.read()
    filename = file.filename or "uploaded_image.jpg"

    # Save original image and create initial version v0
    meta = storage_manager.save_uploaded_image(
        file_bytes=file_bytes,
        original_filename=filename,
        title=title
    )

    # Automatically extract caption, tags, and compute embedding
    try:
        search_engine.index_image(meta.id, force=True)
        meta = storage_manager.get_image(meta.id)
    except Exception:
        pass

    return meta


@app.post("/api/images/{image_id}/edit")
def edit_image(image_id: str, request: EditRequest):
    """
    Apply AI transformation or photographic preset to an image.
    Creates a new version snapshot in the version lineage tree.
    """
    meta = storage_manager.get_image(image_id)

    # Determine base version
    target_vid = request.parent_version_id or meta.active_version_id
    base_ver = meta.get_version_by_id(target_vid)
    if not base_ver:
        base_ver = meta.get_active_version()

    base_path = Path(base_ver.file_path)

    # Execute transformation
    edited_pil, final_prompt, engine_used = edit_engine.execute_edit(
        base_image_path=base_path,
        prompt=request.prompt,
        preset_id=request.preset_id,
        preferred_engine=request.engine,
        existing_caption=meta.caption
    )

    # Record new version
    new_version = storage_manager.add_image_version(
        image_id=image_id,
        pil_image=edited_pil,
        prompt=final_prompt,
        preset_id=request.preset_id,
        parent_version_id=base_ver.version_id,
        engine=engine_used,
        parameters=request.parameters
    )

    # Return updated image metadata
    return {
        "success": True,
        "image": storage_manager.get_image(image_id),
        "new_version": new_version
    }


@app.post("/api/images/{image_id}/revert", response_model=ImageMetadata)
def revert_version(image_id: str, request: RevertVersionRequest):
    """Switch active display version to any previous version in history."""
    return storage_manager.set_active_version(image_id, request.version_id)


@app.delete("/api/images/{image_id}")
def delete_image(image_id: str):
    """Delete image, all its versions, and remove from vector store."""
    vector_store.remove(image_id)
    storage_manager.delete_image(image_id)
    return {"success": True, "deleted_id": image_id}


@app.post("/api/search", response_model=List[SearchResult])
def search_images(query: SearchQuery):
    """
    Execute natural language search using vector embeddings and hybrid ranking.
    e.g., 'sunset', 'mountain', 'coffee desk', 'golden retriever puppy'
    """
    return search_engine.search(
        query=query.query,
        limit=query.limit,
        min_score=query.min_score,
        backend_override=query.backend
    )


@app.post("/api/vector-backend")
def switch_vector_backend(backend: str = Form(...)):
    """Dynamically switch vector database backend between 'chroma', 'faiss', and 'json'."""
    message = vector_store.switch_backend(backend)
    return {
        "success": True,
        "message": message,
        "active_backend": vector_store.backend_type,
        "count": vector_store.count()
    }


@app.post("/api/reindex")
def reindex_all():
    """Trigger re-indexing of all library items."""
    count = search_engine.index_all(force=True)
    return {"success": True, "reindexed_count": count, "vector_count": vector_store.count()}


# --- Static Files & SPA Mounting ---

# Mount data directories to serve images and thumbnails
app.mount("/data/images", StaticFiles(directory=str(IMAGES_DIR)), name="data_images")
app.mount("/assets", StaticFiles(directory=str(ASSETS_DIR)), name="assets")

# Mount frontend directory for SPA
FRONTEND_DIR = BASE_DIR / "frontend"
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="frontend_static")

    @app.get("/")
    def serve_index():
        return FileResponse(FRONTEND_DIR / "index.html")


if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("server:app", host="127.0.0.1", port=port, reload=True)

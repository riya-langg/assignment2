"""
Configuration module for the AI Image Studio & Search Engine.
Handles directory paths, environment variables, model specifications,
and curated preset definitions.
"""
import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Streamlit Cloud secrets integration (optional, gracefully ignored if not running under Streamlit)
try:
    import streamlit as st
    if hasattr(st, "secrets"):
        for k, v in st.secrets.items():
            if k not in os.environ and isinstance(v, (str, int, float, bool)):
                os.environ[k] = str(v)
except Exception:
    pass

# Root & Storage Paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
IMAGES_DIR = DATA_DIR / "images"
ORIGINALS_DIR = IMAGES_DIR / "originals"
VERSIONS_DIR = IMAGES_DIR / "versions"
THUMBNAILS_DIR = IMAGES_DIR / "thumbnails"
CHROMA_DIR = DATA_DIR / "chroma_db"
METADATA_FILE = DATA_DIR / "metadata.json"
VECTOR_INDEX_FILE = DATA_DIR / "vector_index.json"
ASSETS_DIR = BASE_DIR / "assets"
SAMPLES_DIR = ASSETS_DIR / "samples"

# Ensure all critical directories exist
for directory in [DATA_DIR, IMAGES_DIR, ORIGINALS_DIR, VERSIONS_DIR, THUMBNAILS_DIR, CHROMA_DIR, SAMPLES_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# API Keys & Endpoints Configuration
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "").strip() or None
if OPENAI_BASE_URL and OPENAI_BASE_URL.endswith("/responses"):
    OPENAI_BASE_URL = OPENAI_BASE_URL[:-len("/responses")]

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip() or os.getenv("GOOGLE_API_KEY", "").strip()

# Vector Database Backend Selection: 'chroma', 'faiss', or 'json'
VECTOR_DB_BACKEND = os.getenv("VECTOR_DB_BACKEND", "chroma").lower()

# Embedding Models
OPENAI_EMBEDDING_MODEL = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small").strip()
OPENAI_EMBEDDING_DIM = int(os.getenv("OPENAI_EMBEDDING_DIM", "1536"))

GEMINI_EMBEDDING_MODEL = os.getenv("GEMINI_EMBEDDING_MODEL", "models/gemini-embedding-001").strip()
GEMINI_EMBEDDING_DIM = int(os.getenv("GEMINI_EMBEDDING_DIM", "3072"))

LOCAL_EMBEDDING_DIM = 384  # Standard dense projection for local vectorizer

# Vision & Generative Models
OPENAI_VISION_MODEL = os.getenv("OPENAI_VISION_MODEL", "gpt-4.1-mini").strip()
OPENAI_IMAGE_GEN_MODEL = os.getenv("OPENAI_IMAGE_GEN_MODEL", "dall-e-3").strip()

GEMINI_VISION_MODEL = os.getenv("GEMINI_VISION_MODEL", "gemini-3.8-flash").strip()
GEMINI_IMAGEN_MODEL = os.getenv("GEMINI_IMAGEN_MODEL", "imagen-3.0-generate-002").strip()

# Curated Presets for Rapid One-Click AI Edits
PRESET_EDITS = {
    "remove_background": {
        "id": "remove_background",
        "label": "Studio Cutout",
        "description": "Isolate subject on a pure high-key minimalist studio background",
        "category": "Isolation",
        "icon": "✂️",
        "prompt_template": "Isolate the primary subject cleanly, removing background distractions and placing on a modern studio background with gentle soft ground shadows.",
        "filter_mode": "studio_cutout"
    },
    "golden_hour": {
        "id": "golden_hour",
        "label": "Golden Hour",
        "description": "Infuse warm sunset radiance, amber highlights, and cinematic glow",
        "category": "Lighting",
        "icon": "🌅",
        "prompt_template": "Cast a warm, dramatic golden hour sunlight across the scene, creating long soft shadows, warm amber highlights, and glowing atmospheric dusk tones.",
        "filter_mode": "golden_hour"
    },
    "cyberpunk_neon": {
        "id": "cyberpunk_neon",
        "label": "Cyberpunk Neon",
        "description": "Electric cyan and magenta neon rim-lighting with dark futuristic contrast",
        "category": "Stylistic",
        "icon": "⚡",
        "prompt_template": "Transform into a futuristic cyberpunk aesthetic with dramatic vibrant cyan, purple, and hot magenta neon rim lighting against deep shadows.",
        "filter_mode": "cyberpunk"
    },
    "vintage_film": {
        "id": "vintage_film",
        "label": "Vintage 35mm",
        "description": "Warm analog film grain, muted pastels, and nostalgic 1970s tone",
        "category": "Retro",
        "icon": "🎞️",
        "prompt_template": "Apply an authentic 1970s vintage 35mm film photograph aesthetic with subtle organic grain, faded matte shadows, and warm nostalgic color balance.",
        "filter_mode": "vintage"
    },
    "monochrome_dramatic": {
        "id": "monochrome_dramatic",
        "label": "Noir B&W",
        "description": "High-contrast black & white with deep velvety blacks and crisp highlights",
        "category": "Classic",
        "icon": "🖤",
        "prompt_template": "Convert to a master-grade dramatic black and white photograph with deep tonal contrast, rich velvety shadows, and luminous highlights.",
        "filter_mode": "monochrome"
    },
    "hdr_vibrant": {
        "id": "hdr_vibrant",
        "label": "HDR Vivid",
        "description": "Boost dynamic range, crystal clarity, and rich vivid color saturation",
        "category": "Enhancement",
        "icon": "💎",
        "prompt_template": "Enhance dynamic range and micro-contrast, bringing out crisp textures, vivid natural colors, and sparkling clarity.",
        "filter_mode": "hdr_vibrant"
    }
}

# ✨ Lumina AI Studio & Multimodal Search Engine

> **Week 3 Deliverable: Image Search + Backend Enhancements**  
> A portfolio-ready AI image editing and semantic retrieval platform featuring natural language search, multi-provider vector embeddings (ChromaDB, FAISS, JSON), and non-destructive version tracking.

[![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12%20%7C%203.14-blue.svg)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.128-009688.svg)](https://fastapi.tiangolo.com)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.56-FF4B4B.svg)](https://streamlit.io)
[![VectorDB](https://img.shields.io/badge/Vector%20Store-ChromaDB%20%7C%20FAISS%20%7C%20JSON-8b5cf6.svg)](https://www.trychroma.com/)
[![Tests](https://img.shields.io/badge/Tests-16%20Passing-brightgreen.svg)](#running-tests)

---

## 🌟 Key Objectives & Deliverables Achieved

| Objective / Deliverable | Status | Implementation Details |
| :--- | :---: | :--- |
| **Natural Language Search** | ✅ Complete | Search by scene, concept, or caption (e.g., *"sunset"*, *"mountain"*, *"tropical beach"*) with hybrid dense vector + lexical keyword boosting. |
| **Search Embeddings Generation** | ✅ Complete | Multi-provider embedding engine supporting OpenAI (`text-embedding-3-small`), Google Gemini (`text-embedding-004`), and Local Deterministic Semantic Vectorizer (384-dim). |
| **Lightweight Vector Database** | ✅ Complete | Abstracted `BaseVectorStore` supporting **ChromaDB** (persistent HNSW), **FAISS** (IndexFlatIP), and **JSON Vector Index** with live runtime switching. |
| **Backend Enhancements** | ✅ Complete | Robust Pydantic schemas, atomic metadata persistence, typed exception hierarchy (`AppException`), and graceful offline degradation. |
| **Version History & Lineage** | ✅ Complete | Immutable version snapshots (`v0`, `v1`, `v2`), parent-child branching, generation prompts, individual thumbnails, and instant version rollback. |
| **AI-Powered Image Editing** | ✅ Complete | Curated 1-click presets (Studio Cutout, Golden Hour, Cyberpunk Neon, Vintage 35mm, Noir B&W, HDR Vivid) + custom prompt input powered by OpenAI DALL-E 3 & Local Photographic Engine. |
| **Interactive Web Application** | ✅ Complete | High-aesthetic dark-mode glassmorphic Web App with interactive **Before/After Comparison Slider** + native **Streamlit Dashboard**. |
| **Full Architecture Diagram** | ✅ Complete | End-to-end Mermaid architecture and sequence diagrams in [`architecture_diagram.md`](file:///d:/sem5/saras%20ai/Image%20Search%20+%20Backend%20Enhancements/architecture_diagram.md). |

---

## 🏛️ System Architecture Overview

```
                      +---------------------------------------+
                      |       Client User Interfaces          |
                      |  - Reactive Web App (HTML5/CSS3/JS)   |
                      |  - Streamlit Dashboard (app.py)       |
                      +-------------------+-------------------+
                                          |
                                          v
+-----------------------------------------------------------------------------------+
|                        Application Layer (FastAPI / server.py)                    |
|  - REST Endpoints (/api/images, /api/search, /api/edit, /api/revert, /api/stats) |
|  - Standardized Typed Error Handling (AppException) & CORS Middleware             |
+-----------------------------------------+-----------------------------------------+
                                          |
        +---------------------------------+---------------------------------+
        |                                 |                                 |
        v                                 v                                 v
+------------------+             +------------------+             +------------------+
| Storage Manager  |             | Search Engine    |             | AI Edit Engine   |
| (storage.py)     |             | (search.py)      |             | (editor.py)      |
+--------+---------+             +--------+---------+             +--------+---------+
         |                                |                                |
         v                                v                                v
+------------------+             +------------------+             +------------------+
| - originals/     |             | - Embeddings Gen |             | - 1-Click Presets|
| - versions/      |             | - Cosine Metric  |             | - Custom Prompts |
| - thumbnails/    |             | - Hybrid Fusion  |             | - DALL-E / PIL   |
| - metadata.json  |             +--------+---------+             +--------+---------+
+------------------+                      |                                |
                                          v                                v
                                 +------------------+             +------------------+
                                 | Vector Stores:   |             | Version Snapshot |
                                 |  * ChromaDB      |             | - Image File     |
                                 |  * FAISS CPU     |             | - Thumbnail      |
                                 |  * JSON Store    |             | - Version Tree   |
                                 +------------------+             +------------------+
```

*For complete Mermaid flowcharts and data flow sequence diagrams, see [`architecture_diagram.md`](file:///d:/sem5/saras%20ai/Image%20Search%20+%20Backend%20Enhancements/architecture_diagram.md).*

---

## 🚀 Quickstart Guide

### 1. Prerequisites
- Python 3.10+ (tested on Python 3.14 on Windows)
- Git

### 2. Clone Repository & Setup
```bash
git clone https://github.com/Moksh008/SIH26.git
cd "Image Search + Backend Enhancements"
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables (Optional)
The system works **100% offline out-of-the-box** using deterministic semantic vectorization and local photographic filter engines. To enable cloud GenAI APIs, create a `.env` file in the project root:
```env
OPENAI_API_KEY=sk-...
GEMINI_API_KEY=AIzaSy...
VECTOR_DB_BACKEND=chroma
```

---

## 💻 Running the Application

### Option A: Modern Reactive Web Application (Recommended)
Launch the FastAPI server:
```bash
python server.py
```
Open **[http://localhost:8000](http://localhost:8000)** in your browser to experience the full glassmorphic dark-themed UI featuring:
- Real-time semantic search with confidence match badges (e.g. `🎯 95% Match`)
- Interactive **Before/After Comparison Slider**
- 1-Click AI Presets and Custom Prompt Transformation Console
- Version History Tree with rollback and individual downloads
- Live Vector Database Switcher (ChromaDB / FAISS / JSON)

### Option B: Streamlit Python Dashboard
Launch the native Streamlit application:
```bash
streamlit run app.py
```
Open **[http://localhost:8501](http://localhost:8501)** in your browser.

---

## 🧪 Running Automated Tests

A comprehensive test suite validates storage integrity, vector store backends, dynamic backend switching, natural language search queries, and REST endpoints:
```bash
python -m unittest discover tests -v
```
**Test Results:**
- `test_storage.py`: Library seeding, version creation, thumbnail generation, version rollback.
- `test_vector_store.py`: ChromaDB upsert & cosine search, FAISS IndexFlatIP search, JSON vector store, dynamic backend switching.
- `test_search.py`: Query retrieval accuracy for *"sunset"*, *"mountain"*, *"golden retriever puppy"*.
- `test_api.py`: FastAPI TestClient validation of health, stats, search, and image endpoints.

---

## 🔌 REST API Reference

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Backend status, indexed vector count, and active vector engine |
| `GET` | `/api/stats` | Image count, total versions, disk usage, and vector metrics |
| `GET` | `/api/images` | List all library images with current active versions |
| `GET` | `/api/images/{id}` | Single image metadata including complete version history |
| `POST` | `/api/images/upload` | Upload image file; auto-generates captions, tags, and embeddings |
| `POST` | `/api/images/{id}/edit` | Apply preset or prompt; records new version snapshot |
| `POST` | `/api/images/{id}/revert` | Set active version or rollback to previous iteration |
| `DELETE` | `/api/images/{id}` | Remove image, all associated versions, and vector embeddings |
| `POST` | `/api/search` | Natural language search with cosine ranking and keyword boost |
| `POST` | `/api/vector-backend` | Dynamically switch between `chroma`, `faiss`, and `json` |
| `POST` | `/api/reindex` | Force re-index of all images and embeddings |

---

## 📁 Project Directory Structure

```
Image Search + Backend Enhancements/
├── assets/
│   └── samples/                 # Pre-bundled high-res sample images (mountain, beach, etc.)
├── backend/
│   ├── config.py                # Paths, API keys, presets, and model settings
│   ├── models.py                # Pydantic schemas: ImageMetadata, ImageVersion, SearchResult
│   ├── exceptions.py            # Typed error hierarchy (AppException)
│   ├── storage.py               # Image filesystem manager, versioning, atomic metadata
│   ├── embeddings.py            # Multimodal embeddings (OpenAI, Gemini, Local Vectorizer)
│   ├── vector_store.py          # Unified vector store: ChromaDB, FAISS, and JSON index
│   ├── captioner.py             # Vision analysis (captions, tags, colors, mood)
│   ├── editor.py                # Generative image editor (OpenAI DALL-E 3 & PIL filters)
│   ├── prompts.py               # Prompt engineering templates and synthesizers
│   └── search.py                # Semantic search engine with hybrid ranking
├── frontend/
│   ├── index.html               # Responsive Single Page Application
│   ├── css/style.css            # Dark mode glassmorphic styling & comparison slider
│   └── js/app.js                # Reactive client state, search debounce, slider logic
├── tests/
│   ├── test_storage.py          # Storage and versioning unit tests
│   ├── test_vector_store.py     # Chroma, FAISS, and JSON vector store tests
│   ├── test_search.py           # Natural language search relevance tests
│   └── test_api.py              # FastAPI endpoint integration tests
├── data/                        # Persistent storage (auto-created)
│   ├── images/originals/        # v0 original images
│   ├── images/versions/         # v1, v2... transformed versions
│   ├── images/thumbnails/       # 320px preview thumbnails
│   ├── chroma_db/               # Persistent ChromaDB collection
│   ├── metadata.json            # Central JSON metadata registry
│   └── vector_index.json        # JSON vector index mirror
├── server.py                    # FastAPI server (port 8000)
├── app.py                       # Streamlit app (port 8501)
├── architecture_diagram.md      # Comprehensive architecture & sequence diagrams
├── requirements.txt             # Pinned Python package dependencies
└── README.md                    # Project documentation
```

---

## 🚀 Deployment Guide

### Deploying to Streamlit Community Cloud (Free 1-Click Hosting)
1. Push your repository to **GitHub**.
2. Navigate to **[share.streamlit.io](https://share.streamlit.io)** and log in with GitHub.
3. Click **"New App"**:
   - **Repository:** `Your-Username/Your-Repo`
   - **Branch:** `main`
   - **Main file path:** `app.py`
4. *(Optional)* Click **Advanced Settings -> Secrets** and paste your API keys:
   ```toml
   OPENAI_API_KEY = "your-openai-api-key"
   GEMINI_API_KEY = "your-gemini-api-key"
   VECTOR_DB_BACKEND = "chroma"
   ```
5. Click **Deploy!** Streamlit will automatically install dependencies from `requirements.txt` and launch your app.

### Deploying with Docker (Render, Railway, Hugging Face Spaces, AWS)
The repository includes a ready-to-use `Dockerfile` and `Procfile`:
```bash
# Build image
docker build -t lumina-ai-studio .

# Run container
docker run -p 8501:8501 lumina-ai-studio
```

---

## 🛡️ License & Acknowledgments
Built as part of the AI Engineering Specialization (Week 3: Image Search + Backend Enhancements).
Developed with Python, Streamlit, FastAPI, ChromaDB, and FAISS.

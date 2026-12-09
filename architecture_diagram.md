# System Architecture Specification

## Lumina AI Image Studio & Multimodal Search Engine (Week 3 MVP)

This document provides the architectural blueprint, data flow diagrams, schema definitions, and algorithmic workflows powering the Lumina AI Image Search and Generative Studio platform.

---

## 1. High-Level System Architecture Diagram

```mermaid
graph TD
    subgraph ClientLayer ["1. Client Presentation Layer"]
        UI_SPA["Reactive Web Application (HTML5 / Vanilla CSS / JS)"]
        UI_SL["Streamlit Interactive Dashboard (app.py)"]
        UI_API["REST API Consumers / cURL"]
    end

    subgraph APILayer ["2. Application Gateway & API Server (server.py)"]
        Router["FastAPI Application Gateway (Port 8000)"]
        CORS["CORS Middleware"]
        StaticServe["Static Media & Asset Mounts"]
        ErrorHandler["Standardized AppException Handler"]
    end

    subgraph IngestionPipeline ["3. Ingestion & Preprocessing Pipeline"]
        Validator["PIL Image Format & Dimension Validator"]
        ThumbGen["Lanczos 320px Thumbnail Generator"]
        StorageMgr["Storage Manager (backend/storage.py)"]
        OriginalsDir[("Originals Store: data/images/originals/")]
        ThumbsDir[("Thumbnail Store: data/images/thumbnails/")]
    end

    subgraph VisionPipeline ["4. Vision Captioning & Tagging Pipeline"]
        VisionRouter{"Vision Provider Selector"}
        OpenAIVision["OpenAI GPT-4o-mini Vision"]
        GeminiVision["Google Gemini 1.5 Flash Vision"]
        LocalVision["Local Color Quantization & Semantic Heuristics"]
        MetadataExtract["Caption + Tags + Palette + Mood"]
    end

    subgraph EmbeddingPipeline ["5. Vector Embedding & Retrieval Engine"]
        EmbedEngine{"Embedding Provider Engine"}
        OpenAIEmbed["OpenAI text-embedding-3-small (1536-dim)"]
        GeminiEmbed["Google Gemini text-embedding-004 (768-dim)"]
        LocalEmbed["Local Hashed Subword Vectorizer (384-dim)"]
        Norm["L2 Vector Normalization"]
    end

    subgraph VectorDBLayer ["6. Vector Database & Storage Layer"]
        UnifiedStore["Unified Vector Store Interface"]
        ChromaStore[("ChromaDB Persistent (HNSW Cosine)")]
        FAISSStore[("FAISS CPU IndexFlatIP")]
        JSONStore[("JSON Vector Index (data/vector_index.json)")]
        MetaStore[("Central Metadata Registry: data/metadata.json")]
    end

    subgraph EditingPipeline ["7. Generative Studio & Versioning Pipeline"]
        EditRouter{"Transform Engine Dispatcher"}
        DallE["OpenAI DALL-E 3 API"]
        PhotoFilter["Local Photographic Filter Engine (PIL/NumPy)"]
        VersionTracker["Version History & Lineage Tracker"]
        VersionsDir[("Version Snapshots: data/images/versions/")]
    end

    %% Flow Connections
    UI_SPA --> Router
    UI_SL --> StorageMgr
    UI_SL --> UnifiedStore
    UI_API --> Router

    Router --> CORS --> ErrorHandler
    Router --> StaticServe
    Router --> StorageMgr
    Router --> VisionRouter
    Router --> EmbedEngine
    Router --> UnifiedStore
    Router --> EditRouter

    StorageMgr --> Validator --> ThumbGen
    ThumbGen --> OriginalsDir
    ThumbGen --> ThumbsDir
    StorageMgr --> MetaStore

    VisionRouter --> OpenAIVision
    VisionRouter --> GeminiVision
    VisionRouter --> LocalVision
    OpenAIVision --> MetadataExtract
    GeminiVision --> MetadataExtract
    LocalVision --> MetadataExtract
    MetadataExtract --> StorageMgr
    MetadataExtract --> EmbedEngine

    EmbedEngine --> OpenAIEmbed --> Norm
    EmbedEngine --> GeminiEmbed --> Norm
    EmbedEngine --> LocalEmbed --> Norm

    Norm --> UnifiedStore
    UnifiedStore --> ChromaStore
    UnifiedStore --> FAISSStore
    UnifiedStore --> JSONStore

    EditRouter --> DallE --> VersionTracker
    EditRouter --> PhotoFilter --> VersionTracker
    VersionTracker --> VersionsDir
    VersionTracker --> ThumbsDir
    VersionTracker --> StorageMgr
```

---

## 2. Ingestion & Versioning Data Flow

```mermaid
sequenceDiagram
    autonumber
    actor User as User / Client
    participant API as FastAPI Server
    participant Storage as Storage Manager
    participant Vision as Vision Captioner
    participant Embed as Embedding Engine
    participant VectorDB as Vector Store (Chroma/FAISS/JSON)
    participant Meta as metadata.json

    User->>API: POST /api/images/upload (file, title)
    API->>Storage: save_uploaded_image(bytes, filename)
    Storage->>Storage: Validate with PIL & Extract Dimensions
    Storage->>Storage: Save originals/img_xxx_v0.jpg
    Storage->>Storage: Generate thumbnails/img_xxx_v0_thumb.jpg
    Storage->>Meta: Create ImageMetadata with version v0
    
    API->>Vision: generate_caption(img_path)
    Vision-->>API: {caption, tags, mood, primary_colors}
    API->>Storage: update_metadata(id, caption, tags...)
    
    API->>Embed: generate_embedding(search_document)
    Embed-->>API: (vector, provider)
    API->>VectorDB: index_image(id, vector, metadata)
    API->>Storage: update_metadata(id, has_embedding=True)
    API-->>User: 200 OK (ImageMetadata + v0)
```

---

## 3. Natural Language Search & Retrieval Flow

```mermaid
sequenceDiagram
    autonumber
    actor User as User / Search Query
    participant Search as Search Engine
    participant Embed as Embedding Engine
    participant VectorDB as Vector Store (Chroma/FAISS/JSON)
    participant Storage as Storage Manager

    User->>Search: search(query="sunset over mountain lake", limit=12)
    Search->>Embed: generate_embedding("sunset over mountain lake")
    Embed-->>Search: normalized query_vector
    Search->>VectorDB: search(query_vector, top_k=24)
    VectorDB-->>Search: List of (image_id, cosine_score, metadata)
    
    loop For each candidate image
        Search->>Storage: get_image(image_id)
        Search->>Search: Compute lexical keyword overlap (RRF boost)
        Search->>Search: Compute combined hybrid confidence score
    end
    
    Search->>Search: Filter by min_score & Sort Descending
    Search-->>User: Ranked SearchResults [🎯 Match %, Matched Tags, Metadata]
```

---

## 4. Generative AI Editing & Version Tree Branching

```mermaid
sequenceDiagram
    autonumber
    actor User as User / Editor
    participant API as FastAPI Server
    participant Editor as AI Edit Engine
    participant Storage as Storage Manager
    participant Disk as File System

    User->>API: POST /api/images/{id}/edit (prompt="golden hour", parent="v0")
    API->>Storage: get_image(id) -> retrieve parent version file
    API->>Editor: execute_edit(base_image, preset="golden_hour", prompt)
    
    alt Cloud API (OpenAI DALL-E 3)
        Editor->>Editor: Call API & Download transformed visual
    else Local Photographic Filter Engine
        Editor->>Editor: Apply matrix color grade, warm bloom & contrast
    end
    
    Editor-->>API: (transformed_pil_image, final_prompt, engine_name)
    API->>Storage: add_image_version(id, pil_image, prompt, parent="v0")
    Storage->>Disk: Save versions/img_xxx_v1_xxxx.jpg
    Storage->>Disk: Save thumbnails/img_xxx_v1_xxxx_thumb.jpg
    Storage->>Storage: Append ImageVersion to lineage tree
    Storage->>Storage: Set active_version_id = "v1_xxxx"
    Storage->>Storage: Save metadata.json atomically
    API-->>User: 200 OK (Updated ImageMetadata + new_version)
```

---

## 5. Architectural Guarantees & Technical Highlights

| Component | Technical Strategy | Guarantee |
| :--- | :--- | :--- |
| **Vector DB Flexibility** | Abstracted `BaseVectorStore` with ChromaDB, FAISS, and JSON implementations | Instant runtime switching via `/api/vector-backend` with automatic vector mirror sync. |
| **Offline Resilience** | Deterministic subword hash vectorizer + local PIL photo filter engine | The application operates with 100% functionality even with zero API keys or no network. |
| **Non-Destructive History** | Immutable snapshot files with parent-child IDs and separate thumbnails | Complete audit trail; any version can be previewed, compared, reverted, or downloaded. |
| **Hybrid Search Accuracy** | Cosine similarity on dense vectors + Reciprocal Rank Fusion on lexical tags | High precision on short keyword queries (*"sunset"*, *"mountain"*) and long natural language prompts. |
| **Atomic Metadata Storage** | Temporary file write followed by atomic `replace()` operation with `.bak` failover | Zero corrupted JSON states during unexpected system crashes. |

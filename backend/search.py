"""
Search & Retrieval Engine.
Coordinates semantic dense vector search, lexical keyword matching,
hybrid ranking, and automated embedding indexing across the image collection.
"""
import re
from pathlib import Path
from typing import List, Optional
import numpy as np

from backend.captioner import vision_captioner
from backend.embeddings import embedding_engine
from backend.exceptions import ImageNotFoundError
from backend.models import ImageMetadata, SearchQuery, SearchResult
from backend.storage import storage_manager
from backend.vector_store import vector_store


class SearchEngine:
    """Natural language semantic image retrieval system."""

    def __init__(self):
        pass

    def index_image(self, image_id: str, force: bool = False) -> ImageMetadata:
        """
        Generate vision captions (if missing), compute dense vector embedding,
        and register into the vector database.
        """
        meta = storage_manager.get_image(image_id)
        active_provider = embedding_engine.get_active_provider()
        provider_matches = (meta.embedding_provider == active_provider) if meta.embedding_provider else False
        if meta.has_embedding and provider_matches and not force:
            return meta

        active_ver = meta.get_active_version()
        if not active_ver:
            raise ImageNotFoundError(image_id)

        # 1. Ensure image has descriptive caption and tags
        if not meta.caption or not meta.tags or force:
            img_file = Path(active_ver.file_path)
            if img_file.exists():
                caption_data = vision_captioner.generate_caption(img_file)
                storage_manager.update_metadata(
                    image_id,
                    caption=caption_data.get("caption", meta.caption),
                    short_title=caption_data.get("short_title", meta.short_title),
                    tags=caption_data.get("tags", meta.tags),
                    dominant_mood=caption_data.get("dominant_mood", meta.dominant_mood),
                    primary_colors=caption_data.get("primary_colors", meta.primary_colors)
                )
                meta = storage_manager.get_image(image_id)

        # 2. Build composite semantic text representation
        search_text = embedding_engine.create_image_search_text(
            title=meta.title or meta.short_title,
            caption=meta.caption,
            tags=meta.tags,
            mood=meta.dominant_mood,
            colors=meta.primary_colors
        )

        # 3. Generate embedding vector
        vector, provider = embedding_engine.generate_embedding(search_text)

        # 4. Upsert into Vector Store (Chroma / FAISS / JSON)
        vector_metadata = {
            "title": meta.title,
            "short_title": meta.short_title,
            "tags": meta.tags,
            "mood": meta.dominant_mood,
            "provider": provider
        }
        vector_store.index_image(image_id, vector, vector_metadata)

        # 5. Mark as indexed
        updated_meta = storage_manager.update_metadata(
            image_id,
            has_embedding=True,
            embedding_provider=provider
        )
        return updated_meta

    def index_all(self, force: bool = False) -> int:
        """Index all images currently in storage."""
        images = storage_manager.list_images()
        count = 0
        for img in images:
            if not img.has_embedding or force:
                try:
                    self.index_image(img.id, force=force)
                    count += 1
                except Exception:
                    pass
        return count

    def search(
        self,
        query: str,
        limit: int = 12,
        min_score: float = 0.0,
        backend_override: Optional[str] = None
    ) -> List[SearchResult]:
        """
        Execute natural language search across image library.
        Combines dense vector similarity with keyword boosting for maximum accuracy.
        """
        query_clean = query.strip()
        if not query_clean:
            return []

        # Tokenize query for lexical cross-referencing
        query_words = set(re.findall(r"\w+", query_clean.lower()))

        # 1. Compute query dense embedding
        q_vec, provider = embedding_engine.generate_embedding(query_clean)

        # 2. Retrieve nearest neighbors from vector store
        raw_results = vector_store.search(
            query_vector=q_vec,
            top_k=max(limit * 2, 20),
            backend_override=backend_override
        )

        search_results: List[SearchResult] = []
        seen_ids = set()

        for doc_id, vector_score, vec_meta in raw_results:
            if doc_id in seen_ids:
                continue
            seen_ids.add(doc_id)

            try:
                img_meta = storage_manager.get_image(doc_id)
            except Exception:
                continue

            # Identify matched lexical terms
            matched_terms = []
            img_text_corpus = (
                f"{img_meta.title} {img_meta.caption} {' '.join(img_meta.tags)} {img_meta.dominant_mood}"
            ).lower()

            for qw in query_words:
                if len(qw) >= 3 and qw in img_text_corpus:
                    matched_terms.append(qw)

            # Hybrid score boosting: if exact query keywords are found in tags/title, boost score
            lexical_boost = min(0.25, len(matched_terms) * 0.08)
            combined_score = round(min(1.0, vector_score * 0.8 + lexical_boost + (vector_score * 0.2)), 3)

            if combined_score >= min_score:
                match_type = "hybrid_fused" if matched_terms else "semantic_dense"
                search_results.append(SearchResult(
                    image_id=doc_id,
                    score=combined_score,
                    match_type=match_type,
                    matched_terms=matched_terms,
                    image=img_meta
                ))

        # Sort descending by final combined score
        search_results.sort(key=lambda x: x.score, reverse=True)
        return search_results[:limit]


# Global search engine instance
search_engine = SearchEngine()

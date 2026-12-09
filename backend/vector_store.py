"""
Vector Database Abstraction Layer supporting ChromaDB, FAISS, and JSON Vector Index.
Provides unified indexing, similarity search, persistence, and dynamic backend switching.
"""
import json
import os
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from backend.config import CHROMA_DIR, VECTOR_INDEX_FILE, VECTOR_DB_BACKEND
from backend.exceptions import VectorStoreError


class BaseVectorStore(ABC):
    """Abstract interface for vector database implementations."""

    @abstractmethod
    def add_or_update(self, doc_id: str, vector: List[float], metadata: Dict[str, Any]) -> None:
        """Upsert a vector embedding with associated document metadata."""
        pass

    @abstractmethod
    def search(self, query_vector: List[float], top_k: int = 10) -> List[Tuple[str, float, Dict[str, Any]]]:
        """Perform similarity search returning List of (doc_id, score, metadata)."""
        pass

    @abstractmethod
    def delete(self, doc_id: str) -> bool:
        """Remove vector from index."""
        pass

    @abstractmethod
    def count(self) -> int:
        """Total vectors stored in index."""
        pass

    @abstractmethod
    def clear(self) -> None:
        """Wipe index."""
        pass


class ChromaVectorStore(BaseVectorStore):
    """ChromaDB implementation using persistent storage and cosine metric."""

    def __init__(self, persist_dir: Path = CHROMA_DIR, collection_name: str = "image_library_embeddings"):
        import chromadb
        from chromadb.config import Settings
        self.persist_dir = persist_dir
        self.collection_name = collection_name
        self.client = chromadb.PersistentClient(
            path=str(persist_dir),
            settings=Settings(anonymized_telemetry=False)
        )
        self.active_dim = 384
        self.collection = self._get_collection_for_dim(self.active_dim)

    def _get_collection_for_dim(self, dim: int):
        col_name = f"{self.collection_name}_{dim}" if dim != 384 else self.collection_name
        return self.client.get_or_create_collection(
            name=col_name,
            metadata={"hnsw:space": "cosine"}
        )

    def add_or_update(self, doc_id: str, vector: List[float], metadata: Dict[str, Any]) -> None:
        try:
            self.active_dim = len(vector)
            col = self._get_collection_for_dim(self.active_dim)
            # Flatten metadata values for Chroma compliance (strings, ints, floats, bools)
            clean_meta = {}
            for k, v in metadata.items():
                if isinstance(v, (str, int, float, bool)):
                    clean_meta[k] = v
                elif isinstance(v, list):
                    clean_meta[k] = ", ".join(str(x) for x in v)
                else:
                    clean_meta[k] = str(v)

            col.upsert(
                ids=[doc_id],
                embeddings=[vector],
                metadatas=[clean_meta]
            )
        except Exception as e:
            raise VectorStoreError("upsert (Chroma)", str(e))

    def search(self, query_vector: List[float], top_k: int = 10) -> List[Tuple[str, float, Dict[str, Any]]]:
        try:
            dim = len(query_vector)
            col = self._get_collection_for_dim(dim)
            total = col.count()
            if total == 0:
                return []

            limit = min(top_k, total)
            res = col.query(
                query_embeddings=[query_vector],
                n_results=limit,
                include=["metadatas", "distances"]
            )

            results = []
            if res and res["ids"] and len(res["ids"][0]) > 0:
                ids = res["ids"][0]
                distances = res["distances"][0] if "distances" in res else [0.0] * len(ids)
                metas = res["metadatas"][0] if "metadatas" in res else [{}] * len(ids)

                for doc_id, dist, meta in zip(ids, distances, metas):
                    # Chroma cosine distance is in [0, 2]; convert to similarity score in [0, 1]
                    similarity = max(0.0, min(1.0, 1.0 - (dist / 2.0)))
                    results.append((doc_id, float(similarity), meta or {}))

            return sorted(results, key=lambda x: x[1], reverse=True)
        except Exception as e:
            raise VectorStoreError("search (Chroma)", str(e))

    def delete(self, doc_id: str) -> bool:
        deleted = False
        for dim in [384, 768, 1536, 3072]:
            try:
                col = self._get_collection_for_dim(dim)
                col.delete(ids=[doc_id])
                deleted = True
            except Exception:
                pass
        return deleted

    def count(self) -> int:
        col = self._get_collection_for_dim(self.active_dim)
        return col.count()

    def clear(self) -> None:
        for dim in [384, 768, 1536, 3072]:
            try:
                col_name = f"{self.collection_name}_{dim}" if dim != 384 else self.collection_name
                self.client.delete_collection(col_name)
            except Exception:
                pass
        self.collection = self._get_collection_for_dim(self.active_dim)


class FAISSVectorStore(BaseVectorStore):
    """FAISS CPU implementation using Flat Inner Product (Normalized Cosine)."""

    def __init__(self):
        import faiss
        self.faiss = faiss
        self.index = None
        self.dim = None
        self.id_to_int: Dict[str, int] = {}
        self.int_to_id: Dict[int, str] = {}
        self.metadatas: Dict[str, Dict[str, Any]] = {}
        self.vectors_cache: Dict[str, List[float]] = {}

    def _init_index(self, dim: int):
        self.dim = dim
        self.index = self.faiss.IndexFlatIP(dim)

    def add_or_update(self, doc_id: str, vector: List[float], metadata: Dict[str, Any]) -> None:
        try:
            dim = len(vector)
            if self.index is None or self.dim != dim:
                self._init_index(dim)
                # Purge cached vectors with mismatched dimensions
                self.vectors_cache = {k: v for k, v in self.vectors_cache.items() if len(v) == dim}
                self.metadatas = {k: v for k, v in self.metadatas.items() if k in self.vectors_cache}

            # Store in cache
            self.vectors_cache[doc_id] = vector
            self.metadatas[doc_id] = metadata

            # Rebuild index for simplicity and consistency
            self._rebuild()
        except Exception as e:
            raise VectorStoreError("upsert (FAISS)", str(e))

    def _rebuild(self):
        if not self.vectors_cache:
            if self.dim:
                self.index = self.faiss.IndexFlatIP(self.dim)
            return

        ids = [i for i in self.vectors_cache.keys() if len(self.vectors_cache[i]) == self.dim]
        if not ids:
            return

        self.index = self.faiss.IndexFlatIP(self.dim)
        self.id_to_int.clear()
        self.int_to_id.clear()

        matrix = np.array([self.vectors_cache[i] for i in ids], dtype=np.float32)
        # Normalize rows
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        matrix = matrix / norms

        self.index.add(matrix)
        for idx, doc_id in enumerate(ids):
            self.id_to_int[doc_id] = idx
            self.int_to_id[idx] = doc_id

    def search(self, query_vector: List[float], top_k: int = 10) -> List[Tuple[str, float, Dict[str, Any]]]:
        if self.index is None or self.index.ntotal == 0 or len(query_vector) != self.dim:
            return []

        try:
            q_arr = np.array([query_vector], dtype=np.float32)
            norm = np.linalg.norm(q_arr)
            if norm > 0:
                q_arr = q_arr / norm

            k = min(top_k, self.index.ntotal)
            distances, indices = self.index.search(q_arr, k)

            results = []
            for score, idx in zip(distances[0], indices[0]):
                if idx in self.int_to_id:
                    doc_id = self.int_to_id[idx]
                    # Score is cosine similarity in [-1, 1], normalize to [0, 1]
                    norm_score = max(0.0, min(1.0, (float(score) + 1.0) / 2.0))
                    results.append((doc_id, norm_score, self.metadatas.get(doc_id, {})))

            return results
        except Exception as e:
            raise VectorStoreError("search (FAISS)", str(e))

    def delete(self, doc_id: str) -> bool:
        if doc_id in self.vectors_cache:
            del self.vectors_cache[doc_id]
            self.metadatas.pop(doc_id, None)
            self._rebuild()
            return True
        return False

    def count(self) -> int:
        return len(self.vectors_cache)

    def clear(self) -> None:
        self.vectors_cache.clear()
        self.metadatas.clear()
        self.id_to_int.clear()
        self.int_to_id.clear()
        if self.dim:
            self.index = self.faiss.IndexFlatIP(self.dim)


class JSONVectorStore(BaseVectorStore):
    """
    Lightweight, portable JSON Vector Store with pure NumPy cosine similarity.
    Requires zero external C-extensions, fully serializable to disk.
    """

    def __init__(self, file_path: Path = VECTOR_INDEX_FILE):
        self.file_path = file_path
        self.records: Dict[str, Dict[str, Any]] = {}
        self.load()

    def load(self) -> None:
        if not self.file_path.exists():
            self.records = {}
            return
        try:
            with open(self.file_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                self.records = data.get("vectors", {})
        except Exception:
            self.records = {}

    def save(self) -> None:
        try:
            temp = self.file_path.with_suffix(".tmp")
            with open(temp, "w", encoding="utf-8") as f:
                json.dump({"version": "1.0", "total": len(self.records), "vectors": self.records}, f)
            temp.replace(self.file_path)
        except Exception as e:
            raise VectorStoreError("save (JSON)", str(e))

    def add_or_update(self, doc_id: str, vector: List[float], metadata: Dict[str, Any]) -> None:
        self.records[doc_id] = {
            "id": doc_id,
            "vector": vector,
            "metadata": metadata
        }
        self.save()

    def search(self, query_vector: List[float], top_k: int = 10) -> List[Tuple[str, float, Dict[str, Any]]]:
        if not self.records:
            return []

        q_vec = np.array(query_vector, dtype=np.float32)
        q_norm = np.linalg.norm(q_vec)
        if q_norm > 0:
            q_vec = q_vec / q_norm

        scores = []
        for doc_id, item in self.records.items():
            doc_raw = item.get("vector", [])
            if len(doc_raw) != len(query_vector):
                continue
            doc_vec = np.array(doc_raw, dtype=np.float32)
            d_norm = np.linalg.norm(doc_vec)
            if d_norm > 0:
                doc_vec = doc_vec / d_norm

            sim = float(np.dot(q_vec, doc_vec))
            # Normalize to [0, 1]
            norm_sim = max(0.0, min(1.0, (sim + 1.0) / 2.0))
            scores.append((doc_id, norm_sim, item.get("metadata", {})))

        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]

    def delete(self, doc_id: str) -> bool:
        if doc_id in self.records:
            del self.records[doc_id]
            self.save()
            return True
        return False

    def count(self) -> int:
        return len(self.records)

    def clear(self) -> None:
        self.records.clear()
        self.save()


class UnifiedVectorStore:
    """
    Unified manager routing queries to the active vector database engine,
    supporting runtime switching between Chroma, FAISS, and JSON.
    """

    def __init__(self, backend_type: str = VECTOR_DB_BACKEND):
        self.backend_type = backend_type.lower()
        self._init_backend()
        self.json_mirror = JSONVectorStore()

    def _init_backend(self):
        try:
            if self.backend_type == "chroma":
                self.store = ChromaVectorStore()
            elif self.backend_type == "faiss":
                self.store = FAISSVectorStore()
            else:
                self.store = JSONVectorStore()
                self.backend_type = "json"
        except Exception:
            # Fallback to JSON store if Chroma or FAISS encounter issues
            self.store = JSONVectorStore()
            self.backend_type = "json"

    def switch_backend(self, new_backend: str) -> str:
        """Switch active vector engine dynamically."""
        new_backend = new_backend.lower()
        if new_backend not in ["chroma", "faiss", "json"]:
            raise VectorStoreError("switch backend", f"Unknown backend: {new_backend}")

        old_backend = self.backend_type
        self.backend_type = new_backend
        self._init_backend()

        # Sync from JSON mirror into the newly activated backend
        for doc_id, rec in self.json_mirror.records.items():
            self.store.add_or_update(doc_id, rec["vector"], rec["metadata"])

        return f"Switched from {old_backend} to {self.backend_type} ({self.store.count()} items indexed)"

    def index_image(self, image_id: str, vector: List[float], metadata: Dict[str, Any]) -> None:
        """Index vector into active store and JSON mirror."""
        self.store.add_or_update(image_id, vector, metadata)
        self.json_mirror.add_or_update(image_id, vector, metadata)

    def search(self, query_vector: List[float], top_k: int = 10, backend_override: Optional[str] = None) -> List[Tuple[str, float, Dict[str, Any]]]:
        """Search using active or overridden vector store."""
        if backend_override and backend_override.lower() in ["chroma", "faiss", "json"]:
            if backend_override.lower() == "json":
                return self.json_mirror.search(query_vector, top_k)
            elif backend_override.lower() == "faiss":
                faiss_store = FAISSVectorStore()
                for doc_id, rec in self.json_mirror.records.items():
                    faiss_store.add_or_update(doc_id, rec["vector"], rec["metadata"])
                return faiss_store.search(query_vector, top_k)

        return self.store.search(query_vector, top_k)

    def remove(self, image_id: str) -> bool:
        self.json_mirror.delete(image_id)
        return self.store.delete(image_id)

    def count(self) -> int:
        return self.store.count()

    def get_info(self) -> Dict[str, Any]:
        return {
            "active_backend": self.backend_type,
            "total_vectors": self.store.count(),
            "json_mirror_count": self.json_mirror.count()
        }


# Global unified vector store instance
vector_store = UnifiedVectorStore()

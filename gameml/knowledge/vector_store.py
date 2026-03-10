"""FAISS-based vector store for knowledge retrieval."""

import os
import json
import logging
from typing import List, Tuple

import numpy as np

logger = logging.getLogger(__name__)


class VectorStore:
    """Stores and searches text embeddings using FAISS."""

    def __init__(self, dimension: int = 384):
        self.dimension = dimension
        self._index = None
        self._texts: List[str] = []

    def _ensure_index(self):
        if self._index is None:
            import faiss
            self._index = faiss.IndexFlatIP(self.dimension)  # Inner product (cosine after normalization)

    def add(self, texts: List[str], embeddings: np.ndarray):
        """Add texts and their embeddings to the store."""
        self._ensure_index()

        # L2 normalize for cosine similarity
        import faiss
        faiss.normalize_L2(embeddings)
        self._index.add(embeddings)
        self._texts.extend(texts)
        logger.info(f"Added {len(texts)} vectors. Total: {self._index.ntotal}")

    def search(self, query_embedding: np.ndarray, k: int = 5) -> List[Tuple[str, float]]:
        """Search for the k most similar texts.

        Returns:
            List of (text, score) tuples.
        """
        self._ensure_index()
        if self._index.ntotal == 0:
            return []

        import faiss
        query = query_embedding.reshape(1, -1).astype(np.float32)
        faiss.normalize_L2(query)

        k = min(k, self._index.ntotal)
        scores, indices = self._index.search(query, k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < len(self._texts):
                results.append((self._texts[idx], float(score)))
        return results

    def save(self, path: str):
        """Save index and texts to disk."""
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        import faiss
        faiss.write_index(self._index, path + ".faiss")
        with open(path + ".texts.json", "w", encoding="utf-8") as f:
            json.dump(self._texts, f, ensure_ascii=False)
        logger.info(f"Vector store saved: {path}")

    def load(self, path: str):
        """Load index and texts from disk."""
        import faiss
        self._index = faiss.read_index(path + ".faiss")
        with open(path + ".texts.json", "r", encoding="utf-8") as f:
            self._texts = json.load(f)
        self.dimension = self._index.d
        logger.info(f"Vector store loaded: {self._index.ntotal} vectors")

    @property
    def size(self) -> int:
        if self._index is None:
            return 0
        return self._index.ntotal

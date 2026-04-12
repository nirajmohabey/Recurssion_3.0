"""FAISS inner-product index for cosine similarity on L2-normalized vectors."""

from __future__ import annotations

from pathlib import Path

import faiss
import numpy as np


class FaissVectorStore:
    def __init__(self, dim: int) -> None:
        self.dim = dim
        self._index: faiss.IndexFlatIP | None = None

    @property
    def ntotal(self) -> int:
        if self._index is None:
            return 0
        return int(self._index.ntotal)

    def add(self, vectors: np.ndarray) -> None:
        """Add L2-normalized float32 vectors (n, dim)."""
        x = np.asarray(vectors, dtype=np.float32)
        if x.ndim != 2 or x.shape[1] != self.dim:
            raise ValueError(f"Expected (n, {self.dim}), got {x.shape}")
        faiss.normalize_L2(x)
        if self._index is None:
            self._index = faiss.IndexFlatIP(self.dim)
        self._index.add(x)

    def search(self, query_vectors: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        """Return distances (inner product) and indices for each query row."""
        if self._index is None or self._index.ntotal == 0:
            raise RuntimeError("Index is empty")
        q = np.asarray(query_vectors, dtype=np.float32)
        if q.ndim == 1:
            q = q.reshape(1, -1)
        faiss.normalize_L2(q)
        k_eff = min(k, self._index.ntotal)
        scores, indices = self._index.search(q, k_eff)
        return scores, indices

    def save(self, path: str | Path) -> None:
        if self._index is None:
            raise RuntimeError("Nothing to save")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self._index, str(path))

    @classmethod
    def load(cls, path: str | Path) -> FaissVectorStore:
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(path)
        idx = faiss.read_index(str(path))
        store = cls(idx.d)
        store._index = idx
        return store

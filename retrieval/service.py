"""High-level retrieval over a FAISS store and aligned text chunks."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from embeddings.encoder import EmbeddingEncoder
from retrieval.faiss_store import FaissVectorStore


@dataclass
class RetrievalHit:
    chunk_id: str
    text: str
    score: float


class RetrievalService:
    def __init__(
        self,
        store: FaissVectorStore,
        chunk_texts: list[str],
        chunk_ids: list[str],
        encoder: EmbeddingEncoder,
        top_k: int = 5,
    ) -> None:
        if len(chunk_texts) != len(chunk_ids):
            raise ValueError("chunk_texts and chunk_ids length mismatch")
        if store.ntotal != len(chunk_texts):
            raise ValueError(f"Index size {store.ntotal} != chunks {len(chunk_texts)}")
        self._store = store
        self._texts = chunk_texts
        self._ids = chunk_ids
        self._encoder = encoder
        self._top_k = top_k

    @property
    def size(self) -> int:
        """Number of passages that can be returned."""
        return len(self._texts)

    @property
    def top_k(self) -> int:
        return self._top_k

    def retrieve_top_k(self, query: str, k: int | None = None) -> list[RetrievalHit]:
        hits, _, _ = self.retrieve_top_k_timed(query, k=k)
        return hits

    def retrieve_top_k_timed(
        self, query: str, k: int | None = None
    ) -> tuple[list[RetrievalHit], float, float]:
        """
        Returns (hits, embedding_time_ms, retrieval_time_ms).
        Retrieval time is FAISS search only (after the query vector is computed).
        """
        k = k if k is not None else self._top_k
        t0 = time.perf_counter()
        q_emb = self._encoder.encode_query(query)
        t1 = time.perf_counter()
        scores, indices = self._store.search(q_emb, k)
        row_scores = scores[0]
        row_idx = indices[0]
        hits: list[RetrievalHit] = []
        for sc, ix in zip(row_scores, row_idx):
            if ix < 0:
                continue
            hits.append(
                RetrievalHit(
                    chunk_id=self._ids[ix],
                    text=self._texts[ix],
                    score=float(sc),
                )
            )
        t2 = time.perf_counter()
        return hits, (t1 - t0) * 1000.0, (t2 - t1) * 1000.0

    def retrieve_from_embedding(self, query_embedding: np.ndarray, k: int | None = None) -> list[RetrievalHit]:
        k = k if k is not None else self._top_k
        q = np.asarray(query_embedding, dtype=np.float32)
        if q.ndim == 1:
            q = q.reshape(1, -1)
        scores, indices = self._store.search(q, k)
        row_scores = scores[0]
        row_idx = indices[0]
        hits: list[RetrievalHit] = []
        for sc, ix in zip(row_scores, row_idx):
            if ix < 0:
                continue
            hits.append(
                RetrievalHit(
                    chunk_id=self._ids[ix],
                    text=self._texts[ix],
                    score=float(sc),
                )
            )
        return hits

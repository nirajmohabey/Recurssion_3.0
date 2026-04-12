"""Build FAISS index and chunk metadata from preprocessed records."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from embeddings.encoder import EmbeddingEncoder
from retrieval.faiss_store import FaissVectorStore


def records_to_chunks(records: list[dict[str, Any]]) -> tuple[list[str], list[str]]:
    texts = [r["text"] for r in records]
    ids = [str(r.get("chunk_id", i)) for i, r in enumerate(records)]
    return texts, ids


def build_faiss_index(
    texts: list[str],
    ids: list[str],
    encoder: EmbeddingEncoder,
    *,
    show_progress: bool = False,
) -> FaissVectorStore:
    if not texts:
        raise ValueError("Cannot build index with no texts")
    emb = encoder.encode(texts, normalize=True, show_progress=show_progress)
    dim = emb.shape[1]
    store = FaissVectorStore(dim)
    store.add(emb)
    return store


def persist_index(
    store: FaissVectorStore,
    texts: list[str],
    ids: list[str],
    index_path: Path,
    meta_path: Path,
) -> None:
    index_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    store.save(index_path)
    meta = [{"chunk_id": i, "text": t} for i, t in zip(ids, texts)]
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


def load_persisted_index(
    index_path: Path,
    meta_path: Path,
) -> tuple[FaissVectorStore, list[str], list[str]]:
    if not meta_path.is_file():
        raise FileNotFoundError(meta_path)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    texts = [m["text"] for m in meta]
    ids = [str(m["chunk_id"]) for m in meta]
    if not texts:
        raise ValueError("Empty corpus metadata")
    store = FaissVectorStore.load(index_path)
    if store.ntotal != len(texts):
        raise ValueError(f"FAISS ntotal {store.ntotal} != meta rows {len(texts)}")
    return store, texts, ids

"""Build FAISS index and chunk metadata from preprocessed records."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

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


def index_signature(texts, ids, preprocess, encoder_identity) -> str:
    payload = json.dumps([ids, texts, preprocess, encoder_identity], sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()


def _checksum(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def persist_index(store: FaissVectorStore, signature: str, index_path: Path, meta_path: Path) -> None:
    index_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    # Publish each file atomically. A mismatched pair on crash is a cache miss.
    with TemporaryDirectory(dir=index_path.parent) as idir, TemporaryDirectory(dir=meta_path.parent) as mdir:
        index = Path(idir) / "index"
        meta = Path(mdir) / "manifest.json"
        store.save(index)
        meta.write_text(json.dumps({"signature": signature, "sha256": _checksum(index)}), encoding="utf-8")
        index.replace(index_path)
        meta.replace(meta_path)


def load_persisted_index(index_path: Path, meta_path: Path, signature: str) -> FaissVectorStore:
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if not isinstance(meta, dict) or meta.get("signature") != signature:
        raise ValueError("Stale or legacy index metadata")
    if meta.get("sha256") != _checksum(index_path):
        raise ValueError("Index and metadata do not match")
    return FaissVectorStore.load(index_path)

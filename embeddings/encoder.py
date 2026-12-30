"""Sentence-transformer encoder with batching and optional disk cache."""

from __future__ import annotations

import hashlib
import json
from importlib.metadata import version
from pathlib import Path
from threading import Lock
from typing import Sequence

import numpy as np
from sentence_transformers import SentenceTransformer


def _text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class EmbeddingEncoder:
    def __init__(
        self,
        model_name: str,
        cache_dir: Path | str | None = None,
        enable_cache: bool = True,
        batch_size: int = 32,
        revision: str | None = None,
    ) -> None:
        self.model_name = model_name
        self.revision = revision
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.enable_cache = enable_cache and self.cache_dir is not None
        self.batch_size = batch_size
        self._load_lock = Lock()
        self._model: SentenceTransformer | None = None

    def _get_model(self) -> SentenceTransformer:
        with self._load_lock:
            if self._model is None:
                options = {"revision": self.revision} if self.revision else {}
                self._model = SentenceTransformer(self.model_name, **options)
            return self._model

    def load(self) -> None:
        self._get_model()

    def accepts_query(self, text: str) -> bool:
        model = self._get_model()
        return len(model.tokenizer.encode(text, truncation=False)) <= min(model.max_seq_length, 256)

    def split_to_fit(self, text: str) -> list[str]:
        """Split text at word borders into parts the model reads completely.

        The model drops everything after its limit without a warning, so the end of a longer
        passage could never be found.
        """
        if self.accepts_query(text):
            return [text]
        parts: list[str] = []
        words = text.split(" ")
        while words:
            low, high = 1, len(words)  # Always take one word, even an overlong one.
            while low < high:
                middle = (low + high + 1) // 2
                if self.accepts_query(" ".join(words[:middle])):
                    low = middle
                else:
                    high = middle - 1
            parts.append(" ".join(words[:low]))
            words = words[low:]
        return parts

    def encode_query(self, query: str) -> np.ndarray:
        """Only corpus ingestion uses the persistent cache or hashes text."""
        return np.asarray(self._get_model().encode(
            [query], convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False,
        ), dtype=np.float32)

    def identity(self) -> dict:
        model = self._get_model()
        first = next(iter(model.children()), None) if hasattr(model, "children") else None
        config = getattr(getattr(first, "auto_model", None), "config", None)
        resolved = getattr(config, "_commit_hash", None)
        return {
            "model": self.model_name, "revision": self.revision,
            "commit": resolved if isinstance(resolved, str) else None,
            "dimension": model.get_sentence_embedding_dimension(),
            "implementation": version("sentence-transformers"),
        }

    def _cache_path(self, h: str) -> Path:
        assert self.cache_dir is not None
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        return self.cache_dir / f"{h}.npy"

    def encode(
        self,
        texts: Sequence[str],
        *,
        normalize: bool = True,
        show_progress: bool = False,
    ) -> np.ndarray:
        """Encode texts in batches; merge per-text cache hits with fresh encodes."""
        texts_list = list(texts)
        if not texts_list:
            return np.zeros((0, 0), dtype=np.float32)

        model = self._get_model()
        dim = model.get_sentence_embedding_dimension()
        namespace = json.dumps([self.identity(), normalize], sort_keys=True)
        out = np.zeros((len(texts_list), dim), dtype=np.float32)
        pending_idx: list[int] = []
        pending_texts: list[str] = []

        for i, t in enumerate(texts_list):
            h = _text_hash(namespace + t)
            hit = False
            if self.enable_cache and self.cache_dir is not None:
                cp = self._cache_path(h)
                if cp.is_file():
                    try:
                        vec = np.load(cp, allow_pickle=False)
                        if vec.shape == (dim,) and vec.dtype == np.float32 and np.isfinite(vec).all():
                            out[i] = vec
                            hit = True
                    except (EOFError, OSError, ValueError):
                        pass  # A partial or invalid cache entry is a miss.
            if not hit:
                pending_idx.append(i)
                pending_texts.append(t)

        if pending_texts:
            encoded = model.encode(
                pending_texts,
                batch_size=self.batch_size,
                convert_to_numpy=True,
                normalize_embeddings=normalize,
                show_progress_bar=show_progress,
            )
            encoded = np.asarray(encoded, dtype=np.float32)
            for j, row_idx in enumerate(pending_idx):
                vec = encoded[j]
                out[row_idx] = vec
                if self.enable_cache and self.cache_dir is not None:
                    h = _text_hash(namespace + pending_texts[j])
                    np.save(self._cache_path(h), vec.astype(np.float32))

        if normalize:
            norms = np.linalg.norm(out, axis=1, keepdims=True)
            norms = np.where(norms > 0, norms, 1.0)
            out = out / norms
        return out

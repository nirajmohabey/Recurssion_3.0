"""Text cleaning and optional chunking."""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

_WS = re.compile(r"\s+")


def clean_text(text: str) -> str:
    t = text.strip()
    t = _WS.sub(" ", t)
    return t


def split_sentences(text: str) -> list[str]:
    """Lightweight sentence split (no NLTK dependency)."""
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p.strip() for p in parts if p.strip()]


def preprocess_records(
    records: list[dict[str, Any]],
    *,
    sentence_split: bool = False,
    max_chunk_chars: int | None = 2000,
    split_to_fit: Callable[[str], list[str]] | None = None,
) -> list[dict[str, Any]]:
    if max_chunk_chars is not None and max_chunk_chars < 1:
        raise ValueError("max_chunk_chars must be positive or null")
    # split_to_fit comes from the encoder, which knows how much text its model reads.
    fit = split_to_fit or (lambda text: [text])
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for i, row in enumerate(records):
        text = clean_text(row["text"])
        base = str(row.get("chunk_id", i))
        parts = split_sentences(text) if sentence_split else [text]
        j = 0
        for part in parts:
            size = max_chunk_chars or len(part)
            for offset in range(0, len(part), size):
                for excerpt in fit(part[offset:offset + size].strip()):
                    if not excerpt:
                        continue
                    cid = f"{base}-{j}" if sentence_split or j else base
                    if cid in seen:
                        raise ValueError(f"Duplicate chunk ID: {cid}")
                    seen.add(cid)
                    out.append({**row, "text": excerpt, "chunk_id": cid})
                    j += 1
    return out

"""Text cleaning and optional chunking."""

from __future__ import annotations

import re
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
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for i, row in enumerate(records):
        text = clean_text(row["text"])
        if max_chunk_chars and len(text) > max_chunk_chars:
            text = text[:max_chunk_chars]
        if sentence_split:
            sents = split_sentences(text)
            for j, s in enumerate(sents):
                chunk = dict(row)
                chunk["text"] = s
                chunk["chunk_id"] = f"{i}-{j}"
                out.append(chunk)
        else:
            chunk = dict(row)
            chunk["text"] = text
            chunk["chunk_id"] = str(row.get("chunk_id", i))
            out.append(chunk)
    return out

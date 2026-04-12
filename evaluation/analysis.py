"""Answer-level and context-utilization diagnostics for offline evaluation."""

from __future__ import annotations

import re
from typing import Any

_TOKEN_RE = re.compile(r"\b\w+\b", re.UNICODE)


def _tokens(s: str) -> set[str]:
    return set(_TOKEN_RE.findall(s.lower()))


def token_jaccard(a: str, b: str) -> float:
    ta, tb = _tokens(a), _tokens(b)
    if not ta and not tb:
        return 1.0
    inter = len(ta & tb)
    union = len(ta | tb)
    return float(inter / union) if union else 0.0


def context_utilization_score(context: str, answer: str) -> float:
    """
    Proxy for how much retrieved wording appears in the answer: |tokens(context) ∩ tokens(answer)| / |tokens(answer)|.
    Undefined when the answer has no tokens → 0.0.
    """
    tc, ta = _tokens(context), _tokens(answer)
    if not ta:
        return 0.0
    return float(len(tc & ta) / len(ta))


def analyze_answer_paths(
    *,
    query: str,
    reference_answer: str,
    no_context_answer: str,
    rag_answer: str,
    retrieved_contexts: list[str],
) -> dict[str, Any]:
    """Per-path lengths, compression, overlap, and context utilization (RAG only)."""
    ctx_joined = "\n".join(retrieved_contexts)
    ctx_len = max(len(ctx_joined), 1)
    rag_len = max(len(rag_answer), 1)
    q_len = max(len(query), 1)
    no_len = max(len(no_context_answer), 1)

    return {
        "no_context": {
            "answer_length_chars": len(no_context_answer),
            "compression_ratio": q_len / no_len,
            "query_answer_token_overlap": token_jaccard(query, no_context_answer),
        },
        "rag": {
            "answer_length_chars": len(rag_answer),
            "compression_ratio": ctx_len / rag_len,
            "query_answer_token_overlap": token_jaccard(query, rag_answer),
            "context_utilization_score": context_utilization_score(ctx_joined, rag_answer),
        },
    }

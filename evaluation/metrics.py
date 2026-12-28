"""Retrieval and summarization-oriented metrics."""

from __future__ import annotations

from rouge_score import rouge_scorer

_scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)


def rouge_l_f1(prediction: str, reference: str) -> float:
    if not reference.strip():
        return 0.0
    if not prediction.strip():
        return 0.0
    scores = _scorer.score(reference, prediction)
    return float(scores["rougeL"].fmeasure)


def retrieval_mean_score(scores: list[float]) -> float:
    if not scores:
        return 0.0
    return float(sum(scores) / len(scores))


def recall_at_k(relevant_ids: set[str], retrieved_ids: list[str], k: int) -> float:
    """Fraction of all distinct relevant IDs found in the first k results."""
    if k <= 0:
        return 0.0
    if not relevant_ids:
        return 0.0
    top = retrieved_ids[:k]
    return len(relevant_ids.intersection(top)) / len(relevant_ids)


def mean_reciprocal_rank(relevant_ids: set[str], retrieved_ids: list[str]) -> float:
    """
    Reciprocal rank of the first retrieved chunk that is in relevant_ids.
    Returns 0.0 if none of the retrieved IDs are relevant.
    """
    if not relevant_ids or not retrieved_ids:
        return 0.0
    for rank, cid in enumerate(retrieved_ids, start=1):
        if cid in relevant_ids:
            return 1.0 / float(rank)
    return 0.0

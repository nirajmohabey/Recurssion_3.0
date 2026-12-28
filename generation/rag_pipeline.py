"""Retrieve top-k passages and condition generation on concatenated context."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field, replace

from retrieval.service import RetrievalHit, RetrievalService

from .deadline import check_cancelled
from .summarizer import Summarizer

_NO_ANSWER = "I cannot find that in the provided context."


@dataclass
class RAGResult:
    """Prompt excerpts, IDs and scores align. Full retrieval ranks are kept separately."""

    answer: str
    used_context: list[str]
    scores: list[float]
    chunk_ids: list[str] = field(default_factory=list)
    retrieved_hits: list[RetrievalHit] = field(default_factory=list)
    completed_from_excerpt: bool = False


class RAGPipeline:
    def __init__(
        self,
        retriever: RetrievalService,
        generator: Summarizer,
        max_context_chars: int = 3000,
    ) -> None:
        self._retriever = retriever
        self._gen = generator
        self._max_context_chars = max_context_chars

    def _build_prompt(self, query: str, hits: list[RetrievalHit]) -> str:
        prompt, _ = self._prepare_prompt(query, hits)
        return prompt

    def _prepare_prompt(
        self, query: str, hits: list[RetrievalHit]
    ) -> tuple[str, list[RetrievalHit]]:
        prefix = "Use only the following context. Answer the question by copying the most relevant sentence.\n\nContext:\n"
        suffix = f"\n\nQuestion: {query}\nAnswer:"
        accepts = getattr(self._gen, "accepts", None)
        context = ""
        used: list[RetrievalHit] = []
        for hit in hits:
            check_cancelled()
            if not hit.text.strip():
                continue
            separator = "\n" if used else ""
            header = f"{separator}Passage {len(used) + 1} (id={hit.chunk_id}): "
            remaining = self._max_context_chars - len(context) - len(header)
            if remaining <= 0:
                break
            excerpt = hit.text[:remaining]
            # The tokenizer sees instructions and the question as well as the context.
            # Keep a fitting prefix of the last passage rather than losing the question.
            start = prefix + context + header
            if accepts and not accepts(start + excerpt + suffix):
                lo, hi = 0, len(excerpt)
                while hi - lo > 1:
                    check_cancelled()
                    mid = (lo + hi) // 2
                    if accepts(start + excerpt[:mid] + suffix):
                        lo = mid
                    else:
                        hi = mid
                excerpt = excerpt[:lo]
            if not excerpt.strip():
                break
            context += header + excerpt
            used.append(replace(hit, text=excerpt))
            if len(excerpt) < len(hit.text):
                break
        if used:
            return prefix + context + suffix, used
        fallback = "Answer the question. No document context is available." + suffix
        if accepts and not accepts(fallback):
            return "", []
        return fallback, []

    def run(self, query: str, k: int | None = None) -> RAGResult:
        res, _ = self.run_instrumented(query, k=k)
        return res

    def run_instrumented(
        self, query: str, k: int | None = None
    ) -> tuple[RAGResult, dict[str, float]]:
        """
        Returns (result, timings) with embedding_time_ms, retrieval_time_ms,
        generation_time_ms, total_time_ms.
        """
        q = query.strip()
        timings: dict[str, float] = {
            "embedding_time_ms": 0.0,
            "retrieval_time_ms": 0.0,
            "generation_time_ms": 0.0,
            "total_time_ms": 0.0,
        }
        if not q:
            timings["total_time_ms"] = 0.0
            return RAGResult(answer="", used_context=[], scores=[], chunk_ids=[]), timings

        t_all = time.perf_counter()
        check_cancelled()
        hits, emb_ms, retr_ms = self._retriever.retrieve_top_k_timed(q, k=k)
        timings["embedding_time_ms"] = emb_ms
        timings["retrieval_time_ms"] = retr_ms

        check_cancelled()
        t_gen = time.perf_counter()
        prompt, used = self._prepare_prompt(q, hits)
        check_cancelled()
        answer = self._gen.generate_from_prompt(prompt) if prompt else _NO_ANSWER
        # A copied opening fragment can omit the predicate. Complete it only
        # from a unique, complete sentence visible in this prompt.
        completed = False
        if answer and answer[-1] not in ".!?" and len(answer.split()) <= 4:
            sentences = {
                re.split(r"(?<=[.!?])\s+", h.text.strip(), maxsplit=1)[0]
                for h in used if h.text.startswith(answer + " ")
            }
            if len(sentences) == 1:
                sentence = sentences.pop()
                if sentence.endswith((".", "!", "?")):
                    answer, completed = sentence, True
        res = RAGResult(
            answer=answer,
            completed_from_excerpt=completed,
            used_context=[h.text for h in used],
            scores=[h.score for h in used],
            chunk_ids=[h.chunk_id for h in used],
            retrieved_hits=hits,
        )
        timings["generation_time_ms"] = (time.perf_counter() - t_gen) * 1000.0
        timings["total_time_ms"] = (time.perf_counter() - t_all) * 1000.0
        return res, timings

    def answer_without_context(self, query: str) -> str:
        q = query.strip()
        if not q:
            return ""
        prompt = f"Answer briefly.\n\nQuestion: {q}\nAnswer:"
        return self._gen.generate_from_prompt(prompt)

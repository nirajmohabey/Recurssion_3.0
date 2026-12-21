"""Retrieve top-k passages and condition generation on concatenated context."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from .deadline import check_cancelled
from .summarizer import Summarizer
from retrieval.service import RetrievalHit, RetrievalService


@dataclass
class RAGResult:
    answer: str
    used_context: list[str]
    scores: list[float]
    chunk_ids: list[str] = field(default_factory=list)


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
        parts: list[str] = []
        budget = self._max_context_chars
        for i, h in enumerate(hits, start=1):
            block = f"Passage {i} (id={h.chunk_id}): {h.text}"
            if len(block) > budget:
                block = block[:budget]
            parts.append(block)
            budget -= len(block)
            if budget <= 0:
                break
        context = "\n".join(parts)
        return (
            "Answer the question using only the context. If the answer is not in the context, "
            'say "I cannot find that in the provided context."\n\n'
            f"Context:\n{context}\n\nQuestion: {query}\nAnswer:"
        )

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
        if not hits:
            prompt = (
                "Answer the question. No document context is available.\n\n"
                f"Question: {q}\nAnswer:"
            )
            ans = self._gen.generate_from_prompt(prompt)
            res = RAGResult(answer=ans, used_context=[], scores=[], chunk_ids=[])
        else:
            prompt = self._build_prompt(q, hits)
            ans = self._gen.generate_from_prompt(prompt)
            res = RAGResult(
                answer=ans,
                used_context=[h.text for h in hits],
                scores=[h.score for h in hits],
                chunk_ids=[h.chunk_id for h in hits],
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

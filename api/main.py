"""FastAPI entrypoint: health, summarize, search, RAG, metrics."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

from api.telemetry import metrics_snapshot, record_rag_timings
from configs.loader import load_config
from generation.rag_pipeline import RAGPipeline, RAGResult
from generation.summarizer import Summarizer
from pipeline.stack import build_stack
from retrieval.service import RetrievalService


class RuntimeState:
    config: dict[str, Any] | None = None
    encoder: object | None = None
    retriever: RetrievalService | None = None
    summarizer: Summarizer | None = None
    rag: RAGPipeline | None = None


STATE = RuntimeState()


def _init_system() -> None:
    cfg = load_config()
    stack = build_stack(cfg, show_index_progress=True)
    STATE.config = stack["config"]
    STATE.encoder = stack["encoder"]
    STATE.retriever = stack["retriever"]
    STATE.summarizer = stack["summarizer"]
    STATE.rag = stack["rag"]


@asynccontextmanager
async def lifespan(app: FastAPI):
    _init_system()
    yield


app = FastAPI(
    title="Content Intelligence RAG Platform",
    version="1.0.0",
    lifespan=lifespan,
)


class SummarizeRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Document text to summarize")

    @field_validator("text")
    @classmethod
    def nonblank(cls, v: str) -> str:
        s = v.strip()
        if not s:
            raise ValueError("text must not be empty or whitespace-only")
        return s


class SummarizeResponse(BaseModel):
    summary: str


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int | None = Field(None, ge=1, le=50)

    @field_validator("query")
    @classmethod
    def nonblank(cls, v: str) -> str:
        s = v.strip()
        if not s:
            raise ValueError("query must not be empty or whitespace-only")
        return s


class SearchHit(BaseModel):
    chunk_id: str
    text: str
    score: float


class SearchResponse(BaseModel):
    results: list[SearchHit]


class RAGRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int | None = Field(None, ge=1, le=50)

    @field_validator("query")
    @classmethod
    def nonblank(cls, v: str) -> str:
        s = v.strip()
        if not s:
            raise ValueError("query must not be empty or whitespace-only")
        return s


class RetrievedChunkOut(BaseModel):
    chunk_id: str
    text: str
    similarity_score: float
    rank: int
    selection_reason: str


class RAGResponse(BaseModel):
    answer: str
    retrieved_chunks: list[RetrievedChunkOut]
    similarity_scores: list[float]
    top_similarity_score: float
    explainability: dict[str, Any]
    processing_time_ms: float
    embedding_time_ms: float
    retrieval_time_ms: float
    generation_time_ms: float


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "content-intelligence-rag"}


@app.get("/metrics")
def metrics() -> dict[str, Any]:
    """Rolling average latencies and approximate QPS since process start."""
    return metrics_snapshot()


@app.post("/summarize", response_model=SummarizeResponse)
def summarize(req: SummarizeRequest) -> SummarizeResponse:
    if STATE.summarizer is None:
        raise HTTPException(503, "Model not loaded")
    s = STATE.summarizer.summarize(req.text)
    if not s.strip():
        raise HTTPException(
            400,
            "Summary is empty after processing; provide longer or clearer input text.",
        )
    return SummarizeResponse(summary=s)


@app.post("/search", response_model=SearchResponse)
def search(req: SearchRequest) -> SearchResponse:
    if STATE.retriever is None:
        raise HTTPException(503, "Retriever not loaded")
    k = req.top_k if req.top_k is not None else STATE.retriever.top_k
    hits = STATE.retriever.retrieve_top_k(req.query, k=k)
    return SearchResponse(
        results=[SearchHit(chunk_id=h.chunk_id, text=h.text, score=h.score) for h in hits]
    )


def _build_rag_response(res: RAGResult, timings: dict[str, float]) -> RAGResponse:
    scores = list(res.scores)
    top_sim = max(scores) if scores else 0.0
    chunks: list[RetrievedChunkOut] = []
    for rank, (cid, txt, sc) in enumerate(
        zip(res.chunk_ids, res.used_context, res.scores),
        start=1,
    ):
        chunks.append(
            RetrievedChunkOut(
                chunk_id=cid,
                text=txt,
                similarity_score=float(sc),
                rank=rank,
                selection_reason=(
                    f"Selected as rank {rank} in top-k dense retrieval: embedding similarity to the "
                    "query (inner product on L2-normalized vectors, equivalent to cosine similarity). "
                    "Higher scores indicate closer semantic match to the query, not necessarily "
                    "ground-truth relevance."
                ),
            )
        )

    explainability: dict[str, Any] = {
        "why_these_chunks": (
            "Passages are ranked solely by embedding similarity to the query; the generator does "
            "not rerank. There is no keyword or BM25 stage in this baseline."
        ),
        "top_similarity_score": top_sim,
        "retrieval_method": "dense_faiss_indexflatip_normalized",
        "caveat": (
            "High similarity does not guarantee the passage contains the correct answer; "
            "always verify citations for high-stakes use."
        ),
    }

    answer = res.answer.strip()
    if not answer:
        answer = (
            "No answer could be produced for this query. Try rephrasing, adjusting top_k, "
            "or expanding the corpus."
        )

    return RAGResponse(
        answer=answer,
        retrieved_chunks=chunks,
        similarity_scores=scores,
        top_similarity_score=float(top_sim),
        explainability=explainability,
        processing_time_ms=float(timings["total_time_ms"]),
        embedding_time_ms=float(timings["embedding_time_ms"]),
        retrieval_time_ms=float(timings["retrieval_time_ms"]),
        generation_time_ms=float(timings["generation_time_ms"]),
    )


@app.post("/rag", response_model=RAGResponse)
def rag(req: RAGRequest) -> RAGResponse:
    if STATE.rag is None:
        raise HTTPException(503, "RAG pipeline not loaded")
    res, timings = STATE.rag.run_instrumented(req.query, k=req.top_k)
    record_rag_timings(
        total_ms=timings["total_time_ms"],
        embedding_ms=timings["embedding_time_ms"],
        retrieval_ms=timings["retrieval_time_ms"],
        generation_ms=timings["generation_time_ms"],
    )
    return _build_rag_response(res, timings)

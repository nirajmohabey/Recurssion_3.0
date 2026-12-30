"""FastAPI entrypoint: health, summarize, search, RAG, metrics."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any
import logging
import re

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from api.limits import BoundedBody, InferenceBudget, require_corpus
from pydantic import BaseModel, Field, field_validator

from api.telemetry import metrics_snapshot, record_rag_timings
from configs.loader import load_config
from generation.rag_pipeline import RAGPipeline, RAGResult
from generation.summarizer import GenerationError, Summarizer
from pipeline.stack import build_stack
from retrieval.service import RetrievalService


logger = logging.getLogger(__name__)


class RuntimeState:
    config: dict[str, Any] | None = None
    encoder: object | None = None
    retriever: RetrievalService | None = None
    summarizer: Summarizer | None = None
    rag: RAGPipeline | None = None


STATE = RuntimeState()


def _init_system() -> None:
    global STATE
    cfg = load_config()
    stack = build_stack(cfg, show_index_progress=True)
    stack["encoder"].load()
    stack["summarizer"].load()
    ready = RuntimeState()
    ready.config = stack["config"]
    ready.encoder = stack["encoder"]
    ready.retriever = stack["retriever"]
    ready.summarizer = stack["summarizer"]
    ready.rag = stack["rag"]
    STATE = ready


@asynccontextmanager
async def lifespan(app: FastAPI):
    global STATE
    _init_system()
    app.state.budget = InferenceBudget()
    try:
        yield
    finally:
        STATE = RuntimeState()


app = FastAPI(
    title="Content Intelligence RAG Platform",
    version="1.0.0",
    lifespan=lifespan,
)


app.add_middleware(BoundedBody)


@app.exception_handler(GenerationError)
async def generation_failed(request: Request, error: GenerationError) -> JSONResponse:
    logger.error("Generation failed", exc_info=error)
    return JSONResponse({"detail": "The answer could not be generated. Please retry."}, 503)


def _bounded(value: str, byte_limit: int, token_limit: int) -> str:
    stripped = value.strip()
    if not stripped or len(value.encode()) > byte_limit or len(re.findall(r"\w+|[^\s\w]", stripped)) > token_limit:
        raise ValueError("Text is empty or exceeds the input budget")
    return stripped


class SummarizeRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=8192, description="Document text to summarize")

    @field_validator("text")
    @classmethod
    def nonblank(cls, v: str) -> str:
        return _bounded(v, 16384, 512)


class SummarizeResponse(BaseModel):
    summary: str


class SearchRequest(BaseModel):
    include_text: bool = False
    query: str = Field(..., min_length=1, max_length=1024)
    top_k: int | None = Field(None, ge=1, le=50)

    @field_validator("query")
    @classmethod
    def nonblank(cls, v: str) -> str:
        return _bounded(v, 2048, 256)


class SearchHit(BaseModel):
    chunk_id: str
    text: str | None = None
    score: float


class SearchResponse(BaseModel):
    results: list[SearchHit]


class RAGRequest(SearchRequest):
    pass


class RetrievedChunkOut(BaseModel):
    chunk_id: str
    text: str | None = None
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
    if STATE.rag is None:
        raise HTTPException(503, "Models not ready")
    return {"status": "ok", "service": "content-intelligence-rag"}


@app.get("/metrics")
def metrics() -> dict[str, Any]:
    """Rolling average latencies and approximate QPS since process start."""
    return metrics_snapshot()


@app.post("/summarize", response_model=SummarizeResponse)
async def summarize(req: SummarizeRequest, request: Request) -> SummarizeResponse:
    if STATE.summarizer is None:
        raise HTTPException(503, "Model not loaded")
    def generate():
        if not STATE.summarizer.accepts("summarize: " + req.text):
            raise HTTPException(422, "Too many model tokens")
        return STATE.summarizer.summarize(req.text)

    s = await request.app.state.budget.run(request, generate)
    if not s.strip():
        raise HTTPException(
            400,
            "Summary is empty after processing; provide longer or clearer input text.",
        )
    return SummarizeResponse(summary=s)


@app.post("/search", response_model=SearchResponse, response_model_exclude_none=True)
async def search(req: SearchRequest, request: Request) -> SearchResponse:
    require_corpus(request, req.include_text)
    if STATE.retriever is None:
        raise HTTPException(503, "Retriever not loaded")
    k = req.top_k if req.top_k is not None else STATE.retriever.top_k
    def retrieve():
        if not STATE.encoder.accepts_query(req.query):
            raise HTTPException(422, "Too many query tokens")
        return STATE.retriever.retrieve_top_k(req.query, k=k)

    hits = await request.app.state.budget.run(request, retrieve)
    return SearchResponse(
        results=[SearchHit(chunk_id=h.chunk_id, text=h.text if req.include_text else None, score=h.score) for h in hits]
    )


def _build_rag_response(res: RAGResult, timings: dict[str, float], include_text=False) -> RAGResponse:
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
                text=txt if include_text else None,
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
            "Only excerpts included in the prompt are shown, ordered by dense retrieval score."
        ),
        "retrieved_count": len(res.retrieved_hits),
        "prompt_excerpt_count": len(chunks),
        "completed_from_excerpt": res.completed_from_excerpt,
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


@app.post("/rag", response_model=RAGResponse, response_model_exclude_none=True)
async def rag(req: RAGRequest, request: Request) -> RAGResponse:
    require_corpus(request, req.include_text)
    if STATE.rag is None:
        raise HTTPException(503, "RAG pipeline not loaded")
    def answer():
        if not STATE.encoder.accepts_query(req.query) or not STATE.summarizer.accepts(req.query):
            raise HTTPException(422, "Too many query tokens")
        return STATE.rag.run_instrumented(req.query, k=req.top_k)

    res, timings = await request.app.state.budget.run(request, answer)
    record_rag_timings(
        total_ms=timings["total_time_ms"],
        embedding_ms=timings["embedding_time_ms"],
        retrieval_ms=timings["retrieval_time_ms"],
        generation_ms=timings["generation_time_ms"],
    )
    return _build_rag_response(res, timings, req.include_text)

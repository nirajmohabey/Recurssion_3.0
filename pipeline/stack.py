"""Assemble encoder, FAISS retriever, summarizer, and RAG pipeline from config."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from embeddings.encoder import EmbeddingEncoder
from generation.rag_pipeline import RAGPipeline
from generation.summarizer import Summarizer
from retrieval.service import RetrievalService

from .data_loader import load_corpus
from .indexing import build_faiss_index, index_signature, load_persisted_index, persist_index, records_to_chunks
from .preprocess import preprocess_records


def build_stack(cfg: dict[str, Any], *, show_index_progress: bool = False) -> dict[str, Any]:
    data_path = cfg["data"]["input_path_resolved"]
    records = load_corpus(data_path)
    emb = cfg["embedding"]
    perf = cfg.get("performance") or {}
    encoder = EmbeddingEncoder(
        emb["model_name"],
        revision=emb.get("revision"),
        cache_dir=emb.get("cache_dir_resolved"),
        enable_cache=perf.get("enable_cache", True),
        batch_size=perf.get("encode_batch_size", emb.get("batch_size", 32)),
    )

    pp = cfg.get("preprocess") or {}
    records = preprocess_records(
        records,
        sentence_split=pp.get("sentence_split", False),
        max_chunk_chars=pp.get("max_chunk_chars", 2000),
        split_to_fit=encoder.split_to_fit,
    )
    texts, ids = records_to_chunks(records)

    ret = cfg["retrieval"]
    index_path = Path(ret["faiss_index_path_resolved"])
    meta_path = Path(ret["corpus_meta_path_resolved"])

    identity = encoder.identity()
    signature = index_signature(texts, ids, pp, identity)
    try:
        store = load_persisted_index(index_path, meta_path, signature)
        if store.ntotal != len(texts) or store.dim != identity["dimension"]:
            raise ValueError("Unexpected index shape")
    except (ValueError, OSError, RuntimeError):
        store = build_faiss_index(texts, ids, encoder, show_progress=show_index_progress)
        persist_index(store, signature, index_path, meta_path)

    retriever = RetrievalService(
        store,
        texts,
        ids,
        encoder,
        top_k=ret.get("top_k", 5),
    )

    gen = cfg["generation"]
    summarizer = Summarizer(
        gen["model_name"],
        max_new_tokens=gen.get("max_tokens", 128),
        temperature=float(gen.get("temperature", 0.0)),
    )
    rag = RAGPipeline(retriever, summarizer)

    return {
        "config": cfg,
        "encoder": encoder,
        "retriever": retriever,
        "summarizer": summarizer,
        "rag": rag,
    }

"""Process-wide request timing and throughput counters (single-process; best-effort under multi-worker)."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field


@dataclass
class _RagStats:
    count: int = 0
    total_ms: float = 0.0
    total_embed_ms: float = 0.0
    total_retr_ms: float = 0.0
    total_gen_ms: float = 0.0
    last: dict[str, float] = field(default_factory=dict)


_started = time.perf_counter()
_lock = threading.Lock()
_rag = _RagStats()


def record_rag_timings(
    *,
    total_ms: float,
    embedding_ms: float,
    retrieval_ms: float,
    generation_ms: float,
) -> None:
    with _lock:
        _rag.count += 1
        _rag.total_ms += total_ms
        _rag.total_embed_ms += embedding_ms
        _rag.total_retr_ms += retrieval_ms
        _rag.total_gen_ms += generation_ms
        _rag.last = {
            "total_time_ms": total_ms,
            "embedding_time_ms": embedding_ms,
            "retrieval_time_ms": retrieval_ms,
            "generation_time_ms": generation_ms,
        }


def metrics_snapshot() -> dict:
    """Rolling averages since process start; QPS uses wall time since startup."""
    elapsed = max(time.perf_counter() - _started, 1e-9)
    with _lock:
        n = _rag.count
        snap = {
            "uptime_seconds": round(elapsed, 3),
            "rag": {
                "request_count": n,
                "avg_total_latency_ms": round(_rag.total_ms / n, 3) if n else 0.0,
                "avg_embedding_time_ms": round(_rag.total_embed_ms / n, 3) if n else 0.0,
                "avg_retrieval_time_ms": round(_rag.total_retr_ms / n, 3) if n else 0.0,
                "avg_generation_time_ms": round(_rag.total_gen_ms / n, 3) if n else 0.0,
                "approx_queries_per_second_since_startup": round(n / elapsed, 6),
            },
            "last_rag_request": dict(_rag.last) if _rag.last else None,
        }
    return snap

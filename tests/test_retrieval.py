import numpy as np

from embeddings.encoder import EmbeddingEncoder
from retrieval.faiss_store import FaissVectorStore
from retrieval.service import RetrievalService


def test_faiss_search_top_k(tmp_path) -> None:
    cache = tmp_path / "ec"
    enc = EmbeddingEncoder(
        "sentence-transformers/all-MiniLM-L6-v2",
        cache_dir=cache,
        enable_cache=False,
        batch_size=16,
    )
    chunks = [
        "zebra stripes and savannah ecology",
        "quantum computing uses qubits",
        "baking bread needs flour and yeast",
    ]
    ids = ["0", "1", "2"]
    emb = enc.encode(chunks, normalize=True)
    store = FaissVectorStore(emb.shape[1])
    store.add(emb)
    svc = RetrievalService(store, chunks, ids, enc, top_k=2)
    hits = svc.retrieve_top_k("quantum qubits computing", k=2)
    assert len(hits) == 2
    assert all(h.score > 0 for h in hits)
    assert hits[0].chunk_id in ids
    assert "quantum" in hits[0].text.lower() or "quantum" in hits[1].text.lower()

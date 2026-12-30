"""Synthetic local fixtures. No model or corpus downloads."""

from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock
import time

from fastapi.testclient import TestClient
import numpy as np
import pytest

from api import main
from embeddings.encoder import EmbeddingEncoder
from generation.deadline import stop_requested
from generation.rag_pipeline import RAGPipeline
from generation.summarizer import GenerationError, Summarizer
from retrieval.service import RetrievalService


@pytest.fixture
def local(monkeypatch, tmp_path):
    model = Mock()
    model.tokenizer.encode.return_value = [1, 2]
    model.max_seq_length = 256
    model.encode.return_value = np.array([[1.0, 0]])
    monkeypatch.setattr("embeddings.encoder.SentenceTransformer", lambda name: model)
    encoder = EmbeddingEncoder("fixture", cache_dir=tmp_path / "cache")
    store = SimpleNamespace(ntotal=1, search=lambda q, k: ([[1.0]], [[0]]))
    retriever = RetrievalService(store, ["fixture passage"], ["c1"], encoder)
    summarizer = Mock()
    summarizer.summarize.return_value = "Summary"
    summarizer.generate_from_prompt.return_value = "Answer"
    stack = dict(config={}, encoder=encoder, retriever=retriever, summarizer=summarizer,
                 rag=RAGPipeline(retriever, summarizer))
    monkeypatch.setattr(main, "build_stack", lambda *args, **kwargs: stack)
    monkeypatch.setenv("RAG_CORPUS_TOKEN", "a" * 32)
    monkeypatch.setenv("RAG_CITATIONS_TOKEN", "b" * 32)
    with TestClient(main.app) as client:
        yield client, model, summarizer


def test_one_load(monkeypatch):
    tokenizer, model, encoder_model = Mock(), Mock(), Mock()
    monkeypatch.setattr("generation.summarizer.AutoTokenizer.from_pretrained", tokenizer)
    monkeypatch.setattr("generation.summarizer.AutoModelForSeq2SeqLM.from_pretrained", model)
    monkeypatch.setattr("embeddings.encoder.SentenceTransformer", encoder_model)
    def build(name):
        time.sleep(0.01)
        return Mock()
    encoder_model.side_effect = model.side_effect = build
    gen = Summarizer("local")
    encoder = EmbeddingEncoder("local")
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda _: (gen.load(), encoder.load()), range(8)))
    assert tokenizer.call_count == model.call_count == encoder_model.call_count == 1


def test_scoped_retrieval_and_no_query_cache(local, tmp_path):
    client, model, generator = local
    assert client.get("/health").status_code == 200
    generator.load.assert_called_once()
    assert client.post("/summarize", json={"text": "hello"}).json() == {"summary": "Summary"}
    for route in ["/search", "/rag"]:
        before = model.encode.call_count
        payload = {"query": "question"}
        assert client.post(route, json=payload).status_code == 401
        limited = {"Authorization": "Bearer " + "b" * 32}
        full = {"Authorization": "Bearer " + "a" * 32}
        assert client.post(route, json=dict(payload, include_text=True), headers=limited).status_code == 403
        assert model.encode.call_count == before
        response = client.post(route, json=payload, headers=limited)
        assert response.status_code == 200 and "fixture passage" not in response.text
        response = client.post(route, json=dict(payload, include_text=True), headers=full)
        assert response.status_code == 200 and "fixture passage" in response.text
    assert not (tmp_path / "cache").exists()


def test_input_budgets(local):
    client, model, generator = local
    assert client.post("/summarize", content=iter([b" " * 18000, b" " * 18000])).status_code == 413
    for text in ["x" * 8193, "token " * 513, " "]:
        assert client.post("/summarize", json={"text": text}).status_code == 422
    model.tokenizer.encode.return_value = [1] * 257
    for query in ["x" * 1025, "text", "word " * 201 + "a" * 30]:
        assert client.post("/search", json={"query": query}, headers={"Authorization": "Bearer " + "a" * 32}).status_code == 422
    generator.summarize.assert_not_called()
    model.encode.assert_not_called()


def test_model_failure_is_an_error_and_not_an_answer(local):
    client, _, generator = local
    generator.generate_from_prompt.side_effect = GenerationError("out of memory")
    generator.summarize.side_effect = GenerationError("out of memory")
    headers = {"Authorization": "Bearer " + "a" * 32}
    for route, body in [("/rag", {"query": "question"}), ("/summarize", {"text": "hello"})]:
        response = client.post(route, json=body, headers=headers)
        assert response.status_code == 503 and "memory" not in response.text


def test_generation_errors_are_raised():
    summarizer = Summarizer("local")
    summarizer._generate = Mock(side_effect=RuntimeError("bad"))
    for call in (summarizer.summarize, summarizer.generate_from_prompt):
        with pytest.raises(GenerationError):
            call("text")
    summarizer._generate = Mock(side_effect=TimeoutError)
    with pytest.raises(TimeoutError):
        summarizer.summarize("text")


def test_deadline_signals_worker_and_retains_capacity(local):
    client, _, generator = local
    main.app.state.budget.seconds = 0.02
    def slow(text):
        until = time.monotonic() + 1
        while not stop_requested() and time.monotonic() < until:
            time.sleep(0.002)
        time.sleep(0.1)
        return "complete"
    generator.summarize.side_effect = slow
    assert client.post("/summarize", json={"text": "one"}).status_code == 504
    assert client.post("/summarize", json={"text": "two"}).status_code == 429
    assert client.get("/health").status_code == 200

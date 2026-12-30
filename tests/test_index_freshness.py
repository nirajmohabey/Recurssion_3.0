import json
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from configs.loader import load_config
from embeddings.encoder import EmbeddingEncoder
from evaluation.runner import run_evaluation
from generation.rag_pipeline import RAGResult
from generation.summarizer import GenerationError
from pipeline.preprocess import preprocess_records
from pipeline.stack import build_stack
from retrieval.service import RetrievalHit


class LocalModel:
    calls = []

    def __init__(self, name, revision=None):
        self.name, self.revision = name, revision
        self.max_seq_length = 256
        self.tokenizer = SimpleNamespace(encode=lambda text, truncation: ["<s>", *text.split(), "</s>"])

    def get_sentence_embedding_dimension(self):
        return 2

    def encode(self, texts, **kwargs):
        self.calls.append((self.name, self.revision, texts))
        return np.array([[3, 0] if "apple" in t else [0, 4] for t in texts], dtype=np.float32)


@pytest.fixture
def config(tmp_path, monkeypatch):
    LocalModel.calls.clear()
    monkeypatch.setattr("embeddings.encoder.SentenceTransformer", LocalModel)
    cfg = load_config()
    cfg["embedding"].update(model_name="fixture", revision="v1", cache_dir_resolved=tmp_path / "vec")
    cfg["retrieval"].update(faiss_index_path_resolved=tmp_path / "index",
                            corpus_meta_path_resolved=tmp_path / "meta")
    cfg["data"]["input_path_resolved"] = tmp_path / "corpus.json"
    return cfg


def test_restart_respects_deletion_replacement_and_order(config, tmp_path):
    corpus = config["data"]["input_path_resolved"]

    def hits(rows):
        corpus.write_text(json.dumps([{"text": t, "chunk_id": i} for i, t in rows]))
        result = build_stack(config)["retriever"].retrieve_top_k("apple")
        return [(r.chunk_id, r.text) for r in result]

    first = [("a", "apple"), ("b", "berry")]
    assert hits(first) == first
    assert hits(first[::-1]) == first
    assert hits([first[1]]) == [first[1]]
    assert hits([("b", "updated")]) == [("b", "updated")]
    assert hits([("z", "updated")]) == [("z", "updated")]
    for target in ("meta", "index"):
        (tmp_path / target).write_bytes(b"corrupt")
        assert hits(first) == first
        assert hits(first) == first


def test_reuse_and_invalidation(config, tmp_path, monkeypatch):
    (tmp_path / "corpus.json").write_text('[{"text":"apple"}]')
    from pipeline import stack
    build = Mock(wraps=stack.build_faiss_index)
    monkeypatch.setattr(stack, "build_faiss_index", build)
    build_stack(config)
    build_stack(config)
    assert build.call_count == 1
    config["preprocess"]["max_chunk_chars"] = 99
    build_stack(config)
    assert build.call_count == 2
    config["embedding"]["revision"] = "v2"
    build_stack(config)
    config["embedding"]["model_name"] = "second"
    build_stack(config)
    assert build.call_count == 4
    assert [(name, rev) for name, rev, _ in LocalModel.calls] == [
        ("fixture", "v1"), ("fixture", "v2"), ("second", "v2")
    ]


def test_cache_separates_normalization_and_repairs_corruption(config, tmp_path):
    enc = EmbeddingEncoder("fixture", cache_dir=tmp_path)
    np.testing.assert_allclose(enc.encode(["apple"], normalize=False), [[3, 0]])
    np.testing.assert_allclose(enc.encode(["apple"]), [[1, 0]])
    for f in tmp_path.glob("*.npy"):
        f.write_bytes(b"truncated")
    np.testing.assert_allclose(enc.encode(["apple"]), [[1, 0]])
    assert len(LocalModel.calls) == 3


def test_long_text_is_preserved_and_duplicate_ids_rejected():
    rows = [{"chunk_id": "x", "text": "abcdefghijk"}]
    parts = preprocess_records(rows, max_chunk_chars=5)
    assert [p["text"] for p in parts] == ["abcde", "fghij", "k"]
    assert len({p["chunk_id"] for p in parts}) == 3
    with pytest.raises(ValueError, match="Duplicate"):
        preprocess_records(rows * 2)


def test_metrics_score_full_ranking_and_credit_prompt_only(config, tmp_path, monkeypatch):
    path = tmp_path / "eval.json"
    path.write_text('[{"query":"Which fruit?", "reference_answer":"apple", "relevant_chunk_ids":["b"]}]')
    config["evaluation"].update(eval_data_path_resolved=path, output_path_resolved=tmp_path/"result.json")
    config["retrieval"]["top_k"] = 2
    rag = Mock()
    rag.answer_without_context.return_value = "apple"
    rag.run.return_value = RAGResult(
        "apple", ["included"], [0.8], ["a"],
        [RetrievalHit("a", "included", 0.8), RetrievalHit("b", "omitted", 0.6)],
    )
    monkeypatch.setattr("evaluation.runner.load_config", lambda _: config)
    monkeypatch.setattr("evaluation.runner.build_stack", lambda *a, **kw: {"rag": rag, "retriever": retriever})
    retriever = SimpleNamespace(size=9)
    result = run_evaluation()
    item = result["items"][0]
    assert item["retrieved_chunk_ids"] == ["a", "b"]
    assert item["citations"] == [{"chunk_id": "a", "score": 0.8}]
    assert item["retrieval_mean_score"] == pytest.approx(0.7)
    assert result["retrieval_quality"]["mean_recall_at_k"] == {"1": 0, "2": 1}
    assert item["mean_reciprocal_rank"] == 0.5
    # Two of two passages is always full recall.
    retriever.size = 2
    assert run_evaluation()["retrieval_quality"]["mean_recall_at_k"] == {"1": 0}
    # A broken model stops the run instead of being scored.
    rag.run.side_effect = GenerationError("no model")
    with pytest.raises(GenerationError):
        run_evaluation()


def test_every_word_of_a_long_passage_is_searchable(config, tmp_path):
    words = [f"w{i}" for i in range(600)]
    rows = [{"chunk_id": "long", "text": " ".join(words[:599] + ["apple"])}, {"chunk_id": "short", "text": "berry"}]
    (tmp_path / "corpus.json").write_text(json.dumps(rows))
    config["preprocess"]["max_chunk_chars"] = None
    retriever = build_stack(config)["retriever"]
    chunks = LocalModel.calls[0][2]
    assert [len(c.split()) for c in chunks] == [254, 254, 92, 1]
    assert " ".join(chunks[:3]) == rows[0]["text"]
    assert retriever.retrieve_top_k("apple", k=1)[0].chunk_id == "long-2"


def test_bundled_questions_point_at_bundled_passages():
    from pipeline.data_loader import load_corpus

    cfg = load_config()
    ids = {row["chunk_id"] for row in load_corpus(cfg["data"]["input_path_resolved"])}
    questions = json.loads(open(cfg["evaluation"]["eval_data_path_resolved"], encoding="utf-8").read())
    assert len(questions) >= 30 and len(ids) >= 5 * cfg["retrieval"]["top_k"]
    assert all(set(q["relevant_chunk_ids"]) <= ids and q["relevant_chunk_ids"] for q in questions)

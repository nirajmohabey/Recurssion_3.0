from unittest.mock import Mock

import pytest

from configs.loader import load_config
from generation.rag_pipeline import RAGPipeline
from generation.summarizer import Summarizer
from pipeline.stack import build_stack
from retrieval.service import RetrievalHit


def _local_rag(hits, budget=3000):
    retriever = Mock()
    retriever.retrieve_top_k_timed.return_value = hits, 1.0, 2.0
    generator = Mock(spec=Summarizer)
    generator.accepts.return_value = True
    generator.generate_from_prompt.return_value = "Answer"
    return RAGPipeline(retriever, generator, max_context_chars=budget), generator


def test_prompt_credits_only_exact_excerpts_under_default_budget():
    hits = [
        RetrievalHit("first", "a" * 2000, 0.9),
        RetrievalHit("second", "b" * 2000, 0.8),
        RetrievalHit("third", "never visible", 0.7),
    ]
    rag, generator = _local_rag(hits)
    result, timings = rag.run_instrumented(" Question? ", k=3)
    prompt = generator.generate_from_prompt.call_args.args[0]
    context = prompt.split("Context:\n")[1].split("\n\nQuestion:")[0]
    prefix = f"Passage 1 (id=first): {hits[0].text}\nPassage 2 (id=second): "
    excerpt = "b" * (3000 - len(prefix))
    assert context == prefix + excerpt
    assert prompt.endswith("Question: Question?\nAnswer:")
    assert result.used_context == [hits[0].text, excerpt]
    assert result.chunk_ids == ["first", "second"]
    assert result.scores == [0.9, 0.8]
    assert result.retrieved_hits == hits
    assert hits[1].text == "b" * 2000
    assert timings["retrieval_time_ms"] == 2.0


@pytest.mark.parametrize("spare", [0, 1, len("\nPassage 2 (id=b): ")])
def test_prompt_excludes_dangling_headers(spare):
    hits = [RetrievalHit("a", "one", 0.9), RetrievalHit("b", "two", 0.8)]
    rag, generator = _local_rag(hits, len("Passage 1 (id=a): one") + spare)
    result = rag.run("Question?")
    prompt = generator.generate_from_prompt.call_args.args[0]
    assert "one\n\nQuestion:" in prompt
    assert result.chunk_ids == ["a"]
    assert result.used_context == ["one"]
    assert result.scores == [0.9]


@pytest.mark.parametrize(
    ("hits", "budget"),
    [
        ([], 3000),
        ([RetrievalHit("a", "text", 0.8)], 0),
        ([RetrievalHit("a", "text", 0.8)], len("Passage 1 (id=a): ")),
        ([RetrievalHit("a", "  \n", 0.8)], 3000),
    ],
)
def test_prompt_fallback_has_no_passage_credits(hits, budget):
    rag, generator = _local_rag(hits, budget)
    result = rag.run("Question?")
    prompt = generator.generate_from_prompt.call_args.args[0]
    assert "No document context is available" in prompt
    assert "Passage" not in prompt
    assert result.used_context == result.chunk_ids == result.scores == []
    assert result.retrieved_hits == hits


def test_prompt_respects_model_budget_including_instructions_and_question():
    hits = [RetrievalHit("a", "alpha and beta", 0.75)]
    rag, generator = _local_rag(hits)
    generator.accepts.side_effect = lambda prompt: "alpha " not in prompt
    result = rag.run("Question?")
    prompt = generator.generate_from_prompt.call_args.args[0]
    assert "alpha\n\nQuestion: Question?\nAnswer:" in prompt
    assert result.used_context == ["alpha"]
    assert result.chunk_ids == ["a"]
    assert result.scores == [0.75]


def test_prompt_rejects_silent_truncation_of_question():
    rag, generator = _local_rag([RetrievalHit("a", "alpha", 0.75)])
    generator.accepts.return_value = False
    result = rag.run("Question?")
    generator.generate_from_prompt.assert_not_called()
    assert result.answer == "I cannot find that in the provided context."
    assert result.used_context == result.chunk_ids == result.scores == []


@pytest.mark.parametrize("passages,expected", [
    (["Birds fly south. Fish swim."], "Birds fly south."),
    (["Birds fly south"], "Birds fly"),
    (["Birds fly south.", "Birds fly north."], "Birds fly"),
])
def test_only_complete_unambiguous_opening_fragments(passages, expected):
    rag, generator = _local_rag([RetrievalHit(str(i), text, 1.0) for i, text in enumerate(passages)])
    generator.generate_from_prompt.return_value = "Birds fly"
    result = rag.run("Where?")
    assert result.answer == expected
    assert result.completed_from_excerpt == (expected != "Birds fly")


def test_summarizer_non_empty() -> None:
    s = Summarizer("google/flan-t5-small", max_new_tokens=48, temperature=0.0)
    body = (
        "Paris is the capital of France. The Louvre is a famous museum. "
        "Visitors enjoy croissants and walks along the Seine."
    )
    out = s.summarize(body)
    assert isinstance(out, str)
    assert len(out.strip()) > 0


def test_rag_pipeline_non_empty() -> None:
    cfg = load_config()
    stack = build_stack(cfg, show_index_progress=False)
    rag: RAGPipeline = stack["rag"]
    res = rag.run("What is RAG used for?", k=2)
    assert res.answer.strip() != ""
    assert len(res.used_context) >= 1

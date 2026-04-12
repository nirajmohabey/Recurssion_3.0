from generation.rag_pipeline import RAGPipeline
from generation.summarizer import Summarizer
from pipeline.stack import build_stack

from configs.loader import load_config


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

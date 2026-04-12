from evaluation.analysis import analyze_answer_paths, context_utilization_score, token_jaccard


def test_token_jaccard() -> None:
    assert token_jaccard("hello world", "world hello") == 1.0
    assert token_jaccard("a b", "c d") == 0.0


def test_context_utilization() -> None:
    ctx = "the quick brown fox jumps"
    ans = "the fox jumps high"
    s = context_utilization_score(ctx, ans)
    assert 0.0 < s <= 1.0


def test_analyze_answer_paths() -> None:
    out = analyze_answer_paths(
        query="what is RAG",
        reference_answer="grounding",
        no_context_answer="RAG helps grounding",
        rag_answer="retrieval augmented generation grounds the model",
        retrieved_contexts=["RAG uses retrieval.", "More context here."],
    )
    assert "no_context" in out and "rag" in out
    assert out["rag"]["context_utilization_score"] >= 0.0

from evaluation.metrics import mean_reciprocal_rank, recall_at_k


def test_recall_at_k_hit() -> None:
    rel = {"a", "b"}
    retrieved = ["x", "a", "y"]
    assert recall_at_k(rel, retrieved, k=2) == 0.5
    assert recall_at_k(rel, ['a', 'a', 'b'], k=2) == 0.5
    assert recall_at_k(rel, ['a', 'a', 'b'], k=3) == 1.0
    assert recall_at_k(rel, retrieved, k=1) == 0.0


def test_recall_at_k_miss() -> None:
    assert recall_at_k({"z"}, ["a", "b"], k=5) == 0.0


def test_mrr_first_rank() -> None:
    assert mean_reciprocal_rank({"b"}, ["b", "a"]) == 1.0


def test_mrr_second_rank() -> None:
    assert mean_reciprocal_rank({"b"}, ["a", "b"]) == 0.5


def test_mrr_none() -> None:
    assert mean_reciprocal_rank({"z"}, ["a", "b"]) == 0.0

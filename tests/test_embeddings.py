import numpy as np

from embeddings.encoder import EmbeddingEncoder


def test_encode_batch_normalized(tmp_path) -> None:
    cache = tmp_path / "emb_cache"
    enc = EmbeddingEncoder(
        "sentence-transformers/all-MiniLM-L6-v2",
        cache_dir=cache,
        enable_cache=True,
        batch_size=8,
    )
    texts = ["short doc a", "another document about science"]
    mat = enc.encode(texts, normalize=True)
    assert mat.shape == (2, 384)
    norms = np.linalg.norm(mat, axis=1)
    np.testing.assert_allclose(norms, 1.0, atol=1e-4)


def test_cache_skips_recompute(tmp_path) -> None:
    cache = tmp_path / "emb_cache2"
    enc = EmbeddingEncoder(
        "sentence-transformers/all-MiniLM-L6-v2",
        cache_dir=cache,
        enable_cache=True,
        batch_size=8,
    )
    t = ["stable text for hashing"]
    a = enc.encode(t, normalize=True)
    b = enc.encode(t, normalize=True)
    np.testing.assert_array_almost_equal(a, b)

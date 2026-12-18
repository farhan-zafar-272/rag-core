"""Tests for embeddings (uses a fake model, no download)."""

import numpy as np
import pytest

from rag_core import embeddings


class FakeModel:
    """Returns a vector [length of text, 1.0] for each text."""

    def encode(self, texts: list[str]) -> np.ndarray:
        return np.array([[float(len(text)), 1.0] for text in texts])


def test_embed_texts_returns_one_vector_per_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(embeddings, "get_model", lambda: FakeModel())

    assert embeddings.embed_texts(["abc", "de"]) == [[3.0, 1.0], [2.0, 1.0]]


def test_cosine_similarity_of_same_vector_is_one() -> None:
    assert embeddings.cosine_similarity([1.0, 2.0], [1.0, 2.0]) == pytest.approx(1.0)


def test_cosine_similarity_of_zero_vector_is_rejected() -> None:
    with pytest.raises(ValueError, match="zero"):
        embeddings.cosine_similarity([0.0, 0.0], [1.0, 2.0])
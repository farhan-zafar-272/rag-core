"""Tests for the in-memory vector index (fake embeddings, no download)."""

import pytest

from rag_core import search
from rag_core.documents import Chunk


def fake_embed(texts: list[str]) -> list[list[float]]:
    """Give texts about money the vector [1, 0], others [0, 1]."""
    return [[1.0, 0.0] if "refund" in text.lower() else [0.0, 1.0] for text in texts]


def make_chunks() -> list[Chunk]:
    return [
        Chunk(text="Refunds take 5 days.", source="policy.pdf", index=0, page_number=1),
        Chunk(text="We sell pizza.", source="menu.pdf", index=1, page_number=1),
    ]


def test_search_returns_most_similar_chunk_first(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(search, "embed_texts", fake_embed)
    index = search.VectorIndex(make_chunks())

    hits = index.search("refund time", top_k=1)

    assert len(hits) == 1
    assert hits[0].chunk.text == "Refunds take 5 days."
def test_empty_question_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(search, "embed_texts", fake_embed)
    index = search.VectorIndex(make_chunks())

    with pytest.raises(ValueError, match="question"):
        index.search("   ")
    

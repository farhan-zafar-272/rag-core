"""Tests for document chunking."""

import pytest

from rag_core.documents import Chunk, chunk_pages, chunk_text
from rag_core.pdf_reader import PageText


def test_splits_text_into_chunks() -> None:
    chunks = chunk_text("abcdef", source="demo.txt", size=4)

    assert [chunk.text for chunk in chunks] == ["abcd", "ef"]
    assert [chunk.index for chunk in chunks] == [0, 1]


def test_empty_text_gives_no_chunks() -> None:
    assert chunk_text("", source="demo.txt") == []


def test_chunk_is_immutable() -> None:
    chunk = Chunk(text="hello", source="demo.txt", index=0)

    with pytest.raises(AttributeError):
        chunk.text = "changed"


def test_invalid_size_is_rejected() -> None:
    with pytest.raises(ValueError):
        chunk_text("abc", source="demo.txt", size=0)


def test_chunk_pages_keeps_page_numbers() -> None:
    pages = [
        PageText(page_number=1, text="abcdef"),
        PageText(page_number=2, text="gh"),
    ]

    chunks = chunk_pages(pages, source="doc.pdf", size=4)

    assert [chunk.text for chunk in chunks] == ["abcd", "ef", "gh"]
    assert [chunk.page_number for chunk in chunks] == [1, 1, 2]
    assert [chunk.index for chunk in chunks] == [0, 1, 2]
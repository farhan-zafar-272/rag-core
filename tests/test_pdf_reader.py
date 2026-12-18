"""Tests for PDF reading (uses a generated PDF, no real documents)."""

from pathlib import Path

import pytest
from pypdf import PdfWriter

from rag_core.pdf_reader import read_pdf_pages


def test_missing_file_raises_file_not_found(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="PDF not found"):
        read_pdf_pages(tmp_path / "missing.pdf")


def test_blank_pdf_gives_one_empty_page(tmp_path: Path) -> None:
    pdf_path = tmp_path / "blank.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    with pdf_path.open("wb") as file:
        writer.write(file)

    pages = read_pdf_pages(pdf_path)

    assert len(pages) == 1
    assert pages[0].page_number == 1
    assert pages[0].text == ""
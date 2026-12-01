import tiktoken

from app.rag.chunker import split_pages
from app.core.config import settings


def test_split_pages_preserves_page_number_and_content():
    text = "The maximum discount is 20%. " * 300
    chunks = split_pages([{"page_number": 3, "text": text}])

    assert len(chunks) > 1
    assert all(chunk["page_number"] == 3 for chunk in chunks)
    assert all(chunk["chunk_text"].strip() for chunk in chunks)

    encoding = tiktoken.get_encoding("cl100k_base")
    assert all(
        len(encoding.encode(chunk["chunk_text"])) <= settings.chunk_size
        for chunk in chunks
    )


def test_split_pages_keeps_pages_separate():
    pages = [
        {"page_number": 1, "text": "First page content. " * 100},
        {"page_number": 2, "text": "Second page content. " * 100},
    ]
    chunks = split_pages(pages)

    assert chunks
    assert {chunk["page_number"] for chunk in chunks} == {1, 2}

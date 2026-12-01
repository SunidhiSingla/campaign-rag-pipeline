from langchain_text_splitters import RecursiveCharacterTextSplitter
from app.core.config import settings


def split_pages(pages: list[dict]) -> list[dict]:
    """Split each extracted page into token-counted chunks.

    `cl100k_base` is a practical tokenizer approximation. It is not Google's
    exact Gemini tokenizer, so chunk sizes are approximate Gemini-token counts.
    Pages are split independently to preserve their original page numbers.
    """
    splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        encoding_name="cl100k_base",
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
        add_start_index=True,
    )

    chunks: list[dict] = []
    index = 0
    for page in pages:
        page_text = page.get("text", "")
        if not page_text or not page_text.strip():
            continue

        for item in splitter.create_documents([page_text]):
            text = item.page_content.strip()
            if text:
                chunks.append({
                    "chunk_index": index,
                    "chunk_text": text,
                    "page_number": page["page_number"],
                    "start_index": item.metadata.get("start_index"),
                })
                index += 1

    return chunks

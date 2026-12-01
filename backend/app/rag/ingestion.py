from uuid import UUID
from sqlalchemy import select, delete
from sqlalchemy.ext.asyncio import AsyncSession
from app.db.models import Document, DocumentChunk, DocumentStatus
from app.core.config import settings
from app.services.storage import storage
from app.rag.parser import extract_pages
from app.rag.chunker import split_pages
from app.rag.embeddings import GeminiEmbeddingService


async def ingest_document(db: AsyncSession, document_id: UUID) -> None:
    result = await db.execute(select(Document).where(Document.id == document_id))
    document = result.scalar_one_or_none()
    if document is None:
        return
    try:
        document.status = DocumentStatus.processing
        document.error_message = None
        await db.commit()

        raw = await storage.read(document.storage_key)
        pages = extract_pages(document.file_name, raw)
        chunks = split_pages(pages)
        if not chunks:
            raise ValueError("No readable text found. If this is a scanned PDF, OCR is required.")

        embedder = GeminiEmbeddingService()
        vectors = await embedder.embed_documents([chunk["chunk_text"] for chunk in chunks])
        if len(vectors) != len(chunks):
            raise RuntimeError("Embedding response count did not match chunk count")

        await db.execute(delete(DocumentChunk).where(DocumentChunk.document_id == document.id))
        for chunk, vector in zip(chunks, vectors):
            if len(vector) != settings.embedding_dimensions:
                raise RuntimeError(f"Embedding dimension mismatch: expected {settings.embedding_dimensions}, got {len(vector)}")
            db.add(DocumentChunk(
                document_id=document.id,
                organization_id=document.organization_id,
                chunk_index=chunk["chunk_index"],
                chunk_text=chunk["chunk_text"],
                page_number=chunk["page_number"],
                metadata_json={"start_index": chunk["start_index"], "document_type": document.document_type, "version": document.version},
                embedding=vector,
            ))
        document.status = DocumentStatus.processed
        await db.commit()
    except Exception as exc:
        await db.rollback()
        refreshed = await db.get(Document, document_id)
        if refreshed:
            refreshed.status = DocumentStatus.failed
            refreshed.error_message = str(exc)[:2000]
            await db.commit()
        raise

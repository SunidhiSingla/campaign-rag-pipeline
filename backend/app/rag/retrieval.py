from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from app.core.config import settings
from app.db.models import DocumentChunk, Document, DocumentStatus
from app.rag.embeddings import GeminiEmbeddingService


async def retrieve_chunks(
    db: AsyncSession,
    organization_id: str,
    query: str,
    top_k: int | None = None,
    document_type: str | None = None,
) -> list[dict]:
    embedder = GeminiEmbeddingService()
    query_vector = await embedder.embed_query(query)
    distance = DocumentChunk.embedding.cosine_distance(query_vector)
    statement = (
        select(DocumentChunk, Document, distance.label("distance"))
        .join(Document, Document.id == DocumentChunk.document_id)
        .where(
            DocumentChunk.organization_id == organization_id,
            Document.organization_id == organization_id,
            Document.status == DocumentStatus.processed,
        )
        .order_by(distance)
        .limit(top_k or settings.retrieval_top_k)
    )
    if document_type:
        statement = statement.where(Document.document_type == document_type)
    rows = (await db.execute(statement)).all()
    return [
        {
            "chunk_id": str(chunk.id),
            "document_id": str(document.id),
            "document_name": document.file_name,
            "document_type": document.document_type,
            "page_number": chunk.page_number,
            "chunk_text": chunk.chunk_text,
            "similarity_score": round(1 - float(distance_value), 4),
        }
        for chunk, document, distance_value in rows
    ]

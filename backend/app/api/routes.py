from pathlib import Path
from uuid import UUID
from fastapi import APIRouter, Depends, File, Form, Header, HTTPException, UploadFile, BackgroundTasks
from pydantic import BaseModel, Field
from sqlalchemy import select, func
from sqlalchemy.ext.asyncio import AsyncSession
from app.core.config import settings
from app.db.database import get_db, SessionLocal
from app.db.models import Document, DocumentChunk, DocumentStatus
from app.services.storage import storage
from app.rag.ingestion import ingest_document
from app.rag.retrieval import retrieve_chunks
from app.rag.generation import generate_grounded_answer

router = APIRouter()
ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt"}


async def run_ingestion(document_id: UUID):
    # Local starter only: FastAPI BackgroundTasks are not a durable queue.
    async with SessionLocal() as db:
        await ingest_document(db, document_id)


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=3000)
    document_type: str | None = None
    top_k: int = Field(default=5, ge=1, le=20)


@router.post("/documents/upload", status_code=202)
async def upload_document(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    document_type: str = Form(default="general"),
    organization_id: str = Header(..., alias="X-Organization-ID"),
    db: AsyncSession = Depends(get_db),
):
    extension = Path(file.filename or "").suffix.lower()
    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(415, "Only PDF, DOCX and TXT files are supported")
    content = await file.read()
    if not content:
        raise HTTPException(400, "Uploaded file is empty")
    if len(content) > settings.max_upload_mb * 1024 * 1024:
        raise HTTPException(413, f"File exceeds {settings.max_upload_mb} MB limit")

    storage_key = await storage.save(organization_id, file.filename or "upload", content)
    document = Document(
        organization_id=organization_id,
        file_name=Path(file.filename or "upload").name,
        storage_key=storage_key,
        content_type=file.content_type or "application/octet-stream",
        document_type=document_type,
        status=DocumentStatus.uploaded,
    )
    db.add(document)
    await db.commit()
    await db.refresh(document)
    background_tasks.add_task(run_ingestion, document.id)
    return {"document_id": str(document.id), "file_name": document.file_name, "status": document.status.value}


@router.get("/documents/{document_id}")
async def get_document(
    document_id: UUID,
    organization_id: str = Header(..., alias="X-Organization-ID"),
    db: AsyncSession = Depends(get_db),
):
    document = (await db.execute(select(Document).where(
        Document.id == document_id, Document.organization_id == organization_id
    ))).scalar_one_or_none()
    if not document:
        raise HTTPException(404, "Document not found")
    chunk_count = await db.scalar(select(func.count()).select_from(DocumentChunk).where(DocumentChunk.document_id == document.id))
    return {
        "document_id": str(document.id), "file_name": document.file_name,
        "document_type": document.document_type, "status": document.status.value,
        "chunk_count": chunk_count or 0, "error": document.error_message,
    }


@router.post("/rag/retrieve")
async def retrieve(
    request: AskRequest,
    organization_id: str = Header(..., alias="X-Organization-ID"),
    db: AsyncSession = Depends(get_db),
):
    try:
        results = await retrieve_chunks(db, organization_id, request.question, request.top_k, request.document_type)
        return {"query": request.question, "results": results}
    except Exception as exc:
        raise HTTPException(502, f"Retrieval failed: {str(exc)}") from exc


@router.post("/rag/ask")
async def ask(
    request: AskRequest,
    organization_id: str = Header(..., alias="X-Organization-ID"),
    db: AsyncSession = Depends(get_db),
):
    try:
        chunks = await retrieve_chunks(db, organization_id, request.question, request.top_k, request.document_type)
        answer = await generate_grounded_answer(request.question, chunks)
        sources = [{k: item[k] for k in ("document_id", "document_name", "page_number", "similarity_score")} for item in chunks]
        return {"question": request.question, "answer": answer, "sources": sources}
    except Exception as exc:
        raise HTTPException(502, f"RAG request failed: {str(exc)}") from exc

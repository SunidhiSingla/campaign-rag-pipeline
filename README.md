# Campaign Intelligence Copilot — RAG backend starter

A modular FastAPI RAG backend for campaign policies, brand guidelines, approved templates and product information.

## Stack
- FastAPI + SQLAlchemy async
- PostgreSQL + pgvector
- Google Gemini Embedding 2 (`gemini-embedding-2`), 768 dimensions
- Gemini generation model configurable through environment
- PyMuPDF, python-docx, LangChain text splitters
- Local filesystem storage adapter (replace with S3 for deployment)

## 1. Prerequisites
- Python 3.11+
- Docker Desktop
- A Gemini API key

## 2. Start PostgreSQL
From the `backend` directory:

```bash
docker compose up -d
```

## 3. Configure Python

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env   # Windows
# cp .env.example .env   # macOS/Linux
```

Edit `.env` and set `GEMINI_API_KEY`. Keep the key private; never commit `.env`.

## 4. Run the API

```bash
uvicorn app.main:app --reload
```

Open http://localhost:8000/docs for Swagger UI.

## 5. Upload a sample policy

Use Swagger UI or curl:

```bash
curl -X POST "http://localhost:8000/api/v1/documents/upload" \
  -H "X-Organization-ID: demo-org" \
  -F "document_type=campaign_policy" \
  -F "file=@../sample_docs/discount_policy.txt"
```

The endpoint returns a `document_id`. Poll its status:

```bash
curl "http://localhost:8000/api/v1/documents/YOUR_DOCUMENT_ID" \
  -H "X-Organization-ID: demo-org"
```

Wait until status is `processed` and `chunk_count` is greater than zero.

## 6. Ask a RAG question

```bash
curl -X POST "http://localhost:8000/api/v1/rag/ask" \
  -H "Content-Type: application/json" \
  -H "X-Organization-ID: demo-org" \
  -d '{"question":"What is the maximum discount allowed?","document_type":"campaign_policy","top_k":5}'
```

For retrieval without LLM generation, use `POST /api/v1/rag/retrieve` with the same JSON body.

## API endpoints
- `GET /health`
- `POST /api/v1/documents/upload`
- `GET /api/v1/documents/{document_id}`
- `POST /api/v1/rag/retrieve`
- `POST /api/v1/rag/ask`

## Important engineering notes

This is a runnable local-development foundation, not a finished production deployment:

1. `X-Organization-ID` is a development stand-in. Replace it with an authenticated tenant identity from JWT/OIDC middleware. Never trust a tenant ID supplied by an unauthenticated client.
2. FastAPI `BackgroundTasks` is used to keep the first iteration simple. It is not a durable queue. Before production, move ingestion to Celery/RQ or a managed queue such as AWS SQS, with retries, dead-letter handling and idempotency.
3. Local file storage is used behind a storage adapter. Replace it with private S3 buckets, encryption, malware scanning and short-lived presigned URLs.
4. Use Alembic migrations rather than `create_all` for deployed environments.
5. Add OCR for scanned PDFs, document deletion/version lifecycle, quotas, rate limiting, audit logs and observability.
6. Validate embedding dimensions and keep the embedding model/configuration consistent. Changing embedding models requires re-embedding stored chunks.
7. Similarity scores are approximate relevance signals, not calibrated confidence probabilities. Tune chunking and retrieval using a labelled evaluation set.
8. The initial retrieval is vector-only. Add PostgreSQL full-text hybrid retrieval and a reranker after establishing a baseline.

## Project layout

```text
backend/
  app/
    api/routes.py
    core/config.py
    db/database.py
    db/models.py
    rag/parser.py
    rag/chunker.py
    rag/embeddings.py
    rag/ingestion.py
    rag/retrieval.py
    rag/generation.py
    services/storage.py
    main.py
  db/init.sql
  tests/test_chunker.py
  docker-compose.yml
  requirements.txt
```

### LangChain integration update

The RAG pipeline uses LangChain's `RecursiveCharacterTextSplitter` with `tiktoken`'s
`cl100k_base` encoding for approximate token-counted chunks (default: 600 chunk size,
100 overlap). This is an approximation, not Google's exact Gemini tokenizer. The
Gemini embedding adapter uses `GoogleGenerativeAIEmbeddings` from
`langchain-google-genai` and preserves the existing embedding model and configured
output dimensions.

After changing chunking or embedding configuration, reprocess existing documents
so their stored chunks and vectors match the new ingestion pipeline.

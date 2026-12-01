from langchain_google_genai import GoogleGenerativeAIEmbeddings
from app.core.config import settings


class GeminiEmbeddingService:
    """LangChain adapter for Gemini embeddings.

    The public async methods are kept the same so ingestion.py and
    retrieval.py do not need to change.
    """

    def __init__(self):
        if not settings.gemini_api_key:
            raise RuntimeError("GEMINI_API_KEY is not configured")

        self.embeddings = GoogleGenerativeAIEmbeddings(
            model=settings.gemini_embedding_model,
            google_api_key=settings.gemini_api_key,
            output_dimensionality=settings.embedding_dimensions,
        )

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        # Keep batches modest to limit request size and simplify error handling.
        output: list[list[float]] = []
        for start in range(0, len(texts), 32):
            batch = texts[start:start + 32]
            vectors = await self.embeddings.aembed_documents(batch)
            output.extend(vectors)
        return output

    async def embed_query(self, text: str) -> list[float]:
        return await self.embeddings.aembed_query(text)

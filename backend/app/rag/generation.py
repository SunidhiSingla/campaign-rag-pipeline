from google import genai
from google.genai import types
from app.core.config import settings


async def generate_grounded_answer(question: str, retrieved_chunks: list[dict]) -> str:
    if not settings.gemini_api_key:
        raise RuntimeError("GEMINI_API_KEY is not configured")
    if not retrieved_chunks:
        return "I couldn't find relevant information in the available campaign documents. Please upload or select an approved policy or guideline document."

    context = "\n\n".join(
        f"[Source: {item['document_name']}, page {item['page_number']}]\n{item['chunk_text']}"
        for item in retrieved_chunks
    )
    prompt = f"""You are the Campaign Intelligence Copilot's policy-grounded assistant.
Answer using only the supplied context. Do not invent policy details.
If the context does not answer the question, clearly say that the documents do not contain the answer.
Cite supporting sources using the source name and page number shown in the context.

CONTEXT:
{context}

USER QUESTION:
{question}
"""
    client = genai.Client(api_key=settings.gemini_api_key)
    response = await client.aio.models.generate_content(
        model=settings.gemini_generation_model,
        contents=prompt,
        config=types.GenerateContentConfig(temperature=0.2, max_output_tokens=700),
    )
    return response.text or "The model returned an empty response."

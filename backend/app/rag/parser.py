from io import BytesIO
from pathlib import Path
import fitz
from docx import Document as DocxDocument


class UnsupportedDocumentError(ValueError):
    pass


def extract_pages(filename: str, content: bytes) -> list[dict]:
    suffix = Path(filename).suffix.lower()
    if suffix == ".pdf":
        pdf = fitz.open(stream=content, filetype="pdf")
        pages = [{"page_number": i + 1, "text": page.get_text("text").strip()} for i, page in enumerate(pdf)]
    elif suffix == ".docx":
        doc = DocxDocument(BytesIO(content))
        text = "\n".join(p.text for p in doc.paragraphs if p.text.strip())
        pages = [{"page_number": 1, "text": text.strip()}]
    elif suffix == ".txt":
        pages = [{"page_number": 1, "text": content.decode("utf-8", errors="replace").strip()}]
    else:
        raise UnsupportedDocumentError("Supported formats are PDF, DOCX and TXT")
    return [page for page in pages if page["text"]]

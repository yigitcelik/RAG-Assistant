from dataclasses import dataclass
from io import BytesIO

from pypdf import PdfReader

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200


@dataclass
class Chunk:
    text: str
    page: int
    source: str


def normalize(text: str) -> str:
    return " ".join(text.split())


def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    text = normalize(text)
    if not text:
        return []
    if size <= overlap:
        raise ValueError("overlap must be smaller than size")

    chunks = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + size, n)
        if end < n:
            cut = text.rfind(" ", start, end)
            if cut > start:
                end = cut
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= n:
            break
        start = max(end - overlap, start + 1)
    return chunks


def load_pdf_bytes(pdf_bytes: bytes, source: str) -> list[Chunk]:
    reader = PdfReader(BytesIO(pdf_bytes))
    chunks: list[Chunk] = []
    for page_no, page in enumerate(reader.pages, start=1):
        for piece in chunk_text(page.extract_text() or ""):
            chunks.append(Chunk(text=piece, page=page_no, source=source))
    return chunks

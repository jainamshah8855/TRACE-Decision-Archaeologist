"""Document extraction and chunking for TRACE."""
from pathlib import Path
from datetime import datetime
import re

SUPPORTED = {".pdf", ".docx", ".txt", ".md"}

def extract_text(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        from pypdf import PdfReader
        reader = PdfReader(str(path))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    if suffix == ".docx":
        from docx import Document
        doc = Document(str(path))
        return "\n".join(p.text for p in doc.paragraphs)
    return path.read_text(encoding="utf-8", errors="ignore")

def find_date(text: str, fallback: datetime) -> str:
    patterns = [
        r"\b(20\d{2}[-/](?:0?[1-9]|1[0-2])[-/](?:0?[1-9]|[12]\d|3[01]))\b",
        r"\b((?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\s+\d{1,2},?\s+20\d{2})\b",
    ]
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.I)
        if match:
            return match.group(1)
    return fallback.strftime("%Y-%m-%d")

def chunk_text(text: str, chunk_size: int = 900, overlap: int = 140):
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    chunks, start = [], 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            boundary = text.rfind(". ", start, end)
            if boundary > start + chunk_size // 2:
                end = boundary + 1
        chunks.append(text[start:end].strip())
        if end == len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks

def load_documents(paths):
    records = []
    for path in paths:
        path = Path(path)
        if path.suffix.lower() not in SUPPORTED:
            continue
        try:
            text = extract_text(path)
        except Exception as exc:
            records.append({"error": f"{path.name}: {exc}"})
            continue
        date_hint = find_date(text, datetime.fromtimestamp(path.stat().st_mtime))
        for i, chunk in enumerate(chunk_text(text)):
            records.append({
                "text": chunk,
                "source": path.name,
                "chunk": i,
                "date_hint": date_hint,
            })
    return records

import re
from pathlib import Path
from pypdf import PdfReader


def load_document(file_path):
    """Load text from a TXT or PDF file."""

    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError("File does not exist.")

    extension = file_path.suffix.lower()

    if extension == ".txt":
        text = file_path.read_text(encoding="utf-8")

    elif extension == ".pdf":
        reader = PdfReader(str(file_path))

        pages = []

        for page in reader.pages:
            page_text = page.extract_text()

            if page_text:
                pages.append(page_text)

        text = "\n".join(pages)

    else:
        raise ValueError("Only TXT and PDF files are supported.")

    if not text.strip():
        raise ValueError("The document contains no extractable text.")

    return text


def split_into_chunks(text, chunk_size=180, overlap=40):
    """Split text into overlapping word-based chunks."""

    words = text.split()

    if not words:
        return []

    chunks = []
    start = 0

    while start < len(words):
        end = start + chunk_size

        chunk = " ".join(words[start:end])

        if chunk.strip():
            chunks.append(chunk)

        if end >= len(words):
            break

        start = end - overlap

    return chunks


def tokenize(text):
    """Convert text into lowercase word tokens."""

    return re.findall(r"\b\w+\b", text.lower())

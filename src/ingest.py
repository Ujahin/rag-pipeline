"""PDF loading and sentence-aware chunking."""
import re
from pathlib import Path
from typing import Dict, List, Tuple

import pymupdf

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")


def load_pdf(path: Path) -> List[Tuple[int, str]]:
    """Return [(page_number, text), ...] with 1-based page numbers."""
    pages: List[Tuple[int, str]] = []
    try:
        with pymupdf.open(path) as doc:
            if doc.is_encrypted and not doc.authenticate(""):
                raise RuntimeError(f"PDF is password-protected: {path.name}")
            for page_number, page in enumerate(doc, start=1):
                text = _clean(page.get_text("text"))
                if text:
                    pages.append((page_number, text))
    except Exception as exc:
        raise RuntimeError(f"Could not read PDF '{path.name}': {exc}") from exc
    return pages


def _clean(text: str) -> str:
    text = text.replace("\u00ad", "")
    text = re.sub(r"-\n(?=\w)", "", text)
    text = re.sub(r"\s*\n\s*", " ", text)
    text = re.sub(r"\s{2,}", " ", text)
    return text.strip()


def _split_long_sentence(sentence: str, chunk_size: int) -> List[str]:
    """Split unusually long sentences near word boundaries where possible."""
    pieces: List[str] = []
    remaining = sentence.strip()
    while len(remaining) > chunk_size:
        split_at = remaining.rfind(" ", 0, chunk_size + 1)
        if split_at <= 0:
            split_at = chunk_size
        piece = remaining[:split_at].strip()
        if piece:
            pieces.append(piece)
        remaining = remaining[split_at:].strip()
    if remaining:
        pieces.append(remaining)
    return pieces


def _make_chunk(units: List[Tuple[str, int]], source: str) -> Dict:
    page_numbers = [page_number for _, page_number in units]
    return {
        "text": " ".join(text for text, _ in units),
        "source": source,
        "page_start": min(page_numbers),
        "page_end": max(page_numbers),
    }


def chunk_pages(
    pages: List[Tuple[int, str]], source: str, chunk_size: int, overlap: int
) -> List[Dict]:
    """Group sentences into roughly chunk_size-character chunks with overlap."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and smaller than chunk_size.")

    units: List[Tuple[str, int]] = []
    for page_number, page_text in pages:
        for sentence in _SENTENCE_SPLIT.split(page_text):
            for piece in _split_long_sentence(sentence, chunk_size):
                units.append((piece, page_number))

    chunks: List[Dict] = []
    current: List[Tuple[str, int]] = []
    current_length = 0

    for unit in units:
        unit_length = len(unit[0])
        if current and current_length + unit_length + 1 > chunk_size:
            chunks.append(_make_chunk(current, source))

            # Carry the most recent complete sentences into the next chunk.
            keep: List[Tuple[str, int]] = []
            keep_length = 0
            for previous_unit in reversed(current):
                next_length = keep_length + len(previous_unit[0]) + (1 if keep else 0)
                if next_length > overlap:
                    break
                keep.insert(0, previous_unit)
                keep_length = next_length
            # A very long next sentence may not fit alongside the overlap.
            if keep and keep_length + unit_length + 1 > chunk_size:
                keep = []
                keep_length = 0
            current = keep
            current_length = keep_length

        current.append(unit)
        current_length += unit_length + (1 if len(current) > 1 else 0)

    if current:
        chunks.append(_make_chunk(current, source))
    return chunks


def ingest_directory(data_dir: Path, chunk_size: int, overlap: int) -> List[Dict]:
    """Read every PDF in data_dir and return its text chunks."""
    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory does not exist: {data_dir}")

    pdfs = sorted(
        (path for path in data_dir.iterdir() if path.is_file() and path.suffix.lower() == ".pdf"),
        key=lambda path: path.name.lower(),
    )
    if not pdfs:
        raise FileNotFoundError(f"No PDF found in {data_dir}. Put your PDF there first.")

    all_chunks: List[Dict] = []
    for pdf in pdfs:
        print(f"Reading {pdf.name} ...")
        pages = load_pdf(pdf)
        if not pages:
            print(f"  ! No extractable text in {pdf.name} (it may need OCR).")
            continue
        chunks = chunk_pages(pages, pdf.name, chunk_size, overlap)
        print(f"  {len(pages)} pages -> {len(chunks)} chunks")
        all_chunks.extend(chunks)

    if not all_chunks:
        raise RuntimeError("No text could be extracted from the PDF(s).")
    return all_chunks

"""Document extraction (PDF, DOCX, TXT), normalization, and passage chunking."""

import re
import unicodedata
from pathlib import Path
from typing import Dict, List, Optional, Tuple


def clean_text(text: str) -> str:
    """Normalize Unicode to NFC and collapse redundant whitespace while preserving Indic marks."""
    if not text:
        return ""
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\x00", " ").replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_pages(file_path: Path, ext: str) -> List[Tuple[Optional[int], str]]:
    """Return list of (page_number_or_None, cleaned_text) preserving PDF page numbers."""
    ext = ext.lower()
    if ext == ".pdf":
        import fitz  # PyMuPDF

        pages: List[Tuple[Optional[int], str]] = []
        with fitz.open(str(file_path)) as doc:
            for i, page in enumerate(doc, start=1):
                txt = clean_text(page.get_text("text"))
                if txt:
                    pages.append((i, txt))
        return pages

    if ext == ".docx":
        from docx import Document as DocxDocument

        doc = DocxDocument(str(file_path))
        parts: List[str] = []
        for para in doc.paragraphs:
            t = clean_text(para.text)
            if t:
                parts.append(t)
        for table in doc.tables:
            for row in table.rows:
                row_txt = " | ".join(clean_text(c.text) for c in row.cells if clean_text(c.text))
                if row_txt:
                    parts.append(row_txt)
        full = clean_text("\n\n".join(parts))
        return [(None, full)] if full else []

    if ext == ".txt":
        raw = file_path.read_bytes()
        for enc in ("utf-8", "utf-8-sig", "utf-16", "latin-1"):
            try:
                decoded = raw.decode(enc)
                break
            except UnicodeDecodeError:
                continue
        else:
            decoded = raw.decode("utf-8", errors="replace")
        full = clean_text(decoded)
        return [(None, full)] if full else []

    raise ValueError(f"Unsupported file extension: {ext}")


def _word_boundary_tail(text: str, overlap_chars: int) -> str:
    """Return the last ~overlap_chars characters starting cleanly at a word boundary."""
    if overlap_chars <= 0 or not text:
        return ""
    if len(text) <= overlap_chars:
        return text.strip()
    start = len(text) - overlap_chars
    # Advance to the next whitespace so we never slice a word in half (e.g. 'eact.js')
    next_space = text.find(" ", start)
    if next_space != -1 and next_space < len(text) - 1:
        return text[next_space + 1 :].strip()
    return text[start:].strip()


def chunk_pages(
    pages: List[Tuple[Optional[int], str]],
    target_chars: int = 900,
    overlap_chars: int = 150,
) -> List[Dict]:
    """Split extracted pages into overlapping passages on clean word boundaries."""
    chunks: List[Dict] = []
    chunk_idx = 0
    for page_num, text in pages:
        paragraphs = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
        if not paragraphs:
            continue
        buf = ""
        for para in paragraphs:
            if len(buf) + len(para) + 2 <= target_chars:
                buf = f"{buf}\n\n{para}".strip() if buf else para
                continue
            if buf:
                chunks.append({"chunk_index": chunk_idx, "page_number": page_num, "text": buf})
                chunk_idx += 1
                tail = _word_boundary_tail(buf, overlap_chars)
                buf = f"{tail} {para}".strip() if tail else para
            else:
                buf = para
            # Split single huge paragraph cleanly on word boundaries
            while len(buf) > target_chars:
                cut = buf.rfind(" ", 0, target_chars)
                if cut < target_chars // 2:
                    cut = target_chars
                piece = buf[:cut].strip()
                if piece:
                    chunks.append({"chunk_index": chunk_idx, "page_number": page_num, "text": piece})
                    chunk_idx += 1
                tail = _word_boundary_tail(piece, overlap_chars)
                rest = buf[cut:].strip()
                buf = f"{tail} {rest}".strip() if tail and rest else rest
        if buf:
            chunks.append({"chunk_index": chunk_idx, "page_number": page_num, "text": buf})
            chunk_idx += 1
    return chunks

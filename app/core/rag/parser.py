"""Parse supported file formats into plain text with metadata."""
from pathlib import Path


def parse_document(file_bytes: bytes, filename: str, mime_type: str) -> list[dict]:
    """
    Returns list of chunks: [{text, page, line_start, line_end, source_file}]
    """
    ext = Path(filename).suffix.lower()

    if mime_type == "application/pdf" or ext == ".pdf":
        return _parse_pdf(file_bytes, filename)
    elif mime_type == "application/vnd.openxmlformats-officedocument.wordprocessingml.document" or ext == ".docx":
        return _parse_docx(file_bytes, filename)
    elif ext in (".txt", ".md", ".mdx"):
        return _parse_text(file_bytes, filename)
    elif ext == ".rst":
        return _parse_rst(file_bytes, filename)
    else:
        # Fallback: treat as plain text
        return _parse_text(file_bytes, filename)


def _parse_pdf(file_bytes: bytes, filename: str) -> list[dict]:
    import fitz  # PyMuPDF
    sections = []
    doc = fitz.open(stream=file_bytes, filetype="pdf")
    for page_num, page in enumerate(doc, start=1):
        text = page.get_text("text")
        if not text.strip():
            # Attempt OCR fallback
            try:
                import pytesseract
                from PIL import Image
                import io
                pix = page.get_pixmap(dpi=150)
                img = Image.open(io.BytesIO(pix.tobytes("png")))
                text = pytesseract.image_to_string(img)
            except Exception:
                continue
        if text.strip():
            sections.append({
                "text": text,
                "page": page_num,
                "line_start": 0,
                "line_end": 0,
                "source_file": filename,
            })
    doc.close()
    return sections


def _parse_docx(file_bytes: bytes, filename: str) -> list[dict]:
    import docx
    import io
    doc = docx.Document(io.BytesIO(file_bytes))
    lines = _docx_lines(doc)
    sections = []
    chunk_size = 50   # group into page-like sections of 50 lines
    for i in range(0, len(lines), chunk_size):
        group = lines[i: i + chunk_size]
        sections.append({
            "text": "\n".join(t for _, t in group),
            "page": (i // chunk_size) + 1,
            "line_start": group[0][0],
            "line_end": group[-1][0],
            "source_file": filename,
        })
    return sections


def _docx_lines(doc) -> list[tuple[int, str]]:
    """Paragraphs AND table rows, in document order (tables used to be skipped entirely)."""
    texts: list[str] = []
    try:
        from docx.table import Table
        from docx.text.paragraph import Paragraph
        for child in doc.element.body.iterchildren():
            if child.tag.endswith("}p"):
                text = Paragraph(child, doc).text.strip()
                if text:
                    texts.append(text)
            elif child.tag.endswith("}tbl"):
                for row in Table(child, doc).rows:
                    cells: list[str] = []
                    for cell in row.cells:
                        cell_text = " ".join(cell.text.split())
                        if cell_text and (not cells or cells[-1] != cell_text):   # merged cells repeat their text
                            cells.append(cell_text)
                    if cells:
                        texts.append(" | ".join(cells))
    except Exception:
        texts = [p.text.strip() for p in doc.paragraphs if p.text.strip()]   # fall back to plain paragraphs
    return list(enumerate(texts))


def _parse_text(file_bytes: bytes, filename: str) -> list[dict]:
    try:
        text = file_bytes.decode("utf-8")
    except UnicodeDecodeError:
        text = file_bytes.decode("latin-1")

    # Strip markdown syntax for cleaner chunking
    import re
    text = re.sub(r"```[\s\S]*?```", "", text)  # remove code blocks
    text = re.sub(r"`[^`]+`", "", text)          # inline code
    text = re.sub(r"#+\s", "", text)             # headings
    text = re.sub(r"\*\*([^*]+)\*\*", r"\1", text)  # bold

    lines = text.split("\n")
    return [{
        "text": text,
        "page": 1,
        "line_start": 0,
        "line_end": len(lines),
        "source_file": filename,
    }]


def _parse_rst(file_bytes: bytes, filename: str) -> list[dict]:
    try:
        text = file_bytes.decode("utf-8")
    except UnicodeDecodeError:
        text = file_bytes.decode("latin-1")
    # Strip RST directives
    import re
    text = re.sub(r"\.\. [a-z-]+::.*\n(?:\s+.*\n)*", "", text)
    lines = text.split("\n")
    return [{
        "text": text,
        "page": 1,
        "line_start": 0,
        "line_end": len(lines),
        "source_file": filename,
    }]

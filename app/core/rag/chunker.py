"""Chunk text using RecursiveCharacterTextSplitter (token-sized for most scripts, character-sized for Ge'ez)."""
import re

from langchain_text_splitters import RecursiveCharacterTextSplitter
import tiktoken
from app.config import settings

CHUNK_SIZE = settings.RAG_CHUNK_SIZE
CHUNK_OVERLAP = settings.RAG_CHUNK_OVERLAP
MIN_CHUNK_SIZE = settings.RAG_MIN_CHUNK_SIZE
GEEZ_CHUNK_SIZE = settings.RAG_GEEZ_CHUNK_SIZE
GEEZ_CHUNK_OVERLAP = settings.RAG_GEEZ_CHUNK_OVERLAP
GEEZ_MIN_CHUNK = settings.RAG_GEEZ_MIN_CHUNK

_encoding = tiktoken.get_encoding("cl100k_base")
_GEEZ = re.compile(r"[\u1200-\u137F\u1380-\u139F\u2D80-\u2DDF\uAB00-\uAB2F]")


def _count_tokens(text: str) -> int:
    return len(_encoding.encode(text))


def _is_geez(text: str) -> bool:
    letters = [c for c in text[:2000] if c.isalpha()]
    return bool(letters) and sum(1 for c in letters if _GEEZ.match(c)) / len(letters) >= 0.4


def chunk_sections(sections: list[dict], document_id: str) -> list[dict]:
    """Split sections into bounded chunks. Returns list of chunk dicts ready for embedding."""
    token_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP, length_function=_count_tokens,
        separators=["\n\n", ".\n", "\n", " ", ""],
    )
    geez_splitter = RecursiveCharacterTextSplitter(
        chunk_size=GEEZ_CHUNK_SIZE, chunk_overlap=GEEZ_CHUNK_OVERLAP, length_function=len,
        separators=["\n\n", "።\n", "\n", "። ", "።", "? ", " ", ""],
    )

    chunks = []
    chunk_index = 0

    for section in sections:
        geez = _is_geez(section["text"])
        splitter = geez_splitter if geez else token_splitter
        size_of = len if geez else _count_tokens
        minimum = GEEZ_MIN_CHUNK if geez else MIN_CHUNK_SIZE

        raw_chunks = splitter.split_text(section["text"])

        # Merge tiny chunks with next
        merged = []
        buffer = ""
        for chunk in raw_chunks:
            buffer = (buffer + " " + chunk).strip() if buffer else chunk
            if size_of(buffer) >= minimum:
                merged.append(buffer)
                buffer = ""
        if buffer:
            if merged:
                merged[-1] = (merged[-1] + " " + buffer).strip()
            else:
                merged.append(buffer)

        for text in merged:
            chunks.append({
                "text": text,
                "source_file": section["source_file"],
                "page": section.get("page", 1),
                "line_start": section.get("line_start", 0),
                "line_end": section.get("line_end", 0),
                "chunk_index": chunk_index,
                "document_id": document_id,
            })
            chunk_index += 1

    return chunks
"""Chunk text using RecursiveCharacterTextSplitter with tiktoken."""
from langchain_text_splitters import RecursiveCharacterTextSplitter
import tiktoken

CHUNK_SIZE = 512       # tokens
CHUNK_OVERLAP = 64     # tokens
MIN_CHUNK_SIZE = 50    # tokens

_encoding = tiktoken.get_encoding("cl100k_base")


def _count_tokens(text: str) -> int:
    return len(_encoding.encode(text))


def chunk_sections(sections: list[dict], document_id: str) -> list[dict]:
    """
    Split sections into token-bounded chunks.
    Returns list of chunk dicts ready for embedding.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=_count_tokens,
        separators=["\n\n", ".\n", "\n", " ", ""],
    )

    chunks = []
    chunk_index = 0

    for section in sections:
        raw_chunks = splitter.split_text(section["text"])

        # Merge tiny chunks with next
        merged = []
        buffer = ""
        for chunk in raw_chunks:
            buffer = (buffer + " " + chunk).strip() if buffer else chunk
            if _count_tokens(buffer) >= MIN_CHUNK_SIZE:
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

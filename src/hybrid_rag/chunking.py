from __future__ import annotations

import re
from hybrid_rag.models import DocumentChunk


def chunk_markdown_document(
    doc_id: str,
    content: str,
    title: str | None = None,
    max_words: int = 160,
    overlap_words: int = 25,
) -> list[DocumentChunk]:
    """Section-aware hierarchical markdown chunker preserving headings & identifiers."""
    lines = content.splitlines()
    doc_title = title or doc_id
    current_section = "Overview"
    sections: list[tuple[str, list[str]]] = []
    buffer: list[str] = []

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("# ") and title is None:
            doc_title = stripped[2:].strip()
            continue
        if stripped.startswith("## "):
            if buffer:
                sections.append((current_section, buffer))
                buffer = []
            current_section = stripped[3:].strip()
            continue
        if stripped:
            buffer.append(stripped)

    if buffer:
        sections.append((current_section, buffer))

    chunks: list[DocumentChunk] = []
    idx = 0
    for section, sec_lines in sections:
        joined = " ".join(sec_lines)
        words = joined.split()
        if not words:
            continue
        if len(words) <= max_words:
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{doc_id}::c{idx:03d}",
                    doc_id=doc_id,
                    title=doc_title,
                    section=section,
                    text=f"[{doc_title} — {section}] {joined}",
                    metadata={"section": section, "word_count": len(words)},
                )
            )
            idx += 1
        else:
            step = max(1, max_words - overlap_words)
            for start in range(0, len(words), step):
                window = words[start : start + max_words]
                if not window:
                    break
                text = " ".join(window)
                chunks.append(
                    DocumentChunk(
                        chunk_id=f"{doc_id}::c{idx:03d}",
                        doc_id=doc_id,
                        title=doc_title,
                        section=section,
                        text=f"[{doc_title} — {section}] {text}",
                        metadata={"section": section, "word_count": len(window)},
                    )
                )
                idx += 1
                if start + max_words >= len(words):
                    break
    return chunks


TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/%-]*")


def tokenize(text: str) -> list[str]:
    """Identifier-preserving tokenizer (keeps ERR-VC-4291, H400, 18.0%, etc.)."""
    return [t.lower() for t in TOKEN_RE.findall(text)]

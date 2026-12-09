"""Строковый контекст с явными границами между источниками."""
import re

HEADER = re.compile(r"^\[([^\[\]\s]+)\] ", re.MULTILINE)
LEGACY_HEADER = re.compile(r"^\[([^\[\]\s]+)[ \t]+\|[ \t]+[^\r\n]+\][ \t]*\r?$", re.MULTILINE)


def build_context(chunks: list[dict], *, max_chars: int = 6000) -> str:
    if max_chars < 0:
        raise ValueError("Лимит контекста должен быть неотрицательным")
    sections = []
    remaining = max_chars
    for chunk in chunks:
        chunk_id = chunk["chunk_id"]
        metadata = chunk["metadata"]
        header = (
            f"[{chunk_id}] {chunk.get('filename') or metadata.get('filename') or metadata.get('doc_id', '')}"
            f" | стр. {metadata.get('page', '?')} | {metadata.get('section', '')}"
        )
        if not HEADER.match(header) or HEADER.match(header)[1] != chunk_id:
            raise ValueError("Некорректный идентификатор фрагмента")
        header = " ".join(header.splitlines())
        body = "\n".join(f"  {line}" for line in chunk["text"].splitlines())
        section = f"{header}\n{body}"
        if len(section) > remaining:
            if not sections and len(header) + 3 < remaining:
                sections.append(section[:remaining])
            break
        sections.append(section)
        remaining -= len(section) + 2
    return "\n\n".join(sections)


def context_chunk_ids(context: str) -> set[str]:
    return set(HEADER.findall(context)).union(LEGACY_HEADER.findall(context))

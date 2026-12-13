"""Строковый контекст с явными границами между источниками."""
import re

OLD_HEADER = re.compile(r"^\[([^\[\]\s]+)\] [^\r\n]*", re.MULTILINE)
HEADER = re.compile(r"^\[([^\[\]\s]+)[ \t]+\|[ \t]+[^\r\n]+\][ \t]*\r?$", re.MULTILINE)


def build_context(chunks: list[dict], *, max_chars: int = 6000) -> str:
    if max_chars < 0:
        raise ValueError("Лимит контекста должен быть неотрицательным")
    sections = []
    remaining = max_chars
    for chunk in chunks:
        chunk_id = chunk["chunk_id"]
        metadata = chunk["metadata"]
        header = (
            f"[{chunk_id} | {chunk.get('filename') or metadata.get('filename') or metadata.get('doc_id', '')}"
            f" | стр. {metadata.get('page', '?')} | {metadata.get('section', '')}]"
        )
        header = " ".join(header.splitlines())
        if not re.fullmatch(r"[^\[\]\s|]+", chunk_id):
            raise ValueError("Некорректный идентификатор фрагмента")
        body = "\n".join(f"  {line}" for line in chunk["text"].splitlines())
        section = f"{header}\n{body}"
        if len(section) > remaining:
            if not sections and len(header) + 3 < remaining:
                sections.append(section[:remaining])
            break
        sections.append(section)
        remaining -= len(section) + 2
    return "\n\n".join(sections)


def context_sources(context: str) -> dict[str, str]:
    headers = sorted([*HEADER.finditer(context), *OLD_HEADER.finditer(context)], key=lambda m: m.start())
    sources = {}
    for i, header in enumerate(headers):
        if header[1] in sources:
            raise ValueError("Повтор идентификатора источника")
        end = headers[i + 1].start() if i + 1 < len(headers) else len(context)
        sources[header[1]] = context[header.end():end].strip()
    return sources


def context_chunk_ids(context: str) -> set[str]:
    return set(context_sources(context))

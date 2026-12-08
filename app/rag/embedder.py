"""Эмбеддинги запроса и фрагментов активной локальной модели."""
from app.services.embeddings import encoder


def embed_query(query: str) -> list[float]:
    return encoder().query(query)


def embed_passages(texts: list[str]) -> list[list[float]]:
    return encoder().passages(texts)

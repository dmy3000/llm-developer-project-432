"""Локальное кодирование E5 на CPU с разными префиксами для фрагмента и запроса."""
from collections.abc import Iterator
from functools import lru_cache
from hashlib import sha256
from itertools import batched
from pathlib import Path
from threading import Lock

from app.core.config import settings

MAX_TOKENS = 512
WINDOW_OVERLAP = 32
_MODEL_FILES = ("tokenizer.json", "onnx/model.onnx")
_load_lock = Lock()


class EmbeddingError(ValueError):
    """Модель недоступна или её результат несовместим с индексом."""


def model_version() -> str:
    return f"{settings.embedding_model_id}@{settings.embedding_revision}#e5-mean-v1"


def model_path() -> Path:
    version = f"{settings.embedding_model_id}@{settings.embedding_revision}"
    return settings.embedding_cache_dir / sha256(version.encode()).hexdigest()[:20]


def download_model() -> None:
    from huggingface_hub import hf_hub_download

    for filename in _MODEL_FILES:
        hf_hub_download(
            repo_id=settings.embedding_model_id, filename=filename,
            revision=settings.embedding_revision, local_dir=model_path(), token=False,
        )


class E5Encoder:
    def __init__(self, path: Path, dimensions: int) -> None:
        import numpy as np
        import onnxruntime as ort
        from tokenizers import Tokenizer

        if not all((path / filename).is_file() for filename in _MODEL_FILES):
            raise EmbeddingError("Локальная модель не найдена. Запустите python -m app.index_embeddings --download")
        try:
            self.tokenizer = Tokenizer.from_file(str(path / _MODEL_FILES[0]))
            self.tokenizer.no_truncation()
            self.tokenizer.no_padding()
            special_ids = [self.tokenizer.token_to_id(token) for token in ("<s>", "</s>", "<pad>")]
            if any(token_id is None for token_id in special_ids):
                raise ValueError("Токенизатор без служебных токенов E5")
            self._start, self._end, self._pad = special_ids
            self._prefixes = {
                role: self.tokenizer.encode(f"{role}:", add_special_tokens=False).ids
                for role in ("query", "passage")
            }
            options = ort.SessionOptions()
            options.intra_op_num_threads = 2
            options.inter_op_num_threads = 1
            self._session = ort.InferenceSession(
                str(path / _MODEL_FILES[1]), sess_options=options, providers=["CPUExecutionProvider"],
            )
            self._needs_token_types = any(i.name == "token_type_ids" for i in self._session.get_inputs())
            output = next(out for out in self._session.get_outputs() if out.name == "last_hidden_state")
            if output.shape[-1] != dimensions:
                raise ValueError("Размерность модели не совпадает с настройкой")
        except Exception as error:
            raise EmbeddingError("Не удалось загрузить совместимую локальную модель E5") from error
        self._np = np
        self._dimensions = dimensions

    def _token_ids(self, text: str, role: str) -> list[int]:
        return self.tokenizer.encode(f"{role}: {text}", add_special_tokens=False).ids

    def token_count(self, text: str, role: str) -> int:
        return len(self._token_ids(text, role)) + 2

    def _windows(self, text: str, role: str) -> Iterator[list[int]]:
        ids = self._token_ids(text, role)
        if len(ids) + 2 <= MAX_TOKENS:
            yield [self._start, *ids, self._end]
            return
        prefix = self._prefixes[role]
        if ids[:len(prefix)] != prefix:
            raise EmbeddingError("Префикс токенизируется несовместимо с разбиением длинного текста")
        content = ids[len(prefix):]
        capacity = MAX_TOKENS - len(prefix) - 2
        for start in range(0, len(content), capacity - WINDOW_OVERLAP):
            end = min(start + capacity, len(content))
            yield [self._start, *prefix, *content[start:end], self._end]
            if end == len(content):
                break

    def _encode(self, texts: list[str], role: str) -> list[list[float]]:
        if not texts:
            return []
        np = self._np
        totals = np.zeros((len(texts), self._dimensions), dtype=np.float64)
        windows = ((idx, ids) for idx, text in enumerate(texts) for ids in self._windows(text, role))
        for batch in batched(windows, settings.embedding_batch_size):
            width = max(len(ids) for _, ids in batch)
            input_ids = np.full((len(batch), width), self._pad, dtype=np.int64)
            mask = np.zeros_like(input_ids)
            for row, (_, ids) in enumerate(batch):
                input_ids[row, :len(ids)] = ids
                mask[row, :len(ids)] = 1
            inputs = {"input_ids": input_ids, "attention_mask": mask}
            if self._needs_token_types:
                inputs["token_type_ids"] = np.zeros_like(input_ids)
            try:
                hidden = self._session.run(["last_hidden_state"], inputs)[0]
            except Exception as error:
                raise EmbeddingError("Ошибка локального расчёта эмбеддингов") from error
            vectors = (hidden * mask[:, :, None]).sum(axis=1) / mask.sum(axis=1, keepdims=True)
            window_norm = np.linalg.norm(vectors, axis=1, keepdims=True)
            if np.any(window_norm == 0) or not np.isfinite(window_norm).all():
                raise EmbeddingError("Модель вернула некорректный вектор")
            for (idx, _), vector in zip(batch, vectors / window_norm, strict=True):
                totals[idx] += vector
        norms = np.linalg.norm(totals, axis=1, keepdims=True)
        if np.any(norms == 0) or not np.isfinite(norms).all():
            raise EmbeddingError("Не удалось нормализовать эмбеддинг")
        return (totals / norms).tolist()

    def passages(self, texts: list[str]) -> list[list[float]]:
        return self._encode(texts, "passage")

    def query(self, text: str) -> list[float]:
        return self._encode([text], "query")[0]


@lru_cache(maxsize=1)
def _load_encoder(path: Path, dimensions: int) -> E5Encoder:
    return E5Encoder(path, dimensions)


def encoder() -> E5Encoder:
    with _load_lock:
        return _load_encoder(model_path().resolve(), settings.embedding_dimensions)

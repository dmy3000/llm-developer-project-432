from decimal import Decimal
from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

TokenRate = Annotated[Decimal, Field(ge=0, allow_inf_nan=False, max_digits=18, decimal_places=9)]


class ModelRate(BaseModel):
    input_per_million: TokenRate
    output_per_million: TokenRate


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    llm_base_url: str = "http://localhost:1234/v1"
    llm_api_key: str = "lm-studio"
    llm_model: str = "gemma-4-e4b-it"
    llm_aux_model: str | None = None
    llm_judge_model: str | None = None
    llm_rates: dict[str, ModelRate] = Field(default_factory=dict)

    database_url: str = "postgresql://card:card@127.0.0.1:5433/card"

    # Общие требования к строке каталога. Не зависят от категории товара.
    catalog_fields: list[Annotated[str, Field(min_length=1, max_length=80)]] = Field(
        default_factory=lambda: ["Гарантия", "Цвет", "Страна-производитель"], max_length=16,
    )
    document_max_bytes: int = Field(default=10 * 1024 * 1024, gt=0)
    document_security_max_fragments: int = Field(default=400, gt=0, le=2000)
    document_security_exclusion_threshold: int = Field(default=1, ge=0)
    document_detector_max_calls: int = Field(default=6, ge=0, le=30)
    document_detector_timeout_s: float = Field(default=12.0, gt=0, le=60, allow_inf_nan=False)
    suspicious_chunk_limit: int = Field(default=2, ge=0)

    embedding_model_id: str = "intfloat/multilingual-e5-small"
    embedding_revision: str = Field(
        default="614241f622f53c4eeff9890bdc4f31cfecc418b3", pattern=r"^[0-9a-f]{40}$",
    )
    embedding_cache_dir: Path = Path(".models")
    embedding_dimensions: int = Field(default=384, gt=0)
    embed_dim: int = Field(default=768, ge=768, le=768)
    embedding_batch_size: int = Field(default=8, ge=1, le=64)
    search_semantic_threshold: float = Field(default=0.83, ge=-1, le=1, allow_inf_nan=False)
    search_keyword_threshold: float = Field(default=0.01, ge=0, allow_inf_nan=False)

    temporal_host: str = "localhost:7233"
    temporal_task_queue: str = "card-queue"

    llm_timeout_s: float = Field(default=120.0, gt=0, allow_inf_nan=False)
    llm_max_retries: int = Field(default=3, ge=1)
    card_confidence_threshold: float = Field(default=0.6, ge=0, le=1, allow_inf_nan=False)


settings = Settings()

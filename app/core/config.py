from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    llm_base_url: str = "http://localhost:1234/v1"
    llm_api_key: str = "lm-studio"
    llm_model: str = "gemma-4-e4b-it"

    database_url: str = "postgresql://card:card@127.0.0.1:5433/card"
    rabbitmq_url: str = "amqp://card:card@127.0.0.1:5673//"
    job_lease_s: int = Field(default=30, ge=3)

    temporal_host: str = "localhost:7233"
    temporal_task_queue: str = "card-queue"

    llm_timeout_s: float = 120.0
    llm_max_retries: int = 3


settings = Settings()

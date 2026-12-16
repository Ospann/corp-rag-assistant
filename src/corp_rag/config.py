import json
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Any

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

DEFAULT_ONEC_ENTITIES: tuple[str, ...] = (
    "Catalog_Пользователи",
    "Catalog_Контрагенты",
    "Catalog_ДоговорыКонтрагентов",
    "Document_СчетНаОплатуПокупателю",
)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_ignore_empty=True,
        extra="ignore",
    )

    data_dir: Path = Path("data")

    onec_base_url: str = "http://localhost:8081/odata/standard.odata"
    onec_username: str = ""
    onec_password: SecretStr = SecretStr("")
    onec_entities: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: list(DEFAULT_ONEC_ENTITIES)
    )
    onec_page_size: int = Field(default=100, gt=0)
    onec_timeout: float = Field(default=30.0, gt=0)
    onec_max_retries: int = Field(default=3, ge=0)
    onec_backoff: float = Field(default=0.5, ge=0)

    ollama_base_url: str = "http://localhost:11434"
    ollama_llm_model: str = "qwen3.5:9b"
    ollama_embed_model: str = "bge-m3"
    ollama_request_timeout: float = Field(default=120.0, gt=0)
    ollama_thinking: bool = False

    qdrant_url: str = ""
    qdrant_api_key: SecretStr = SecretStr("")
    qdrant_collection: str = "corp_rag"

    rag_top_k: int = Field(default=5, gt=0)

    @field_validator("onec_entities", mode="before")
    @classmethod
    def _parse_entities(cls, value: Any) -> Any:
        if not isinstance(value, str):
            return value
        text = value.strip()
        if text.startswith("["):
            return json.loads(text)
        return [item.strip() for item in text.split(",") if item.strip()]

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def qdrant_local_dir(self) -> Path:
        return self.data_dir / "qdrant_local"


@lru_cache
def get_settings() -> Settings:
    return Settings()

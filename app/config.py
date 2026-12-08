"""Application configuration loaded from environment variables and .env."""

from functools import lru_cache
from pathlib import Path
from typing import List

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Typed runtime settings for FinBot."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_env: str = "development"
    log_level: str = "INFO"

    jwt_secret_key: str = "dev-insecure-secret-change-in-production-min-32-bytes"
    jwt_algorithm: str = "HS256"
    jwt_expire_minutes: int = 60
    cors_origins: str = "http://localhost:8501,http://127.0.0.1:8501"

    data_dir: str = "data"
    rbac_config_path: str = "config/rbac_config.yaml"
    audit_log_path: str = "logs/audit.jsonl"

    qdrant_path: str = "qdrant_db"
    qdrant_url: str = ""
    qdrant_collection: str = "finbot_docs"

    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    top_k: int = 5
    use_mmr: bool = True
    mmr_lambda: float = 0.7
    min_similarity_score: float = 0.22
    max_session_history: int = 6

    llm_provider: str = "ollama"
    llm_temperature: float = 0.1
    llm_max_tokens: int = 512

    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.2"

    groq_api_key: str = ""
    groq_model: str = "llama-3.1-8b-instant"

    openai_api_key: str = ""
    openai_base_url: str = "https://api.openai.com/v1"
    openai_model: str = "gpt-4o-mini"

    @field_validator("jwt_secret_key")
    @classmethod
    def validate_secret_in_prod(cls, v: str, info) -> str:
        env = info.data.get("app_env", "development")
        if env == "production" and (not v or "change" in v.lower() or len(v) < 32):
            raise ValueError("JWT_SECRET_KEY must be a strong >=32 char secret in production")
        return v

    def resolve_path(self, raw_path: str) -> Path:
        p = Path(raw_path)
        return p if p.is_absolute() else PROJECT_ROOT / p

    @property
    def cors_origin_list(self) -> List[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()

"""Application configuration loaded from environment variables and .env."""

from __future__ import annotations

import secrets
from functools import lru_cache
from pathlib import Path
from typing import Any, List, Optional

from pydantic import AliasChoices, Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent
_ALLOWED_JWT_ALGS = {"HS256", "HS384", "HS512"}
_DEV_ENVS = {"development", "dev", "test"}
_WEAK_SECRET_MARKERS = ("change", "insecure", "example", "placeholder", "default")
_EPHEMERAL_DEV_SECRET = secrets.token_urlsafe(48)


class Settings(BaseSettings):
    """Typed runtime settings for FinBot."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    app_env: str = "development"
    demo_mode: bool = False
    allow_demo_in_production: bool = False
    log_level: str = "INFO"

    jwt_secret: str = Field(
        default="",
        validation_alias=AliasChoices("JWT_SECRET", "JWT_SECRET_KEY"),
    )
    jwt_algorithm: str = "HS256"
    jwt_expire_minutes: int = 60
    cors_origins: str = "http://localhost:8501,http://127.0.0.1:8501"

    login_max_attempts: int = 5
    login_window_seconds: int = 300
    login_lockout_seconds: int = 300
    trusted_proxy_count: int = Field(default=0, ge=0)

    data_dir: str = "data"
    rbac_config_path: str = "config/rbac_config.yaml"
    users_config_path: str = "config/users.yaml"
    audit_log_path: str = "logs/audit.jsonl"

    qdrant_path: str = "qdrant_db"
    qdrant_url: str = ""
    qdrant_collection: str = "finbot_docs"

    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    rerank_top_n: int = 20

    retrieval_mode: str = "hybrid_rerank"
    use_reranker: bool = True
    database_url: str = ""
    top_k: int = 5
    use_mmr: bool = True
    mmr_lambda: float = 0.7
    min_similarity_score: Optional[float] = None
    max_session_history: int = 6

    @field_validator("min_similarity_score", mode="before")
    @classmethod
    def _empty_min_similarity_to_none(cls, value: Any) -> Any:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("min_similarity_score")
    @classmethod
    def _validate_min_similarity_range(cls, value: Optional[float]) -> Optional[float]:
        if value is not None and not (0.0 <= value <= 1.0):
            raise ValueError("MIN_SIMILARITY_SCORE must be between 0.0 and 1.0")
        return value
    max_active_sessions: int = 500
    enable_llm_injection_guard: bool = False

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

    @model_validator(mode="after")
    def validate_security_settings(self) -> "Settings":
        env = self.app_env.strip().lower()
        alg = self.jwt_algorithm.strip().upper()
        if alg not in _ALLOWED_JWT_ALGS:
            raise ValueError(f"Unsupported JWT_ALGORITHM '{self.jwt_algorithm}'. Must be one of {sorted(_ALLOWED_JWT_ALGS)}")
        self.jwt_algorithm = alg

        if self.jwt_expire_minutes < 1 or self.jwt_expire_minutes > 1440:
            raise ValueError("JWT_EXPIRE_MINUTES must be between 1 and 1440")

        secret = self.jwt_secret.strip()
        is_dev = env in _DEV_ENVS
        has_weak_marker = any(m in secret.lower() for m in _WEAK_SECRET_MARKERS)

        if not is_dev:
            if not secret or len(secret) < 32 or has_weak_marker:
                raise ValueError(
                    "JWT_SECRET (min 32 random chars) is required when APP_ENV is not development/test"
                )
            if self.demo_mode and not self.allow_demo_in_production:
                raise ValueError(
                    "DEMO_MODE=true is disallowed when APP_ENV is not development/test unless ALLOW_DEMO_IN_PRODUCTION=true"
                )
            if any("*" in origin for origin in self.cors_origin_list):
                raise ValueError(
                    "Wildcard CORS_ORIGINS ('*') is disallowed when APP_ENV is not development/test"
                )
        elif not secret:
            self.jwt_secret = _EPHEMERAL_DEV_SECRET

        rmode = self.retrieval_mode.strip().lower()
        if rmode not in {"dense", "hybrid", "hybrid_rerank"}:
            raise ValueError("RETRIEVAL_MODE must be 'dense', 'hybrid', or 'hybrid_rerank'")
        self.retrieval_mode = rmode
        return self

    @property
    def jwt_secret_key(self) -> str:
        """Backwards-compatible alias for jwt_secret."""
        return self.jwt_secret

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

from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    UPSTREAM_BASE_URL: str = "http://127.0.0.1:8000/mock"
    REDIS_URL: str = "redis://127.0.0.1:6379/0"
    DATABASE_URL: str = "postgresql+asyncpg://postgres:postgres@127.0.0.1:5432/fluxguard"
    DEFAULT_RPM_LIMIT: int = 60
    DEFAULT_TPM_LIMIT: int = 100000
    DEFAULT_COMPLETION_RESERVATION: int = 256
    RATE_LIMIT_KEY_PREFIX: str = "fluxguard:ratelimit"
    SEMANTIC_CACHE_THRESHOLD: float = 0.94
    SEMANTIC_CACHE_MAX_TEMPERATURE: float = 0.2
    CIRCUIT_FAILURE_THRESHOLD: int = 5
    CIRCUIT_WINDOW_SECONDS: float = 30.0
    CIRCUIT_RECOVERY_SECONDS: float = 15.0
    CIRCUIT_FALLBACK_MODELS: dict[str, str] = Field(default_factory=dict)
    LOG_LEVEL: str = "INFO"
    HTTP_TIMEOUT_SECONDS: float = 60.0
    HTTP_MAX_CONNECTIONS: int = 100
    HTTP_MAX_KEEPALIVE_CONNECTIONS: int = 50
    REDIS_MAX_CONNECTIONS: int = 32


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()

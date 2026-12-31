"""Application settings loaded from environment variables and .env file."""

from __future__ import annotations

import logging
import secrets
from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent
STORAGE_DIR = BASE_DIR / "storage"


class Settings(BaseSettings):
    """Typed configuration backed by environment variables / backend/.env."""

    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Local Ollama configuration (100% free, no API key required)
    OLLAMA_BASE_URL: str = "http://127.0.0.1:11434"
    OLLAMA_MODEL: str = "llama3.2"
    OLLAMA_EMBEDDING_MODEL: str = "nomic-embed-text"
    OLLAMA_TIMEOUT_SECONDS: int = 180
    OLLAMA_KEEP_ALIVE: str = "30m"
    OLLAMA_NUM_CTX: int = 2048
    OLLAMA_SUMMARY_NUM_CTX: int = 8192
    ENABLE_VERIFY_PASS: bool = False

    # Auth & DB
    JWT_SECRET_KEY: str = ""
    JWT_ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 1440
    DATABASE_URL: str = "sqlite:///./chatbot.db"
    FRONTEND_ORIGIN: str = "http://localhost:5173"

    # RAG & Upload defaults
    MAX_UPLOAD_SIZE_BYTES: int = 10 * 1024 * 1024  # 10 MB
    CHUNK_SIZE: int = 800
    CHUNK_OVERLAP: int = 150
    EMBEDDING_BATCH_SIZE: int = 40
    RAG_TOP_K: int = 6
    RAG_MIN_SCORE: float = 0.45
    CHAT_HISTORY_TURNS: int = 4
    RATE_LIMIT_PER_MINUTE: int = 20

    # Whole-document summary budgets (24k chars ≈ 6k tokens, fits single-pass in num_ctx=8192)
    OVERVIEW_MAX_SINGLE_PASS_CHARS: int = 24000
    SUMMARY_BATCH_CHARS: int = 4500

    @property
    def ollama_base_url(self) -> str:
        """Return normalized Ollama base URL without trailing slash."""
        return self.OLLAMA_BASE_URL.strip().rstrip("/")

    @property
    def allowed_origins(self) -> list[str]:
        """Parse comma-separated CORS origins from FRONTEND_ORIGIN."""
        origins = [
            origin.strip().rstrip("/")
            for origin in self.FRONTEND_ORIGIN.split(",")
            if origin.strip()
        ]
        return origins or ["http://localhost:5173"]

    def get_jwt_secret(self) -> str:
        """Return configured JWT secret or fall back to an ephemeral runtime key."""
        secret = self.JWT_SECRET_KEY.strip()
        if not secret:
            if not hasattr(self, "_ephemeral_jwt_secret"):
                logger.warning(
                    "JWT_SECRET_KEY is not set in environment; using an ephemeral runtime secret. "
                    "Set JWT_SECRET_KEY in backend/.env for persistent sessions."
                )
                object.__setattr__(self, "_ephemeral_jwt_secret", secrets.token_urlsafe(48))
            return object.__getattribute__(self, "_ephemeral_jwt_secret")
        return secret


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached singleton Settings instance."""
    return Settings()


settings = get_settings()
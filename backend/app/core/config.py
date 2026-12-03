"""
Application configuration.

All settings come from environment variables (or `backend/.env`), parsed and
validated by pydantic-settings into one typed `Settings` object. Benefits:

- No secrets in code: the OpenAI key is read from the environment only.
- Fail fast: a typo like `TOP_K=five` stops the app at startup with a clear
  message instead of failing later in the middle of a request.
- One source of truth: every module receives the same `Settings` instance.

Environment variable names are case-insensitive matches of the field names
(`CHUNK_SIZE` -> `chunk_size`).
"""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# backend/ directory (this file is backend/app/core/config.py).
# Relative paths in settings are resolved against it, so the app behaves the
# same no matter which directory `uvicorn` is started from.
BACKEND_DIR = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=BACKEND_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",  # unknown variables in .env are ignored, not errors
    )

    # --- App ---
    app_env: Literal["development", "test", "production"] = "development"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    log_format: Literal["json", "text"] = "json"
    # Comma-separated list, e.g. "http://localhost:3000,http://127.0.0.1:3000"
    cors_origins: str = "http://localhost:3000"

    # --- Paths ---
    storage_dir: Path = Path("storage")
    chroma_dir: Path = Path("chroma_db")
    sqlite_path: Path = Path("data/app.db")

    # --- Upload limits ---
    max_upload_size_mb: int = Field(default=25, ge=1, le=500)
    max_excel_rows: int = Field(default=5000, ge=1)

    # --- Chunking defaults ---
    chunk_size: int = Field(default=800, ge=100, le=4000)
    chunk_overlap: int = Field(default=150, ge=0)

    # --- Embeddings ---
    embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_batch_size: int = Field(default=32, ge=1, le=512)
    embedding_device: Literal["cpu", "cuda", "mps"] = "cpu"
    # Load the model in the background at startup, so the first upload doesn't wait for it.
    embedding_preload: bool = True

    # --- Vector store ---
    # false = in-memory store, lost on restart. Only for tests/experiments: it skips
    # the disk sync that makes every write ~0.5 s (measured ~40x faster).
    chroma_persist: bool = True
    # ChromaDB's naming rule: 3-512 characters from [a-zA-Z0-9._-], starting and ending alphanumeric.
    chroma_collection_name: str = Field(
        default="documents", pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._-]{1,510}[a-zA-Z0-9]$"
    )

    # --- Retrieval defaults ---
    top_k: int = Field(default=5, ge=1, le=20)
    similarity_threshold: float = Field(default=0.30, ge=0.0, le=1.0)
    max_context_tokens: int = Field(default=3000, ge=500, le=100_000)
    chat_history_turns: int = Field(default=3, ge=0, le=20)

    # --- LLM ---
    llm_provider: Literal["openai", "gemini"] = "openai"
    # SecretStr hides the value in logs/repr: str(settings) shows '**********'.
    openai_api_key: SecretStr = SecretStr("")
    openai_model: str = "gpt-4o-mini"
    # Used when LLM_PROVIDER=gemini (Google AI Studio key).
    gemini_api_key: SecretStr = SecretStr("")
    gemini_model: str = "gemini-2.5-flash"
    llm_temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    llm_max_tokens: int = Field(default=800, ge=1)
    llm_timeout_seconds: float = Field(default=30, gt=0)
    # After processing, ask the LLM for 3 example questions per document (one small call).
    # Without an API key, or when false, suggestions are derived from headings instead.
    llm_suggest_questions: bool = True

    # --- Demo login ---
    # Empty = no login (local development). When set, every /api route except
    # /api/health and /api/auth/* needs the session cookie that
    # POST /api/auth/login hands out for this password.
    demo_password: SecretStr = SecretStr("")
    # Key that signs session cookies. Empty = a random key per process, so a
    # restart logs everyone out. Set it to keep sessions across restarts.
    session_secret: SecretStr = SecretStr("")
    session_days: int = Field(default=7, ge=1, le=90)

    @model_validator(mode="after")
    def _validate_and_resolve(self) -> "Settings":
        # Overlap must be smaller than the chunk, otherwise the splitter could
        # never move forward (every new chunk would start where the last one did).
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError(
                f"CHUNK_OVERLAP ({self.chunk_overlap}) must be smaller than "
                f"CHUNK_SIZE ({self.chunk_size})"
            )
        # Make relative paths absolute, anchored at backend/.
        for name in ("storage_dir", "chroma_dir", "sqlite_path"):
            path: Path = getattr(self, name)
            if not path.is_absolute():
                setattr(self, name, (BACKEND_DIR / path).resolve())
        return self

    # --- Derived values -----------------------------------------------------

    @property
    def cors_origin_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    @property
    def max_upload_size_bytes(self) -> int:
        return self.max_upload_size_mb * 1024 * 1024

    @property
    def llm_configured(self) -> bool:
        """True when the chosen provider's API key is present. We never send a test request just to check."""
        key = self.gemini_api_key if self.llm_provider == "gemini" else self.openai_api_key
        return bool(key.get_secret_value().strip())

    @property
    def llm_model(self) -> str:
        """Model name of the chosen provider."""
        return self.gemini_model if self.llm_provider == "gemini" else self.openai_model

    @property
    def auth_enabled(self) -> bool:
        """True when a demo password is set, i.e. the API requires a login."""
        return bool(self.demo_password.get_secret_value())


@lru_cache
def get_settings() -> Settings:
    """Load settings once per process and reuse them (reading .env on every call is wasteful)."""
    return Settings()

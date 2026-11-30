"""Type-safe settings for the optional FastAPI web adapter."""

from enum import StrEnum
from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

import nestor


class PipelineMode(StrEnum):
    """Pipeline execution wiring mode for the web adapter."""

    PRODUCTION = "production"
    DEMO = "demo"


class Environment(StrEnum):
    """Deployment environment identifier for the web adapter."""

    DEVELOPMENT = "development"
    STAGING = "staging"
    PRODUCTION = "production"
    TEST = "test"


class LogLevel(StrEnum):
    """Supported Python logging levels."""

    DEBUG = "DEBUG"
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"
    CRITICAL = "CRITICAL"


class LogFormat(StrEnum):
    """Supported log output formats."""

    TEXT = "text"
    JSON = "json"


class WebServerSettings(BaseSettings):
    """Type-safe configuration for the FastAPI inbound HTTP adapter.

    All environment overrides use the ``NESTOR_WEB_`` prefix so web server
    settings remain decoupled from core LLM, FFmpeg, and Tectonic settings.
    """

    model_config = SettingsConfigDict(
        env_prefix="NESTOR_WEB_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        frozen=True,
    )

    app_name: str = Field(default="Nestor API", min_length=1)
    app_version: str = Field(default=nestor.__version__, min_length=1)
    environment: Environment = Field(default=Environment.DEVELOPMENT)
    debug: bool = Field(default=False)

    host: str = Field(default="127.0.0.1", min_length=1)
    port: int = Field(default=8000, ge=1, le=65535)

    cors_allow_origins: list[str] = Field(
        default_factory=lambda: ["http://localhost:3000", "http://127.0.0.1:3000"],
        description="Allowed CORS origins (defaults to local Next.js Web UI).",
    )
    cors_allow_credentials: bool = Field(default=True)
    cors_allow_methods: list[str] = Field(
        default_factory=lambda: ["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
    )
    cors_allow_headers: list[str] = Field(default_factory=lambda: ["*"])
    cors_expose_headers: list[str] = Field(
        default_factory=lambda: ["X-Request-ID", "Content-Disposition"]
    )

    request_id_header: str = Field(
        default="X-Request-ID",
        min_length=1,
        description="HTTP header name used to propagate request correlation IDs.",
    )

    log_level: LogLevel = Field(default=LogLevel.INFO)
    log_format: LogFormat = Field(default=LogFormat.TEXT)
    log_buffer_capacity: int = Field(
        default=1000,
        ge=1,
        description="Maximum number of structured log records retained in the admin ring buffer.",
    )

    ws_max_queue_size: int = Field(
        default=256,
        ge=1,
        description="Maximum buffered outbound WebSocket events per connected subscriber.",
    )
    ws_history_limit: int = Field(
        default=200,
        ge=0,
        description="Maximum historical stream events retained per session for late subscribers.",
    )
    pipeline_mode: PipelineMode = Field(
        default=PipelineMode.PRODUCTION,
        description="Pipeline adapter wiring mode ('production' or local offline 'demo').",
    )
    upload_dir: Path | None = Field(
        default=None,
        description="Optional directory for uploaded lecture recordings; uses ephemeral temp dir when None.",
    )
    demo_stage_delay_seconds: float = Field(
        default=0.35,
        ge=0.0,
        description="Optional simulated delay per stage in demo pipeline mode for real-time WS observation.",
    )
    use_real_tectonic: bool = Field(
        default=False,
        description="Use real TectonicCompiler even in demo mode when tectonic binary is available.",
    )
    hitl_pause_after_preprocessing: bool = Field(
        default=False,
        description="Default HitlPolicy flag to pause immediately after preprocessing.",
    )
    hitl_pause_before_compile_on_ambiguous_math: bool = Field(
        default=False,
        description="Default HitlPolicy flag to pause before compilation on low-confidence DTC blocks.",
    )
    hitl_pause_before_completion: bool = Field(
        default=False,
        description="Default HitlPolicy flag to pause before completion for human review.",
    )
    database_url: str | None = Field(
        default=None,
        description=(
            "Optional PostgreSQL connection string for persistent sessions, courses, "
            "and LangGraph PostgresSaver checkpoints. Uses in-memory storage when None."
        ),
    )
    db_pool_size: int = Field(
        default=5,
        ge=1,
        description="SQLAlchemy / psycopg base connection pool size.",
    )
    db_max_overflow: int = Field(
        default=10,
        ge=0,
        description="Maximum overflow connections for SQLAlchemy async engine.",
    )
    db_pool_timeout: float = Field(
        default=30.0,
        gt=0.0,
        description="Connection pool checkout timeout in seconds.",
    )
    db_echo: bool = Field(
        default=False,
        description="Emit SQLAlchemy SQL statements to logs.",
    )
    auto_run_migrations: bool = Field(
        default=False,
        description="Automatically run Alembic 'upgrade head' on app startup when database_url is set.",
    )
    admin_token: SecretStr | None = Field(
        default=None,
        description=(
            "Optional shared secret token for /api/v1/admin/* endpoints "
            "(via X-Admin-Token header or Authorization: Bearer <token>). "
            "When None in production, admin endpoints reject all requests."
        ),
    )

    @field_validator("pipeline_mode", mode="before")
    @classmethod
    def _normalize_pipeline_mode(cls, value: object) -> object:
        """Accept case-insensitive pipeline mode names from environment variables."""
        if isinstance(value, str):
            return value.strip().lower()
        return value

    @field_validator("log_level", mode="before")
    @classmethod
    def _normalize_log_level(cls, value: object) -> object:
        """Accept case-insensitive log level names from environment variables."""
        if isinstance(value, str):
            return value.strip().upper()
        return value

    @field_validator("log_format", "environment", mode="before")
    @classmethod
    def _normalize_lowercase_enum(cls, value: object) -> object:
        """Accept case-insensitive lowercase enum values from environment variables."""
        if isinstance(value, str):
            return value.strip().lower()
        return value

    @field_validator("admin_token", mode="before")
    @classmethod
    def _normalize_admin_token(cls, value: object) -> object:
        """Treat blank admin token strings as unset (None)."""
        if isinstance(value, str):
            cleaned = value.strip()
            return cleaned or None
        return value

    @field_validator("request_id_header")
    @classmethod
    def _validate_request_id_header(cls, value: str) -> str:
        """Ensure request ID header name is a single valid HTTP header token."""
        cleaned = value.strip()
        if not cleaned or any(ch.isspace() for ch in cleaned):
            msg = "request_id_header must be a non-empty HTTP header name without whitespace."
            raise ValueError(msg)
        return cleaned

    @model_validator(mode="after")
    def _validate_cors_credentials_policy(self) -> "WebServerSettings":
        """Reject wildcard CORS origins when credentials are enabled."""
        if self.cors_allow_credentials and "*" in self.cors_allow_origins:
            msg = "cors_allow_origins cannot contain '*' when cors_allow_credentials is True."
            raise ValueError(msg)
        return self


@lru_cache(maxsize=1)
def get_settings() -> WebServerSettings:
    """Return a cached WebServerSettings instance loaded from environment."""
    return WebServerSettings()

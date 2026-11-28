"""Type-safe settings for the optional FastAPI web adapter."""

from enum import StrEnum
from functools import lru_cache

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

import nestor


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
    cors_expose_headers: list[str] = Field(default_factory=lambda: ["X-Request-ID"])

    request_id_header: str = Field(
        default="X-Request-ID",
        min_length=1,
        description="HTTP header name used to propagate request correlation IDs.",
    )

    log_level: LogLevel = Field(default=LogLevel.INFO)
    log_format: LogFormat = Field(default=LogFormat.TEXT)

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

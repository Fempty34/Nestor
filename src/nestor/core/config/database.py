"""Configuration settings and DSN normalization helpers for PostgreSQL storage."""

import os
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, field_validator


def to_asyncpg_url(url: str) -> str:
    """Normalize a PostgreSQL DSN for SQLAlchemy's ``asyncpg`` dialect."""
    cleaned = url.strip()
    if not cleaned:
        msg = "PostgreSQL connection URL must be a non-empty string."
        raise ValueError(msg)

    if cleaned.startswith("postgres://"):
        return "postgresql+asyncpg://" + cleaned.removeprefix("postgres://")
    if cleaned.startswith("postgresql+psycopg://"):
        return "postgresql+asyncpg://" + cleaned.removeprefix("postgresql+psycopg://")
    if cleaned.startswith("postgresql+psycopg2://"):
        return "postgresql+asyncpg://" + cleaned.removeprefix("postgresql+psycopg2://")
    if cleaned.startswith("postgresql://"):
        return "postgresql+asyncpg://" + cleaned.removeprefix("postgresql://")
    return cleaned


def to_psycopg_url(url: str) -> str:
    """Normalize a PostgreSQL DSN for ``psycopg`` / LangGraph ``AsyncPostgresSaver``."""
    cleaned = url.strip()
    if not cleaned:
        msg = "PostgreSQL connection URL must be a non-empty string."
        raise ValueError(msg)

    for prefix in (
        "postgres://",
        "postgresql+asyncpg://",
        "postgresql+psycopg://",
        "postgresql+psycopg2://",
    ):
        if cleaned.startswith(prefix):
            return "postgresql://" + cleaned.removeprefix(prefix)
    return cleaned


class DatabaseConfig(BaseModel):
    """Configuration settings for async PostgreSQL persistence."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    url: str = Field(
        min_length=1,
        description="PostgreSQL connection string (asyncpg or standard postgresql:// DSN).",
    )
    pool_size: int = Field(
        default=5,
        ge=1,
        description="Base SQLAlchemy/psycopg connection pool size.",
    )
    max_overflow: int = Field(
        default=10,
        ge=0,
        description="Maximum overflow connections allowed beyond pool_size.",
    )
    pool_timeout: float = Field(
        default=30.0,
        gt=0.0,
        description="Seconds to wait for a pooled database connection before timing out.",
    )
    echo: bool = Field(
        default=False,
        description="Emit SQLAlchemy SQL statements to logs for debugging.",
    )

    @field_validator("url")
    @classmethod
    def _validate_url(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            msg = "Database URL must not be blank."
            raise ValueError(msg)
        return cleaned

    @property
    def asyncpg_url(self) -> str:
        """Return the SQLAlchemy ``postgresql+asyncpg://`` connection URL."""
        return to_asyncpg_url(self.url)

    @property
    def psycopg_url(self) -> str:
        """Return the standard ``postgresql://`` connection URL for ``psycopg``."""
        return to_psycopg_url(self.url)

    @classmethod
    def from_env(cls) -> Self | None:
        """Load ``DatabaseConfig`` from environment variables when a DSN is configured."""
        raw_url = (
            os.environ.get("NESTOR_DATABASE_URL")
            or os.environ.get("NESTOR_WEB_DATABASE_URL")
            or os.environ.get("DATABASE_URL")
        )
        if not raw_url or not raw_url.strip():
            return None
        pool_size = int(os.environ.get("NESTOR_DB_POOL_SIZE", "5"))
        max_overflow = int(os.environ.get("NESTOR_DB_MAX_OVERFLOW", "10"))
        pool_timeout = float(os.environ.get("NESTOR_DB_POOL_TIMEOUT", "30.0"))
        echo = os.environ.get("NESTOR_DB_ECHO", "false").strip().lower() in {"1", "true", "yes"}
        return cls(
            url=raw_url,
            pool_size=pool_size,
            max_overflow=max_overflow,
            pool_timeout=pool_timeout,
            echo=echo,
        )

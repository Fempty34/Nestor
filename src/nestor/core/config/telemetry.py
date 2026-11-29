"""Telemetry and observability configuration schemas (Langfuse)."""

import os
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, SecretStr


def _parse_bool_env(value: str | None, *, default: bool) -> bool:
    """Parse a boolean environment variable with a safe fallback."""
    if value is None:
        return default
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    return default


class LangfuseConfig(BaseModel):
    """Configuration for Langfuse LLM & LangGraph observability."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    enabled: bool = Field(
        default=True,
        description="Enable Langfuse tracing when public and secret keys are configured.",
    )
    public_key: SecretStr | None = Field(
        default=None,
        description="Langfuse public key. Falls back to LANGFUSE_PUBLIC_KEY.",
    )
    secret_key: SecretStr | None = Field(
        default=None,
        description="Langfuse secret key. Falls back to LANGFUSE_SECRET_KEY.",
    )
    host: str = Field(
        default="https://cloud.langfuse.com",
        min_length=1,
        description="Langfuse API host URL. Falls back to LANGFUSE_HOST or LANGFUSE_BASE_URL.",
    )
    environment: str | None = Field(
        default=None,
        description="Optional environment tag (e.g. development, staging, production).",
    )
    release: str | None = Field(
        default=None,
        description="Optional application release/version identifier.",
    )
    sample_rate: float = Field(
        default=1.0,
        ge=0.0,
        le=1.0,
        description="Fraction of traces sampled and exported to Langfuse (0.0 to 1.0).",
    )
    debug: bool = Field(
        default=False,
        description="Enable verbose Langfuse SDK debug logging.",
    )

    @property
    def raw_public_key(self) -> str | None:
        """Resolve public key from explicit config or environment fallback."""
        if self.public_key is not None:
            return self.public_key.get_secret_value()
        return os.environ.get("LANGFUSE_PUBLIC_KEY") or None

    @property
    def raw_secret_key(self) -> str | None:
        """Resolve secret key from explicit config or environment fallback."""
        if self.secret_key is not None:
            return self.secret_key.get_secret_value()
        return os.environ.get("LANGFUSE_SECRET_KEY") or None

    @property
    def is_configured(self) -> bool:
        """Return True when Langfuse tracing is enabled and both API keys are present."""
        return self.enabled and bool(self.raw_public_key) and bool(self.raw_secret_key)

    @classmethod
    def from_env(cls) -> Self:
        """Construct ``LangfuseConfig`` from standard ``LANGFUSE_*`` environment variables."""
        public_key = os.environ.get("LANGFUSE_PUBLIC_KEY")
        secret_key = os.environ.get("LANGFUSE_SECRET_KEY")
        host = (
            os.environ.get("LANGFUSE_HOST")
            or os.environ.get("LANGFUSE_BASE_URL")
            or "https://cloud.langfuse.com"
        )
        environment = (
            os.environ.get("LANGFUSE_TRACING_ENVIRONMENT")
            or os.environ.get("NESTOR_WEB_ENVIRONMENT")
            or None
        )
        release = os.environ.get("LANGFUSE_RELEASE") or None
        raw_sample_rate = os.environ.get("LANGFUSE_SAMPLE_RATE")
        sample_rate = float(raw_sample_rate) if raw_sample_rate is not None else 1.0

        return cls(
            enabled=_parse_bool_env(os.environ.get("LANGFUSE_ENABLED"), default=True),
            public_key=SecretStr(public_key) if public_key else None,
            secret_key=SecretStr(secret_key) if secret_key else None,
            host=host,
            environment=environment,
            release=release,
            sample_rate=sample_rate,
            debug=_parse_bool_env(os.environ.get("LANGFUSE_DEBUG"), default=False),
        )

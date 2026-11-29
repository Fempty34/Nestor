"""Unit tests for Langfuse telemetry configuration schema."""

import pytest
from pydantic import SecretStr

from nestor.core.config.telemetry import LangfuseConfig


def test_langfuse_config_defaults_not_configured(monkeypatch: pytest.MonkeyPatch) -> None:
    """Default config without keys reports is_configured=False."""
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)
    config = LangfuseConfig()
    assert config.enabled is True
    assert config.host == "https://cloud.langfuse.com"
    assert config.sample_rate == 1.0
    assert config.is_configured is False


def test_langfuse_config_explicit_keys() -> None:
    """Explicit keys mark config as configured unless enabled=False."""
    configured = LangfuseConfig(
        public_key=SecretStr("pk-lf-test"),
        secret_key=SecretStr("sk-lf-test"),
    )
    assert configured.is_configured is True
    assert configured.raw_public_key == "pk-lf-test"
    assert configured.raw_secret_key == "sk-lf-test"

    disabled = LangfuseConfig(
        enabled=False,
        public_key=SecretStr("pk-lf-test"),
        secret_key=SecretStr("sk-lf-test"),
    )
    assert disabled.is_configured is False


def test_langfuse_config_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """from_env loads keys, host/base_url fallback, environment, and sample rate."""
    monkeypatch.setenv("LANGFUSE_ENABLED", "true")
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-lf-env")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-lf-env")
    monkeypatch.delenv("LANGFUSE_HOST", raising=False)
    monkeypatch.setenv("LANGFUSE_BASE_URL", "https://eu.cloud.langfuse.com")
    monkeypatch.setenv("LANGFUSE_TRACING_ENVIRONMENT", "staging")
    monkeypatch.setenv("LANGFUSE_RELEASE", "0.1.0")
    monkeypatch.setenv("LANGFUSE_SAMPLE_RATE", "0.5")
    monkeypatch.setenv("LANGFUSE_DEBUG", "1")

    config = LangfuseConfig.from_env()
    assert config.is_configured is True
    assert config.raw_public_key == "pk-lf-env"
    assert config.raw_secret_key == "sk-lf-env"
    assert config.host == "https://eu.cloud.langfuse.com"
    assert config.environment == "staging"
    assert config.release == "0.1.0"
    assert config.sample_rate == 0.5
    assert config.debug is True

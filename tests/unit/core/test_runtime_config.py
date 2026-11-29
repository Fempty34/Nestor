"""Unit tests for whitelisted mutable runtime configuration schemas."""

import pytest
from pydantic import ValidationError

from nestor.core.config.runtime import (
    RUNTIME_CONFIG_WHITELIST,
    RuntimeConfig,
    RuntimeConfigUpdate,
)


def test_runtime_config_defaults_and_normalization() -> None:
    """RuntimeConfig normalizes case, trims model names, and enforces bounds."""
    cfg = RuntimeConfig(
        pipeline_mode="DEMO",  # type: ignore[arg-type]
        log_level="debug",  # type: ignore[arg-type]
        llm_drafting_model="  gemini-2.5-pro  ",
        llm_critic_model="   ",
    )
    assert cfg.pipeline_mode == "demo"
    assert cfg.log_level == "DEBUG"
    assert cfg.llm_drafting_model == "gemini-2.5-pro"
    assert cfg.llm_critic_model is None


def test_runtime_config_rejects_invalid_values_and_extra_fields() -> None:
    """RuntimeConfig rejects out-of-range values and non-whitelisted fields."""
    with pytest.raises(ValidationError):
        RuntimeConfig(fps=0.0)

    with pytest.raises(ValidationError):
        RuntimeConfig(segment_duration=-10.0)

    with pytest.raises(ValidationError):
        RuntimeConfig(llm_drafting_temperature=2.5)

    with pytest.raises(ValidationError):
        RuntimeConfig(database_url="postgresql://bad")  # type: ignore[call-arg]


def test_runtime_config_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """RuntimeConfig.from_env reads baseline defaults from environment variables."""
    monkeypatch.setenv("NESTOR_WEB_PIPELINE_MODE", "demo")
    monkeypatch.setenv("NESTOR_WEB_LOG_LEVEL", "warning")
    monkeypatch.setenv("VIDEO_FPS", "1.5")
    monkeypatch.setenv("VIDEO_BATCH_DURATION", "180")
    monkeypatch.setenv("NESTOR_WEB_HITL_PAUSE_AFTER_PREPROCESSING", "true")
    monkeypatch.setenv("NESTOR_LLM_DRAFTING_MODEL", "openrouter/claude-3.7")
    monkeypatch.setenv("NESTOR_LLM_DRAFTING_TEMPERATURE", "0.35")
    monkeypatch.setenv("NESTOR_MULTIMODAL_MODEL", "gemini-2.5-flash")

    cfg = RuntimeConfig.from_env()
    assert cfg.pipeline_mode == "demo"
    assert cfg.log_level == "WARNING"
    assert cfg.fps == 1.5
    assert cfg.segment_duration == 180.0
    assert cfg.hitl_pause_after_preprocessing is True
    assert cfg.llm_drafting_model == "openrouter/claude-3.7"
    assert cfg.llm_drafting_temperature == 0.35
    assert cfg.multimodal_model == "gemini-2.5-flash"


def test_apply_overrides_whitelist_enforcement() -> None:
    """apply_overrides rejects unknown keys unless ignore_unknown=True."""
    base = RuntimeConfig()
    updated = base.apply_overrides({"log_level": "ERROR", "fps": 2.0})
    assert updated.log_level == "ERROR"
    assert updated.fps == 2.0
    assert base.log_level == "INFO"

    with pytest.raises(ValueError, match="non-whitelisted"):
        base.apply_overrides({"database_url": "postgresql://nope"})

    ignored = base.apply_overrides(
        {"database_url": "postgresql://nope", "fps": 1.0}, ignore_unknown=True
    )
    assert ignored.fps == 1.0
    assert "database_url" not in RUNTIME_CONFIG_WHITELIST


def test_runtime_config_update_exclude_unset() -> None:
    """RuntimeConfigUpdate tracks only explicitly provided fields, including None resets."""
    patch = RuntimeConfigUpdate(log_level="DEBUG", llm_drafting_model=None)  # type: ignore[arg-type]
    overrides = patch.to_overrides()
    assert overrides == {"log_level": "DEBUG", "llm_drafting_model": None}

    with pytest.raises(ValidationError):
        RuntimeConfigUpdate(host="0.0.0.0")  # type: ignore[call-arg]
